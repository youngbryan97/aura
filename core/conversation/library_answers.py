"""What her library says to the questions of a turn, found before a word of the reply is written.

Where it is sure and the answer is a name, a number or a date, that is the answer to the question, with the sentence it was read in
and the article's name. Her model is then left only what else was asked. Otherwise what was read goes to the reply as something she
found, and the question stays open.
"""
from __future__ import annotations

import asyncio
import logging
from hashlib import sha256
from typing import TYPE_CHECKING

from core.conversation.supporting_evidence import record_supporting_reply_evidence
from core.runtime.errors import record_degradation
from core.runtime.the_turn_clock import time_for_supporting_read

if TYPE_CHECKING:
    from core.knowledge.what_her_library_says import Said

logger = logging.getLogger("Aura.Conversation.LibraryAnswers")

__all__ = ["keep_what_her_library_says", "prewarm_library_answers", "questions_for_her_library"]

#: How long reading may take in one turn, and the most questions of it that are read for. It is as long as a lookup outside may take
#: (chat_turn_evidence). A question takes about three seconds. At eight for the turn, the first question after a start was given up
#: while the reader was still loading, and her model then took three and a half minutes over it (22 December 2026).
WITHIN_S, MOST = 35.0, 4
#: Less sure than this, an answer is not passed on. Between here and 0.5 her first answer was right for 108 of 207 practice questions,
#: and below it for 123 of 864. Of 27 such questions it was right for 16, and her model for 5 with eighty paragraphs before it.
WORTH_TELLING = 0.3
#: The longest request it reads questions out of, in characters.
_LONGEST = 4096


async def keep_what_her_library_says(request: str) -> None:
    """Keep what her library says to the questions of ``request``, where it is made of questions about something named."""
    if len(request) > _LONGEST:
        return
    try:
        async with asyncio.timeout(time_for_supporting_read(WITHIN_S)):
            for question in (await asyncio.to_thread(questions_for_her_library, request))[:MOST]:
                await _keep(request, question)
    except TimeoutError:
        logger.info("her library was still being read when the turn went on")
    except (OSError, RuntimeError, ValueError) as exc:
        record_degradation("chat.library_answers", exc, severity="info", enforce_failure_policy=False,
                           action="left the question to the rest of the turn")


def prewarm_library_answers() -> bool:
    """Look one thing up from end to end, so nobody waits for the index to open or for a reader to load. Not on the event loop."""
    from core.knowledge.what_her_library_says import what_it_says

    return bool(what_it_says("In what year did James Cook die?"))


def questions_for_her_library(request: str) -> list[str]:
    """The questions of ``request`` that an article could answer, where it says nothing besides questions, and [] otherwise.

    What else is said can change what a question means or what would answer it: "What is the PDF of Y = X2?", after a sentence that
    says what X is, asks nothing of an article on the file format. A list to choose from, or an order about the form of the answer,
    asks for more than a fact.
    """
    from core.language.what_she_is_asked_to_do import the_questions_put_to_her
    from core.runtime.structured_input import literal_sentence_segments

    if "\n" in request.strip():
        return []
    questions = the_questions_put_to_her(request) or []
    if len(literal_sentence_segments(request)) == 1 and questions:
        questions = [request.strip()]
    if " ".join(questions) != " ".join(request.split()):
        return []
    return [one for one in questions if _asks_about_the_world(one)]


def _asks_about_the_world(question: str) -> bool:
    """Whether ``question`` speaks of neither her nor the person, and names what it is about in full.

    It is read from grammar. Whether something is named was once read from capital letters, and people mostly type without them: of
    250 searches real people had made, one would have been looked up. This way 185 are.
    """
    from core.language.english_grammar import parse
    from core.language.questions_in_full import points_back

    read = parse(question)
    if read is None or sum(not word.is_punct for word in read) < 3:
        return False
    spoken_to = any(word.pos_ in ("PRON", "DET") and {"1", "2"} & set(word.morph.get("Person")) for word in read)
    return not spoken_to and not points_back(question)


async def _keep(request: str, question: str) -> None:
    from core.knowledge.what_her_library_says import SURE, what_it_says, where_it_is_read

    found = await asyncio.to_thread(what_it_says, question)
    if not found or found[0].sure < WORTH_TELLING:
        return
    best = found[0]
    names_it = await asyncio.to_thread(_is_a_name_or_a_number, best, question=question)
    settles = names_it and best.sure >= SURE
    where = await asyncio.to_thread(where_it_is_read, best.title)
    source = question.rstrip(" .!?")
    start = request.find(source)
    record_supporting_reply_evidence(
        request, producer="her library", source=source, observed=_told(best) if names_it else _where_it_stands(best),
        scope=where if settles else f"{where}. The likeliest answer found, {best.sure:.0%} sure.",
        evidence_roots=(sha256(f"{best.title}\n{best.paragraph}".encode()).hexdigest(),),
        completes_clause=settles,
        source_span=(start, start + len(source)) if start >= 0 and request.count(source) == 1 else None,
    )


def _told(best: Said) -> str:
    return best.words if best.sentence.strip(" .") == best.words.strip(" .") else f"{best.words}\n\n“{best.sentence}”"


def _where_it_stands(best: Said) -> str:
    """The sentence her answer was read in, behind the article's title where the answer is the title's own words."""
    return best.sentence if best.words in best.sentence else f"{best.title}: {best.sentence}"


def _is_a_name_or_a_number(best: Said, *, question: str = "") -> bool:
    """A complete named or numeric value can settle the clause directly."""
    from core.knowledge.what_her_library_says import _calendar_date
    from core.language.english_grammar import parse

    shown = _where_it_stands(best)
    document = parse(shown)
    at = shown.find(best.words)
    if document is None or at < 0 or shown.count(best.words) != 1:
        return False
    end = at + len(best.words)
    inside = [word for word in document if word.idx < end and word.idx + len(word) > at and not word.is_punct]
    if any(word.idx < at or word.idx + len(word) > end for word in inside):
        return False

    def year_answer(date: tuple[int, int, int] | None) -> bool:
        year = _calendar_date(best.words)
        return (year is not None and date is not None and year[1] == 0 and year[0] == date[0]
                and any(word.lemma_ == "year" and any(child.tag_ == "WDT" for child in word.children)
                        for word in parse(question) or ()))

    for entity in document.ents:
        shared = at < entity.end_char and entity.start_char < end
        whole = at <= entity.start_char and entity.end_char <= end
        if shared and not whole and not (entity.label_ == "DATE" and year_answer(_calendar_date(entity.text))):
            return False

    for word in inside:
        if word.pos_ == "PROPN" and (
            (word.dep_ in {"compound", "flat"} and word.head.pos_ == "PROPN" and word.head not in inside)
            or any(part.dep_ in {"compound", "flat"} and part.pos_ == "PROPN" and part not in inside for part in word.children)
        ):
            return False
        if word.pos_ != "NUM" or word.dep_ not in {"nummod", "compound"} or word.head in inside:
            continue
        if word.head.pos_ == "NUM":
            return False
        nominal = document[word.head.left_edge.i:word.head.right_edge.i + 1].text
        date = _calendar_date(nominal)
        if date is not None and date[1] != 0 and not year_answer(date):
            return False
    heads = [word for word in inside if word.head.i == word.i or word.head not in inside]
    return bool(heads) and all(word.pos_ in ("PROPN", "NUM") or word.ent_type_ or any(
        child.pos_ == "NUM" for child in word.children if child in inside) for word in heads)
