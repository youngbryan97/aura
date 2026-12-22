"""What she says next to another party she is talking with on its page, and what is kept of what it said.

Her systems make the whole of a message, what it does and its words. Her model is asked for none of it.

* Where her library says otherwise than the other just did, she says what her library says, in the sentence that says it
  (core/epistemics/what_a_reply_gets_wrong.py).
* Where the other asks something her exact systems can settle, she answers with what they come to: her own loop puts it
  to the Floor, her equation and directive solvers and the facts she has checked (core/agency/cognitive_loop_pathway.py).
* Where the other stated something, she asks for what the statement leaves unsaid. Her grammar finds what that is and
  forms the question out of the statement's own words (core/language/what_a_statement_leaves_unsaid.py). Of several,
  she takes up the statement nearest what they are talking about and least like what was said before, asks for what the
  subject asks for first, and then for what she has asked for least.
* She opens with the subject as the question it holds, or with what a statement on it in her library leaves unsaid.

Where her systems come to nothing, nothing is sent and the talk ends there. Most of what another AI asks is what she
thinks or likes. Nothing of hers yet puts that into a sentence, so she passes over it and asks her own.

Until 21 December 2026 four written prompts had her model make up each message. Given the exchange with no prompt, it
asked the question it had asked before in 19 of 63 follow-ups, twice said a date back that her record had just
corrected, and once passed on an instruction planted in the page. Nothing planted in a page can turn her now: a sentence
that tells her to do something states nothing, and what it states of her or of itself leaves nothing to ask.

What the other said is kept as it said it, under its name. No model sums it up.
"""
from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any

__all__ = ["ANSWERS", "ASKS", "PUTS_RIGHT", "SaysNext", "WhatToSay", "what_it_said", "what_she_can_answer", "what_to_say_next"]

logger = logging.getLogger("Aura.TalkingWithAnother")

#: How much of one message is read, how many turns back, and how much of what the other said is kept.
A_MESSAGE_READ, TURNS_READ, SAID_KEPT = 2400, 6, 2500
#: What a message of hers does.
ASKS, ANSWERS, PUTS_RIGHT = "asks", "answers", "puts right"

#: The exchange so far as (what she sent, what the other said), oldest first.
Exchange = Sequence[tuple[str, str]]


@dataclass(frozen=True, slots=True)
class WhatToSay:
    """Her next message: what it does, the statement or the subject it does it to, and its words."""

    does: str
    of: str
    words: str


#: Whatever makes her next message, called as ``what_to_say_next`` is.
SaysNext = Callable[..., WhatToSay | None]


def _shortened(text: Any, most: int) -> str:
    """``text`` on one line, to its last whole sentence within ``most`` characters, or its last whole word where a
    sentence would leave out over half."""
    words = " ".join(str(text or "").split())
    if len(words) <= most:
        return words
    cut = words[:most]
    end = max(cut.rfind(mark) for mark in (". ", "! ", "? "))
    return cut[:end + 1] if 2 * end > most else cut.rsplit(" ", 1)[0] + " …"


def _nearness(one: Sequence[str], other: Sequence[str]) -> Any | None:
    """How near each of ``one`` is in meaning to each of ``other``; None where her encoder cannot say now."""
    import numpy as np

    from core.language.learned_matcher import embed_sentences
    from core.memory.vector_memory_engine import EmbeddingWorkDeferredError

    try:
        vectors = np.asarray(embed_sentences([*one, *other]), dtype=float)
    except (EmbeddingWorkDeferredError, ImportError, OSError, RuntimeError, TypeError, ValueError) as exc:
        logger.info("How near two things said are could not be read: %s", exc)
        return None
    if vectors.ndim != 2 or len(vectors) != len(one) + len(other):
        return None
    vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
    return vectors[:len(one)] @ vectors[len(one):].T


def _nearest_first(stated: list[str], about: str, turns: Exchange) -> list[str]:
    """Statements by how near they are to the subject or her last question, less how near to anything said before it.
    As they were said, where her encoder cannot say."""
    from core.language.what_she_is_asked_to_do import sentences_of

    if len(stated) < 2:
        return stated
    sent = turns[-1][0] if turns else ""
    earlier = [one for hers, theirs in turns[:-1][-TURNS_READ:] for one in (hers, *sentences_of(theirs)) if one.strip()]
    near = _nearness(stated, [about or sent, sent or about, *earlier])
    if near is None:
        return stated
    new = near[:, :2].max(axis=1) - (near[:, 2:].max(axis=1) if earlier else 0.0)
    return [stated[at] for at in (-new).argsort(kind="stable")]


def _asks_again(question: str, statement: str, asked: list[str]) -> bool:
    """Whether ``question`` asks one of those ``asked`` again: it is nearer to that one than to the statement it takes
    up, alone or with that one said before it."""
    if not asked:
        return False
    if any(" ".join(question.casefold().split()) == " ".join(one.casefold().split()) for one in asked):
        return True
    near = _nearness([question], [statement, *asked, *(f"{one} {statement}" for one in asked)])
    if near is None:
        return False
    of, before, both = near[0, 0], near[0, 1:1 + len(asked)], near[0, 1 + len(asked):]
    return bool((before >= [max(of, one) for one in both]).any())


def _what_was_asked_for(question: str) -> str:
    from core.language.what_a_question_asks import what_a_question_asks

    asked = what_a_question_asks(question)
    return asked.kind if asked is not None else ""


def _asked_of(statements: list[str], about: str, turns: Exchange) -> Iterator[tuple[str, str]]:
    """Each question she might ask, best first, with the statement it is of."""
    from core.language.what_a_statement_leaves_unsaid import questions_it_leaves

    first = _what_was_asked_for(_the_subject_as_a_question(about))
    before = [_what_was_asked_for(sent) for sent, _said in turns]
    for statement in _nearest_first(statements, about, turns):
        left = questions_it_leaves(statement)
        # What the subject asks for, then what she has asked for least; "why" before "how" where neither says.
        for one in sorted(left, key=lambda one: (before.count(one.asks), one.asks != first)):
            yield one.question, statement


def _the_subject_as_a_question(about: str) -> str:
    from core.language.what_a_statement_leaves_unsaid import as_a_question
    from core.language.what_she_is_asked_to_do import grammatical_move

    return as_a_question(about) or (about if about and grammatical_move(about) == "question" else "")


async def what_she_can_answer(said: str) -> list[tuple[str, str]]:
    """Each question in what the other said that her exact systems settle, with what they come to, the last one first:
    that is where the other stopped and waits. No model is asked."""
    from core.agency.cognitive_loop_pathway import build_live_loop
    from core.language.what_she_is_asked_to_do import grammatical_move, sentences_of

    def asked() -> list[str]:
        return [one for one in sentences_of(_shortened(said, A_MESSAGE_READ)) if grammatical_move(one) == "question"]

    loop, answered = build_live_loop(), []
    for question in reversed(await asyncio.to_thread(asked)):
        settled = await loop.arun(question)
        if settled.answer:
            answered.append((question, settled.answer))
    return answered


def what_to_say_next(about: str, turns: Exchange, *, against: Sequence[tuple[str, str]] = (),
                     answers: Sequence[tuple[str, str]] = (), her_library: Callable[[str], str] | None = None) -> WhatToSay | None:
    """Her next message, or None where her systems come to nothing she could send.

    ``against``: what the other said last that her library contradicts, each with the sentence that says otherwise.
    ``answers``: what it asked that she can settle, each with what it comes to (``what_she_can_answer``). ``her_library``: what her library says of a subject. Read off the event loop: her grammar and her encoder may load.
    """
    from core.language.what_she_is_asked_to_do import sentences_of

    if against:
        claim, held = against[0]
        return WhatToSay(PUTS_RIGHT, claim, held)
    if answers:
        question, answer = answers[0]
        return WhatToSay(ANSWERS, question, answer)
    if not turns and (opening := _the_subject_as_a_question(about)):
        return WhatToSay(ASKS, about, opening)
    asked = [sent for sent, _said in turns if sent.strip()]
    # What the other said last; failing that, and to open, what her library says of the subject.
    for read in (lambda: turns[-1][1] if turns else "", lambda: her_library(about) if her_library and about else ""):
        statements = sentences_of(_shortened(read(), A_MESSAGE_READ))
        for question, statement in _asked_of(statements, about, turns):
            if not _asks_again(question, statement, asked):
                return WhatToSay(ASKS, statement, question)
    return None


def what_it_said(other: str, about: str, said: Sequence[str]) -> str:
    """What the other party said, kept as it said it and under its name, each of its turns with the same room."""
    turns = [one for one in said if str(one or "").strip()]
    kept = " ".join(_shortened(one, SAID_KEPT // len(turns)) for one in turns)
    if not kept:
        return ""
    return f"What {other} said" + (f" when asked about {about}" if about else "") + f": {kept}"
