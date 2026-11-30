"""What her sources say of what she is making: her library, the web and her own model, asked as one asks advisers.

Bryan, 27 November 2026: "she should be able to use the internet, her own llms, and her wikipedia corpus for advice, context,
information, solutions, research, definitions, how-tos, etc. not always as authoritative ofc. but as consulting rather than only
relying on her python."

What is asked is built from what there is, and not written by her model: the request in its own words, a rule as it is written,
what a failing check said first, and the questions on record whose answers went into kept mends of failures like it
(questions_of). Bryan, 30 November 2026: the system works out what to look up; "The model will hallucinate". Each question goes to
her library on this machine (the encyclopaedia, textbooks and manuals) and to the web, through her own browser as the finding of
things does; and what her own model would advise is asked of it once, as advice. Each answer is kept with where it came from, and
what goes to her is a reading of them, said to be advice. What is so of the program is still what its tests and checks show, which
no source is asked.
"""
from __future__ import annotations

import asyncio
import logging
import math
from collections.abc import Awaitable, Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, Field

from core.runtime.errors import record_degradation

__all__ = ["ANSWERS", "AQuestion", "Consulted", "Said", "answering", "consult", "nearest_answers", "questions_of"]

logger = logging.getLogger("Making.Consulting")

#: How many questions are asked, how many answers of each source are kept for each, and how much of an answer is read.
QUESTIONS, OF_EACH, AN_ANSWER = 4, 3, 420
#: How many passages her library is searched for by words, for those that answer to be chosen from by meaning: as many again as
#: are kept, three times over, so that the nearest by meaning need not be among the first by words.
FOUND_BY_WORDS = OF_EACH * 4
#: How long the web is given for all of them, in seconds, and her library for each: it answers in well under a second.
WEB_S, LIBRARY_S = 90.0, 10.0


#: A question of making something, and a passage of an encyclopedia that answers it. How near her encoder holds the least near
#: of these is how near a passage of her library has to be to a question to be read as answering it. LIVE 28 November 2026,
#: asked how a reading tracker should keep its data, her library gave Ember.js, Google Cloud Datastore and Object REXX.
ANSWERS: tuple[tuple[str, str], ...] = (
    ("How should a small app keep what is put in it between one use and the next?",
     "Web storage provides web applications with methods for storing data in the browser. Data kept with localStorage stays after "
     "the browser is closed and is there the next time the page is opened."),
    ("How can a search find a title even when it is spelled wrongly?",
     "Approximate string matching, often called fuzzy string searching, finds strings that match a pattern approximately rather than "
     "exactly, allowing for letters left out, added or swapped."),
    ("What makes a progress bar easy to read at a glance?",
     "A progress bar is a graphical control element that shows how far an operation has gone. The filled part grows from one end, and "
     "it is often shown with the percentage in text beside it."),
    ("How should a list with nothing in it yet be shown?",
     "An empty state is what an interface shows when there is no content yet. A good one says what will appear there and offers the "
     "action that puts the first thing in."),
    ("How should dates be written so that people read them easily?",
     "ISO 8601 writes dates year, month, day, for machines to sort. For people, applications usually show the month as a word and "
     "follow the conventions of the reader's locale."),
    ("Which colours can people with colour blindness tell apart?",
     "People with red-green colour blindness confuse reds and greens of similar lightness, so designers pair colour with shape, "
     "pattern or text rather than letting colour alone carry the meaning."),
    ("How does a jump in a platform game come to feel right?",
     "In platform games a jump is usually a parabola: the character leaves the ground with an upward speed that gravity takes away each "
     "frame, and many games cut the jump short when the button is let go."),
)
#: Her encoder, for some texts: [] where it is not loaded.
Vectors = Callable[[Iterable[str]], list[list[float]]]
_BOUND: dict[Any, float] = {}


def _vectors(texts: Iterable[str]) -> list[list[float]]:
    from core.cognition.evidence_relevance import vectors_if_ready

    return vectors_if_ready(list(texts))


def _as_asked(question: str) -> str:
    from core.memory.embedding_model import query_prompt

    return query_prompt("document") + " ".join(str(question).split())


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    top, na, nb = sum(x * y for x, y in zip(a, b, strict=False)), math.sqrt(sum(x * x for x in a)), math.sqrt(sum(y * y for y in b))
    return top / (na * nb) if na and nb else 0.0


def _bound(vectors: Vectors) -> float | None:
    if vectors not in _BOUND:
        made = vectors([text for question, passage in ANSWERS for text in (_as_asked(question), passage)])
        if len(made) != 2 * len(ANSWERS):
            return None
        _BOUND[vectors] = min(_cosine(made[2 * i], made[2 * i + 1]) for i in range(len(ANSWERS)))
    return _BOUND[vectors]


def answering(question: str, passages: Sequence[str], vectors: Vectors | None = None) -> list[bool]:
    """For each passage, whether it answers the question as near as the passages on record answer theirs; every one, where her
    encoder is not there to read them."""
    vectors = vectors or _vectors
    texts = [" ".join(str(p or "").split())[:AN_ANSWER * 2] for p in passages]
    bound = _bound(vectors) if texts else None
    made = vectors([_as_asked(question), *texts]) if bound is not None else []
    if bound is None or len(made) != len(texts) + 1:
        return [True] * len(texts)
    return [_cosine(made[0], vector) >= bound for vector in made[1:]]


def nearest_answers(question: str, passages: Sequence[str], most: int, vectors: Vectors | None = None) -> list[int]:
    """Which passages answer the question as near as the passages on record answer theirs, the nearest first, at most ``most``:
    what a wide search by words found, read again by meaning (retrieve, then rerank). The first ``most``, as found, where her
    encoder is not there to read them."""
    vectors = vectors or _vectors
    texts = [" ".join(str(p or "").split())[:AN_ANSWER * 2] for p in passages]
    bound = _bound(vectors) if texts else None
    made = vectors([_as_asked(question), *texts]) if bound is not None else []
    if bound is None or len(made) != len(texts) + 1:
        return list(range(min(most, len(texts))))
    near = [(_cosine(made[0], vector), i) for i, vector in enumerate(made[1:])]
    return [i for score, i in sorted(near, reverse=True) if score >= bound][:most]


class AQuestion(BaseModel):
    question: str = Field(description="something worth knowing to make it well, as a question that makes sense read alone")
    search: str = Field(description="the words to look it up by")


#: The most words of a question a search is made of: a search engine reads the first words of what it is given most.
SEARCH_WORDS = 12


def questions_of(said: Sequence[str], *, helped: Sequence[str] = (), written_in: str = "") -> list[Any]:
    """What to ask her sources, built from what there is: each thing said (a rule as written, what a failing check said first) as
    how to build it, then each question on record whose answers went into a mend that was kept, of failures like this one. None
    of it is written by her model (core/making/inquiry.py builds the rest)."""
    from core.making.inquiry import Question, searched_as

    out: list[Any] = []
    for intent, texts in (("how to build it", said), ("asked before", helped)):
        for text in texts:
            question = " ".join(str(text or "").split())[:240]
            if question and question not in {q.asked for q in out}:
                out.append(Question(intent, question, searched_as(question.rstrip(".?!"), written_in), ("web", "library")))
    return out[:QUESTIONS]


@dataclass(frozen=True)
class Said:
    """One answer, and where it came from, and what the question it answers was for."""

    question: str
    source: Literal["library", "web", "her model"]
    where: str
    text: str
    intent: str = ""


@dataclass
class Consulted:
    asked: list[str]
    said: list[Said]

    def reading(self) -> str:
        """What her sources said, to weigh: each with where it came from, none of it checked against what she is making."""
        if not self.said:
            return ""
        lines = ["What her sources say, which is advice to weigh and not what is so of it:"]
        for intent in dict.fromkeys(s.intent for s in self.said if s.source != "her model"):
            lines.append(f"\n{intent.capitalize() if intent else 'Asked'}:")
            for question in self.asked:
                answers = [s for s in self.said if s.question == question and s.intent == intent and s.source != "her model"]
                if answers:
                    lines.append(f"{question}")
                    lines += [f"- {s.source}, {s.where}: {s.text}" for s in answers]
        advice = [s for s in self.said if s.source == "her model"]
        lines += [f"\nWhat her own model would advise{' of ' + s.question if s.question else ''}, not looked up, a view to weigh: {s.text}" for s in advice]
        return "\n".join(lines)


Write = Callable[[str, int], Awaitable[str]]
Library = Callable[[str], Sequence[tuple[str, str, str]]]
Web = Callable[[Sequence[str]], Awaitable[Sequence[tuple[str, str, str, str]]]]


def _short(text: str, most: int = AN_ANSWER) -> str:
    text = " ".join(str(text or "").split())
    return text if len(text) <= most else text[:most].rsplit(" ", 1)[0] + "…"


def her_library(query: str) -> list[tuple[str, str, str]]:
    """Her library's passages for a query, found by its words, more of them than are kept, to be read again by meaning:
    (title, shelf, words)."""
    from core.knowledge.local_corpus import get_local_corpus_store

    return [(hit.title, hit.source, hit.snippet) for hit in get_local_corpus_store().search(query, FOUND_BY_WORDS)]


async def the_web(queries: Sequence[str]) -> list[tuple[str, str, str, str]]:
    """What the web gives for each query, in her own browser: (query, address, title, words around it)."""
    from core.search.engines_in_her_browser import search_in_her_browser

    found = await search_in_her_browser(list(queries), at_most=OF_EACH, principal="research_pipeline")
    return [(query, url, title, around) for query in queries for url, title, around in (found.get(query) or [])[:OF_EACH]]


async def consult(asked: Sequence[Any], *, write: Write, library: Library | None = None, web: Web | None = None,
                  advice_on: str = "") -> Consulted:
    """Ask her sources the questions ``asked`` (core/making/inquiry.py), each of the sources it is for: the web and her library
    every one meant for them, and her own model the first that is for its advice, or, where none is and ``advice_on`` is given,
    what it would advise of that. Nothing that does not answer holds anything up: what comes back by its time is what was said."""
    from core.making.inquiry import by_intent

    # Her library and the web as they are when she asks, where she is not given others to ask.
    library = library or her_library
    web = web or the_web
    questions = by_intent([q for q in asked if q.asked.strip() and q.search.strip()])[:QUESTIONS]

    # Her library, the web and her own model are asked at once, and none waits on another: the web is pages loading and her model
    # is writing. MEASURED 29 November 2026, asked one after another they took four of the first five minutes of making a game.
    async def from_the_library() -> list[Said]:
        out: list[Said] = []
        for q in (q for q in questions if "library" in q.sources):
            # Looked up by the words to look it up by and by the question as it is asked, for her library is read both by its
            # words and by their meaning; what does not answer the question is left on the shelf below.
            hits: list[tuple[str, str, str]] = []
            for words in dict.fromkeys([q.search, q.asked]):
                try:
                    found = await asyncio.wait_for(asyncio.to_thread(library, words), timeout=LIBRARY_S)
                except (TimeoutError, OSError, RuntimeError, ValueError) as why:
                    logger.info("Her library was not read for %r: %s", words, why)
                    found = []
                hits += [hit for hit in found if hit[0] not in {had[0] for had in hits}]
            # Found widely by its words, read again by meaning: what answers the question nearest is kept, and the rest is left on
            # the shelf (retrieve, then rerank).
            best = await asyncio.to_thread(nearest_answers, q.asked, [words for _title, _shelf, words in hits], OF_EACH) if hits else []
            out += [Said(q.asked, "library", f"{hits[i][0]} ({hits[i][1]})", _short(hits[i][2]), q.intent) for i in best]
        return out

    async def from_the_web() -> list[Said]:
        searched = [q for q in questions if "web" in q.sources]
        if not searched:
            return []
        try:
            found = await asyncio.wait_for(web([q.search for q in searched]), timeout=WEB_S)
        except (TimeoutError, OSError, RuntimeError, ValueError) as why:
            logger.info("The web was not read: %s", why)
            found = []
        by_search = {q.search: q for q in searched}
        return [Said(by_search[query].asked if query in by_search else query, "web", f"{_short(title, 90)} <{url}>", _short(around),
                     by_search[query].intent if query in by_search else "") for query, url, title, around in found if around.strip()]

    async def from_her_model() -> list[Said]:
        mine = next((q for q in questions if "her model" in q.sources), None)
        if mine is not None:
            words = await write(f"{advice_on}\n\nWhat would you advise of this: {mine.asked}? Say it briefly.".strip(), 700)
            return [Said(mine.asked, "her model", "asked", _short(words, 1600), mine.intent)] if words.strip() else []
        if not advice_on:
            return []
        words = await write(f"{advice_on}\n\nWhat would you advise, as somebody who has made many of these: what makes one feel finished and "
                            "well made, and what is easy to get wrong?", 700)
        return [Said("", "her model", "asked", _short(words, 1600), "best practice")] if words.strip() else []

    # A source that fails says nothing, and holds up none of the others; and whatever is still asking when this is left is
    # stopped, so that no page is left loading behind it. A web search left running when one of the others failed kept a browser's
    # connection open past the end of the loop that asked, and the loop could not be closed.
    asking = [asyncio.ensure_future(ask()) for ask in (from_the_library, from_the_web, from_her_model)]
    try:
        answered = await asyncio.gather(*asking, return_exceptions=True)
    finally:
        for task in asking:
            if not task.done():
                task.cancel()
    for source, got in zip(("her library", "the web", "her model"), answered, strict=True):
        if isinstance(got, BaseException):
            record_degradation("making.consulting", got, action=f"{source} said nothing to this consult")
    library_said, web_said, model_said = (got if isinstance(got, list) else [] for got in answered)
    said: list[Said] = [*library_said, *web_said, *model_said]
    logger.info("Consulted on %d question(s): %d from her library, %d from the web, %d from her model.", len(questions),
                sum(s.source == "library" for s in said), sum(s.source == "web" for s in said), sum(s.source == "her model" for s in said))
    return Consulted([q.asked for q in questions], said)
