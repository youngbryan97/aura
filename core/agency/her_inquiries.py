"""Bounded autonomous inquiries with independently checked answers.

The caller supplies the subject. A retrieval pass keeps its source readings.
Only a witness tied to the exact question can advance it to answered.
"""
from __future__ import annotations

import logging
import time
from collections.abc import Awaitable, Callable, Iterable, Sequence
from dataclasses import InitVar, asdict, dataclass, field
from typing import Any

__all__ = ["AnswerEvidence", "Answered", "Inquiry", "LET_GO_AFTER", "NotNowError", "Page", "Pages",
           "Question", "Reading", "look_into_one", "page_from_her_library"]

logger = logging.getLogger("Aura.HerInquiries")

#: How often a question is taken up before it is let go, and how many inquiries are kept.
LET_GO_AFTER, KEPT = 2, 64
PAGES, PAGE_ROOM = 4, 9000

ANSWERED, PARTLY, OPEN, LET_GO = "answered", "partly", "open", "let go"


class NotNowError(RuntimeError):
    """What a pass needs is held for something else: it is put down, and says nothing of what it was about."""


@dataclass(frozen=True, slots=True)
class Reading:
    address: str
    digest: str
    excerpt: str = ""
    read_on: str = ""


@dataclass(frozen=True, slots=True)
class AnswerEvidence:
    """An answer and the readings that establish it for one exact question."""

    question: str
    answer: str
    readings: tuple[Reading, ...]
    valid_on: str = ""

    def matches(self, question: str) -> bool:
        return (self.question == question and bool(self.answer.strip()) and bool(self.readings)
                and all(r.address and r.digest for r in self.readings)
                and (not self.valid_on or self.valid_on == time.strftime("%Y-%m-%d")))

    @staticmethod
    def of(kept: dict[str, Any]) -> AnswerEvidence:
        return AnswerEvidence(kept["question"], kept["answer"], tuple(Reading(**r) for r in kept["readings"]),
                              kept.get("valid_on", ""))


@dataclass(frozen=True)
class Page:
    url: str
    title: str
    text: str


Pages = Callable[[str], Awaitable[Sequence[Callable[[], Awaitable[Page | None]]]]]
Resolve = Callable[[str], Awaitable[AnswerEvidence | None]]


@dataclass
class Question:
    question: str
    search: str
    stands: str = OPEN
    answer: str = ""
    quote: str = ""
    where: str = ""
    tries: int = 0
    evidence: AnswerEvidence | None = None
    readings: dict[str, str] = field(default_factory=dict)

    @staticmethod
    def of(kept: dict[str, Any]) -> Question:
        body = dict(kept)
        if body.get("evidence") is not None:
            body["evidence"] = AnswerEvidence.of(body["evidence"])
        return Question(**body)

    @property
    def verified(self) -> bool:
        return self.evidence is not None and self.evidence.matches(self.question)

    @property
    def can_retry(self) -> bool:
        return (self.stands == ANSWERED and not self.verified
                or self.stands in (OPEN, PARTLY) and self.tries < LET_GO_AFTER)

    @property
    def credit(self) -> float:
        return 1.0 if self.stands == ANSWERED and self.verified else 0.0


@dataclass(frozen=True)
class Answered:
    """What one pass came to."""

    question: Question
    read: tuple[str, ...] = ()
    credit_before: InitVar[float] = 0.0
    got: float = field(init=False)

    def __post_init__(self, credit_before: float) -> None:
        object.__setattr__(self, "got", max(0.0, self.question.credit - credit_before))


@dataclass
class Inquiry:
    """What she is finding out about one thing."""

    about: str
    questions: list[Question] = field(default_factory=list)
    changed_at: float = 0.0
    previous_questions: list[dict[str, Any]] = field(default_factory=list)

    @staticmethod
    def of(kept: Any) -> "Inquiry | None":
        try:
            held = dict(kept)
            questions = list(held.get("questions") or ())
            previous = held.get("previous_questions")
            # Old question selection and credit came from model output. Keep the record as research history.
            if previous is None:
                previous, questions = questions, []
            return Inquiry(str(held["about"]), [Question.of(q) for q in questions],
                           float(held.get("changed_at") or 0.0), list(previous))
        # not a failure: what cannot be read as an inquiry of this shape is begun again when it is next taken up.
        except (KeyError, TypeError, ValueError):
            return None

    def kept(self) -> dict[str, Any]:
        return asdict(self)

    def next(self) -> Question | None:
        """The question to take up: the first open one, those tried before last."""
        return min((q for q in self.questions if q.can_retry), key=lambda q: q.tries, default=None)

    @property
    def is_done(self) -> bool:
        """Every question it came to has an answer."""
        return bool(self.questions) and all(q.credit == 1.0 for q in self.questions)

    @property
    def met(self) -> float:
        """How much of what it came to has been answered."""
        return sum(q.credit for q in self.questions) / len(self.questions) if self.questions else 0.0

    def known(self) -> list[str]:
        return [f"{q.question} {q.evidence.answer}" for q in self.questions if q.credit and q.evidence is not None]


async def page_from_her_library(doc_id: int, title: str) -> Page | None:
    """A document of her library (core/knowledge/local_corpus.py) as a page to read, as much of it as a page is read; None
    where it cannot be read. What her search answers from her library has no address on the web: LIVE 27 November 2026
    "What are the standard times for quiet hours in residential areas?" was answered by five documents of hers, and her
    inquiry read none of them."""
    import asyncio

    from core.knowledge.local_corpus import get_local_corpus_store

    text = await asyncio.to_thread(get_local_corpus_store().body, int(doc_id), max_chars=PAGE_ROOM)
    return Page(f"her library, document {doc_id}", title, text) if text.strip() else None


async def look_into_one(inquiry: Inquiry, *, resolve: Resolve, pages: Pages,
                        seen: Callable[[Iterable[str]], Any]) -> Answered | None:
    """Resolve the caller's question, or retain reads that may support a later check."""
    from core.epistemics.what_she_has_verified import source_text_digest

    if not inquiry.questions and inquiry.about.strip():
        question = inquiry.about.strip()
        inquiry.questions.append(Question(question, question))
    question = inquiry.next()
    if question is None:
        return None
    credit_before = question.credit
    evidence = await resolve(question.question)
    read: list[str] = []
    if evidence is not None and evidence.matches(question.question):
        question.stands = ANSWERED
        question.evidence = evidence
        question.answer = evidence.answer
        question.quote = evidence.readings[0].excerpt
        question.where = evidence.readings[0].address
    else:
        found = list(await pages(question.search))[:PAGES]
        for open_page in found:
            page = await open_page()
            if page is not None and (digest := source_text_digest(page.text)):
                question.readings[page.url] = digest
                read.append(page.url)
        if found and not read:
            raise NotNowError("the pages found for the question could not be read")
        if question.stands == ANSWERED:
            question.stands, question.tries = OPEN, 0
            question.evidence = None
            question.answer = question.quote = question.where = ""
        question.tries += 1
        if question.tries >= LET_GO_AFTER:
            question.stands = LET_GO
    seen(read)
    inquiry.changed_at = time.time()
    logger.info("She asked %r: %s, from %d pages", question.question[:160], question.stands, len(read))
    return Answered(question, tuple(read), credit_before)
