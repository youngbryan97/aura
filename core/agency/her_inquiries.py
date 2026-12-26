"""Bounded autonomous inquiries with independently checked answers.

The caller supplies the subject. A retrieval pass keeps its source readings.
Only a witness tied to the exact question can advance it to answered.
"""
from __future__ import annotations

import logging
import re
import time
from collections.abc import Awaitable, Callable, Iterable, Sequence
from dataclasses import InitVar, asdict, dataclass, field, replace
from typing import Any

from core.epistemics.checked_answer import AnswerEvidence, Reading
from core.epistemics.what_she_has_verified import PassageScope

__all__ = ["AnswerEvidence", "Answered", "Inquiry", "InquiryResource", "LET_GO_AFTER", "NotNowError", "Page", "Pages",
           "Question", "Reading", "investigate_one", "look_into_one", "page_from_her_library"]

logger = logging.getLogger("Aura.HerInquiries")

#: How often a question is taken up before it is let go, and how many inquiries are kept.
LET_GO_AFTER, KEPT = 2, 64
PAGES, PAGE_ROOM = 6, 9000

ANSWERED, PARTLY, OPEN, LET_GO = "answered", "partly", "open", "let go"


class NotNowError(RuntimeError):
    """What a pass needs is held for something else: it is put down, and says nothing of what it was about."""


@dataclass(frozen=True)
class Page:
    url: str
    title: str
    text: str
    material_digest: str = ""
    canonical_url: str = ""
    read_at: str = ""
    related_urls: tuple[str, ...] = ()
    scope: PassageScope = "read_day"

    def __post_init__(self) -> None:
        object.__setattr__(self, "related_urls", tuple(self.related_urls))


Pages = Callable[[str], Awaitable[Sequence[Callable[[], Awaitable[Page | None]]]]]
Resolve = Callable[[str], Awaitable[AnswerEvidence | None]]
Assess = Callable[[str, Sequence[Page]], Awaitable[AnswerEvidence | None]]


@dataclass(frozen=True, slots=True)
class InquiryResource:
    """One admitted reading operation and its work bound."""

    name: str
    read: Callable[[str], Awaitable[Sequence[Page]]]
    timeout_s: float


@dataclass(frozen=True, slots=True)
class ResourceUse:
    attempts: int = 0
    completed: bool = False
    seconds: float = 0.0


@dataclass(frozen=True, slots=True)
class MaterialCheck:
    digest: str
    attempts: int
    completed: bool

    @property
    def can_retry(self) -> bool:
        return not self.completed and self.attempts < LET_GO_AFTER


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
    resources: dict[str, ResourceUse] = field(default_factory=dict)
    material: list[Page] = field(default_factory=list)
    last_checked: AnswerEvidence | None = None
    material_check: MaterialCheck | None = None

    @staticmethod
    def of(kept: dict[str, Any]) -> Question:
        body = dict(kept)
        for key in ("evidence", "last_checked"):
            if body.get(key) is not None:
                body[key] = AnswerEvidence.of(body[key])
        if "resources" not in body and body.get("stands") == LET_GO:
            body.update(stands=OPEN, tries=0)
        body["resources"] = {key: ResourceUse(**record) for key, record in body.get("resources", {}).items()}
        body["material"] = [Page(**page) for page in body.get("material", [])[-2 * PAGES:]]
        if (check := body.get("material_check")) is not None:
            body["material_check"] = MaterialCheck(**check)
        return Question(**body)

    @property
    def verified(self) -> bool:
        return self.evidence is not None and self.evidence.matches(self.question)

    @property
    def can_retry(self) -> bool:
        return (self.stands == ANSWERED and not self.verified
                or self.stands in (OPEN, PARTLY) and (
                    bool(self.resources) or self.tries < LET_GO_AFTER
                    or self.material_check is not None and self.material_check.can_retry
                ))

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
    resource: str = ""
    advanced: bool = False
    waiting: bool = False

    def __post_init__(self, credit_before: float) -> None:
        object.__setattr__(self, "got", max(0.0, self.question.credit - credit_before))


@dataclass
class Inquiry:
    """What she is finding out about one thing."""

    about: str
    questions: list[Question] = field(default_factory=list)
    changed_at: float = 0.0
    previous_questions: list[dict[str, Any]] = field(default_factory=list)
    reply_target: str = ""

    @staticmethod
    def of(kept: Any) -> "Inquiry | None":
        try:
            held = dict(kept)
            questions = list(held.get("questions") or ())
            previous = held.get("previous_questions")
            # Old question selection and credit came from model output. Keep the record as research history.
            if previous is None:
                previous, questions = questions, []
            target = held.get("reply_target")
            if not isinstance(target, str) or not re.fullmatch(r"[0-9a-f]{64}", target):
                target = ""
            return Inquiry(str(held["about"]), [Question.of(q) for q in questions],
                           float(held.get("changed_at") or 0.0), list(previous), reply_target=target)
        # not a failure: what cannot be read as an inquiry of this shape is begun again when it is next taken up.
        except (KeyError, TypeError, ValueError):
            return None

    def kept(self) -> dict[str, Any]:
        return asdict(self)

    def next(self) -> Question | None:
        """The question to take up: the first open one, those tried before last."""
        return min((q for q in self.questions if q.can_retry), key=lambda q: q.tries, default=None)

    @property
    def can_continue(self) -> bool:
        """A question is still to be started or has a remaining check."""
        return not self.questions or self.next() is not None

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


async def page_from_her_library(doc_id: int, title: str, *, note_digest: str) -> Page | None:
    """Read the original publication when present, otherwise the local document."""
    import asyncio

    from core.epistemics.checked_answer import published_library_reading
    from core.knowledge.local_corpus import get_local_corpus_store
    from core.utils.readable_text import source_text_digest

    def read() -> Page | None:
        if not note_digest:
            return None
        publication = published_library_reading(doc_id, note_digest=note_digest)
        if publication is not None:
            return Page(publication.url, title, publication.excerpt, publication.material_digest,
                        publication.canonical_url, publication.read_at, publication.related_urls, publication.scope)
        text = get_local_corpus_store().body(doc_id)
        if source_text_digest(text) != note_digest:
            return None
        return Page(f"her library, document {doc_id}", title, text[:PAGE_ROOM], note_digest)

    return await asyncio.to_thread(read)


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
        _resolved(question, evidence)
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
            _reopen(question)
        question.tries += 1
        if question.tries >= LET_GO_AFTER:
            question.stands = LET_GO
    seen(read)
    inquiry.changed_at = time.time()
    logger.info("She asked %r: %s, from %d pages", question.question[:160], question.stands, len(read))
    return Answered(question, tuple(read), credit_before)


def _next_resource(question: Question, resources: Sequence[InquiryResource]) -> InquiryResource | None:
    pending = [(question.resources.get(resource.name, ResourceUse()), resource) for resource in resources]
    eligible = ((use, resource) for use, resource in pending if not use.completed and use.attempts < LET_GO_AFTER)
    selected = min(eligible, key=lambda entry: entry[0].attempts, default=None)
    return selected[1] if selected is not None else None


def _keep_material(question: Question, pages: Sequence[Page]) -> tuple[tuple[str, ...], bool]:
    from core.epistemics.what_she_has_verified import source_text_digest

    seen_material = set(question.readings.values())
    read = {}
    for page in pages[:PAGES]:
        digest = page.material_digest or source_text_digest(page.text)
        if page.url and page.text.strip() and digest:
            previous = next((past for past in question.material if past.url == page.url), None)
            if previous is not None and previous.read_at > page.read_at and previous.material_digest != digest:
                continue
            current = replace(page, text=page.text[:PAGE_ROOM], material_digest=digest)
            if previous is not None and previous.material_digest == digest:
                newer = max((current, previous), key=lambda item: (item.scope == "timeless", item.read_at))
                aliases = tuple(dict.fromkeys(
                    address for item in (previous, current) for address in (item.canonical_url, *item.related_urls)
                    if address and address not in (newer.url, newer.canonical_url)
                ))
                current = replace(newer, related_urls=aliases)
            read[current.url] = current.material_digest
            kept = [past for past in question.material if past.url != current.url]
            question.material = [*kept, current][-2 * PAGES:]
    question.readings.update(read)
    return tuple(read), bool(set(read.values()) - seen_material)


async def investigate_one(
    inquiry: Inquiry, *, resolve: Resolve, resources: Sequence[InquiryResource],
    seen: Callable[[Iterable[str]], Any], assess: Assess | None = None,
    checkpoint: Callable[[], Awaitable[None]] | None = None, verify_within_s: float = 12.0,
) -> Answered | None:
    """Checkpoint observations before checks, and persist the resulting decision."""
    import asyncio

    from core.runtime.chat_delivery_journal import canonical_request_hash

    if not inquiry.questions and inquiry.about.strip():
        inquiry.questions.append(Question(inquiry.about.strip(), inquiry.about.strip()))
    question = inquiry.next()
    if question is None:
        return None

    async def save() -> None:
        if checkpoint is not None:
            saved = asyncio.ensure_future(checkpoint())
            try:
                await asyncio.shield(saved)
            except asyncio.CancelledError:
                await saved
                raise

    checked_this_pass: set[str] = set()

    async def check_material() -> tuple[AnswerEvidence | None, bool]:
        if assess is None or not question.material:
            return None, False
        material = tuple(question.material)
        digest = canonical_request_hash({"question": question.question, "pages": [asdict(page) for page in material]})
        previous = question.material_check
        if previous is None or previous.digest != digest:
            previous = MaterialCheck(digest, 0, False)
        if not previous.can_retry or digest in checked_this_pass:
            return None, previous.can_retry
        checked_this_pass.add(digest)
        try:
            async with asyncio.timeout(verify_within_s):
                checked = await assess(question.question, material)
        except (TimeoutError, NotNowError):
            checked, completed = None, False
        else:
            completed = True
        check = MaterialCheck(digest, previous.attempts + 1, completed)
        question.material_check = check
        return checked, check.can_retry

    credit_before = question.credit
    deferred = False
    try:
        async with asyncio.timeout(verify_within_s):
            evidence = await resolve(question.question)
    except (TimeoutError, NotNowError):
        evidence, deferred = None, True
    retry_assessment = False
    if evidence is None or not evidence.matches(question.question):
        evidence, retry_assessment = await check_material()
    if evidence is not None and evidence.matches(question.question):
        _resolved(question, evidence)
        inquiry.changed_at = time.time()
        await save()
        return Answered(question, credit_before=credit_before)

    if question.stands == ANSWERED:
        question.resources.clear()
        question.material_check = None
        _reopen(question)
    resource = _next_resource(question, resources)
    if resource is None:
        if deferred and not resources:
            question.tries += 1
        waiting = retry_assessment or (deferred and not resources and question.tries < LET_GO_AFTER)
        question.stands = (PARTLY if question.material else OPEN) if waiting else LET_GO
        inquiry.changed_at = time.time()
        await save()
        return Answered(question, credit_before=credit_before, waiting=waiting)

    history = question.resources.get(resource.name, ResourceUse())
    began = time.monotonic()
    try:
        async with asyncio.timeout(resource.timeout_s):
            pages = await resource.read(question.search)
    except (NotNowError, TimeoutError):
        pages, completed = (), False
    else:
        completed = True
    question.resources[resource.name] = ResourceUse(history.attempts + 1, completed, time.monotonic() - began)
    question.tries += 1
    read, expanded = _keep_material(question, pages)
    pending = _next_resource(question, resources) is not None
    will_assess = bool(read) and assess is not None
    question.stands = (PARTLY if question.material else OPEN) if pending or will_assess or retry_assessment else LET_GO
    inquiry.changed_at = time.time()
    if read:
        seen(read)
    # The observations survive an interruption before the assessor returns.
    await save()
    if will_assess:
        evidence, retry_assessment = await check_material()
        if evidence is not None and evidence.matches(question.question):
            _resolved(question, evidence)
        elif not pending and not retry_assessment:
            question.stands = LET_GO
        await save()
    return Answered(question, read, credit_before, resource.name, expanded or (completed and pending),
                    waiting=(not completed and pending) or (retry_assessment and question.stands == PARTLY))


def _reopen(question: Question) -> None:
    question.stands, question.tries = OPEN, 0
    if question.evidence is not None:
        question.last_checked = question.evidence
    question.evidence = None
    question.answer = question.quote = question.where = ""


def _resolved(question: Question, evidence: AnswerEvidence) -> None:
    question.stands = ANSWERED
    question.evidence = evidence
    question.answer = evidence.answer
    question.quote = evidence.readings[0].excerpt
    question.where = evidence.readings[0].address
