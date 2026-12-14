"""Persistent inquiries with bounded local research and checked answers."""

import asyncio
import hashlib
import json
import logging
import math
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from threading import Lock
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from core.cognition.asking_her_sources import (
    LIBRARY,
    MODEL,
    OF_EACH,
    WEB,
    SourceRead,
    read_local_sources,
    told_about,
)
from core.cognition.what_could_still_be import WhatCouldStillBe
from core.config import config
from core.epistemics.checked_answer import (
    AnswerEvidence,
    Reading,
    checked_answer,
    checked_passage_answer,
    published_library_reading,
)
from core.epistemics.what_she_has_verified import SourceReading, her_verified_facts, key_of
from core.runtime.atomic_writer import atomic_write_text
from core.runtime.background_policy import (
    background_activity_allowed,
    background_loop_start_allowed,
)
from core.runtime.errors import FallbackClassification, Severity, record_degradation
from core.runtime.executors import off_the_loop
from core.runtime.service_access import resolve_orchestrator
from core.utils.concurrency import cancel_and_join
from core.utils.task_tracker import get_task_tracker

_DISPUTE_ID_PREFIX = "fact-dispute:"
#: A claim about the world that a person told her, held open until her sources settle it.
_TOLD_ID_PREFIX = "told-claim:"
#: A question about the world she raised herself, held open until her sources settle it. What follows the prefix is the
#: digest her knowledge graph files the same question under (KnowledgeGraph.ask_question).
_WONDERED_ID_PREFIX = "wondered:"
BELIEF_REVIEW_DOMAIN = "belief_review"
GOAL_INQUIRY_DOMAIN = "goal_inquiry"
#: The unknown an open question's possible answers are held under (core/cognition/what_could_still_be.py): every
#: answer a source told, held at once and weighed by the sources that told it, until a checked answer rules the rest out.
THE_ANSWER = "the answer"
#: A side of a disputed claim, as a possible answer.
HOLDS, DOES_NOT_HOLD = "the claim holds", "the claim does not hold"


logger = logging.getLogger("Aura.InquiryEngine")


def _record_inquiry_degradation(
    error: BaseException,
    *,
    action: str,
    severity: Severity = "warning",
    classification: FallbackClassification = FallbackClassification.SAFE_FALLBACK,
    extra: dict[str, Any] | None = None,
) -> None:
    record_degradation(
        "inquiry_engine",
        error,
        severity=severity,
        action=action,
        classification=classification,
        receipt_required=severity in {"degraded", "critical"},
        extra=extra,
    )


def _held_publications(question: str) -> list[SourceReading]:
    """Read observations already collected for the exact inquiry."""
    publications = []
    for piece in told_about(question, sources=(WEB,), exact=True):
        if (piece.question != question or piece.publication_passage is None
                or type(piece.at) not in (int, float) or not 0 < piece.at <= time.time()):
            continue
        try:
            day = time.strftime("%Y-%m-%d", time.localtime(piece.at))
        except (OverflowError, OSError, ValueError):
            continue
        publications.append(SourceReading(
            piece.publication_passage, piece.address, piece.material_digest, piece.canonical_url, day, piece.related_urls,
        ))
    return publications


def _library_witnesses(question: str, local: tuple[SourceRead, ...]) -> list[tuple[int, str]]:
    return [
        (piece.library_document_id, piece.material_digest)
        for read in local if read.source == LIBRARY and read.completed
        for piece in read.told
        if piece.source == LIBRARY and piece.question == question
        and type(piece.library_document_id) is int and piece.library_document_id > 0
        and piece.material_digest
    ]


def _local_publications(witnesses: tuple[tuple[int, str], ...]) -> list[SourceReading]:
    return [
        original for document, digest in witnesses
        if (original := published_library_reading(document, note_digest=digest)) is not None
    ]


def _clamp(value: Any, *, low: float, high: float, default: float) -> float:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return default
    return max(low, min(high, numeric)) if math.isfinite(numeric) else default


def _default_db_path() -> Path:
    return config.paths.data_dir / "inquiry_journal.json"


@dataclass
class Evidence:
    """A piece of evidence for or against a question's provisional answer."""
    content: str
    source: str                # "research", "conversation", "reflection", "synthesis"
    weight: float              # -1.0 (contradicts) to +1.0 (supports)
    timestamp: float = field(default_factory=lambda: time.time())
    confidence: float = 0.6   # how reliable this piece is


@dataclass
class OpenQuestion:
    """
    A question Aura is actively pursuing.
    Not a task. A genuine intellectual inquiry.
    """
    id: str
    question: str              # The question in natural language
    domain: str
    urgency: float             # 0.0-1.0, from EpistemicTracker
    opened_at: float
    last_active: float
    evidence: list[Evidence] = field(default_factory=list)
    sub_questions: list[str] = field(default_factory=list)
    provisional_answer: str = ""
    confidence: float = 0.0
    research_attempts: int = 0
    status: str = "open"          # "open", "forming", "contested", "queued", "settled", "suspended"
    # How many times this question came up in conversation
    conversation_references: int = 0
    answer_evidence: AnswerEvidence | None = None
    local_reads: list[dict[str, Any]] = field(default_factory=list)
    local_publication_witnesses: list[tuple[int, str]] = field(default_factory=list)
    source_check_pending: bool = False
    last_research_at: float = 0.0
    opposing_readings: tuple[Reading, ...] = ()
    #: Every answer proposed for it, held at once (WhatCouldStillBe.as_record), with where each came from, what
    #: weighed it, and what ruled any out and why. Empty until an answer is proposed.
    possible: dict[str, Any] = field(default_factory=dict)
    #: Each telling weighed: the kind of source, its address, the digest of what was read, and the answer it told. A
    #: telling met again in a later round of research is the same telling, and is not weighed twice.
    told: list[dict[str, str]] = field(default_factory=list)
    evidence_schema: int = 2
    research_rounds: int = 0
    suspension_reason: str = ""

    def age_days(self) -> float:
        return (time.time() - self.opened_at) / 86400

    def freshness(self) -> float:
        """0.0 = stale, 1.0 = just opened."""
        hours_since_active = (time.time() - self.last_active) / 3600
        return max(0.0, 1.0 - hours_since_active / 48)

    def to_context_snippet(self, reliability: dict[str, list[int]] | None = None) -> str:
        standing = possible_answers(self)
        parts = [f"OPEN INQUIRY: {self.question}", f"  Status: {self.status}"]
        if self.suspension_reason:
            parts.append(f"  Research paused: {self.suspension_reason}")
        if standing:
            # The candidate set is open. Normalized weights over supplied
            # candidates are conditional on that set, even after calibration.
            choices = "; ".join(sorted(answer[:120] for answer, _ in standing))
            qualifier = "sources not yet checked" if reliability is not None and not calibrated(self, reliability) else "candidate set open"
            parts.append(f"  Possible answers: {choices} ({qualifier})")
        readings = sum(len(read.get("sources") or ()) for read in self.local_reads)
        if readings:
            parts.append(f"  Retained source passages awaiting interpretation: {readings}")
        return "\n".join(parts)


def _held(q: OpenQuestion) -> WhatCouldStillBe | None:
    if not q.possible:
        return None
    try:
        return WhatCouldStillBe.from_record(q.possible)
    # not a failure: a record that does not read is answers not yet proposed, and they are proposed again.
    except (KeyError, TypeError, ValueError):
        return None


def _an_answer(text: str) -> str:
    return " ".join(str(text).split())[:600]


def _reliability_told(telling: dict[str, str]) -> float:
    """How often the source of ``telling`` was taken to tell the true answer when it told it; for a telling kept
    before that was kept, what a source no check has scored is taken to be (``reliability_of``)."""
    try:
        reliability = float(telling["reliability"])
    except (KeyError, TypeError, ValueError):
        return reliability_of({}, telling.get("where", ""))[0]
    return reliability if 0.0 < reliability < 1.0 else reliability_of({}, telling.get("where", ""))[0]


def _answers_weighed(q: OpenQuestion, proposed: list[tuple[str, str]]) -> WhatCouldStillBe:
    """Every answer proposed for ``q`` (each with where it came from), weighed by every telling kept for ``q`` from the
    first: an answer thought of after a telling is weighed by it as if it had been held then, so the order sources told
    their answers in does not change what they come to, and each telling counts once."""
    answers = list(dict.fromkeys([answer for answer, _ in proposed] + [t.get("answer", "") for t in q.told]))
    held = WhatCouldStillBe.of({THE_ANSWER: answers})
    held.proposed = [(THE_ANSWER, answer, came_from) for answer, came_from in proposed]
    others = max(1, len(answers) - 1)
    for telling in q.told:
        told, reliability = telling.get("answer", ""), _reliability_told(telling)
        held.observe((THE_ANSWER,), lambda a, told=told, r=reliability: r if a == told else (1.0 - r) / others,
                     because=f"{telling.get('came_from') or telling.get('where') or 'a source'} told it")
    return held


def propose_answer(q: OpenQuestion, answer: str, came_from: str) -> WhatCouldStillBe:
    """``answer`` held beside the answers already proposed for ``q``, with where it came from, and all of them weighed
    again by every telling kept."""
    answer = _an_answer(answer)
    before = _held(q)
    proposed = [(str(value), str(why)) for _name, value, why in before.proposed] if before is not None else []
    if answer not in {value for value, _ in proposed}:
        proposed.append((answer, came_from))
    held = _answers_weighed(q, proposed)
    q.possible = held.as_record()
    return held


def _address_identity(address: str) -> str:
    try:
        parsed = urlsplit(address)
    except ValueError:
        return ""
    if not parsed.netloc:
        return address
    return urlunsplit((parsed.scheme.lower(), parsed.netloc.lower(), parsed.path or "/", parsed.query, ""))


def _shares_source(first: dict[str, str], second: dict[str, str]) -> bool:
    return any(first.get(key) and first[key] == second.get(key) for key in ("address", "digest"))


def _teller_digest(teller: str, proposition: str) -> str:
    return hashlib.sha256(f"{teller}\n{proposition}".encode()).hexdigest()


def told_answer(q: OpenQuestion, answer: str, came_from: str, reliability: float, *, where: str = "",
                address: str = "", digest: str = "") -> bool:
    """Hold an explicitly supplied candidate and weigh independently anchored tellings."""
    answer = _an_answer(answer)
    if not answer or where == MODEL or q.status == "settled":
        return False
    likelihood = float(reliability)
    candidate = {
        "where": where, "address": _address_identity(address), "digest": digest,
        "answer": answer, "came_from": came_from, "reliability": repr(likelihood),
    }
    # A declared candidate can remain under consideration. A telling with
    # missing ancestry cannot change its likelihood.
    admissible = bool(where and candidate["address"] and digest and 0.0 < likelihood < 1.0)
    fresh = admissible and not any(_shares_source(past, candidate) for past in q.told)
    if fresh:
        q.told.append(candidate)
    propose_answer(q, answer, came_from)
    return fresh


def _checked_value(evidence: AnswerEvidence) -> str:
    if evidence.claim_value == "holds":
        return HOLDS
    if evidence.claim_value == "refuted":
        return DOES_NOT_HOLD
    return _an_answer(evidence.candidate)


def settled_by_check(q: OpenQuestion, evidence: AnswerEvidence) -> None:
    """Resolve the typed answer while keeping its deciding readings."""
    answer = _checked_value(evidence)
    if not answer:
        # The receipt establishes a response, but a paragraph cannot refute
        # unrelated candidate strings by failing to spell them verbatim.
        return
    held = propose_answer(q, answer, "a checked answer")
    where = ", ".join(r.address for r in evidence.readings[:3])
    held.observe((THE_ANSWER,), lambda a: 1.0 if a == answer else 0.0, because=f"checked against {where}")
    q.possible = held.as_record()


def reliability_of(record: dict[str, list[int]], where: str) -> tuple[float, int]:
    """How often a kind of source has told the answer a check then found, by Laplace's rule (one right and one wrong
    before any is checked), and of how many tellings."""
    right, of = (record.get(where) or [0, 0])[:2]
    return (right + 1.0) / (of + 2.0), int(of)


def calibrated(q: OpenQuestion, record: dict[str, list[int]]) -> bool:
    """Whether every kind of source that weighed ``q``'s answers has had a telling checked: until then its weight is a
    prior, and the shares it gives are not yet probabilities."""
    return bool(q.told) and all(reliability_of(record, t.get("where", ""))[1] > 0 for t in q.told)


def possible_answers(q: OpenQuestion) -> list[tuple[str, float]]:
    """The answers still held for ``q``, the likeliest first, with how likely each is."""
    held = _held(q)
    return list(held.spread(THE_ANSWER).items()) if held is not None else []


def a_person(by: str) -> str:
    """A person as a source with a record of their own: what ``by`` tells her is scored apart from what anyone else
    tells her, and apart from her library and the web."""
    return f"what {' '.join(str(by).split()) or 'a person'} told her"


def wondered_digest(question: str) -> str:
    """The digest her knowledge graph files a question under (KnowledgeGraph.ask_question)."""
    return hashlib.sha256(question.encode()).hexdigest()[:16]


def _answered_where_she_wondered(digest: str, answer: str) -> None:
    """Answer the question her knowledge graph shows her wondering, now that her sources have settled it."""
    from core.container import ServiceContainer

    knowledge = ServiceContainer.get("knowledge_graph", default=None)
    answer_question = getattr(knowledge, "answer_question", None)
    if callable(answer_question):
        answer_question(digest, answer)


def how_much_a_check_would_teach(record: dict[str, list[int]], where: str, *, waiting: int = 0) -> float:
    """How much settling one more of ``where``'s tellings would tell her about how often it is right: the spread of
    Beta(right + 1, wrong + 1) over its spread before any check. 1.0 for a source never checked, falling toward 0.0 as
    checks accumulate, whichever way they went.

    ``waiting`` tellings of the same source already held open will be checked first, so they count as checks under
    way, split between right and wrong by the record so far: ten claims from one person teach less each than one."""
    right, of = (record.get(where) or [0, 0])[:2]
    p = (right + 1.0) / (of + 2.0)
    a, b = right + waiting * p + 1.0, max(0, of - right) + waiting * (1.0 - p) + 1.0
    spread = math.sqrt(a * b / ((a + b) ** 2 * (a + b + 1.0)))
    return spread / math.sqrt(1.0 / 12.0)


# ─── InquiryEngine ───────────────────────────────────────────────────────────

class InquiryEngine:
    """Own the retained questions and schedule independent source reads."""

    name = "inquiry_engine"
    MAX_ACTIVE = 7
    MAX_HELD = 50
    MAX_RESEARCH_ATTEMPTS = 5
    RESEARCH_INTERVAL = 600

    def __init__(self):
        self._questions: list[OpenQuestion] = []
        self._settled: list[OpenQuestion] = []
        #: Per kind of source, how many of its tellings a check found right, and of how many.
        self._reliability: dict[str, list[int]] = {}
        self._db_path = _default_db_path()
        self._epistemic = None
        self._journal_writer = Lock()
        self._research_task: asyncio.Task | None = None
        self.running = False
        self._load()
        logger.info("InquiryEngine constructed (%d active questions).", len(self._questions))

    async def on_start_async(self) -> None:
        if background_loop_start_allowed():
            await self.start()

    async def start(self):
        from core.container import ServiceContainer
        if self._research_task is not None and not self._research_task.done():
            return
        self._epistemic = ServiceContainer.get("epistemic_tracker", default=None)

        self.running = True
        self._research_task = get_task_tracker().create_task(
            self._research_loop(), name="InquiryEngine.research"
        )

        # Seed from existing epistemic gaps
        await self._seed_from_epistemic()

        try:
            from core.event_bus import get_event_bus
            await get_event_bus().publish("mycelium.register", {
                "component": "inquiry_engine",
                "hooks_into": ["epistemic_tracker", "asking_her_sources", "checked_answer"]
            })
        except (ImportError, AttributeError, RuntimeError) as exc:
            _record_inquiry_degradation(
                exc,
                action="continued online after mycelium registration failed",
                classification=FallbackClassification.AUDIT_GAP,
                extra={"component": "inquiry_engine"},
            )
            logger.debug("InquiryEngine mycelium registration failed: %s", exc)

        logger.info("InquiryEngine ONLINE — %d active questions.", len(self._questions))

    async def stop(self):
        self.running = False
        if self._research_task:
            await cancel_and_join(self._research_task, owner="core.epistemics.inquiry_engine")
        await off_the_loop(self._save)

    # ─── Public API ──────────────────────────────────────────────────────────

    def open_question(self, question: str, domain: str, urgency: float = 0.5,
                      from_gap: bool = False) -> OpenQuestion:
        """Open one exact question within its domain."""
        opened, changed = self._open_question(question, domain, urgency)
        if changed:
            self._save()
        return opened

    async def open_question_async(self, question: str, domain: str, urgency: float = 0.5) -> OpenQuestion:
        """Open on the scheduling lane and persist without holding its loop."""
        opened, changed = self._open_question(question, domain, urgency)
        if changed:
            await off_the_loop(self._save)
        return opened

    async def review_claim_async(self, claim: str) -> OpenQuestion | None:
        """Review one exact claim using checked evidence or schedule a local inquiry."""
        return await self._review_exact_async(claim, BELIEF_REVIEW_DOMAIN, proposition=True)

    async def investigate_goal_async(self, goal: str) -> OpenQuestion | None:
        """Hold a goal for local investigation, subject to the inquiry budget."""
        return await self._review_exact_async(goal, GOAL_INQUIRY_DOMAIN)

    async def _review_exact_async(
        self, question: str, domain: str, *, proposition: bool = False,
    ) -> OpenQuestion | None:
        question = " ".join(question.split())
        if not question or len(question) > 500:
            return None
        evidence = await off_the_loop(checked_answer, question)
        settled = next((q for q in reversed(self._settled)
                        if (q.question, q.domain) == (question, domain)), None)
        if evidence is None and settled is not None:
            witnesses = tuple(settled.local_publication_witnesses)

            def recheck() -> AnswerEvidence | None:
                readings = _held_publications(question) + _local_publications(witnesses)
                return checked_passage_answer(question, readings)

            evidence = await off_the_loop(recheck)
            # Research may have replaced the settled row during the reread.
            if not any(q is settled for q in self._settled):
                return None
        held = next((q for q in self._questions if (q.question, q.domain) == (question, domain)), None)
        if evidence is not None and evidence.matches(question) and (not proposition or evidence.claim_value is not None):
            if held is None and settled is not None and settled.answer_evidence == evidence:
                # A caller may be retrying after an earlier persistence failure.
                await off_the_loop(self._save, require_durable=True)
                return settled
            if held is None:
                now = time.time()
                held = OpenQuestion(uuid.uuid4().hex, question, domain, 0.5, now, now)
                if settled is not None:
                    held.local_publication_witnesses = list(settled.local_publication_witnesses)
                self._questions.append(held)
            if settled is not None:
                self._settled.remove(settled)
            self._settle_checked_question(held, evidence)
            await off_the_loop(self._save, require_durable=True)
            return held
        if held is not None:
            await off_the_loop(self._save, require_durable=True)
            return held
        if (len(self._questions) >= self.MAX_HELD
                or proposition and sum(map(self._researchable, self._questions)) >= self.MAX_ACTIVE):
            return None
        held, _ = self._open_question(question, domain, 0.5)
        await off_the_loop(self._save, require_durable=True)
        return held

    def _open_question(self, question: str, domain: str, urgency: float) -> tuple[OpenQuestion, bool]:
        question = " ".join(question.split())
        if not question:
            raise ValueError("question text is required")
        for existing in self._questions:
            if (existing.question, existing.domain) == (question, domain):
                return existing, False
        if len(self._questions) >= self.MAX_HELD:
            raise ValueError("The inquiry journal has no space for a new question.")

        now = time.time()
        opened = OpenQuestion(
            id=str(uuid.uuid4())[:8], question=question, domain=domain, urgency=urgency,
            opened_at=now, last_active=now,
        )
        self._questions.append(opened)
        self._allocate_research_slots()
        logger.info("New inquiry: [%s] %s", domain, question[:80])
        return opened, True

    def hear_a_claim(self, claim: str, by: str) -> OpenQuestion | None:
        """A claim about the world that ``by`` told her, held open as a question whose answer they told: the claim
        holds. Their telling is weighed by their own record (``a_person``), and when her sources settle the claim that
        record moves. The same claim told again by someone else is the same question with a second telling.

        Its urgency is ``how_much_a_check_would_teach`` about the teller, so with only ``MAX_ACTIVE`` questions held, a
        claim from someone she has rarely checked keeps its place over one from someone she has checked often."""
        claim = " ".join(str(claim or "").split())
        if not claim or len(claim) > 500:
            return None
        where, record = a_person(by), self._reliability_record()
        proposition = key_of(claim)
        identity = f"{_TOLD_ID_PREFIX}{hashlib.sha256(proposition.encode()).hexdigest()}"
        # A pending row from an earlier schema can retain its identity where
        # the complete proposition matches, even if its old hash had folded case.
        q = next((held for held in self._questions if held.domain == "told_claim"
                  and key_of(held.question) == proposition), None)
        waiting = sum(
            1 for held in self._questions
            if held is not q and any(t.get("where") == where for t in held.told)
        )
        teaches = how_much_a_check_would_teach(record, where, waiting=waiting)
        if q is None:
            if len(self._questions) >= self.MAX_HELD:
                return None
            now = time.time()
            q = OpenQuestion(identity, claim, "told_claim", teaches, now, now)
            self._questions.append(q)
        else:
            q.urgency = max(q.urgency, teaches)
            q.last_active = time.time()
        told_answer(
            q, HOLDS, f"{by} said so", reliability_of(record, where)[0], where=where, address=f"conversation:{by}",
            digest=_teller_digest(by, proposition),
        )
        self._allocate_research_slots()
        return q

    async def hear_a_claim_async(self, claim: str, by: str) -> OpenQuestion | None:
        """``hear_a_claim`` on the event loop, with the record written off it."""
        q = self.hear_a_claim(claim, by)
        await off_the_loop(self._save)
        return q

    def wonder(self, question: str) -> OpenQuestion | None:
        """A question about the world she raised herself, in a reply or a thought (core/cognition/what_she_wonders.py),
        held open until her sources settle it, when the question her knowledge graph shows her wondering is answered.

        The more often she raises it, the more urgent it is: raised n times, n / (n + 1), a half the first time."""
        question = " ".join(str(question or "").split())
        if not question or len(question) > 500:
            return None
        identity = f"{_WONDERED_ID_PREFIX}{wondered_digest(question)}"
        q = self._get_by_id(identity)
        now = time.time()
        if q is None:
            if len(self._questions) >= self.MAX_HELD:
                return None
            q = OpenQuestion(identity, question, "wondered", 0.0, now, now)
            self._questions.append(q)
        q.conversation_references += 1
        q.last_active = now
        raised = q.conversation_references
        q.urgency = max(q.urgency, raised / (raised + 1.0))
        self._allocate_research_slots()
        return q

    async def wonder_async(self, question: str) -> OpenQuestion | None:
        """``wonder`` on the event loop, with the record written off it."""
        q = self.wonder(question)
        await off_the_loop(self._save)
        return q

    def add_evidence(self, question_id: str, content: str, source: str,
                     weight: float, confidence: float = 0.6):
        """Add a piece of evidence to a question."""
        q = self._get_by_id(question_id)
        if not q:
            return
        q.evidence.append(Evidence(
            content=content, source=source, weight=weight, confidence=confidence
        ))
        q.last_active = time.time()

        self._save()

    def reference_in_conversation(self, question_id: str):
        """Called when this question comes up in a real conversation."""
        q = self._get_by_id(question_id)
        if q:
            q.conversation_references += 1
            q.last_active = time.time()
            q.urgency = min(1.0, q.urgency + 0.05)

    def _reliability_record(self) -> dict[str, list[int]]:
        """Per kind of source, how many of its tellings a check found right, and of how many."""
        return self.__dict__.setdefault("_reliability", {})

    def _settle_checked_question(self, q: OpenQuestion, evidence: AnswerEvidence) -> None:
        if not evidence.matches(q.question):
            raise ValueError("answer evidence belongs to another question or has expired")
        q.answer_evidence = evidence
        q.provisional_answer = evidence.answer
        settled_by_check(q, evidence)
        checked = _checked_value(evidence)
        if checked:
            basis = [{"address": _address_identity(r.address), "digest": r.digest} for r in evidence.readings]
            record = self._reliability_record()
            for telling in q.told:
                where = telling.get("where", "")
                if not where or where == MODEL or any(_shares_source(telling, item) for item in basis):
                    continue
                if q.domain == "told_claim":
                    address = telling.get("address", "")
                    teller = address.removeprefix("conversation:")
                    if teller == address or where != a_person(teller) or telling.get("digest") not in {
                        _teller_digest(teller, key_of(q.question)),
                        _teller_digest(teller, q.question),
                    }:
                        continue
                right, of = (record.get(where) or [0, 0])[:2]
                record[where] = [right + (telling.get("answer") == checked), of + 1]
        q.status = "settled"
        self._questions.remove(q)
        self._settled = [*self._settled[-49:], q]
        self._allocate_research_slots()

    def _researchable(self, q: OpenQuestion) -> bool:
        return (q.status in {"open", "forming", "contested"}
                and max(q.research_attempts, q.research_rounds) < self.MAX_RESEARCH_ATTEMPTS)

    def get_active_question(self) -> OpenQuestion | None:
        return max(
            (q for q in self._questions if self._researchable(q)),
            key=lambda q: q.urgency * q.freshness(), default=None,
        )

    def get_context_for(self, topic: str, limit: int = 2) -> str:
        """
        Get relevant open questions as a context block for CognitiveKernel.
        Returns empty string if nothing relevant.
        """
        lower = topic.lower()
        relevant = []
        for q in self._questions:
            overlap = self._text_overlap(lower, q.question.lower())
            domain_match = q.domain.lower() in lower or lower in q.domain.lower()
            if overlap > 0.2 or domain_match:
                relevant.append((overlap + (0.2 if domain_match else 0), q))

        relevant.sort(key=lambda entry: entry[0], reverse=True)
        if not relevant:
            return ""

        snippets = [q.to_context_snippet(self._reliability_record()) for _, q in relevant[:limit]]
        return "ACTIVE INQUIRIES:\n" + "\n".join(snippets)

    def notify_topic(self, topic: str, domain: str = "general"):
        """
        Called when a topic comes up in conversation.
        May open a question if there's a gap, or boost an existing one.
        """
        # Check if this matches an existing question
        for q in self._questions:
            if self._text_overlap(topic.lower(), q.question.lower()) > 0.3:
                q.conversation_references += 1
                q.urgency = min(1.0, q.urgency + 0.03)
                return

        # Check epistemic tracker for a gap
        if self._epistemic:
            gaps = self._epistemic.get_urgent_gaps(min_urgency=0.5)
            for gap in gaps:
                if self._text_overlap(topic.lower(), gap.domain.lower() + " " + gap.description.lower()) > 0.3:
                    self.open_question(gap.seed_question, gap.domain, gap.urgency)
                    return

    # ─── Research loop ───────────────────────────────────────────────────────

    async def _research_loop(self):
        """Keep one admitted research pass in progress at a time."""
        while self.running:
            await asyncio.sleep(self.RESEARCH_INTERVAL)
            if self.running and background_activity_allowed(resolve_orchestrator()):
                try:
                    await self._research_once()
                except (OSError, RuntimeError, TypeError, ValueError) as exc:
                    _record_inquiry_degradation(
                        exc, action="kept the inquiry scheduler active after a failed research pass",
                    )

    async def _research_once(self) -> None:
        await self._reconcile_verified_disputes()
        self._allocate_research_slots()
        q = min(
            (q for q in self._questions if self._researchable(q)),
            key=self._research_order,
            default=None,
        )
        if q is not None:
            await self._research_question(q)

    async def _reconcile_verified_disputes(self) -> None:
        """Open a local investigation for the exact proposition that lacks consensus."""
        current = {f"{_DISPUTE_ID_PREFIX}{row.claim_identity}": row
                   for row in await off_the_loop(lambda: her_verified_facts().disputes())}
        changed = False
        readings = {
            identity: tuple(Reading(row.url, row.source_digest, row.quote, row.read_at)
                            for row in (dispute.supports, dispute.contradicts))
            for identity, dispute in current.items()
        }
        for q in tuple(self._questions):
            if not q.id.startswith(_DISPUTE_ID_PREFIX):
                continue
            if q.id in current and q.question == current[q.id].claim:
                if q.opposing_readings != readings[q.id]:
                    q.opposing_readings = readings[q.id]
                    q.research_attempts = 0
                    q.research_rounds = 0
                    if q.suspension_reason:
                        q.status = "open"
                        q.suspension_reason = ""
                    changed = True
                continue
            answer = await off_the_loop(checked_answer, q.question)
            if self._get_by_id(q.id) is not q:
                continue
            if answer is not None and answer.matches(q.question):
                self._settle_checked_question(q, answer)
            else:
                self._questions.remove(q)
            changed = True

        existing = {q.id for q in self._questions}
        now = time.time()
        for identity, dispute in current.items():
            if len(self._questions) >= self.MAX_HELD or sum(map(self._researchable, self._questions)) >= self.MAX_ACTIVE:
                break
            if identity in existing or len(dispute.claim) > 500:
                continue
            opened = OpenQuestion(identity, dispute.claim, "verified_claim",
                                  0.0, now, now, opposing_readings=readings[identity])
            propose_answer(opened, HOLDS, f"{dispute.supports.url} supports it")
            propose_answer(opened, DOES_NOT_HOLD, f"{dispute.contradicts.url} contradicts it")
            self._questions.append(opened)
            changed = True
        if changed:
            await off_the_loop(self._save)

    async def _research_question(self, q: OpenQuestion) -> None:
        if not self._researchable(q):
            return
        question = q.question
        coverage = q.source_check_pending and bool(q.local_reads) and all(
            read.get("status") in ("complete", "empty") for read in q.local_reads
        )
        retry_check = False
        try:
            answer = await off_the_loop(checked_answer, question)
            if answer is None or not answer.matches(question):
                if q.source_check_pending:
                    # A previous checkpoint write may have failed and left the
                    # receipts only in memory. Make them durable before use.
                    await off_the_loop(self._save, require_durable=True)
                held = await off_the_loop(_held_publications, question)
                witnesses = tuple(q.local_publication_witnesses)
                publications = await off_the_loop(_local_publications, witnesses) if witnesses else []
                answer = await off_the_loop(checked_passage_answer, question, held + publications)
                if answer is None and not q.source_check_pending:
                    reads = await read_local_sources(question)
                    if self._get_by_id(q.id) is not q or q.question != question:
                        return
                    if reads:
                        coverage = all(read.completed for read in reads)
                        q.local_reads = [
                            {**read.receipt(), "sources": [
                                {"where": piece.where, "address": piece.address,
                                 "material_digest": piece.material_digest, "words": piece.words}
                                for piece in read.told if piece.question == question
                            ]}
                            for read in reads
                        ]
                        recent = _library_witnesses(question, reads)
                        q.local_publication_witnesses = list(dict.fromkeys((*recent, *witnesses)))[
                            :OF_EACH * self.MAX_RESEARCH_ATTEMPTS
                        ]
                        q.source_check_pending = True
                        await off_the_loop(self._save, require_durable=True)
                        if self._get_by_id(q.id) is not q or q.question != question:
                            return
                        combined = tuple(q.local_publication_witnesses)
                        if set(combined) != set(witnesses):
                            publications = await off_the_loop(_local_publications, combined)
                            answer = await off_the_loop(checked_passage_answer, question, held + publications)
        except (OSError, RuntimeError, TypeError, ValueError) as exc:
            _record_inquiry_degradation(
                exc,
                action="kept the inquiry open after an independent research pass failed",
                extra={"question_id": q.id},
            )
            coverage, answer = False, None
            retry_check = q.source_check_pending
        if self._get_by_id(q.id) is not q or q.question != question:
            return
        q.research_rounds = max(q.research_attempts, q.research_rounds) + 1
        q.last_research_at = time.time()
        q.source_check_pending = retry_check
        if (answer is not None and answer.matches(question)
                and (q.domain != BELIEF_REVIEW_DOMAIN or answer.claim_value is not None)):
            self._settle_checked_question(q, answer)
            if q.id.startswith(_WONDERED_ID_PREFIX):
                await off_the_loop(_answered_where_she_wondered, q.id.removeprefix(_WONDERED_ID_PREFIX), answer.answer)
        elif coverage:
            q.research_attempts += 1
        if q.status != "settled" and q.research_rounds >= self.MAX_RESEARCH_ATTEMPTS:
            q.status = "suspended"
            if retry_check:
                q.suspension_reason = "The research budget ended before the retained observations could be checked."
            elif coverage:
                q.suspension_reason = "The independent sources did not establish a checked answer."
            else:
                q.suspension_reason = "The research budget ended with source observations unavailable."
        self._allocate_research_slots()
        await off_the_loop(self._save)

    # ─── Seeding ─────────────────────────────────────────────────────────────

    async def _seed_from_epistemic(self):
        """Seed initial questions from epistemic tracker's gaps."""
        if not self._epistemic:
            return
        gaps = self._epistemic.get_urgent_gaps(min_urgency=0.5)
        settled = {
            (q.question, q.domain) for q in self._settled
            if q.answer_evidence is not None and q.answer_evidence.matches(q.question)
        }
        seeded = 0
        available = min(5, self.MAX_HELD - len(self._questions),
                        self.MAX_ACTIVE - sum(map(self._researchable, self._questions)))
        for gap in gaps:
            if seeded >= available:
                break
            question = " ".join(gap.seed_question.split())
            if not question or (question, gap.domain) in settled:
                continue
            _, changed = self._open_question(question, gap.domain, gap.urgency)
            seeded += changed
        if seeded:
            await off_the_loop(self._save)
            logger.info("InquiryEngine: seeded %d questions from epistemic gaps.", seeded)

    # ─── Helpers ─────────────────────────────────────────────────────────────

    @staticmethod
    def _research_order(question: OpenQuestion) -> tuple[float, float, float]:
        return question.last_research_at, -question.urgency, question.opened_at

    def _allocate_research_slots(self) -> None:
        """Fit pending inquiries to the research budget while retaining the rest."""
        pending = sorted((q for q in self._questions if q.status == "queued" or self._researchable(q)),
                         key=self._research_order)
        for index, q in enumerate(pending):
            if index >= self.MAX_ACTIVE:
                q.status = "queued"
            elif q.status == "queued":
                q.status = "open"

    def _get_by_id(self, question_id: str) -> OpenQuestion | None:
        return next((q for q in self._questions if q.id == question_id), None)

    @staticmethod
    def _text_overlap(a: str, b: str) -> float:
        """Simple word-level Jaccard similarity."""
        words_a = set(w for w in str(a).lower().split() if len(w) > 3)
        words_b = set(w for w in str(b).lower().split() if len(w) > 3)
        if not words_a or not words_b:
            return 0.0
        return len(words_a & words_b) / len(words_a | words_b)

    # ─── Persistence ─────────────────────────────────────────────────────────

    def _restore_evidence(self, payload: Any) -> Evidence:
        if not isinstance(payload, dict):
            raise TypeError("evidence payload must be an object")
        return Evidence(
            content=str(payload.get("content", ""))[:800],
            source=str(payload.get("source", "unknown") or "unknown")[:80],
            weight=_clamp(payload.get("weight", 0.0), low=-1.0, high=1.0, default=0.0),
            timestamp=_clamp(payload.get("timestamp", time.time()), low=0.0, high=time.time(), default=time.time()),
            confidence=_clamp(payload.get("confidence", 0.6), low=0.0, high=1.0, default=0.6),
        )

    def _restore_question(self, payload: Any) -> OpenQuestion:
        if not isinstance(payload, dict):
            raise TypeError("question payload must be an object")
        question_text = str(payload.get("question", "") or "").strip()
        if not question_text:
            raise ValueError("question text is required")
        status = str(payload.get("status", "open") or "open").lower()
        if status not in {"open", "forming", "settled", "suspended", "contested", "queued"}:
            status = "open"
        opened_at = _clamp(payload.get("opened_at", time.time()), low=0.0, high=time.time(), default=time.time())
        last_active = _clamp(payload.get("last_active", opened_at), low=opened_at, high=time.time(), default=opened_at)
        question = OpenQuestion(
            id=str(payload.get("id") or str(uuid.uuid4())[:8])[:80],
            question=question_text[:500],
            domain=str(payload.get("domain", "general") or "general")[:120],
            urgency=_clamp(payload.get("urgency", 0.5), low=0.0, high=1.0, default=0.5),
            opened_at=opened_at,
            last_active=last_active,
            provisional_answer=str(payload.get("provisional_answer", "") or "")[:1200],
            confidence=_clamp(payload.get("confidence", 0.0), low=0.0, high=1.0, default=0.0),
            research_attempts=max(0, int(payload.get("research_attempts", 0) or 0)),
            status=status,
            conversation_references=max(0, int(payload.get("conversation_references", 0) or 0)),
        )
        evidence_payloads = payload.get("evidence", [])
        if not isinstance(evidence_payloads, list):
            evidence_payloads = []
        restored_evidence: list[Evidence] = []
        for item in evidence_payloads[:50]:
            try:
                restored_evidence.append(self._restore_evidence(item))
            except (TypeError, ValueError) as exc:
                _record_inquiry_degradation(
                    exc,
                    action="skipped invalid inquiry evidence while loading durable store",
                    extra={"question_id": question.id},
                )
        question.evidence = restored_evidence
        sub_questions = payload.get("sub_questions", [])
        if isinstance(sub_questions, list):
            question.sub_questions = [str(item)[:500] for item in sub_questions[:20] if str(item or "").strip()]
        checked = payload.get("answer_evidence")
        if isinstance(checked, dict):
            try:
                receipt = AnswerEvidence.of(checked)
                if receipt.matches(question.question):
                    question.answer_evidence = receipt
            except (KeyError, TypeError, AttributeError, ValueError):
                logger.warning("Could not read checked answer for inquiry %s", question.id)
        question.last_research_at = _clamp(
            payload.get("last_research_at", 0), low=0.0, high=time.time(), default=0.0
        )
        if "last_research_at" not in payload:
            question.research_attempts = 0
        question.research_rounds = max(question.research_attempts, int(payload.get("research_rounds", 0) or 0))
        question.suspension_reason = str(payload.get("suspension_reason") or "")[:240]
        local_reads = payload.get("local_reads", [])
        if isinstance(local_reads, list):
            question.local_reads = [item for item in local_reads if isinstance(item, dict)]
        witnesses = payload.get("local_publication_witnesses")
        if isinstance(witnesses, list):
            question.local_publication_witnesses = list(dict.fromkeys(
                (row[0], row[1]) for row in witnesses[:OF_EACH * self.MAX_RESEARCH_ATTEMPTS]
                if isinstance(row, list) and len(row) == 2 and type(row[0]) is int and row[0] > 0
                and isinstance(row[1], str) and len(row[1]) == 64 and all(c in "0123456789abcdef" for c in row[1])
            ))
        question.source_check_pending = payload.get("source_check_pending") is True and bool(question.local_reads)
        typed_answers = payload.get("evidence_schema") == question.evidence_schema
        told = payload.get("told")
        if typed_answers and isinstance(told, list):
            question.told = [
                {str(k): str(v) for k, v in t.items()} for t in told
                if isinstance(t, dict) and t.get("address") and t.get("digest") and t.get("where")
                and t["where"] != MODEL
            ]
        possible = payload.get("possible")
        if typed_answers and isinstance(possible, dict):
            question.possible = possible
            if _held(question) is None:
                question.possible = {}
        opposition = payload.get("opposing_readings")
        if isinstance(opposition, list) and len(opposition) == 2:
            try:
                question.opposing_readings = tuple(Reading(**row) for row in opposition)
            except (TypeError, ValueError):
                logger.warning("Could not read the conflicting sources for inquiry %s", question.id)
        if question.answer_evidence is None:
            if question.provisional_answer:
                question.evidence.append(Evidence(question.provisional_answer, "historical", 0.0, confidence=0.0))
            question.provisional_answer = ""
            question.confidence = 0.0
            if question.status in {"forming", "settled", "contested"}:
                question.status = "open"
        if question.status in {"open", "forming", "contested"} and not self._researchable(question):
            question.status = "suspended"
            question.suspension_reason = "The research budget ended before an answer could be checked."
        return question

    def _quarantine_corrupt_store(self) -> None:
        quarantine_path = self._db_path.with_name(
            f"{self._db_path.stem}.corrupt-{int(time.time())}{self._db_path.suffix}"
        )
        try:
            self._db_path.replace(quarantine_path)
        except OSError as exc:
            _record_inquiry_degradation(
                exc,
                action="left corrupt inquiry journal in place after quarantine move failed",
                severity="degraded",
                classification=FallbackClassification.AUDIT_GAP,
                extra={"path": str(self._db_path)},
            )

    def _save(self, *, require_durable: bool = False) -> None:
        try:
            with self._journal_writer:
                data = {
                    "questions": [asdict(q) for q in self._questions],
                    "settled": [asdict(q) for q in self._settled[-50:]],
                    "reliability_schema": 2,
                    "reliability": self._reliability_record(),
                }
                atomic_write_text(self._db_path, json.dumps(data, indent=2))
        except (OSError, TypeError, ValueError) as e:
            if require_durable:
                raise
            _record_inquiry_degradation(
                e,
                action="kept in-memory inquiries after durable save failed",
                severity="degraded",
                extra={"path": str(self._db_path), "active_questions": len(self._questions)},
            )
            logger.debug("InquiryEngine save failed: %s", e)

    def _load(self):
        if not self._db_path.exists():
            return
        try:
            raw = self._db_path.read_text(encoding="utf-8")
        except OSError as e:
            _record_inquiry_degradation(
                e,
                action="started with empty inquiry journal after durable load failed",
                severity="degraded",
                extra={"path": str(self._db_path)},
            )
            logger.debug("InquiryEngine load failed: %s", e)
            return
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as e:
            _record_inquiry_degradation(
                e,
                action="started with empty inquiry journal and quarantined corrupt store",
                severity="degraded",
                classification=FallbackClassification.AUDIT_GAP,
                extra={"path": str(self._db_path)},
            )
            self._quarantine_corrupt_store()
            return
        if not isinstance(data, dict):
            _record_inquiry_degradation(
                TypeError("inquiry journal root must be an object"),
                action="started with empty inquiry journal after invalid store root",
                severity="degraded",
                classification=FallbackClassification.AUDIT_GAP,
                extra={"path": str(self._db_path)},
            )
            return
        reliability = data.get("reliability")
        if data.get("reliability_schema") == 2 and isinstance(reliability, dict):
            self._reliability = {
                str(k): v for k, v in reliability.items()
                if isinstance(v, list) and len(v) == 2 and all(type(n) is int for n in v)
                and 0 <= v[0] <= v[1]
            }
        for qd in data.get("questions", []):
            try:
                self._questions.append(self._restore_question(qd))
            except (AttributeError, TypeError, ValueError) as exc:
                _record_inquiry_degradation(
                    exc,
                    action="skipped invalid active inquiry while loading durable store",
                    extra={"path": str(self._db_path)},
                )
                logger.debug("Skipped invalid active inquiry: %s", exc)
        self._allocate_research_slots()
        for qd in data.get("settled", []):
            try:
                restored = self._restore_question(qd)
                if restored.answer_evidence is None:
                    # Keep historical entries available in the journal without counting them as checked.
                    restored.status = "suspended"
                self._settled.append(restored)
            except (AttributeError, TypeError, ValueError) as exc:
                _record_inquiry_degradation(
                    exc,
                    action="skipped invalid settled inquiry while loading durable store",
                    extra={"path": str(self._db_path)},
                )
                logger.debug("Skipped invalid settled inquiry: %s", exc)

    def get_status(self) -> dict[str, Any]:
        active = [q for q in self._questions if self._researchable(q)]
        return {
            "active_questions": len(active),
            "queued_questions": sum(q.status == "queued" for q in self._questions),
            "suspended_questions": sum(q.status == "suspended" for q in self._questions),
            "settled":          sum(q.answer_evidence is not None and q.answer_evidence.matches(q.question) for q in self._settled),
            "most_urgent":      max(active, key=lambda q: q.urgency).question[:60] if active else None,
            "avg_confidence":   round(
                sum(q.confidence for q in active) / max(1, len(active)), 2
            ),
            "told_claims_open": sum(q.id.startswith(_TOLD_ID_PREFIX) for q in active),
            "her_wonderings_open": sum(q.id.startswith(_WONDERED_ID_PREFIX) for q in active),
            "how_often_each_source_was_right": {
                where: {"right": right, "of": of} for where, (right, of, *_) in self._reliability_record().items()
            },
        }


# ─── Singleton ───────────────────────────────────────────────────────────────

_engine: InquiryEngine | None = None

def get_inquiry_engine() -> InquiryEngine:
    global _engine
    if _engine is None:
        _engine = InquiryEngine()
    return _engine
