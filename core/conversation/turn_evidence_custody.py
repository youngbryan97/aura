"""Exact ownership for evidence produced while serving one conversation turn.

``ContextVar`` answers *which turn is this code running under?* It does not
answer *may this task write evidence for that turn?* Async tasks inherit a
copy of their parent's context, so putting a mutable collector in a ContextVar
lets every background task spawned during a request mutate the foreground
reply's evidence. Making the value immutable fixes contamination but also
makes legitimate child-task writes invisible to the parent.

This module answers it with the context itself. A custody object lives in a
contextvar, so the children a turn starts inherit it and nothing else does: a
background task started before the turn, a loop running beside it, or another
turn sees nothing to write into. Two further facts close the gap — the turn
must still be open, and the session and turn the execution runs under must be
this one's — which together refuse a child that outlives its turn and a task
carrying an older turn's context.

An earlier version enumerated the exact (thread, task) pairs allowed to write,
and handed out one-use leases so a deliberate child could join. That refused
the turn's own tool loop and repair passes unless somebody had threaded a lease
to them by hand, and where nobody had, the turn reported that its tools had
found nothing.
"""

from __future__ import annotations

import contextvars
import logging
import math
import time
from collections.abc import Iterator
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Literal

from core.conversation.delivered_history import delivered_exchange_messages
from core.conversation.rolling_dialogue import DialogueWindow, admitted_dialogue
from core.conversation.session_scope import (
    conversation_session_var,
    conversation_turn_var,
    current_conversation_session,
    current_conversation_turn,
    normalize_conversation_id,
    normalize_conversation_turn_id,
    user_question_var,
)
from core.runtime.context_budget_usage import ContextBudgetUsage
from core.runtime.lockdep import checked_lock
from core.runtime.tool_result_contracts import tool_receipt_is_unconfirmed

__all__ = [
    "CompleteRuntimeAnswer",
    "READ_IN_HER_BROWSER",
    "READ_ON_HER_SCREEN",
    "TurnEvidenceCustody",
    "a_page_she_read_awaits_her_answer",
    "bind_turn_evidence_custody",
    "current_turn_evidence_custody",
    "record_turn_capability_availability",
    "record_turn_tools_offered",
    "record_turn_model_generation",
    "record_complete_runtime_answer",
    "record_turn_grounding",
    "record_turn_operational_self",
    "record_turn_context_budget",
    "take_turn_context_budget",
    "record_turn_transcript",
    "record_turn_sensory_evidence",
    "record_turn_world_evidence",
    "record_turn_world_source",
    "turn_capability_availability",
    "turn_tools_offered",
    "turn_model_generations",
    "turn_grounding_evidence",
    "turn_operational_self",
    "turn_transcript",
    "turn_sensory_evidence",
    "turn_world_evidence",
    "turn_world_sources",
]


_logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class CompleteRuntimeAnswer:
    """A response that a native producer established for the complete request."""

    request: str
    text: str
    status: str
    confidence: Literal["computed", "observed"]


@dataclass(frozen=True, slots=True)
class ClaimEvidenceSnapshot:
    revision: int
    receipts: tuple[dict[str, Any], ...]
    offered: tuple[str, ...]
    sensory: tuple[dict[str, Any], ...]


def _the_same_call(one: dict[str, Any], other: dict[str, Any]) -> bool:
    """Whether two receipts duplicate an observation of the same call.

    Her tool loop's calls carry what she made, so they are told apart by that: the loop and the caller that writes its
    batch word what came back differently. Different outcomes or unverified
    requirements are separate evidence even when the observed call is the same.
    """
    if any(one.get(field) != other.get(field) for field in (
        "tool", "ok", "effect_observed", "input_dispatched", "not_so", "captured_output", "step_dispatches",
    )):
        return False
    if tool_receipt_is_unconfirmed(one) != tool_receipt_is_unconfirmed(other):
        return False
    if (one.get("dispatch_id") or other.get("dispatch_id")) and one.get("dispatch_id") != other.get("dispatch_id"):
        return False
    made, also_made = one.get("as_made"), other.get("as_made")
    call_id = made.get("id") if isinstance(made, dict) else None
    other_id = also_made.get("id") if isinstance(also_made, dict) else None
    if call_id and other_id:
        return call_id == other_id and made.get("arguments") == also_made.get("arguments")
    return all(
        one.get(field) == other.get(field)
        for field in ("action", "object_ref", "observed_content", "evidence", "verification", "as_made")
    )


class TurnEvidenceCustody:
    """Synchronized evidence owned by one exact session/turn/task tree."""

    def __init__(self, *, session_id: str, turn_id: str) -> None:
        session = normalize_conversation_id(session_id)
        turn = normalize_conversation_turn_id(turn_id)
        if not session or not turn:
            raise ValueError("turn evidence custody requires exact session and turn identities")
        self.session_id = session
        self.turn_id = turn
        self.started_at = time.time()
        self._lock = checked_lock("core.conversation.turn_evidence_custody", reentrant=True)
        self._receipts: list[dict[str, Any]] = []
        self._capability_dispatches: dict[str, str] = {}
        self._solved_answers: dict[str, str] = {}
        self._complete_answers: dict[str, set[CompleteRuntimeAnswer]] = {}
        self._runtime_notices: set[str] = set()
        self._grounding: list[str] = []
        self._bound_source_text: dict[str, str] = {}
        #: What each checked finding says, word for word. The turn's own record of it is written for the log, with figures hidden.
        self._findings: dict[str, dict[str, Any]] = {}
        self._operational_self = ""
        self._exchange_appraisal: dict[str, Any] | None = None
        self._work_subjects: tuple[str, ...] = ()
        self._work_subject_confirmed = False
        self._work_status_project: str = ""
        self._work_status_request: str = ""
        self._work_status_summary: str = ""
        self._world_evidence: list[str] = []
        self._world_sources: list[dict[str, str]] = []
        self._transcript: tuple[tuple[str, str], ...] | None = None
        self._dialogue: DialogueWindow | None = None
        self._sensory_evidence: dict[str, dict[str, Any]] = {}
        self._generations: list[dict[str, Any]] = []
        self._context_budgets: dict[str, ContextBudgetUsage] = {}
        self._context_budget_consumed = False
        self._capability_availability: dict[str, dict[str, Any]] = {}
        #: The tools offered to her model in this turn, in the order they were first offered.
        self._tools_offered: list[str] = []
        self._claim_evidence_revision = 0
        self._closed = False
        self._closed_source_count = 0

    @property
    def closed(self) -> bool:
        with self._lock:
            return self._closed

    def _identity_matches(self) -> bool:
        return (
            current_conversation_session() == self.session_id
            and current_conversation_turn() == self.turn_id
        )

    def admits_current_execution(self) -> bool:
        """Whether the execution asking is part of this turn.

        Two things decide it, and both are facts rather than bookkeeping: the
        turn is still open, and the conversation session and turn this
        execution runs under are this one's.

        There used to be a third — that the execution's (thread, task) pair had
        been registered as a participant — and the lease machinery existed to
        work around it. It refused the turn's own children: a tool loop, a
        repair pass, anything the turn started in a task of its own. Live on
        2026-08-28 a turn read three files and told the person "nothing to
        report from this turn's tools", because five receipts were written by
        executions nobody had enumerated.

        It was also redundant. This object is reachable only through a
        contextvar, and a contextvar is inherited by exactly the children a
        turn starts and by nothing else. Anything that can see this custody was
        started inside the turn; anything started before it, or beside it, sees
        nothing at all. Belonging was already proved by the way the object
        arrived, and the set was a second copy of that proof which could not
        keep up with it.
        """

        with self._lock:
            return not self._closed and self._identity_matches()

    def record_runtime_notice(self, digest: str) -> None:
        with self._lock:
            if not self._closed and self._identity_matches() and len(self._runtime_notices) < 64:
                self._runtime_notices.add(digest)

    def owns_runtime_notice(self, digest: str) -> bool:
        with self._lock:
            return not self._closed and self._identity_matches() and digest in self._runtime_notices

    def clear_receipts(self) -> bool:
        with self._lock:
            if self._closed or not self._identity_matches():
                return False
            if self._receipts:
                self._receipts.clear()
                self._claim_evidence_revision += 1
        return True

    @property
    def has_capability_dispatches(self) -> bool:
        """Whether this turn holds a native dispatch claim."""
        with self._lock:
            return bool(self._capability_dispatches)

    def claim_capability_dispatch(self, capability: str, call_id: str) -> bool:
        """Admit one native invocation per capability under this turn's identity."""
        return self.claim_capability_dispatches(frozenset({capability}), call_id)

    def claim_capability_dispatches(self, capabilities: frozenset[str], call_id: str) -> bool:
        """Reserve all capabilities of one proved request before any member can run."""
        with self._lock:
            if (not capabilities or self._closed or not self._identity_matches()
                    or not capabilities.isdisjoint(self._capability_dispatches)):
                return False
            self._capability_dispatches.update(dict.fromkeys(capabilities, call_id))
            return True

    def release_undispatched_capability(self, capability: str, call_id: str) -> None:
        """Release only the caller's claim when its execution never started."""
        with self._lock:
            if (not self._closed and self._identity_matches()
                    and self._capability_dispatches.get(capability) == call_id):
                del self._capability_dispatches[capability]

    def append_receipt(self, receipt: dict[str, Any]) -> bool:
        if not self.admits_current_execution():
            return False
        row = deepcopy(receipt)
        row["session_id"] = self.session_id
        row["turn_id"] = self.turn_id
        with self._lock:
            if self._closed:
                return False
            # The same call, recorded twice, is still one call.
            #
            # A tool result is written when the tool returns, so it belongs to
            # the turn however the loop that ran it ends. The loop's caller
            # also writes the whole batch when it finishes normally, which is
            # the common path — and a record that shows every tool twice is a
            # worse account of the turn than one that shows it once.
            #
            # By what the call was and what came back, not by receipt_id: the
            # ids are minted per write and would make every duplicate unique,
            # which is the opposite of what is needed here.
            if any(_the_same_call(row, seen) for seen in self._receipts):
                return True
            if len(self._receipts) < 64:
                self._receipts.append(row)
                self._claim_evidence_revision += 1
                return True
        return False

    def receipts(self) -> tuple[dict[str, Any], ...]:
        with self._lock:
            if self._closed or not self._identity_matches():
                return ()
            snapshot = tuple(self._receipts)
        return deepcopy(snapshot)

    def claim_evidence(self) -> ClaimEvidenceSnapshot | None:
        """Take one version of the record used to assess a user-facing claim."""
        with self._lock:
            if self._closed or not self._identity_matches():
                return None
            revision = self._claim_evidence_revision
            receipts = tuple(self._receipts)
            offered = tuple(self._tools_offered)
            sensory = tuple(self._sensory_evidence[channel] for channel in sorted(self._sensory_evidence))
        return ClaimEvidenceSnapshot(revision, deepcopy(receipts), offered, deepcopy(sensory))

    def record_solved_answer(self, label: str, body: str) -> None:
        with self._lock:
            if not self._closed and self._identity_matches():
                self._solved_answers.pop(label, None)
                self._solved_answers[label] = body

    def solved_answers(self) -> dict[str, str]:
        with self._lock:
            if self._closed or not self._identity_matches():
                return {}
            return dict(self._solved_answers)

    def record_complete_answer(self, answer: CompleteRuntimeAnswer) -> None:
        if not (answer.request.strip() and answer.text.strip() and answer.status):
            return
        with self._lock:
            if not self._closed and self._identity_matches():
                self._complete_answers.setdefault(answer.request, set()).add(answer)

    def complete_answer(self, request: str, *, semantic_request: str | None = None) -> CompleteRuntimeAnswer | None:
        """Read matching answer identities as one set of claims under this turn."""
        with self._lock:
            if self._closed or not self._identity_matches():
                return None
            for_request = self._complete_answers.get(request, ())
            for_semantics = self._complete_answers.get(semantic_request, ()) if semantic_request is not None else ()
            answers = {
                (answer.text, answer.status, answer.confidence): answer
                for answer in (*for_request, *for_semantics)
            }
            return next(iter(answers.values())) if len(answers) == 1 else None

    def record_exchange_appraisal(self, appraisal: dict[str, Any]) -> bool:
        if not self.admits_current_execution():
            return False
        with self._lock:
            if self._closed:
                return False
            self._exchange_appraisal = deepcopy(appraisal)
            return True

    def exchange_appraisal(self) -> dict[str, Any] | None:
        if not self.admits_current_execution():
            return None
        with self._lock:
            return None if self._closed else deepcopy(self._exchange_appraisal)

    def append_generation(self, generation: dict[str, Any]) -> bool:
        """Record that a model generated text for this turn."""

        if not self.admits_current_execution():
            return False
        row = deepcopy(generation)
        row["session_id"] = self.session_id
        row["turn_id"] = self.turn_id
        with self._lock:
            if self._closed or len(self._generations) >= 32:
                return False
            self._generations.append(row)
            return True

    def generations(self) -> tuple[dict[str, Any], ...]:
        with self._lock:
            if self._closed or not self._identity_matches():
                return ()
            snapshot = tuple(self._generations)
        return deepcopy(snapshot)

    def append_grounding(self, evidence: Any) -> bool:
        """Attach source text that this exact turn was entitled to use."""

        if not self.admits_current_execution():
            return False
        text = str(evidence or "").strip()
        if not text:
            return False
        with self._lock:
            if self._closed:
                return False
            if text not in self._grounding and len(self._grounding) < 32:
                self._grounding.append(text[:16_000])
            return True

    def append_world_evidence(self, evidence: Any) -> bool:
        """Attach what the world says about this turn: sources read for it, shown to her beside it."""

        if not self.admits_current_execution():
            return False
        text = str(evidence or "").strip()
        if not text:
            return False
        with self._lock:
            if self._closed:
                return False
            if text not in self._world_evidence and len(self._world_evidence) < 8:
                self._world_evidence.append(text[:24_000])
            return True

    def keep_bound_source_text(self, digest: str, text: str) -> bool:
        """Keep raw text for this request's composition without logging it."""
        if not self.admits_current_execution() or not 0 < len(text) <= 16_000:
            return False
        with self._lock:
            if self._closed or (digest not in self._bound_source_text and len(self._bound_source_text) >= 8):
                return False
            return self._bound_source_text.setdefault(digest, text) == text

    def bound_source_text(self, digest: str) -> str:
        if not self.admits_current_execution():
            return ""
        with self._lock:
            return "" if self._closed else self._bound_source_text.get(digest, "")

    def keep_finding(self, digest: str, says: dict[str, Any]) -> None:
        """Keep the exact words of a finding for this turn's reply, without logging them."""
        if self.admits_current_execution():
            with self._lock:
                if not self._closed and len(self._findings) < 64:
                    self._findings.setdefault(digest, dict(says))

    def finding(self, digest: str) -> dict[str, Any]:
        """The exact words of a finding, or nothing where they were not kept."""
        if not self.admits_current_execution():
            return {}
        with self._lock:
            return dict(self._findings.get(digest, {}))

    def why_its_sources_are_withheld(self) -> str:
        """Why a reader in this execution is given none of the sources kept for the turn, or "" when it is not."""

        with self._lock:
            if self._closed:
                return f"{self._closed_source_count} kept, and the turn is closed" if self._closed_source_count else ""
            held = len(self._world_evidence)
            if not held:
                return ""
            session, turn = current_conversation_session(), current_conversation_turn()
            if session != self.session_id:
                return f"{held} kept for session {self.session_id!r}, and this execution runs under {session!r}"
            if turn != self.turn_id:
                return f"{held} kept for turn {self.turn_id!r}, and this execution runs under {turn!r}"
            return ""

    def world_evidence(self) -> tuple[str, ...]:
        """The sources read for this turn, for her prompt; never the person's own words."""

        if not self.admits_current_execution():
            return ()
        with self._lock:
            return tuple(self._world_evidence)

    def append_world_source(self, source: Any) -> bool:
        """Keep one source read for this turn whole, for checks on what her reply says."""

        if not self.admits_current_execution():
            return False
        get = source.get if isinstance(source, dict) else (lambda key, default="": getattr(source, key, default))
        kept = {
            "origin": str(get("origin", "") or ""),
            "title": str(get("title", "") or ""),
            "location": str(get("location", "") or ""),
            "text": str(get("full_text", "") or get("text", "") or "")[:60_000],
            "passage": str(get("text", "") or "")[:1_400],
        }
        for name, limit in (
            ("evidence_kind", 64), ("material_digest", 64), ("canonical_url", 800),
            ("requested_url", 800), ("publisher_date", 64),
        ):
            value = get(name, "")
            if isinstance(value, str) and value and len(value) <= limit:
                kept[name] = value
        if not kept["text"].strip():
            return False
        with self._lock:
            if self._closed:
                return False
            if kept not in self._world_sources and len(self._world_sources) < 12:
                self._world_sources.append(kept)
            return True

    def world_sources(self) -> tuple[dict[str, str], ...]:
        """The sources read for this turn, each with its whole text."""

        if not self.admits_current_execution():
            return ()
        with self._lock:
            return tuple(dict(source) for source in self._world_sources)

    def record_transcript(self, exchanges: Any) -> bool:
        """Keep the admitted dialogue unchanged across model handoffs."""

        if not self.admits_current_execution():
            return False
        dialogue = admitted_dialogue(exchanges, self.session_id, self.turn_id)
        snapshot = tuple(
            (message["role"], message["content"])
            for message in delivered_exchange_messages(exchanges)
        )
        with self._lock:
            if self._closed:
                return False
            if self._transcript is None:
                self._transcript = snapshot
                self._dialogue = dialogue
            return self._transcript == snapshot

    def dialogue(self) -> DialogueWindow | None:
        from core.conversation.our_shared_past import current_shared_past_scope

        scope = current_shared_past_scope()
        with self._lock:
            if self._closed or not self._identity_matches() or self._dialogue is None or scope is None:
                return None
            identity = scope.session_id, scope.principal_id, scope.principal_surface
            return self._dialogue if identity == self._dialogue.identity else None

    def transcript(self) -> tuple[dict[str, str], ...] | None:
        """None means unread; an empty tuple means an admitted empty history."""

        if not self.admits_current_execution():
            return None
        with self._lock:
            if self._transcript is None:
                return None
            return tuple(
                {"role": role, "content": content} for role, content in self._transcript
            )

    def grounding(self) -> tuple[str, ...]:
        """Authenticated recall/evidence text admitted to the current turn."""

        if not self.admits_current_execution():
            return ()
        with self._lock:
            return tuple(self._grounding)

    def record_sensory_evidence(self, evidence: Any) -> bool:
        """Attach one typed sensor result to this exact turn.

        Prose grounding reaches the model, but a separate MLX worker cannot
        recover provenance from prose. Keeping the bounded typed receipt here
        lets every gate distinguish a real observation from model-authored
        text without treating a sense as a tool execution.
        """

        if not self.admits_current_execution() or not isinstance(evidence, dict):
            return False
        channel = str(evidence.get("channel") or "").strip().casefold()
        if channel not in {"camera", "microphone", "screen"}:
            return False
        if not isinstance(evidence.get("ok"), bool):
            return False
        try:
            observed_at = float(evidence.get("observed_at") or 0.0)
        # not a failure: a value that is not a number is not one this can read.
        except (TypeError, ValueError):
            return False
        if not math.isfinite(observed_at) or observed_at <= 0.0:
            return False
        if bool(evidence.get("ok")) and not str(evidence.get("observation") or "").strip():
            return False
        row = deepcopy(evidence)
        row["session_id"] = self.session_id
        row["turn_id"] = self.turn_id
        with self._lock:
            if self._closed:
                return False
            self._sensory_evidence[channel] = row
            self._claim_evidence_revision += 1
        return True

    def sensory_evidence(self) -> tuple[dict[str, Any], ...]:
        """Typed sensor results admitted to this exact turn."""

        with self._lock:
            if self._closed or not self._identity_matches():
                return ()
            snapshot = tuple(self._sensory_evidence[channel] for channel in sorted(self._sensory_evidence))
        return deepcopy(snapshot)

    def record_context_budget(self, measurement: ContextBudgetUsage) -> bool:
        with self._lock:
            if self._closed or self._context_budget_consumed or not self._identity_matches():
                return False
            if measurement.request_id in self._context_budgets:
                return self._context_budgets[measurement.request_id] == measurement
            if len(self._context_budgets) >= 32:
                return False
            self._context_budgets[measurement.request_id] = measurement
            return True

    def take_context_budget(self) -> ContextBudgetUsage | None:
        with self._lock:
            if self._closed or self._context_budget_consumed or not self._identity_matches():
                return None
            if not self._context_budgets:
                return None
            self._context_budget_consumed = True
            return max(self._context_budgets.values(), key=lambda item: item.demand)

    def record_capability_availability(
        self,
        capability: Any,
        *,
        available: bool,
        reason: Any = "",
        observed_at: float | None = None,
    ) -> bool:
        """Record a turn-bound observation, never a durable capability claim."""

        if not self.admits_current_execution():
            return False
        name = str(capability or "").strip().casefold()
        if not name:
            return False
        row = {
            "capability": name[:64],
            "available": bool(available),
            "reason": " ".join(str(reason or "").split())[:240],
            "observed_at": float(observed_at if observed_at is not None else time.time()),
            "session_id": self.session_id,
            "turn_id": self.turn_id,
        }
        with self._lock:
            if self._closed:
                return False
            self._capability_availability[name] = row
            return True

    def record_tools_offered(self, tools: Any) -> bool:
        """Keep the tools her model was offered in this turn: what she could have done, beside what she did."""
        if not self.admits_current_execution():
            return False
        with self._lock:
            if self._closed:
                return False
            for tool in tools or ():
                name = str(tool or "").strip()[:128]
                if name and name not in self._tools_offered:
                    self._tools_offered.append(name)
                    self._claim_evidence_revision += 1
            return True

    def tools_offered(self) -> tuple[str, ...]:
        if not self.admits_current_execution():
            return ()
        with self._lock:
            return tuple(self._tools_offered)

    def capability_availability(self) -> tuple[dict[str, Any], ...]:
        """Freshness-checkable availability observations for this exact turn."""

        if not self.admits_current_execution():
            return ()
        with self._lock:
            return tuple(
                dict(self._capability_availability[name])
                for name in sorted(self._capability_availability)
            )

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._closed_source_count = len(self._world_evidence)
            # Children can still carry the closed custody in their context.
            # Drop turn data once delivery no longer has access to it.
            self._receipts.clear()
            self._capability_dispatches.clear()
            self._solved_answers.clear()
            self._complete_answers.clear()
            self._runtime_notices.clear()
            self._grounding.clear()
            self._bound_source_text.clear()
            self._findings.clear()
            self._operational_self = ""
            self._exchange_appraisal = None
            self._world_evidence.clear()
            self._world_sources.clear()
            self._transcript = None
            self._dialogue = None
            self._sensory_evidence.clear()
            self._generations.clear()
            self._capability_availability.clear()
            self._tools_offered.clear()
            self._context_budgets.clear()


_ACTIVE_CUSTODY: contextvars.ContextVar[TurnEvidenceCustody | None] = contextvars.ContextVar(
    "aura_turn_evidence_custody",
    default=None,
)


def current_turn_evidence_custody() -> TurnEvidenceCustody | None:
    return _ACTIVE_CUSTODY.get()


def record_complete_runtime_answer(answer: CompleteRuntimeAnswer) -> None:
    """Retain a native answer under the live turn that established it."""
    if (custody := current_turn_evidence_custody()) is not None:
        custody.record_complete_answer(answer)


def record_turn_grounding(evidence: Any) -> bool:
    """Attach recall evidence to the active turn, if this task owns it."""

    custody = current_turn_evidence_custody()
    return bool(custody and custody.append_grounding(evidence))


def turn_grounding_evidence() -> tuple[str, ...]:
    """Return only evidence owned by the current exact turn execution."""

    custody = current_turn_evidence_custody()
    return custody.grounding() if custody is not None else ()


def record_turn_operational_self(evidence: str) -> bool:
    """Attach the operational self reading to its owning turn."""
    custody = current_turn_evidence_custody()
    if custody is None or not evidence.strip():
        return False
    with custody._lock:
        if custody._closed or not custody._identity_matches():
            return False
        custody._operational_self = evidence.strip()
        return True


def turn_operational_self() -> str:
    custody = current_turn_evidence_custody()
    if custody is None:
        return ""
    with custody._lock:
        if custody._closed or not custody._identity_matches():
            return ""
        return custody._operational_self


def record_turn_work_subjects(project_ids: tuple[str, ...], *, observed: bool = False) -> None:
    """Keep catalogue matches until the route settles a Work subject."""
    custody = current_turn_evidence_custody()
    if custody is not None and custody.admits_current_execution() and project_ids:
        with custody._lock:
            if not custody._closed and not (observed and custody._work_subject_confirmed):
                custody._work_subjects = project_ids
                custody._work_subject_confirmed = not observed


def turn_work_subjects() -> tuple[str, ...]:
    custody = current_turn_evidence_custody()
    if custody is None or not custody.admits_current_execution():
        return ()
    with custody._lock:
        return () if custody._closed else custody._work_subjects


def record_turn_work_status(project_id: str, request: str, summary: str) -> None:
    """Record a completed status read tied to the turn's unique Work subject."""
    custody = current_turn_evidence_custody()
    if custody is not None and custody.admits_current_execution():
        with custody._lock:
            if not custody._closed and custody._work_subjects == (project_id,):
                custody._work_status_project = project_id
                custody._work_status_request = " ".join(request.split())
                custody._work_status_summary = summary


def turn_work_status_summary(request: str) -> str:
    """Read the observed Work status only for the original request in this turn."""
    custody = current_turn_evidence_custody()
    if custody is None or not custody.admits_current_execution():
        return ""
    with custody._lock:
        if (custody._closed or custody._work_status_request != " ".join(request.split())
                or custody._work_subjects != (custody._work_status_project,)):
            return ""
        return custody._work_status_summary


def turn_work_status_answers(request: str) -> bool:
    return bool(turn_work_status_summary(request))


def record_turn_world_evidence(evidence: Any) -> bool:
    """Attach the sources read for the active turn, if this task owns it.

    They travel beside the person's message, not inside it. Appended to the
    message, they were read as material the person had supplied: LIVE
    2026-10-03 the Bam question was classified a "structured learning bundle",
    taken off the quick lane, and wrapped in a 62,603-character contract.
    """

    custody = current_turn_evidence_custody()
    return bool(custody and custody.append_world_evidence(evidence))


def turn_world_evidence() -> tuple[str, ...]:
    """The sources read for the current exact turn."""

    custody = current_turn_evidence_custody()
    return custody.world_evidence() if custody is not None else ()


def record_turn_world_source(source: Any) -> bool:
    """Keep one source read for the active turn whole (its full text, not the passage shown)."""

    custody = current_turn_evidence_custody()
    return bool(custody and custody.append_world_source(source))


def turn_world_sources() -> tuple[dict[str, str], ...]:
    """The sources read for the current exact turn, each with its whole text."""

    custody = current_turn_evidence_custody()
    return custody.world_sources() if custody is not None else ()


#: Where a page her browser ended on for the question is said to come from, when it goes to her turn.
READ_IN_HER_BROWSER = "read in her browser at "

#: Where what her screen sense last read is said to come from, when it goes beside her turn.
READ_ON_HER_SCREEN = "read on her screen at "


def a_page_she_read_awaits_her_answer() -> bool:
    """Whether this turn holds a page her browser ended on for the question, which her own turn answers from: the
    browsing is done, and what is still to do is hers to write."""
    return any(source.get("origin", "").startswith(READ_IN_HER_BROWSER) for source in turn_world_sources())


def record_turn_transcript(exchanges: Any) -> bool:
    """Attach runtime-attested completed exchanges to their exact turn."""

    custody = current_turn_evidence_custody()
    return bool(custody and custody.record_transcript(exchanges))


def turn_transcript() -> tuple[dict[str, str], ...] | None:
    """Read the dialogue already admitted by this turn, not another model."""

    custody = current_turn_evidence_custody()
    return custody.transcript() if custody is not None else None


def record_turn_sensory_evidence(evidence: Any) -> bool:
    """Attach typed sensory evidence under the active turn's custody."""

    custody = current_turn_evidence_custody()
    return bool(custody and custody.record_sensory_evidence(evidence))


def turn_sensory_evidence() -> tuple[dict[str, Any], ...]:
    """Return only typed sensory evidence owned by this execution."""

    custody = current_turn_evidence_custody()
    return custody.sensory_evidence() if custody is not None else ()


def record_turn_capability_availability(
    capability: Any,
    *,
    available: bool,
    reason: Any = "",
    observed_at: float | None = None,
) -> bool:
    """Record one current availability observation under turn custody."""

    custody = current_turn_evidence_custody()
    return bool(
        custody
        and custody.record_capability_availability(
            capability,
            available=available,
            reason=reason,
            observed_at=observed_at,
        )
    )


def record_turn_tools_offered(tools: Any) -> bool:
    """Keep the tools her model was offered under the active turn's custody (core/epistemics/what_her_record_refutes.py
    reads one she did not call as a line of the turn's record)."""
    custody = current_turn_evidence_custody()
    return bool(custody and custody.record_tools_offered(tools))


def turn_tools_offered() -> tuple[str, ...]:
    """The tools offered to her model in this exact turn."""
    custody = current_turn_evidence_custody()
    return custody.tools_offered() if custody is not None else ()


def turn_capability_availability() -> tuple[dict[str, Any], ...]:
    """Return exact-turn capability observations, never inherited ambient state."""

    custody = current_turn_evidence_custody()
    return custody.capability_availability() if custody is not None else ()


def record_turn_context_budget(measurement: ContextBudgetUsage) -> bool:
    custody = current_turn_evidence_custody()
    return custody is not None and custody.record_context_budget(measurement)


def take_turn_context_budget() -> ContextBudgetUsage | None:
    custody = current_turn_evidence_custody()
    return custody.take_context_budget() if custody is not None else None


def record_turn_model_generation(
    model: Any,
    *,
    tokens: int,
    path: Any = "",
) -> bool:
    """Record that a model wrote text for this turn, and how much.

    Provenance belongs to the turn, not to whichever object produced it.

    A foreground answer proves its authorship from a surface-control receipt
    with a token count in it, and that receipt is published on the object that
    ran the generation. The tool loop runs on the inference gate; the layer
    that checks the proof reads the health router. Both are correct about
    their own object and the answer falls between them.

    LIVE 2026-08-29: five tool calls, a code_repl that returned the trial
    balance, an answer composed from it — and "ownership_evidence=[live_mind
    (tokens=-,decode=-,attempts=0,applied=False); latent_cortex_receipt
    (tokens=-,decode=0)]". No receipt for the generation that wrote the answer
    reached the contract at all, because it was published somewhere the
    contract does not look.

    The turn is the one thing every path shares. This says nothing about
    quality and grants nothing: repair text and legacy fallbacks do not call
    it, because it is written where the model's own tokens are counted.
    """

    custody = _ACTIVE_CUSTODY.get()
    if custody is None:
        return False
    counted = max(0, int(tokens or 0))
    if counted <= 0:
        # A generation that produced nothing proves nothing, and saying so is
        # the point: absence of a count is not a small count.
        return False
    return custody.append_generation(
        {
            "model": str(model or "")[:200],
            "tokens": counted,
            "path": str(path or "")[:120],
            "recorded_at": time.time(),
        }
    )


def turn_model_generations() -> tuple[dict[str, Any], ...]:
    """What this exact turn's own execution generated."""

    custody = _ACTIVE_CUSTODY.get()
    return custody.generations() if custody is not None else ()


@contextmanager
def bind_turn_evidence_custody(
    *,
    session_id: str,
    turn_id: str,
) -> Iterator[TurnEvidenceCustody]:
    """Own evidence for exactly one conversation turn and close it on exit.

    Its time is evidence of it too: the turn's receipt is opened here, from the person's message to delivery, and her
    thinking joins it (core/verify/turn_receipt.py, R11).
    """
    from core.verify.turn_receipt import recording_turn

    with recording_turn(str(turn_id), phases_available=()):
        with _bound_custody(session_id=session_id, turn_id=turn_id) as custody:
            yield custody


@contextmanager
def _bound_custody(*, session_id: str, turn_id: str) -> Iterator[TurnEvidenceCustody]:
    custody = TurnEvidenceCustody(session_id=session_id, turn_id=turn_id)
    session_token = conversation_session_var.set(custody.session_id)
    turn_token = conversation_turn_var.set(custody.turn_id)
    question_token = user_question_var.set("")
    custody_token = _ACTIVE_CUSTODY.set(custody)
    # One turn owns the runtime for the length of this scope. `take_over`
    # rather than `begin`: a new user message legitimately supersedes whatever
    # was running, and refusing here would be this scope deciding a policy it
    # does not own. What it buys is that the runtime can say which turn owns
    # it, and that a turn superseded mid-flight is told so through its lease
    # rather than finding out by writing into somebody else's turn.
    lease = _took_the_turn(custody.turn_id)
    try:
        yield custody
    finally:
        _gave_the_turn_back(lease)
        custody.close()
        _ACTIVE_CUSTODY.reset(custody_token)
        user_question_var.reset(question_token)
        conversation_turn_var.reset(turn_token)
        conversation_session_var.reset(session_token)


def _took_the_turn(turn_id: str) -> Any:
    try:
        from core.runtime.whose_turn_it_is import the_turn

        return the_turn().take_over(origin="conversation", turn_id=str(turn_id))
    except (ImportError, RuntimeError) as exc:
        _logger.debug("turn ownership not recorded for %s: %s", turn_id, exc)
        return None


def _gave_the_turn_back(lease: Any) -> None:
    """Hand it back, unless something took over while this turn ran.

    A `NotTheOwner` here is the interesting case rather than an error: it
    means this turn was superseded, which is exactly what the lease exists to
    let a superseded owner discover.
    """
    if lease is None:
        return
    try:
        from core.runtime.whose_turn_it_is import NotTheOwner, the_turn

        try:
            the_turn().finish(lease)
        except NotTheOwner:
            _logger.debug(
                "turn %s finished after being superseded", getattr(lease, "turn_id", "?")
            )
    # not a failure: the module is optional here, and its absence is the answer.
    except ImportError:
        return

