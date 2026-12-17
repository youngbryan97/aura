"""Let agency work out an admitted goal and offer its checked result to the workspace.

The task is supervised and inert when its question has no checked answer.
Recorded goals supply the subject. A private monologue can be context for
conversation, but it cannot start this cycle or establish a result.
"""
from __future__ import annotations

import asyncio
import logging
import os
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from core.epistemics.checked_answer import AnswerEvidence
    from core.learning.cognitive_loop import LoopResult

COGNITIVE_LOOP_PATHWAY_SCHEMA = "aura.cognitive_loop_pathway.v1"
ENABLE_FLAG = "AURA_COGNITIVE_LOOP_PATHWAY"
logger = logging.getLogger("Aura.Agency.CognitiveLoop")


def _bounded_seconds(name: str, default: float, *, minimum: float, maximum: float) -> float:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        value = float(raw)
    except (TypeError, ValueError):
        logger.warning("Invalid %s=%r; using %.1fs", name, raw, default)
        return default
    if not minimum <= value <= maximum:
        logger.warning("Out-of-range %s=%r; using %.1fs", name, raw, default)
        return default
    return value


TARGET_PATHWAYS = ("cognitive_loop",)
COOLDOWN_SECONDS = _bounded_seconds(
    "AURA_COGNITIVE_LOOP_COOLDOWN", 180.0, minimum=1.0, maximum=86_400.0
)
CYCLE_TIMEOUT_S = _bounded_seconds(
    "AURA_COGNITIVE_LOOP_CYCLE_TIMEOUT", 150.0, minimum=1.0, maximum=900.0
)
WORKSPACE_TIMEOUT_S = _bounded_seconds(
    "AURA_COGNITIVE_LOOP_WORKSPACE_TIMEOUT", 2.0, minimum=0.05, maximum=30.0
)


def _degrade(exc: BaseException, action: str, *, severity: str = "degraded") -> None:
    """Route a swallowed exception through the canonical degradation channel.

    CLAUDE.md forbids silent catch-alls; every ``except`` here records why it
    fired, at info-level for expected backpressure (timeouts) and degraded
    otherwise, so a live failure is visible rather than hidden behind a
    returned None.
    """
    try:
        from core.runtime.errors import record_degradation

        record_degradation(
            "cognitive_loop_pathway", exc, severity=severity, action=action,
            enforce_failure_policy=False,
        )
    except Exception as record_exc:  # noqa: BLE001 - the recorder itself failed; logged as the secondary signal
        # The primary recorder may itself be unavailable during boot. Keep a
        # secondary observable signal without raising into the agency pulse.
        logger.warning(
            "Cognitive-loop degradation recorder failed (%s) while handling %s: %s",
            type(record_exc).__name__,
            action,
            type(exc).__name__,
        )


def is_enabled() -> bool:
    return os.environ.get(ENABLE_FLAG, "1") != "0"


class _ObservedInquiry:
    async def _answer(self, query: str) -> tuple[AnswerEvidence | None, str]:
        from core.brain.tool_augmented_reasoning import read_equation_request
        from core.cognition.floor_execution import (
            FLOOR_INPUT_DEFERRED,
            FloorInputDeferred,
            read_floor_input,
            work_out_floor_problem,
        )
        from core.cognition.native_problem import (
            work_out_directed_equation,
            work_out_native_problem,
        )
        from core.epistemics.checked_answer import (
            answer_from_floor,
            answer_from_specialist,
            checked_answer,
        )

        if query.lstrip().startswith("{"):
            worked_native = await work_out_native_problem(query, within_s=6.0, activity_task="cognitive_loop")
            if worked_native is not None:
                evidence = answer_from_specialist(query, worked_native.receipt) if worked_native.complete else None
                return evidence, worked_native.receipt["status"]
        if (equation := read_equation_request(query)) is not None:
            worked_equation = await work_out_directed_equation(
                query, equation, within_s=6.0, activity_task="cognitive_loop",
            )
            if worked_equation is not None:
                evidence = answer_from_specialist(query, worked_equation.receipt) if worked_equation.complete else None
                return evidence, worked_equation.receipt["status"]

        try:
            admitted = await read_floor_input(query)
        except FloorInputDeferred:
            return None, FLOOR_INPUT_DEFERRED
        if admitted is not None:
            worked = await work_out_floor_problem(query, admitted, task="cognitive_loop", origin="agency-goal")
            evidence = answer_from_floor(query, worked) if worked is not None else None
            status = worked.status if worked is not None else "worker_unavailable"
        else:
            evidence = await asyncio.to_thread(checked_answer, query)
            status = "checked_answer" if evidence is not None else "no_checked_answer"
        return evidence, status

    async def arun(self, query: str) -> LoopResult:
        from core.learning.cognitive_loop import LoopResult, StageResult
        from core.runtime.structured_input import (
            literal_question_segments,
            literal_sentence_segments,
        )

        evidence, status = await self._answer(query)
        stages = [StageResult("resolve", "ok" if evidence else "unavailable", {"disposition": status})]
        if evidence is not None:
            return LoopResult(query, evidence.answer, True, 1, stages, False, evidence=asdict(evidence))
        if status != "no_checked_answer" or len(query) > 4096:
            return LoopResult(query, None, False, 1, stages, False)
        parts = await asyncio.to_thread(literal_question_segments, query)
        if not parts:
            parts = literal_sentence_segments(query)
        if not 2 <= len(parts) <= 4:
            return LoopResult(query, None, False, 1, stages, False)
        findings = []
        for part in parts:
            evidence, status = await self._answer(part)
            detail = {"question": part, "disposition": status}
            if evidence is not None:
                retained = asdict(evidence)
                findings.append(retained)
                detail["evidence"] = retained
            stages.append(StageResult("resolve_clause", "ok" if evidence else "unavailable", detail))
        attempts = len(stages)
        if len(findings) != len(parts):
            return LoopResult(query, None, False, attempts, stages, False)
        answer = "\n\n".join(finding["answer"] for finding in findings)
        proof = {"schema": "aura.checked_question_group.v1", "question": query, "readings": findings}
        return LoopResult(query, answer, True, attempts, stages, False, evidence=proof)


def build_live_loop() -> _ObservedInquiry:
    return _ObservedInquiry()


@dataclass(frozen=True, eq=False, slots=True)
class _GoalRead:
    goal: dict[str, Any]
    query: str

    def same_as(self, other: _GoalRead | None) -> bool:
        return other is not None and self.goal is other.goal and self.query == other.query


def _pending_goal_reads(agency: Any) -> Iterator[_GoalRead]:
    goals = getattr(getattr(agency, "state", None), "pending_goals", None) or []
    for goal in goals:
        if not isinstance(goal, dict) or goal.get("status", "pending") != "pending":
            continue
        for key in ("text", "goal", "description", "objective"):
            text = goal.get(key)
            if isinstance(text, str) and text.strip():
                yield _GoalRead(goal, text.strip())
                break


def _next_goal_read(agency: Any) -> _GoalRead | None:
    """Give each pending goal a turn and retire its already delivered proofs."""
    reads = tuple(_pending_goal_reads(agency))
    kept = getattr(agency, "_cognitive_loop_proved", {})
    proved = {id(read.goal): kept[id(read.goal)] for read in reads if read.same_as(kept.get(id(read.goal)))}
    if proved != kept:
        agency._cognitive_loop_proved = proved
    previous = getattr(agency, "_cognitive_loop_previous", None)
    start = next((index + 1 for index, read in enumerate(reads) if read.same_as(previous)), 0)
    return next((read for read in reads[start:] + reads[:start] if id(read.goal) not in proved), None)


def _proof_needs_no_new_reading(evidence: dict[str, Any]) -> bool:
    from core.epistemics.checked_answer import AnswerEvidence

    claims = evidence.get("readings") if evidence.get("schema") == "aura.checked_question_group.v1" else [evidence]
    try:
        return bool(claims) and all(AnswerEvidence.of(claim).is_closed_computation() for claim in claims)
    except (KeyError, TypeError, ValueError) as exc:
        _degrade(exc, "kept the goal eligible after its evidence could not be read", severity="info")
        return False


async def cognitive_loop_provider(
    *, pathway: str, now: float, idle_seconds: float, agency: Any
) -> dict[str, Any] | None:
    """Schedule one cycle without blocking the agency pulse.

    A completed supervised task is collected on the next pulse. Running work
    returns immediately, preserving AgencyCore's non-blocking contract.
    """
    pending = getattr(agency, "_cognitive_loop_task", None)
    if pending is not None:
        if not isinstance(pending, asyncio.Task):
            _degrade(
                TypeError("cognitive-loop task latch is not an asyncio.Task"),
                "cognitive-loop task latch reset",
            )
            try:
                agency._cognitive_loop_task = None
            # not a failure: a latch that will not clear on this object is one this pathway
            # has nothing more to do with.
            except (AttributeError, TypeError):
                return None
        elif not pending.done():
            return None
        else:
            try:
                action = pending.result()
            # not a failure: a cancelled pending action produced no action, and this reader
            # is not the one that cancelled it.
            except asyncio.CancelledError:
                action = None
            except Exception as exc:
                _degrade(exc, "cognitive-loop supervised task failed")
                action = None
            try:
                agency._cognitive_loop_task = None
            except (AttributeError, TypeError):
                logger.warning("Cognitive-loop completed task latch could not be cleared")
            return action if isinstance(action, dict) else None

    raw_last_run = getattr(agency, "_cognitive_loop_last_run", None)
    if isinstance(raw_last_run, dict):
        # Migrate the pre-CP254 per-pathway clock without losing its bound.
        prior_values = [float(value or 0.0) for value in raw_last_run.values()]
        last_run = max(prior_values, default=0.0)
    elif raw_last_run is None:
        last_run = None
    else:
        last_run = float(raw_last_run)
    if last_run is not None and (
        now <= last_run or now - last_run < COOLDOWN_SECONDS
    ):
        return None
    read = _next_goal_read(agency)
    if read is None:
        return None
    loop = build_live_loop()
    try:
        agency._cognitive_loop_last_run = float(now)
    except (AttributeError, TypeError) as exc:
        _degrade(exc, "cognitive-loop cooldown latch unavailable")
        return None

    cycle = _run_cognitive_loop_cycle(
        loop=loop,
        read=read,
        pathway=pathway,
        agency=agency,
    )
    try:
        from core.utils.task_tracker import get_task_tracker

        task = get_task_tracker().create_task(
            cycle,
            name="agency.cognitive_loop.cycle",
        )
    except Exception as exc:
        cycle.close()
        agency._cognitive_loop_last_run = raw_last_run
        _degrade(exc, "cognitive-loop supervised task creation failed")
        return None
    if not isinstance(task, asyncio.Task):
        cycle.close()
        agency._cognitive_loop_last_run = raw_last_run
        _degrade(
            RuntimeError("task tracker returned no asyncio.Task"),
            "cognitive-loop supervised task creation rejected",
        )
        return None
    try:
        agency._cognitive_loop_task = task
    except (AttributeError, TypeError) as exc:
        task.cancel()
        try:
            agency._cognitive_loop_last_run = raw_last_run
        except (AttributeError, TypeError):
            logger.warning("Cognitive-loop cooldown could not be rolled back")
        _degrade(exc, "cognitive-loop supervised task latch unavailable")
        return None
    return None


async def _run_cognitive_loop_cycle(
    *,
    loop: Any,
    read: _GoalRead,
    pathway: str,
    agency: Any,
) -> dict[str, Any] | None:
    """Execute the governed background cycle and return an internal action."""

    query = read.query
    # The worker and receipt writer share the owned maintenance scope.
    # The pulse supervises the cycle without waiting on it.
    try:
        from core.governance_context import local_internal_governed_scope

        with local_internal_governed_scope(
            "cognitive_loop_pathway", domain="state_mutation"
        ):
            result = await asyncio.wait_for(loop.arun(query), timeout=CYCLE_TIMEOUT_S)
    except TimeoutError as exc:
        _degrade(exc, f"cognitive-loop cycle timed out on {pathway}", severity="warning")
        return None
    except Exception as exc:
        _degrade(exc, f"cognitive-loop cycle failed on {pathway}")
        return None
    receipt = result.to_receipt()
    answer = result.answer or ""
    still_pending = any(current.same_as(read) for current in _pending_goal_reads(agency))
    workspace_receipt = {"admitted": False, "reason": "no_checked_answer"}
    if not still_pending:
        workspace_receipt["reason"] = "goal_no_longer_pending"
    elif answer and result.verified and result.evidence is not None:
        workspace_receipt = await _publish_result_to_workspace(
            answer=answer, pathway=pathway, loop_receipt=receipt,
        )
    receipt = {**receipt, "workspace": workspace_receipt}
    try:
        agency._cognitive_loop_previous = read
        agency._last_cognitive_loop_receipt = receipt
        if workspace_receipt.get("admitted") and result.evidence and _proof_needs_no_new_reading(result.evidence):
            agency._cognitive_loop_proved = {**getattr(agency, "_cognitive_loop_proved", {}), id(read.goal): read}
    except (AttributeError, TypeError):
        logger.warning("Cognitive-loop receipt could not be attached to AgencyCore")
    if not still_pending or not answer or not result.verified or result.evidence is None:
        return None
    return {
        "type": "internal_reflection",
        "internal_only": True,
        "source": f"{pathway}:cognitive_loop",
        "thought": answer[:600],
        "content": answer[:600],
        "trust": "verified",
        "verified": True,
        "attempts": result.attempts,
        "priority": 0.55,
        "workspace_admitted": bool(workspace_receipt.get("admitted")),
        "receipt": receipt,
    }


async def _publish_result_to_workspace(
    *,
    answer: str,
    pathway: str,
    loop_receipt: dict[str, Any],
) -> dict[str, Any]:
    """Offer a checked answer to attention with its identified evidence."""
    if loop_receipt.get("verified") is not True or not isinstance(loop_receipt.get("evidence"), dict):
        return {"admitted": False, "reason": "no_checked_answer"}
    try:
        from core.consciousness.workspace_candidate import ContentType
        from core.container import ServiceContainer

        workspace = ServiceContainer.get("global_workspace", default=None)
    except (ImportError, AttributeError, RuntimeError) as exc:
        _degrade(exc, "cognitive-loop workspace resolution failed")
        return {"admitted": False, "reason": "workspace_resolution_failed"}
    if workspace is None or not hasattr(workspace, "publish"):
        return {"admitted": False, "reason": "workspace_unavailable"}
    try:
        admitted = await asyncio.wait_for(
            workspace.publish(
                priority=0.55,
                source="cognitive_loop_pathway",
                payload={
                    "schema": COGNITIVE_LOOP_PATHWAY_SCHEMA,
                    "pathway": pathway,
                    "trust": "verified",
                    "answer": answer[:600],
                    "loop_receipt": loop_receipt,
                    "retained_as_belief": False,
                },
                reason=answer[:600],
                content_type=ContentType.META,
            ),
            timeout=WORKSPACE_TIMEOUT_S,
        )
    except TimeoutError as exc:
        _degrade(exc, "cognitive-loop workspace publication timed out", severity="warning")
        return {"admitted": False, "reason": "workspace_timeout"}
    except Exception as exc:
        _degrade(exc, "cognitive-loop workspace publication failed")
        return {"admitted": False, "reason": "workspace_error"}
    return {
        "admitted": bool(admitted),
        "reason": "accepted_for_competition" if admitted else "workspace_rejected",
        "trust": "verified",
    }


def register_if_enabled(agency: Any) -> dict[str, Any]:
    """Register the loop hook on the target pathways, IF enabled.

    Returns a receipt of what was registered. When the flag is off this
    registers nothing and reports so -- the live instance is unchanged.
    """
    if not is_enabled():
        return {
            "schema": COGNITIVE_LOOP_PATHWAY_SCHEMA,
            "enabled": False,
            "registered": [],
        }
    registered = []
    for pathway in TARGET_PATHWAYS:
        try:
            agency.register_pathway_hook(pathway, cognitive_loop_provider)
            registered.append(pathway)
        except (ValueError, TypeError):
            # Unknown pathway or bad provider -> skip it, do not crash agency.
            continue
    return {
        "schema": COGNITIVE_LOOP_PATHWAY_SCHEMA,
        "enabled": True,
        "registered": registered,
    }


__all__ = [
    "COGNITIVE_LOOP_PATHWAY_SCHEMA",
    "ENABLE_FLAG",
    "TARGET_PATHWAYS",
    "build_live_loop",
    "cognitive_loop_provider",
    "is_enabled",
    "register_if_enabled",
]
