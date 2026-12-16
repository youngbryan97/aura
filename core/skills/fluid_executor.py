"""Fluid execution loop — the closed perceive→act→verify→recover cycle.

What makes acting in the world feel *fluid* instead of brittle is not the individual
actions — Aura already has rich action primitives (``computer_use``), effect
verification (``PostActionVerifier``), learned affordances
(``AffordanceKnowledgeBase``) and an action-governance gate
(``EnvironmentActionGateway``). What was missing is the tight loop that *composes*
them so that every action is governed, executed, **verified against its expected
effect**, and — when it fails — **autonomously recovered** rather than silently
dropped or left to stall.

This module is that loop. Each :class:`Step` pairs an action with the verification
predicate that proves it worked. :class:`FluidExecutor` governs the action, runs it,
verifies the effect, and on failure runs a recovery hook + bounded backoff retry. A
run aborts cleanly on a stall (no verified progress over a window) instead of
grinding forever, and returns a full receipt of what actually happened — the
provenance the rest of the system (governance, memory, autonomy) consumes.

The verifier / gateway / sleep are injected, so the loop is deterministically
testable and wires to the real subsystems in production.
"""
from __future__ import annotations

import asyncio
import inspect
import logging
import time
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from core.capabilities.post_action_verifier import VerificationOutcome, VerificationResult
from core.runtime.a_word_in import a_word_in
from core.runtime.errors import record_degradation
from core.runtime.what_stops_it import AnExecutionContext, current, interruptible
from core.verify.invariants import invariant

logger = logging.getLogger("Aura.FluidExecutor")

ActionFn = Callable[[], Awaitable[Any]]
RecoveryFn = Callable[["StepResult"], Awaitable[Any]]


@dataclass(frozen=True)
class StepActionResult:
    """Action completion, optionally carrying an assessment already performed.

    Completion alone does not establish correctness. Existing actions returning
    None retain their dispatch contract; explicit failures cannot pass it, and an
    action that returns False has said it failed.
    """

    completed: bool
    detail: str = ""
    assessment: VerificationResult | None = None
    deferred: bool = False
    manual_reconciliation_required: bool = False
    blocked: bool = False
    retryable: bool = True

    def __post_init__(self) -> None:
        if type(self.completed) is not bool:
            raise TypeError("action completion must be boolean")
        if self.assessment is not None and not isinstance(self.assessment, VerificationResult):
            raise TypeError("action assessment must be a VerificationResult")
        if type(self.deferred) is not bool or (self.deferred and (self.completed or self.assessment is not None)):
            raise ValueError("a deferred action cannot carry completion or an assessment")

        if type(self.retryable) is not bool:
            raise TypeError("retryability must be boolean")
        dispositions = (self.deferred, self.manual_reconciliation_required, self.blocked)
        if any(type(value) is not bool for value in dispositions) or (
            any(dispositions) and (self.completed or self.assessment is not None or sum(dispositions) > 1)
        ):
            raise ValueError("an unsettled action cannot report completion or another disposition")


class _Waiting:
    """What a decision gives when it chooses to wait: a lesson is playing, or the world is mid-way through something."""

    def __repr__(self) -> str:
        return "WAITING"


#: Given by ``decide`` in place of a step where waiting is the choice. Not counted as a step that made no progress:
#: LIVE 2026-10-10 she read a game's instructions as they played, pressing nothing, and the run was ended as having no
#: move available three looks in. The run's clock still bounds it, and so many waits in a row are counted at last.
WAITING: Any = _Waiting()
#: How many waits in a row before they count as making no progress.
MOST_WAITS = 60
#: How a run ends that whoever it is for stopped.
STOPPED_BY_THEM = "stopped_by_them"
WAITING_FOR_ADMISSION = "waiting_for_admission"


@dataclass
class Step:
    """One unit of fluid action: do ``action``, then prove it with ``verify``."""

    name: str
    action: ActionFn
    verify: str = "always_true"                 # PostActionVerifier predicate
    verify_args: dict[str, Any] = field(default_factory=dict)
    max_retries: int = 2
    recovery: RecoveryFn | None = None          # run before each retry
    optional: bool = False                      # a failed optional step doesn't abort the run
    backoff_base_s: float = 0.5
    #: Which approach produced this step ("desktop", "reasoning", "reach", ...).
    #:
    #: Set by whoever planned it. A step name says WHAT was tried; this says
    #: HOW it was arrived at, which is the thing a second attempt needs to
    #: avoid. Without it a replanner has only the name to go on, and mapping
    #: names back to approaches means a second vocabulary that drifts from the
    #: planner's own.
    approach: str = ""

    # The effect observation is retried without repeating the completed action.
    verification_retries: int = 2


@dataclass
class StepResult:
    name: str
    ok: bool
    attempts: int = 0
    verified: bool = False
    recovered: bool = False
    blocked: bool = False
    #: Wall-clock this step spent, retries and backoff included. Numbers, not
    #: a ceiling: a limit chosen without knowing the distribution is an
    #: arbitrary constant wearing a safety label, and the distribution is what
    #: this is for. A receipt that says only "failed after 3 attempts" cannot
    #: tell a step that failed fast from one that burned a minute doing it.
    seconds: float = 0.0
    detail: str = ""
    #: Copied from the Step, so a receipt can say which APPROACH failed rather
    #: than only which step did.
    approach: str = ""
    action_completed: bool = False
    verification_outcome: str = ""
    deferred: bool = False
    manual_reconciliation_required: bool = False

    @property
    def awaiting_verification(self) -> bool:
        return (
            self.action_completed and not self.ok
            and self.verification_outcome == VerificationOutcome.UNAVAILABLE
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "approach": self.approach,
            "ok": self.ok,
            "attempts": self.attempts,
            "verified": self.verified,
            "recovered": self.recovered,
            "blocked": self.blocked,
            "seconds": round(self.seconds, 3),
            "detail": self.detail,
            "action_completed": self.action_completed,
            "verification_outcome": self.verification_outcome,
            "awaiting_verification": self.awaiting_verification,
            "deferred": self.deferred,
            "manual_reconciliation_required": self.manual_reconciliation_required,
        }


@dataclass
class ExecutionReceipt:
    goal: str
    completed: bool
    steps: list[StepResult] = field(default_factory=list)
    verified_progress: int = 0
    stalled: bool = False
    elapsed_s: float = 0.0
    #: Why a goal-directed run ended. "" for a plan-shaped run, which ends
    #: when its list does.
    outcome: str = ""
    #: Iterations of the perceive-decide-act cycle, which is not the same as
    #: len(steps): a cycle can decide to do nothing and still be a cycle.
    cycles: int = 0
    acting_cycles: int = 0
    acting_cycle_seconds: float = 0.0

    @property
    def verification_complete(self) -> bool:
        return self.completed and (
            self.outcome == "goal_reached"
            or (bool(self.steps) and all(step.ok and step.verified for step in self.steps))
        )

    @property
    def seconds_in_steps(self) -> float:
        """What the steps spent, as against how long the run took.

        The gap between this and ``elapsed_s`` is what went on deciding rather
        than doing, which is the number that says whether a slow run was slow
        at thinking or slow at acting.
        """
        return sum(one.seconds for one in self.steps)

    @property
    def seconds_deciding(self) -> float:
        return max(0.0, self.elapsed_s - self.seconds_in_steps)

    @property
    def attempts(self) -> int:
        """Every try, not every step. Three steps at two tries each is six."""
        return sum(one.attempts for one in self.steps)

    def to_dict(self) -> dict[str, Any]:
        return {
            "goal": self.goal,
            "completed": self.completed,
            "verified_progress": self.verified_progress,
            "verification_complete": self.verification_complete,
            "stalled": self.stalled,
            "elapsed_s": round(self.elapsed_s, 3),
            "outcome": self.outcome,
            "cycles": self.cycles,
            "attempts": self.attempts,
            "seconds_in_steps": round(self.seconds_in_steps, 3),
            "seconds_deciding": round(self.seconds_deciding, 3),
            "steps": [s.to_dict() for s in self.steps],
        }


def _read_decision(decision: Any) -> tuple[bool, str]:
    """Read an approval verdict in either of the two shapes gateways return.

    `bool(getattr(decision, "allowed", decision))` handled the attribute shape
    and silently inverted the mapping one: `core/security/conscience.py`
    returns `{"allowed": False, "reason": ...}`, and a non-empty dict is
    truthy, so a refusal from it read as approval. A mapping is checked for the
    key before the object is fallen back to.
    """
    if type(decision) is bool:
        return decision, ""
    if isinstance(decision, Mapping):
        return decision.get("allowed") is True, str(decision.get("reason", "") or "")
    return getattr(decision, "allowed", None) is True, str(getattr(decision, "reason", "") or "")


@invariant("agency.action_completion_is_not_verification", scope="agency",
           owner="core/skills/fluid_executor.py", observational=False)
def _action_evidence_invariant() -> tuple:
    unchecked = StepResult("answer", ok=True, action_completed=True,
                           verification_outcome=VerificationOutcome.NOT_REQUESTED.value)
    receipt = ExecutionReceipt("answer", completed=True, steps=[unchecked])
    assert not receipt.verification_complete
    pending = StepResult("effect", ok=False, action_completed=True,
                         verification_outcome=VerificationOutcome.UNAVAILABLE.value)
    assert pending.awaiting_verification
    checked = StepResult("effect", ok=True, verified=True, action_completed=True,
                         verification_outcome=VerificationOutcome.MATCH.value)
    assert ExecutionReceipt("effect", completed=True, steps=[checked]).verification_complete
    return ()


class FluidExecutor:
    """Run governed, verified, self-recovering action sequences."""

    def __init__(
        self,
        *,
        verifier: Any | None = None,
        gateway: Any | None = None,
        stall_window: int = 3,
        sleep: Callable[[float], Awaitable[None]] | None = None,
    ) -> None:
        self._verifier = verifier
        self._gateway = gateway
        # Abort if this many consecutive steps make no verified progress.
        self.stall_window = max(1, int(stall_window))
        self._sleep = sleep or asyncio.sleep

    async def _get_verifier(self) -> Any | None:
        if self._verifier is not None:
            return self._verifier
        try:
            from core.capabilities.post_action_verifier import get_post_action_verifier

            self._verifier = get_post_action_verifier()
            return self._verifier
        except (ImportError, AttributeError, RuntimeError) as exc:
            record_degradation("fluid_executor", exc)
            return None

    async def _verify(self, predicate: str, args: dict[str, Any]) -> VerificationResult:
        if predicate in ("always_true", "", None):
            return VerificationResult.not_requested(predicate or "", args)
        verifier = await self._get_verifier()
        if verifier is None:
            return VerificationResult.unavailable(predicate, args, "verifier unavailable")
        try:
            result = await verifier.verify(predicate, args)
            if isinstance(result, VerificationResult):
                return result
            # Older injected verifiers expose a boolean; malformed return values
            # have not observed either a match or a mismatch.
            success = getattr(result, "success", None)
            detail = str(getattr(result, "detail", "") or getattr(result, "reason", ""))
            if type(success) is not bool:
                return VerificationResult.unavailable(predicate, args, "invalid verifier result")
            return VerificationResult(predicate, args, success, evidence=detail)
        except (RuntimeError, AttributeError, TypeError, ValueError) as exc:
            record_degradation("fluid_executor", exc)
            return VerificationResult.unavailable(predicate, args, f"verification error: {exc}")

    async def _resolve_gateway(self) -> Any | None:
        """The injected gateway, or the canonical one, or None.

        `gateway=None` used to mean "allowed", and `DesktopPlanner` builds this
        executor without passing one — so the default construction of the
        desktop lane approved every step it was asked about. A default that
        means "no opinion" has to resolve the real gateway before concluding
        anything, which is what this does.
        """
        if self._gateway is not None:
            return self._gateway
        try:
            from core.skills.action_gateway import get_action_gateway

            self._gateway = get_action_gateway()
        except (ImportError, AttributeError, RuntimeError) as exc:
            record_degradation("fluid_executor", exc)
            return None
        return self._gateway

    async def _approved(self, step: Step) -> tuple[bool, str]:
        gateway = await self._resolve_gateway()
        if gateway is None:
            # No gateway anywhere. Refuse: an action lane whose governance is
            # missing is not an ungoverned lane that may proceed, it is a lane
            # that cannot say whether the step is allowed.
            return False, "no action gateway available to approve this step"
        try:
            decision = gateway.approve(step.name)
            return _read_decision(decision)
        except (RuntimeError, AttributeError, TypeError, ValueError) as exc:
            # A gateway that raised did not approve. Returning True here read
            # "governance has its own hard gates elsewhere", which is the
            # assumption this whole lane exists to stop relying on.
            record_degradation(
                "fluid_executor",
                exc,
                action="refused a step because the action gateway raised",
            )
            return False, f"action gateway error: {exc}"

    async def run_step(self, step: Step, *, execution_context: AnExecutionContext | None = None) -> StepResult:
        context = execution_context or current(whose="fluid_executor.run_step")
        with interruptible(context):
            return await self._run_step(step, context)

    async def _run_step(self, step: Step, context: AnExecutionContext) -> StepResult:
        """Govern → act → verify → (recover+retry). Returns the step outcome."""
        began = time.monotonic()
        context.check()
        approved, reason = await self._approved(step)
        context.check()
        if not approved:
            logger.info("[Fluid] step '%s' blocked by governance: %s", step.name, reason)
            return StepResult(
                step.name, ok=False, blocked=True, detail=f"blocked: {reason}",
                approach=step.approach, seconds=time.monotonic() - began,
            )

        recovered = False
        last_detail = ""
        action_completed = False
        verification_outcome = ""
        for attempt in range(1, step.max_retries + 2):
            context.check()
            if attempt > 1 and step.recovery is not None:
                try:
                    await step.recovery(StepResult(step.name, ok=False, attempts=attempt - 1, detail=last_detail))
                    context.check()
                    recovered = True
                except (RuntimeError, AttributeError, TypeError, ValueError) as exc:
                    record_degradation("fluid_executor", exc)
            try:
                context.check()
                action_completed = False
                verification_outcome = ""
                action_result = await step.action()
                context.check()
                if action_result is False:
                    # An act that says it did not happen did not: counted done, it was progress to the loop that ran
                    # it, and nothing could stall. LIVE 5 December 2026, 01:42 to 02:00 local: "the restart did not
                    # take" 43 times, each one a step done, and the pursuit went on choosing it.
                    action_result = StepActionResult(False, "the act said it did not happen")
                if isinstance(action_result, StepActionResult) and not action_result.completed:
                    last_detail = action_result.detail or "action did not complete"
                    if (action_result.deferred or action_result.manual_reconciliation_required
                            or action_result.blocked or not action_result.retryable):
                        return StepResult(
                            step.name, ok=False, attempts=attempt, detail=last_detail,
                            approach=step.approach, deferred=action_result.deferred,
                            manual_reconciliation_required=action_result.manual_reconciliation_required,
                            blocked=action_result.blocked, seconds=time.monotonic() - began,
                        )
                    await self._sleep(step.backoff_base_s * attempt)
                    continue
                action_completed = True
            except (RuntimeError, AttributeError, TypeError, ValueError, OSError) as exc:
                record_degradation("fluid_executor", exc)
                last_detail = f"action error: {exc}"
                await self._sleep(step.backoff_base_s * attempt)
                continue

            carried = action_result.assessment if isinstance(action_result, StepActionResult) else None
            if step.verify in ("always_true", "", None) and carried is not None:
                assessment = carried
                # An answer may be produced without a conclusive correctness
                # assessment. Keep it; do not invent verification or rerun it.
                accepted = assessment.outcome != VerificationOutcome.MISMATCH
            else:
                assessment = await self._verify(step.verify, step.verify_args)
                for observation in range(max(0, step.verification_retries)):
                    if not assessment.infrastructure_failed:
                        break
                    await self._sleep(step.backoff_base_s * (observation + 1))
                    assessment = await self._verify(step.verify, step.verify_args)
                accepted = assessment.success
            last_detail = assessment.evidence
            if assessment.outcome == VerificationOutcome.NOT_REQUESTED and isinstance(action_result, StepActionResult):
                last_detail = action_result.detail or last_detail
            verification_outcome = assessment.outcome.value
            if accepted:
                return StepResult(
                    step.name, ok=True, attempts=attempt, verified=assessment.conclusive_success,
                    recovered=recovered, detail=last_detail, approach=step.approach,
                    action_completed=True, verification_outcome=verification_outcome,
                    seconds=time.monotonic() - began,
                )
            if assessment.infrastructure_failed:
                return StepResult(
                    step.name, ok=False, attempts=attempt, recovered=recovered,
                    detail=last_detail, approach=step.approach, action_completed=True,
                    verification_outcome=verification_outcome,
                    seconds=time.monotonic() - began,
                )
            await self._sleep(step.backoff_base_s * attempt)

        logger.warning("[Fluid] step '%s' failed after %d attempts: %s",
                       step.name, step.max_retries + 1, last_detail)
        return StepResult(
            step.name, ok=False, attempts=step.max_retries + 1, verified=False,
            recovered=recovered, detail=last_detail, approach=step.approach,
            action_completed=action_completed, verification_outcome=verification_outcome,
            seconds=time.monotonic() - began,
        )

    async def pursue(
        self,
        goal: str,
        *,
        observe: Callable[[], Awaitable[Any]],
        decide: Callable[[Any], Awaitable[Step | None]],
        is_satisfied: Callable[[Any], Awaitable[bool]] | Callable[[Any], bool],
        max_cycles: int = 200,
        max_seconds: float = 600.0,
        perception_reason: str = "",
        execution_context: AnExecutionContext | None = None,
    ) -> ExecutionReceipt:
        context = execution_context or current(whose="fluid_executor.pursue")
        with interruptible(context):
            return await self._pursue(
                goal, observe=observe, decide=decide, is_satisfied=is_satisfied,
                max_cycles=max_cycles, max_seconds=max_seconds,
                perception_reason=perception_reason, execution_context=context,
            )

    async def _pursue(
        self,
        goal: str,
        *,
        observe: Callable[[], Awaitable[Any]],
        decide: Callable[[Any], Awaitable[Step | None]],
        is_satisfied: Callable[[Any], Awaitable[bool]] | Callable[[Any], bool],
        max_cycles: int = 200,
        max_seconds: float = 600.0,
        perception_reason: str = "",
        execution_context: AnExecutionContext,
    ) -> ExecutionReceipt:
        """Pursue a goal by looking, deciding, acting and looking again.

        ``run`` executes a list someone wrote in advance. That is the right
        shape when the steps are known — open this app, click that button —
        and the wrong shape for anything whose next move depends on what just
        happened. A board that changes, a page that loads at its own pace, a
        drag that has to be corrected mid-flight: none of them can be written
        down as a list beforehand, so none of them were reachable through the
        executor even though every part needed to reach them already existed.

        This is the same loop with the plan removed. Everything it runs still
        goes through run_step, so governance, effect verification, recovery
        and receipts are unchanged — the only new thing is that ``decide``
        gets to see the world before choosing, and the run ends on a PREDICATE
        rather than on running out of list.

        Bounded three ways, because a loop with a goal and no bound is how a
        process eats a machine: cycles, wall-clock, and the same stall
        detection ``run`` uses. ``decide`` returning None means "nothing worth
        doing from here", which counts as a cycle without progress and stalls
        out honestly rather than spinning.

        Perception is held open for the whole run. A loop that acts on what it
        sees is exactly the case where sight was being throttled to one frame
        every ten seconds — see core/runtime/perception_demand.py.
        """
        started = time.monotonic()
        receipt = ExecutionReceipt(goal=goal, completed=False)
        consecutive_no_progress = 0
        waits = 0
        cycles = max(1, int(max_cycles))
        deadline = started + max(0.1, float(max_seconds))

        token = None
        try:
            from core.runtime.perception_demand import (
                claim_perception,
                release_perception,
                renew_perception,
            )

            token = claim_perception(perception_reason or f"pursuing: {goal}")
        except (ImportError, AttributeError, RuntimeError, TypeError, ValueError) as exc:
            record_degradation(
                "fluid_executor",
                exc,
                severity="info",
                action="pursued a goal without raising perception cadence",
            )
            renew_perception = release_perception = None  # type: ignore[assignment]

        try:
            for _ in range(cycles):
                execution_context.check()
                asked = time.monotonic()
                if (await a_word_in(hears=False)).stopped:
                    receipt.outcome = STOPPED_BY_THEM
                    break
                # What it is held for is not time it took.
                deadline += time.monotonic() - asked
                receipt.cycles += 1
                cycle_started = time.monotonic()
                if cycle_started >= deadline:
                    receipt.outcome = "out_of_time"
                    break
                if token is not None and renew_perception is not None:
                    renew_perception(token)

                observation = await observe()
                execution_context.check()

                satisfied = is_satisfied(observation)
                if inspect.isawaitable(satisfied):
                    satisfied = await satisfied
                execution_context.check()
                if satisfied:
                    receipt.completed = True
                    receipt.outcome = "goal_reached"
                    break

                step = await decide(observation)
                execution_context.check()
                if step is WAITING:
                    waits += 1
                    if waits < MOST_WAITS:
                        continue
                    step, waits = None, 0
                else:
                    waits = 0
                if step is None:
                    consecutive_no_progress += 1
                    if consecutive_no_progress >= self.stall_window:
                        receipt.stalled = True
                        receipt.outcome = "no_move_available"
                        break
                    continue

                result = await self.run_step(step, execution_context=execution_context)
                receipt.steps.append(result)
                if result.ok:
                    receipt.acting_cycles += 1
                    receipt.acting_cycle_seconds += time.monotonic() - cycle_started
                    receipt.verified_progress += int(result.verified)
                    consecutive_no_progress = 0
                    continue
                if result.manual_reconciliation_required:
                    receipt.outcome = "awaiting_reconciliation"
                    break
                if result.awaiting_verification:
                    receipt.outcome = "awaiting_verification"
                    break
                if result.deferred:
                    receipt.outcome = WAITING_FOR_ADMISSION
                    break
                if result.blocked:
                    receipt.outcome = "blocked_by_governance"
                    logger.info(
                        "[Fluid] pursuit of '%s' halted: step blocked by governance.",
                        goal,
                    )
                    break
                consecutive_no_progress += 1
                if consecutive_no_progress >= self.stall_window:
                    receipt.stalled = True
                    receipt.outcome = "stalled"
                    logger.warning(
                        "[Fluid] pursuit of '%s' stalled after %d cycles with no "
                        "verified progress.",
                        goal,
                        consecutive_no_progress,
                    )
                    break
            else:
                receipt.outcome = "out_of_cycles"
        finally:
            if token is not None and release_perception is not None:
                release_perception(token)

        receipt.elapsed_s = time.monotonic() - started
        return receipt

    async def run(self, goal: str, steps: list[Step], *, execution_context: AnExecutionContext | None = None) -> ExecutionReceipt:
        context = execution_context or current(whose="fluid_executor.run")
        with interruptible(context):
            return await self._run(goal, steps, context)

    async def _run(self, goal: str, steps: list[Step], context: AnExecutionContext) -> ExecutionReceipt:
        """Execute a sequence, aborting on a stall, returning a full receipt."""
        started = time.monotonic()
        receipt = ExecutionReceipt(goal=goal, completed=False)
        consecutive_no_progress = 0
        for step in steps:
            context.check()
            if (await a_word_in(hears=False)).stopped:
                receipt.outcome = STOPPED_BY_THEM
                receipt.elapsed_s = time.monotonic() - started
                return receipt
            result = await self.run_step(step, execution_context=context)
            receipt.steps.append(result)
            if result.ok:
                receipt.verified_progress += int(result.verified)
                consecutive_no_progress = 0
                continue
            if result.manual_reconciliation_required:
                receipt.outcome = "awaiting_reconciliation"
                receipt.elapsed_s = time.monotonic() - started
                return receipt
            if result.awaiting_verification:
                receipt.outcome = "awaiting_verification"
                receipt.elapsed_s = time.monotonic() - started
                return receipt
            if result.deferred:
                receipt.outcome = WAITING_FOR_ADMISSION
                receipt.elapsed_s = time.monotonic() - started
                return receipt
            if result.blocked:
                receipt.outcome = "blocked_by_governance"
                receipt.elapsed_s = time.monotonic() - started
                logger.info("[Fluid] run '%s' halted: step blocked by governance.", goal)
                return receipt
            if step.optional:
                consecutive_no_progress = 0
                continue
            consecutive_no_progress += 1
            if consecutive_no_progress >= self.stall_window:
                receipt.stalled = True
                receipt.elapsed_s = time.monotonic() - started
                logger.warning(
                    "[Fluid] run '%s' stalled after %d steps with no verified progress.",
                    goal, consecutive_no_progress,
                )
                return receipt
            # a non-optional, non-blocking failure that hasn't stalled yet: stop here
            # (the sequence's contract is broken), but mark not-stalled so callers can
            # distinguish "one step failed" from "loop spun without progress".
            receipt.elapsed_s = time.monotonic() - started
            return receipt
        receipt.completed = True
        receipt.elapsed_s = time.monotonic() - started
        return receipt
