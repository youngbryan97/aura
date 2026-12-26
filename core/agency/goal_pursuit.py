"""Autonomous goal pursuit — drive a goal to *completion*, with follow-through.

The capstone of the four capability pushes. Aura already decides *what* to do
(``InitiativeArbiter`` scores pending initiatives) and *when* (its timing / user-presence
check). What was missing is the orchestrator that takes a selected goal and actually
**pursues it to a verified finish** using the rest of the stack:

  * a timing gate (don't act over the user's shoulder — governed autonomy, not a
    runaway loop);
  * execution through the :class:`FluidExecutor` (sequential verified steps) or the
    :class:`ParallelExecutor` (concurrent forked subgoals);
  * **follow-through** — if a pursuit stalls and a replanner is available, re-plan and try
    again (bounded), instead of giving up after one shot;
  * a :class:`PursuitOutcome` receipt recorded for the intention/memory layer.

This is what turns Aura's capabilities into *agency*: a goal goes in, governed,
decomposed, executed, retried, and finished — autonomously.
"""
from __future__ import annotations

import inspect
import logging
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any

from core.agency.parallel_executor import ParallelExecutor, ParallelTask, SwarmReceipt
from core.runtime.errors import record_degradation
from core.skills.fluid_executor import (
    STOPPED_BY_THEM,
    WAITING_FOR_ADMISSION,
    ExecutionReceipt,
    FluidExecutor,
    Step,
    StepResult,
)

logger = logging.getLogger("Aura.GoalPursuit")


async def _maybe_await(value: Any) -> Any:
    if inspect.isawaitable(value):
        return await value
    return value


@dataclass
class PursuitOutcome:
    goal: str
    completed: bool
    deferred: bool = False
    attempts: int = 0
    reason: str = ""
    receipts: list[Any] = field(default_factory=list)
    verified: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "goal": self.goal,
            "completed": self.completed,
            "verified": self.verified,
            "deferred": self.deferred,
            "attempts": self.attempts,
            "reason": self.reason,
            "receipts": [r.to_dict() for r in self.receipts if hasattr(r, "to_dict")],
        }


def _verified_prefix(
    previous: list[Step], replacement: list[Step], results: list[StepResult],
) -> list[StepResult] | None:
    """Carry completed steps only when the revised plan preserves their identity."""
    last_effect = max((index for index, result in enumerate(results)
                       if result.ok and result.action_completed), default=-1)
    prefix = results[:last_effect + 1]
    if prefix and (len(replacement) <= len(prefix) or len(previous) < len(prefix)):
        return None
    for index, result in enumerate(prefix):
        if not (result.ok and result.verified and result.action_completed
                and result.name == previous[index].name and previous[index] is replacement[index]):
            return None
    return prefix


class GoalPursuitEngine:
    """Govern → execute → follow through, until a goal is finished or bounded out."""

    def __init__(
        self,
        *,
        executor: FluidExecutor | None = None,
        parallel: ParallelExecutor | None = None,
        max_replans: int = 1,
    ) -> None:
        self._executor = executor or FluidExecutor()
        self._parallel = parallel or ParallelExecutor()
        self.max_replans = max(0, int(max_replans))

    async def pursue(
        self,
        goal: str,
        plan: list[Step] | list[ParallelTask] | None = None,
        *,
        parallel: bool = False,
        timing_ok: Callable[[], Any] | None = None,
        replan: Callable[[Any], Any] | None = None,
        think: Any = None,
    ) -> PursuitOutcome:
        """Pursue ``goal`` to completion, building and repairing the plan as needed.

        ``timing_ok`` (sync or async) gates whether now is an appropriate moment to act
        autonomously — wire it to ``InitiativeArbiter.is_appropriate_time``.

        Implicit plans use checked computation and local inquiry. Callers supply
        the steps for effectful or parallel work.
        """
        if timing_ok is not None:
            try:
                if await _maybe_await(timing_ok()) is not True:
                    logger.info("[Pursuit] deferring '%s' — not an appropriate time to act.", goal)
                    return PursuitOutcome(goal=goal, completed=False, deferred=True, reason="timing not appropriate")
            except (OSError, RuntimeError, AttributeError, TypeError, ValueError) as exc:
                record_degradation("goal_pursuit", exc)
                return PursuitOutcome(goal=goal, completed=False, deferred=True, reason="timing check unavailable")

        if plan is None:
            if parallel:
                return PursuitOutcome(goal=goal, completed=False, reason="parallel pursuit needs declared tasks")
            from core.agency.goal_planner import get_goal_planner

            plan = await get_goal_planner().plan(goal, avoid=("desktop", "reach"))
            if not plan:
                return PursuitOutcome(goal=goal, completed=False, reason="no plan could be built")
        if replan is None and not parallel and self.max_replans:
            replan = self._repairer(goal, plan, think=think)

        outcome = PursuitOutcome(goal=goal, completed=False)
        current_plan = list(plan)
        preserved: list[StepResult] = []
        for attempt in range(1, self.max_replans + 2):
            outcome.attempts = attempt
            try:
                if parallel:
                    receipt: Any = await self._parallel.run(current_plan)  # type: ignore[arg-type]
                    completed = isinstance(receipt, SwarmReceipt) and receipt.all_completed
                else:
                    receipt = await self._executor.run(goal, current_plan[len(preserved):])  # type: ignore[arg-type]
                    if preserved:
                        receipt.steps[:0] = preserved
                        receipt.verified_progress += len(preserved)
                    completed = isinstance(receipt, ExecutionReceipt) and receipt.completed
            except (RuntimeError, AttributeError, TypeError, ValueError) as exc:
                record_degradation("goal_pursuit", exc)
                outcome.reason = f"execution error: {exc}"
                return outcome

            outcome.receipts.append(receipt)
            if not parallel:
                # What each step waited for, learned from every run (core/agency/replanning.py).
                try:
                    import asyncio

                    from core.agency.replanning import learn_from_the_run

                    await asyncio.to_thread(learn_from_the_run, receipt, retained_prefix=len(preserved))
                except (RuntimeError, OSError, ValueError, TypeError) as exc:
                    record_degradation("goal_pursuit", exc)
            if completed:
                outcome.completed = True
                checked = receipt.tasks if isinstance(receipt, SwarmReceipt) else [receipt]
                outcome.verified = bool(checked) and all(item.verification_complete for item in checked)
                outcome.reason = "goal verified" if outcome.verified else "the plan finished with goal verification open"
                logger.info("[Pursuit] '%s' after %d attempt(s): %s", goal, attempt, outcome.reason)
                return outcome

            pending = receipt.tasks if isinstance(receipt, SwarmReceipt) else [receipt]
            if any(item.outcome == STOPPED_BY_THEM for item in pending):
                outcome.reason = "stopped by the user"
                return outcome
            refused = isinstance(receipt, SwarmReceipt) and bool(receipt.refused)
            if refused or any(item.outcome == "blocked_by_governance" or any(step.blocked for step in item.steps)
                              for item in pending):
                outcome.reason = "blocked by governance"
                return outcome
            if any(item.outcome == "awaiting_reconciliation" for item in pending):
                outcome.deferred = True
                outcome.reason = "the previous action needs reconciliation"
                return outcome
            if any(item.outcome == "awaiting_verification" for item in pending):
                outcome.deferred = True
                outcome.reason = "action completed; effect observation unavailable"
                return outcome
            if (waiting := next((item for item in pending if item.outcome == WAITING_FOR_ADMISSION), None)) is not None:
                outcome.deferred = True
                outcome.reason = waiting.steps[-1].detail if waiting.steps else "waiting for runtime admission"
                return outcome

            if replan is not None and attempt <= self.max_replans:
                try:
                    # The record used to guard replay belongs to the executor.
                    new_plan = await _maybe_await(replan(deepcopy(receipt)))
                except (RuntimeError, AttributeError, TypeError, ValueError) as exc:
                    record_degradation("goal_pursuit", exc)
                    new_plan = None
                if new_plan:
                    if parallel:
                        if any(step.ok and step.action_completed for item in pending for step in item.steps):
                            outcome.deferred = True
                            outcome.reason = "the revised parallel plan needs to account for completed actions"
                            return outcome
                    else:
                        prefix = _verified_prefix(current_plan, new_plan, receipt.steps)
                        if prefix is None:
                            outcome.deferred = True
                            outcome.reason = "the revised plan needs to account for completed actions"
                            return outcome
                        preserved = prefix
                    logger.info("[Pursuit] '%s' stalled; re-planning (attempt %d).", goal, attempt + 1)
                    current_plan = list(new_plan)
                    continue
            break

        outcome.reason = "not completed"
        logger.info("[Pursuit] '%s' not completed after %d attempt(s).", goal, outcome.attempts)
        return outcome



    @staticmethod
    def _repairer(goal: str, plan: list[Any], *, think: Any) -> Callable[[Any], Any]:
        from core.agency.replanning import replanner

        return replanner(goal, plan, think=think)


_instance: GoalPursuitEngine | None = None


def get_goal_pursuit_engine() -> GoalPursuitEngine:
    global _instance
    if _instance is None:
        _instance = GoalPursuitEngine()
    return _instance
