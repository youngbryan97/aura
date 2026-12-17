"""Plan known goals and hold unresolved goals for independent investigation."""
from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Sequence

from core.cognition.floor_execution import FloorInputDeferred, read_floor_input, work_out_floor_problem
from core.cognition.floor_source import FloorTurnInput
from core.cognition.native_problem import read_native_problem, work_out_native_problem
from core.runtime.errors import record_degradation
from core.runtime.service_registry import get_runtime_service
from core.skills.fluid_executor import Step, StepActionResult

if TYPE_CHECKING:
    from core.skills.http_request import HttpRequestInput

logger = logging.getLogger("Aura.GoalPlanner")

ResultSink = Callable[[str, str, str], None]   # (goal, kind, answer)


@dataclass
class PlannedStep:
    kind: str
    answer: str = ""


def _tagged(steps: list[Step], approach: str) -> list[Step]:
    """Stamp each step with the approach that produced it.

    A replanner needs to know which APPROACH failed, not which step name did.
    Tagging at the point of planning keeps that fact where it is known, instead
    of reconstructing it later from a name-to-approach table that would be a
    second vocabulary drifting from this one.
    """
    for step in steps:
        if not getattr(step, "approach", ""):
            step.approach = approach
    return steps


class GoalPlanner:
    """Classify a goal and produce executable, result-capturing steps."""

    def __init__(
        self,
        *,
        reach: Any | None = None,
        on_result: ResultSink | None = None,
    ) -> None:
        self._reach = reach
        self._on_result = on_result
        self.last = PlannedStep(kind="none")

    async def __call__(self, goal: str, *, avoid: Sequence[str] = ()) -> list[Step]:
        return await self.plan(goal, avoid=avoid)

    def classify(self, goal: str, *, avoid: Sequence[str] = ()) -> str:
        """Which approach fits this goal and remains available after earlier attempts."""
        if read_native_problem(str(goal or "")) is not None:
            return "none" if "native" in avoid else "native"
        return self._read_approach(goal, avoid)[0]

    def _read_approach(self, goal: str, avoid: Sequence[str]) -> tuple[str, HttpRequestInput | None]:
        g = str(goal or "").strip()
        if not g:
            return "none", None
        blocked = {str(kind).strip().lower() for kind in avoid or ()}

        if self._reach is not None and (request := self._bound_reach_input(g)) is not None:
            return ("none", None) if "reach" in blocked else ("reach", request)

        try:
            from core.brain.tool_augmented_reasoning import looks_computational
            from core.conversation.computable_math import complete_arithmetic_term, contains_arithmetic_notation

            if ("computational" not in blocked and (looks_computational(g)
                    or (contains_arithmetic_notation(g) and complete_arithmetic_term(g) is not None))):
                return "computational", None
        except (ImportError, RuntimeError) as exc:
            logger.debug(
                "%s unavailable (%s: %s); the computational route was not considered for this goal",
                "looks_computational",
                type(exc).__name__,
                exc,
            )
        # Desktop UI control ("open Notes", "make a folder", "open <url> in Chrome") plans
        # into verified computer-use steps.
        try:
            from core.agency.desktop_planner import is_desktop_goal

            if "desktop" not in blocked and is_desktop_goal(g):
                return "desktop", None
        except (ImportError, RuntimeError) as exc:
            logger.debug(
                "%s unavailable (%s: %s); the desktop route was not considered for this goal",
                "is_desktop_goal",
                type(exc).__name__,
                exc,
            )
        # An unbound goal can be investigated through the local inquiry service.
        return ("reasoning" if "reasoning" not in blocked else "none"), None

    @staticmethod
    def _bound_reach_input(goal: str) -> HttpRequestInput | None:
        from core.cognition.what_each_input_is import bind_exact_operation_request
        from core.skills.http_request import HttpRequestInput

        proof, _ = bind_exact_operation_request(HttpRequestInput, goal, eligible={"get"}, action_selector="method")
        if proof is None or not proof.ready or proof.given.keys() - {"url", "method"}:
            return None
        try:
            request = HttpRequestInput.model_validate(proof.given, strict=True, extra="forbid")
        except ValueError:
            return None
        return request if request.method == "GET" else None

    async def plan(self, goal: str, *, avoid: Sequence[str] = ()) -> list[Step]:
        message = str(goal or "")
        if message.lstrip().startswith("{") and await asyncio.to_thread(read_native_problem, message) is not None:
            return [] if "native" in avoid else _tagged([self._native_step(message)], "native")
        try:
            admitted = await read_floor_input(message)
        except FloorInputDeferred as exc:
            reason = str(exc)

            async def deferred() -> StepActionResult:
                return StepActionResult(False, reason, deferred=True)

            return _tagged([Step("read the integer problem", deferred, max_retries=0)], "floor")
        if admitted is not None:
            return [] if "floor" in avoid else _tagged([self._floor_step(message, admitted)], "floor")
        kind, request = await asyncio.to_thread(self._read_approach, goal, avoid)
        if kind == "none":
            return []
        if kind == "computational":
            return _tagged([self._compute_step(goal)], kind)
        if kind == "desktop":
            try:
                from core.agency.desktop_planner import get_desktop_planner

                steps = await get_desktop_planner().plan(goal)
                if steps:
                    return _tagged(steps, kind)
            except (ImportError, RuntimeError, AttributeError, TypeError, ValueError) as exc:
                record_degradation("goal_planner", exc)
            if "reasoning" in {str(k).strip().lower() for k in avoid or ()}:
                return []
            return _tagged([self._investigate_step(goal)], "reasoning")
        if request is not None:
            return _tagged([self._reach_step(goal, request)], kind)
        return _tagged([self._investigate_step(goal)], kind)

    # ── sub-planners ──────────────────────────────────────────────────────

    def _native_step(self, goal: str) -> Step:
        async def solve() -> StepActionResult:
            from core.capabilities.post_action_verifier import VerificationResult

            result = await work_out_native_problem(goal, within_s=6.0, activity_task="goal_pursuit")
            if result is None:
                return StepActionResult(False, "The specialist input could no longer be bound.")
            self._emit(goal, "native", result.text)
            if not result.complete:
                return StepActionResult(False, result.text, deferred=result.receipt["status"] == "deferred")
            proof = result.receipt["receipt_sha256"]
            return StepActionResult(
                True, assessment=VerificationResult("checked_specialist_result", {"receipt_sha256": proof}, True,
                                                    evidence=result.text + f" Receipt sha256 {proof}."),
            )

        return Step("solve the supplied specialist problem", solve, max_retries=0)

    def _floor_step(self, goal: str, admitted: FloorTurnInput) -> Step:
        async def prove() -> StepActionResult:
            from core.capabilities.post_action_verifier import VerificationResult

            result = await work_out_floor_problem(goal, admitted, task="goal_pursuit", origin="goal-floor-request")
            if result is None:
                return StepActionResult(False, "The proof worker did not return a checked result.")
            self._emit(goal, "floor", result.text)
            if not result.complete or not result.receipt:
                held = bool(result.receipt and result.receipt.get("resource_admission"))
                return StepActionResult(False, result.text, deferred=held)
            proof = result.receipt["receipt_sha256"]
            return StepActionResult(
                True, assessment=VerificationResult("integer_proof", {"receipt_sha256": proof}, True,
                                                    evidence=result.text + f" Proof sha256 {proof}."),
            )

        return Step("prove the integer problem", prove, max_retries=0)

    def _emit(self, goal: str, kind: str, answer: str) -> None:
        self.last = PlannedStep(kind=kind, answer=answer)
        if self._on_result is not None:
            try:
                self._on_result(goal, kind, answer)
            except (RuntimeError, AttributeError, TypeError, ValueError) as exc:
                record_degradation("goal_planner", exc)
        logger.info("[Planner] %s goal → %s: %s", kind, goal[:40], (answer or "")[:60])

    def _compute_step(self, goal: str) -> Step:
        async def _act() -> StepActionResult:
            from core.brain.tool_augmented_reasoning import read_equation_request
            from core.epistemics.checked_answer import answer_from_calculation

            if (equation := read_equation_request(goal)) is not None:
                return await self._prove_equation(goal, *equation)

            started = time.monotonic()
            checked = await asyncio.to_thread(answer_from_calculation, goal)
            if checked is not None:
                from core.capabilities.post_action_verifier import VerificationResult
                from core.cognition.invoking_herself import Concern, record_closed_invocation

                reading, = checked.readings
                evidence = reading.artifact
                assert evidence is not None
                way = "working out mathematics exactly"
                concern = Concern(goal, way, task="goal_pursuit", private=True, no_more_than="pure_compute")
                try:
                    await record_closed_invocation(concern, way, evidence, time.monotonic() - started, verified=True)
                except (OSError, RuntimeError, ValueError) as exc:
                    record_degradation("goal_planner.exact_arithmetic", exc, enforce_failure_policy=False,
                                       action="kept the checked calculation after its activity record failed")
                self._emit(goal, "computational", checked.candidate)
                return StepActionResult(True, assessment=VerificationResult(
                    "checked_rational_calculation", evidence, True,
                    evidence=f"{checked.answer} Receipt sha256 {reading.digest}.",
                ))

            try:
                from core.brain.tool_augmented_reasoning import solve_exact

                r = await asyncio.to_thread(solve_exact, goal)
                self._emit(goal, "computational", r.answer if r.ok else "")
                return StepActionResult(bool(r.ok and r.answer.strip()), r.detail)
            except (ImportError, RuntimeError, AttributeError, TypeError, ValueError) as exc:
                record_degradation("goal_planner", exc)
                return StepActionResult(False, str(exc))
        return Step(name="compute", action=_act, max_retries=0)

    async def _prove_equation(self, goal: str, expression: str, unknown: str) -> StepActionResult:
        from hashlib import sha256

        from core.capabilities.post_action_verifier import VerificationResult

        request = json.dumps({"schema": "aura.native_problem.v1", "backend": "mathematics",
                              "inputs": {"do": "solve", "expression": expression, "unknown": unknown}})
        source = sha256(goal.encode()).hexdigest()
        result = await work_out_native_problem(request, within_s=6.0, source_roots=(source,),
                                               activity_task="goal_pursuit")
        if result is None:
            return StepActionResult(False, "The equation could not be read as a whole.")
        if not result.complete:
            return StepActionResult(False, result.text, deferred=result.receipt["status"] == "deferred")
        self._emit(goal, "computational", result.text)
        return StepActionResult(True, assessment=VerificationResult(
            "checked_equation", result.receipt, True, evidence=result.text,
        ))

    def _investigate_step(self, goal: str) -> Step:
        async def _act() -> StepActionResult:
            try:
                from core.capabilities.post_action_verifier import VerificationResult

                inquiry = get_runtime_service("inquiry_engine", default=None)
                if inquiry is None:
                    return StepActionResult(False, "The local inquiry service was unavailable.", deferred=True)
                held = await inquiry.investigate_goal_async(goal)
                if held is None:
                    return StepActionResult(False, "The exact goal could not be held for local investigation.", deferred=True)
                if held.status == "queued":
                    return StepActionResult(False, f"Inquiry {held.id} is queued for a local research slot.", deferred=True)
                if held.status == "suspended":
                    return StepActionResult(False, f"Inquiry {held.id} paused. {held.suspension_reason}", deferred=True)
                evidence = held.answer_evidence if held.status == "settled" else None
                if evidence is None:
                    return StepActionResult(False, f"Inquiry {held.id} is waiting for independently checked evidence.", deferred=True)
                self._emit(goal, "reasoning", evidence.answer)
                return StepActionResult(True, assessment=VerificationResult(
                    "checked_inquiry_answer", {"inquiry_id": held.id}, True, evidence=evidence.answer,
                ))
            except (ImportError, OSError, RuntimeError, AttributeError, TypeError, ValueError) as exc:
                record_degradation("goal_planner", exc, action="kept the goal open after local inquiry failed")
                return StepActionResult(False, "The local inquiry could not be recorded.", deferred=True)
        return Step(name="investigate", action=_act, max_retries=0)

    def _reach_step(self, goal: str, request: HttpRequestInput) -> Step:
        async def _act() -> StepActionResult:
            try:
                from core.capabilities.post_action_verifier import VerificationResult

                result = await self._reach.get(request.url)
                if not result.ok or result.method != request.method or not 200 <= result.status < 300:
                    self._emit(goal, "reach", "")
                    return StepActionResult(False, result.reason or "The gateway did not observe a successful read.")
                self._emit(goal, "reach", result.body_preview[:200])
                return StepActionResult(True, assessment=VerificationResult(
                    "http_read", {"url": request.url}, True,
                    evidence=f"Observed {result.method} {result.status} from {result.url}",
                ))
            except (RuntimeError, AttributeError, TypeError, ValueError) as exc:
                record_degradation("goal_planner", exc)
                return StepActionResult(False, str(exc))
        return Step(name="reach", action=_act, max_retries=0)


_instance: GoalPlanner | None = None


def get_goal_planner() -> GoalPlanner:
    global _instance
    if _instance is None:
        _instance = GoalPlanner()
    return _instance
