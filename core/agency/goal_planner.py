"""Goal planner — turn an open-ended goal into an executable, verified plan.

The proactive arm could pursue a *plan* but had no way to make one from a plain goal.
This library is that missing piece: it classifies a goal and routes it to the right
sub-planner, producing :class:`~core.skills.fluid_executor.Step` objects the
``GoalPursuitEngine`` can run:

  * **computational** ("calculate 47*89", "solve x²-5x+6=0") → one step that returns the
    EXACT answer from the prover/CAS (no guessing);
  * **reach** ("fetch the status from <allowlisted host>") → a governed reach step
    (deny-by-default; only fires for operator-allowlisted hosts);
  * **general / open-ended** ("figure out the best approach to X", a mission step) → one
    step that runs the inference-time amplifier (sample → verify → vote → escalate),
    i.e. she *reasons it through* — a safe, side-effect-free action that always applies.

Every planned step emits its result (insight) so the autonomy layer can record what it
learned. ``generate`` / ``reach`` / ``on_result`` are injected, so it is deterministically
testable and wires to the live model + reach gate in production. Registered as
``ProactiveAgency``'s default planner, so the autonomy loop can now act on open-ended
goals end-to-end, gated by background policy + timing.
"""
from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Awaitable, Callable, Sequence

from core.cognition.floor_execution import FloorInputDeferred, read_floor_input, work_out_floor_problem
from core.cognition.floor_source import FloorTurnInput
from core.runtime.errors import record_degradation
from core.runtime.service_registry import get_runtime_service
from core.skills.fluid_executor import Step, StepActionResult

if TYPE_CHECKING:
    from core.skills.http_request import HttpRequestInput

logger = logging.getLogger("Aura.GoalPlanner")

GenerateFn = Callable[[str, float], Awaitable[str]]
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
        generate: GenerateFn | None = None,
        reach: Any | None = None,
        on_result: ResultSink | None = None,
        deliberate_samples: int = 3,
    ) -> None:
        self._generate = generate
        self._reach = reach
        self._on_result = on_result
        self._deliberate_samples = max(1, int(deliberate_samples))
        self.last = PlannedStep(kind="none")

    async def __call__(self, goal: str, *, avoid: Sequence[str] = ()) -> list[Step]:
        return await self.plan(goal, avoid=avoid)

    def classify(self, goal: str, *, avoid: Sequence[str] = ()) -> str:
        """Which approach fits this goal and remains available after earlier attempts."""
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

            if looks_computational(g) and "computational" not in blocked:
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

            if is_desktop_goal(g) and "desktop" not in blocked:
                return "desktop", None
        except (ImportError, RuntimeError) as exc:
            logger.debug(
                "%s unavailable (%s: %s); the desktop route was not considered for this goal",
                "is_desktop_goal",
                type(exc).__name__,
                exc,
            )
        # Reasoning is the universal fallback: side-effect-free and always
        # applicable. If even that has been tried and failed, there is no
        # different attempt left to make, and saying so is better than handing
        # back the plan that just failed.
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
            return _tagged([self._reason_step(goal)], "reasoning")   # fall back if unparseable
        if request is not None:
            return _tagged([self._reach_step(goal, request)], kind)
        return _tagged([self._reason_step(goal)], kind)

    # ── sub-planners ──────────────────────────────────────────────────────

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
            try:
                from core.brain.tool_augmented_reasoning import solve_exact

                r = await asyncio.to_thread(solve_exact, goal)
                self._emit(goal, "computational", r.answer if r.ok else "")
                return StepActionResult(bool(r.ok and r.answer.strip()), r.detail)
            except (ImportError, RuntimeError, AttributeError, TypeError, ValueError) as exc:
                record_degradation("goal_planner", exc)
                return StepActionResult(False, str(exc))
        return Step(name="compute", action=_act, verify="always_true")

    async def _default_generate(self, prompt: str, temperature: float) -> str:
        try:
            gate = get_runtime_service("inference_gate", default=None)
            if gate is None or not hasattr(gate, "generate_response"):
                return ""
            # Background proactive thinking runs on the cheap background lane, NOT the
            # foreground Cortex — so it never competes with the user's live conversation
            # or saturate the 32B worker.
            return await gate.generate_response(
                prompt,
                origin="proactive_reasoning",
                temperature=temperature,
                max_tokens=384,
                is_background=True,
            )
        except (ImportError, AttributeError, RuntimeError, TypeError, ValueError) as exc:
            record_degradation("goal_planner", exc)
            return ""

    def _reason_step(self, goal: str) -> Step:
        async def _act() -> StepActionResult:
            try:
                from core.brain.reasoning_amplifier import DeliberationEngine, VerifierOutcome
                from core.capabilities.post_action_verifier import VerificationResult

                gen = self._generate or self._default_generate
                eng = DeliberationEngine(n_samples=self._deliberate_samples)
                result = await eng.adaptive_deliberate(
                    goal, gen, min_samples=self._deliberate_samples, max_samples=self._deliberate_samples + 2
                )
                self._emit(goal, "reasoning", result.answer)
                if result.verified:
                    assessment = VerificationResult("reasoning_answer", {}, True,
                                                    evidence="reasoning amplifier verified the selected answer")
                elif result.answer_verdict == VerifierOutcome.FAIL:
                    assessment = VerificationResult("reasoning_answer", {}, False,
                                                    evidence="reasoning amplifier rejected the selected answer")
                else:
                    assessment = VerificationResult.unavailable("reasoning_answer", {},
                                                               "selected answer has no conclusive assessment")
                return StepActionResult(bool(result.answer.strip()), assessment=assessment)
            except (ImportError, RuntimeError, AttributeError, TypeError, ValueError) as exc:
                record_degradation("goal_planner", exc)
                return StepActionResult(False, str(exc))
        return Step(name="reason", action=_act, verify="always_true")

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
