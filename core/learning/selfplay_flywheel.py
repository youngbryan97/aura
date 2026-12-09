"""core/learning/selfplay_flywheel.py — idle self-play through the serving lane.

The closed experience→weights flywheel, final segment. The pieces already
running: real conversations feed the SFT buffer (learning_phase), the
reasoning amplifier emits verifier-checked DPO pairs when hard problems come
through chat, and the compounding scheduler turns the stores into weight
updates during deep idle. The gap this closes: DPO pairs only trickled in when
a USER happened to ask a verifiable question. Aura's idle time did nothing for
her weights.

Now idle time is practice. A burst samples a handful of seeded, exact-checkable
tasks and answers them THROUGH THE SERVING LANE (``llm_router.think`` with
``is_background=True`` — the priority beacon yields to any conversation, and no
second model is ever loaded). Every attempt is graded by the task's exact
checker; win/loss contrasts on the same prompt land in the canonical
VerifiablePreferenceHarness — the same store the amplifier feeds and the
compounding loop trains from. The promoted weights answer the next burst.
Practice → verified contrast → weight update → better practice. Receipts at
every step.

Soundness boundary, stated once: only exact-checkable attempts become training
signal (the verifier is the reward). Incident narratives and quality-gate
failures stay observability — a style-gate rejection is not a verified wrong
answer, and pretending otherwise would poison the reward.

Task seeds stay strictly below the held-out floor (1000): eval batteries are
minted at/above it, and the compounding harvest additionally drops any row
that textually collides with the sealed battery. The correct-rate this module
persists over time is itself a live capability trace worth watching.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import time
import uuid
from pathlib import Path
from typing import Any

from core.learning.heldout_battery import BatterySpec, generate_battery, grade_response
from core.runtime.atomic_writer import atomic_write_text
from core.runtime.component_health import ComponentHealth, observe_scheduled_check
from core.runtime.errors import FallbackClassification, record_degradation
from core.runtime.executors import off_the_loop
from core.runtime.lockdep import checked_async_lock
from core.utils.concurrency import cancel_and_join

logger = logging.getLogger("Aura.SelfPlayFlywheel")

_RECOVERABLE = (ImportError, AttributeError, OSError, RuntimeError, TypeError, ValueError)

SERVICE_NAME = "selfplay_flywheel"
_CHECK_INTERVAL_S = 60.0
EVAL_SEED_FLOOR = 1000          # seeds at/above are reserved for gate batteries
SEED_SPAN = 997                 # rotate task seeds 3..999 (prime span, full coverage)


def _resolve_practice_director() -> Any | None:
    """The Practice Director from the service spine, or None. Consumers must
    NEVER self-create one: boot registers the real instance, and an implicit
    singleton here would read (and write!) the runtime data dir from any
    hermetic test that exercises a burst."""
    try:
        from core.runtime.service_access import resolve_practice_director

        return resolve_practice_director(default=None)
    # not a failure: no practice director here, so the caller runs without one.
    except _RECOVERABLE:
        return None


def _env_flag(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


class SelfPlayFlywheel:
    """Idle-gated practice bursts that convert idle time into DPO pairs."""

    def __init__(self, orchestrator: Any = None) -> None:
        self._orchestrator = orchestrator
        self._task: asyncio.Task | None = None
        self._active = False
        self._practice_requested = asyncio.Event()
        self._burst_lane = checked_async_lock("learning.selfplay_flywheel.burst")
        self._checkpoint_task: asyncio.Task[bool] | None = None
        self.burst_tasks = _env_int("AURA_SELFPLAY_BURST_TASKS", 4)
        self.attempts_per_task = _env_int("AURA_SELFPLAY_ATTEMPTS", 3)
        self.burst_interval_s = float(_env_int("AURA_SELFPLAY_INTERVAL_S", 600))
        self.max_tokens = _env_int("AURA_SELFPLAY_MAX_TOKENS", 256)
        self._last_burst_at = 0.0
        self._scheduled_health = ComponentHealth(None, "the first practice check has not run")
        self._last_practice_health: ComponentHealth | None = None

    # ── lifecycle ────────────────────────────────────────────────────────────

    async def start(self) -> None:
        if not _env_flag("AURA_SELFPLAY_FLYWHEEL", True):
            logger.info("Self-play flywheel disabled by AURA_SELFPLAY_FLYWHEEL=0.")
            return
        if self._task is not None and not self._task.done():
            return
        self._scheduled_health = ComponentHealth(None, "the first practice check has not run")
        self._active = True
        self._practice_requested.clear()
        from core.utils.task_tracker import get_task_tracker

        self._task = get_task_tracker().create_task(
            self._run(), name="selfplay_flywheel.loop"
        )
        logger.info(
            "Self-play flywheel online (%d tasks × %d attempts per burst, ≥%.0fs apart).",
            self.burst_tasks, self.attempts_per_task, self.burst_interval_s,
        )

    async def stop(self) -> None:
        self._active = False
        if self._task is not None:
            await cancel_and_join(
                self._task, owner="core.learning.selfplay_flywheel", timeout=5.0
            )
            self._task = None

    # ── loop ─────────────────────────────────────────────────────────────────

    async def _run(self) -> None:
        await asyncio.sleep(300.0)  # never compete with boot warmup
        while self._active:
            practice_before = self._last_practice_health
            try:
                self._scheduled_health = (await self._check_scheduled_practice()).at_sample()
            except asyncio.CancelledError:
                raise
            except _RECOVERABLE as exc:
                previous = self._last_practice_health
                if previous is not None and previous is not practice_before and previous.score == 0.0:
                    self._scheduled_health = previous
                else:
                    self._scheduled_health = ComponentHealth(
                        0.0, f"practice check failed: {type(exc).__name__}",
                        measurement_source=f"{SERVICE_NAME}.schedule",
                    ).at_sample()
                record_degradation(
                    SERVICE_NAME,
                    exc,
                    action="skipped this practice burst; flywheel loop continues",
                    classification=FallbackClassification.SAFE_FALLBACK,
                )
            try:
                await asyncio.wait_for(self._practice_requested.wait(), timeout=_CHECK_INTERVAL_S)
            except TimeoutError:
                pass
            self._practice_requested.clear()

    def request_practice_check(self) -> bool:
        """Coalesce idle signals in the existing scheduler without starting work."""
        if (not self._active or self._task is None or self._task.done()
                or not _env_flag("AURA_SELFPLAY_FLYWHEEL", True)
                or self._practice_requested.is_set()
                or time.time() - self._last_burst_at < self.burst_interval_s):
            return False
        self._practice_requested.set()
        return True

    def _deferred_practice_health(self, reason: str) -> ComponentHealth:
        previous = self._last_practice_health
        if previous is not None and previous.score == 0.0:
            # A valid deferral does not retry the failed work. Keep the original
            # sample time so a deferral cannot make its evidence fresh again.
            return previous
        return ComponentHealth(1.0, reason, measurement_source=f"{SERVICE_NAME}.schedule")

    def _record_practice_health(self, score: float, reason: str) -> ComponentHealth:
        self._last_practice_health = ComponentHealth(
            score, reason, measurement_source=f"{SERVICE_NAME}.practice",
        ).at_sample()
        return self._last_practice_health

    async def _check_scheduled_practice(self) -> ComponentHealth:
        if not self._burst_allowed():
            return self._deferred_practice_health("practice deferred by its schedule or background admission")
        try:
            outcome = await self._burst()
        except _RECOVERABLE as exc:
            self._record_practice_health(0.0, f"practice failed: {type(exc).__name__}")
            raise
        self._last_burst_at = time.time()
        if outcome.get("skipped"):
            return self._record_practice_health(0.0, f"practice did not run: {outcome['skipped']}")
        if not outcome["state_recorded"]:
            return self._record_practice_health(0.0, "the practice state could not be saved")
        if outcome.get("curriculum_recorded") is False:
            return self._record_practice_health(0.0, "practice outcomes await curriculum custody")
        if not outcome["attempts"]:
            if outcome["aborted"]:
                return self._deferred_practice_health("practice yielded before an attempt")
            return self._record_practice_health(0.0, "practice ran without a verifiable attempt")
        return self._record_practice_health(1.0, "practice recorded its result")

    def _burst_allowed(self) -> bool:
        if time.time() - self._last_burst_at < self.burst_interval_s:
            return False
        return self._still_allowed()

    # ── the burst ────────────────────────────────────────────────────────────

    async def _burst(self) -> dict[str, Any]:
        async with self._burst_lane:
            if self._checkpoint_task is not None:
                await asyncio.shield(self._checkpoint_task)
                self._checkpoint_task = None
            return await self._run_burst()

    async def _run_burst(self) -> dict[str, Any]:
        from core.learning.verifiable_preference_harness import (
            Attempt,
            get_verifiable_preference_harness,
        )
        from core.runtime.service_access import resolve_llm_router

        state = await off_the_loop(self._load_state)
        if state is None:
            return {"skipped": "practice_state_unreadable"}
        if not await self._deliver_curriculum_outcomes(state):
            return {"skipped": "curriculum_checkpoint_pending"}
        llm_router = resolve_llm_router(default=None)
        if llm_router is None or not hasattr(llm_router, "think"):
            record_degradation(
                SERVICE_NAME,
                RuntimeError("llm_router unavailable"),
                action="skipped practice burst without an LLM route",
                classification=FallbackClassification.SAFE_FALLBACK,
            )
            return {"skipped": "no_llm_router"}

        seed = 3 + (int(state.get("seed_cursor", 0)) % SEED_SPAN)
        tasks = self._practice_tasks(seed)
        harness = get_verifiable_preference_harness()

        burst_stats = {"seed": seed, "attempts": 0, "correct": 0, "pairs": 0, "aborted": False}
        domain_results: dict[str, list[int]] = {}
        for task in tasks:
            attempts: list[Attempt] = []
            for _ in range(self.attempts_per_task):
                # Yield mid-burst: if a conversation started, stop practicing.
                if not self._still_allowed():
                    burst_stats["aborted"] = True
                    break
                response = await llm_router.think(
                    task.prompt,
                    is_background=True,
                    origin="selfplay_flywheel",
                    temperature=0.85,
                    max_tokens=self.max_tokens,
                )
                text = str(response or "")
                if not text.strip():
                    continue
                ok = grade_response(task, text)
                attempts.append(
                    Attempt(candidate=text, verified=ok, checked=True,
                            confidence=1.0 if ok else 0.0)
                )
                burst_stats["attempts"] += 1
                burst_stats["correct"] += int(ok)
                tally = domain_results.setdefault(task.domain, [0, 0])
                tally[0] += 1
                tally[1] += int(ok)
            if len(attempts) >= 2:
                burst_stats["pairs"] += harness.ingest(
                    task.prompt, attempts, domain=f"selfplay:{task.domain}"
                )
            if burst_stats["aborted"]:
                break

        state["seed_cursor"] = int(state.get("seed_cursor", 0)) + 1
        # A burst that yielded before any attempt (machine stayed busy) is a
        # correct yield, not practice — count it separately so `bursts` stays
        # an honest count of real practice windows and the correct-rate isn't
        # diluted by no-ops.
        if burst_stats["attempts"]:
            state["bursts"] = int(state.get("bursts", 0)) + 1
        else:
            state["yielded_bursts"] = int(state.get("yielded_bursts", 0)) + 1
        state["total_attempts"] = int(state.get("total_attempts", 0)) + burst_stats["attempts"]
        state["total_correct"] = int(state.get("total_correct", 0)) + burst_stats["correct"]
        state["total_pairs"] = int(state.get("total_pairs", 0)) + burst_stats["pairs"]
        state["last_burst"] = {**burst_stats, "at": time.time()}
        # capability trace: exponential moving average of per-burst correct-rate
        if burst_stats["attempts"]:
            rate = burst_stats["correct"] / burst_stats["attempts"]
            prior = float(state.get("correct_rate_ema", rate))
            state["correct_rate_ema"] = round(0.8 * prior + 0.2 * rate, 4)
        if domain_results and _resolve_practice_director() is not None:
            state["curriculum_outbox"] = {
                "results": domain_results,
                "receipt": f"{self._state_path()}#seed{seed}:{uuid.uuid4().hex}",
                "observed_at": state["last_burst"]["at"],
            }
        burst_stats["state_recorded"] = await self._commit_state(state)
        if burst_stats["state_recorded"]:
            burst_stats["curriculum_recorded"] = await self._deliver_curriculum_outcomes(state)

        if burst_stats["attempts"]:
            logger.info(
                "Self-play burst (seed %d): %d/%d correct, +%d pairs%s.",
                seed, burst_stats["correct"], burst_stats["attempts"],
                burst_stats["pairs"], " (yielded early)" if burst_stats["aborted"] else "",
            )
        return burst_stats

    async def _deliver_curriculum_outcomes(self, state: dict[str, Any]) -> bool:
        if "curriculum_outbox" not in state:
            return True
        outbox = state["curriculum_outbox"]
        director = _resolve_practice_director()
        if director is None:
            return False
        try:
            recorded = await off_the_loop(
                director.observe_burst, {domain: tuple(counts) for domain, counts in outbox["results"].items()},
                source=SERVICE_NAME, receipt=outbox["receipt"], observed_at=outbox["observed_at"],
            )
        except (*_RECOVERABLE, KeyError) as exc:
            record_degradation(SERVICE_NAME, exc, action="retained undelivered practice evidence")
            return False
        if not recorded:
            return False
        acknowledged = dict(state)
        del acknowledged["curriculum_outbox"]
        if not await self._commit_state(acknowledged):
            return False
        del state["curriculum_outbox"]
        return True

    def _practice_tasks(self, seed: int) -> list:
        """The burst's task set. The Practice Director concentrates it on the
        domains Aura actually fails (receipts-ranked); uniform round-robin is
        the fallback whenever direction is absent, disabled, or broken."""
        director = _resolve_practice_director()
        if director is None:
            return generate_battery(BatterySpec(seed=seed, size=self.burst_tasks))
        try:
            return director.focused_battery(seed=seed, size=self.burst_tasks)
        except _RECOVERABLE as exc:
            record_degradation(
                SERVICE_NAME,
                exc,
                action="fell back to uniform practice battery",
                classification=FallbackClassification.SAFE_FALLBACK,
                severity="debug",
            )
            return generate_battery(BatterySpec(seed=seed, size=self.burst_tasks))

    def _still_allowed(self) -> bool:
        from core.runtime.background_policy import (
            THOUGHT_BACKGROUND_POLICY,
            background_activity_allowed,
        )
        from core.runtime.service_access import optional_service

        try:
            compute = optional_service("compute_orchestrator", default=None)
            if compute is not None and not compute.can_run_background_task():
                return False
            return background_activity_allowed(
                self._orchestrator, profile=THOUGHT_BACKGROUND_POLICY
            )
        # not a failure: background activity that cannot be confirmed as allowed is not
        # allowed, which is the refusing direction.
        except _RECOVERABLE:
            return False

    # ── state + status ───────────────────────────────────────────────────────

    def _state_path(self) -> Path:
        from core.config import get_config

        root = Path(get_config().paths.data_dir) / "learning"
        root.mkdir(parents=True, exist_ok=True)
        return root / "selfplay_flywheel.json"

    def _load_state(self) -> dict[str, Any] | None:
        try:
            data = json.loads(self._state_path().read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                raise ValueError("practice state requires an object")
            return data
        except FileNotFoundError:
            return {}
        except _RECOVERABLE as exc:
            record_degradation(
                SERVICE_NAME, exc, action="retained unreadable practice state for recovery",
                classification=FallbackClassification.SAFE_FALLBACK,
            )
            return None

    async def _commit_state(self, state: dict[str, Any]) -> bool:
        # An interrupted caller must leave the write under custody so its
        # successor starts from the actual committed state.
        self._checkpoint_task = asyncio.create_task(off_the_loop(self._save_state, state))
        saved = await asyncio.shield(self._checkpoint_task)
        self._checkpoint_task = None
        return saved

    def _save_state(self, state: dict[str, Any]) -> bool:
        try:
            atomic_write_text(
                self._state_path(),
                json.dumps(state, indent=2, sort_keys=True),
                encoding="utf-8",
            )
        except _RECOVERABLE as exc:
            record_degradation(
                SERVICE_NAME,
                exc,
                action="continued with unpersisted flywheel state",
                classification=FallbackClassification.SAFE_FALLBACK,
            )
            return False
        return True

    def observe_health(self) -> ComponentHealth:
        return observe_scheduled_check(
            self._task, expected_to_run=self._active,
            enabled=_env_flag("AURA_SELFPLAY_FLYWHEEL", True), observation=self._scheduled_health,
            interval_s=2 * _CHECK_INTERVAL_S,
        )

    def get_status(self) -> dict[str, Any]:
        state = self._load_state() or {}
        last_practice = self._last_practice_health
        return {
            "service": SERVICE_NAME,
            "active": self._active,
            "bursts": state.get("bursts", 0),
            "yielded_bursts": state.get("yielded_bursts", 0),
            "total_attempts": state.get("total_attempts", 0),
            "total_correct": state.get("total_correct", 0),
            "total_pairs": state.get("total_pairs", 0),
            "correct_rate_ema": state.get("correct_rate_ema"),
            "last_burst": state.get("last_burst"),
            "last_practice_health": (
                {"score": last_practice.score, "reason": last_practice.reason, "sampled_at": last_practice.sampled_at}
                if last_practice is not None else None
            ),
        }


_flywheel: SelfPlayFlywheel | None = None


def get_selfplay_flywheel(orchestrator: Any = None) -> SelfPlayFlywheel:
    global _flywheel
    if _flywheel is None:
        _flywheel = SelfPlayFlywheel(orchestrator)
    return _flywheel


def reset_selfplay_flywheel_for_test() -> None:
    global _flywheel
    _flywheel = None


__all__ = [
    "SERVICE_NAME",
    "SelfPlayFlywheel",
    "get_selfplay_flywheel",
    "reset_selfplay_flywheel_for_test",
]
