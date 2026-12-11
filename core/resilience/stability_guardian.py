from __future__ import annotations

import asyncio
import inspect  # noqa: F401  (read at call time by the lifted module)
import json
import logging
import os
import sys
import threading
import time
from collections import deque
from collections.abc import Callable
from contextvars import copy_context
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from core.runtime.errors import record_degradation
from core.runtime.executors import run_blocking_io
from core.runtime.file_write_gateway import get_file_write_gateway
from core.runtime.service_access import resolve_inference_gate
from core.runtime.state_ownership import state_root
from core.utils.concurrency import cancel_and_join

from .stability_checks import _ChecksEachSubsystem

if TYPE_CHECKING:
    from core.runtime.resource_observation import ComputeObservation, MemoryObservation

logger = logging.getLogger("Aura.StabilityGuardian")


def _record_guardian_degradation(error: BaseException, **kwargs: Any) -> None:
    """Record guardian-internal faults without recursively killing the guardian."""
    try:
        record_degradation(
            "stability_guardian",
            error,
            enforce_failure_policy=False,
            **kwargs,
        )
    except (RuntimeError, AttributeError, TypeError, ValueError) as exc:
        logger.debug("StabilityGuardian degradation recording failed: %s", exc)


def _observe_host_load() -> tuple[MemoryObservation, ComputeObservation]:
    from core.runtime.resource_observation import get_resource_observer

    observer = get_resource_observer()
    return observer.memory(include_process_tree=False), observer.compute()


# ── Health check result ───────────────────────────────────────────────────────

@dataclass
class HealthCheckResult:
    name:       str
    healthy:    bool
    message:    str
    severity:   str = "info"    # "info", "warning", "error", "critical"
    action_taken: str | None = None
    timestamp:  float = field(default_factory=lambda: time.time())

    def to_dict(self) -> dict:
        return {
            "name":         self.name,
            "healthy":      self.healthy,
            "message":      self.message,
            "severity":     self.severity,
            "action_taken": self.action_taken,
            "timestamp":    self.timestamp,
        }


@dataclass
class SystemHealthReport:
    timestamp:     float
    overall_healthy: bool
    checks:        list[HealthCheckResult]
    memory_pct:    float | None
    cpu_pct:       float | None
    task_count:    int
    tick_rate_hz:  float
    mean_tick_ms:  float
    observed_monotonic: float = field(default_factory=time.monotonic)

    def to_dict(self) -> dict:
        return {
            "timestamp":      self.timestamp,
            "overall_healthy": self.overall_healthy,
            "memory_pct":     round(self.memory_pct, 1) if self.memory_pct is not None else None,
            "cpu_pct":        round(self.cpu_pct, 1) if self.cpu_pct is not None else None,
            "task_count":     self.task_count,
            "tick_rate_hz":   round(self.tick_rate_hz, 3),
            "mean_tick_ms":   round(self.mean_tick_ms, 1),
            "checks":         [c.to_dict() for c in self.checks],
        }

    def print_summary(self) -> None:
        status = "HEALTHY" if self.overall_healthy else "DEGRADED"
        logger.info("\n[StabilityGuardian] %s  %s", status, f"{time.strftime('%H:%M:%S', time.localtime(self.timestamp))}")
        logger.info(
            "  Memory: %s  CPU: %s  Tasks: %s",
            f"{self.memory_pct:.0f}%" if self.memory_pct is not None else "unavailable",
            f"{self.cpu_pct:.0f}%" if self.cpu_pct is not None else "unavailable",
            self.task_count,
        )
        logger.info("  Tick rate: %sHz  Mean tick: %sms", f"{self.tick_rate_hz:.2f}", f"{self.mean_tick_ms:.0f}")
        for c in self.checks:
            icon = "✓" if c.healthy else ("warning" if c.severity in ("warning", "info") else "✗")
            logger.info("  %s %s: %s", icon, c.name, c.message)
            if c.action_taken:
                logger.info("     → %s", c.action_taken)


# ── The Guardian ──────────────────────────────────────────────────────────────

class StabilityGuardian(_ChecksEachSubsystem):
    """
    Comprehensive health monitoring and recovery.

    Runs a check loop every 10 seconds.
    Fires targeted recovery for each detected issue.
    Maintains a rolling health log.
    Exposes a /health endpoint-compatible dict.
    """

    CHECK_INTERVAL_S    = 10.0
    MEMORY_WARNING_PCT  = 82.0    # 64GB system — don't warn until ~52GB used
    MEMORY_CRITICAL_PCT = 92.0    # True critical on 64GB — ~59GB used
    MAX_TICK_LAG_MS     = 5000.0   # 5s mean tick = something is blocking
    MAX_EVENT_LOOP_LAG_MS = 2500.0
    MAX_EVENT_LOOP_LAG_BOOT_MS = 12000.0
    MAX_EVENT_LOOP_LAG_ACTIVE_MS = 5000.0
    EVENT_LOOP_LAG_BOOT_GRACE_S = 300.0
    MIN_TICK_RATE_HZ    = 0.01     # If we're not ticking at all, something is wrong
    MAX_TASK_COUNT      = 260      # asyncio task explosion guard
    MAX_UNSUPERVISED_TASK_COUNT = 80
    EVENT_LOOP_LAG_WINDOW_S = 45.0
    EVENT_LOOP_LAG_FRESH_WINDOW_S = 20.0
    EVENT_LOOP_LAG_DUMP_COOLDOWN_S = 60.0

    @staticmethod
    def _memory_thresholds(total_bytes: int) -> tuple[float, float]:
        if total_bytes >= 60 * 1024 ** 3:
            return 88.0, 94.0
        return StabilityGuardian.MEMORY_WARNING_PCT, StabilityGuardian.MEMORY_CRITICAL_PCT

    @staticmethod
    def _env_float(name: str, default: float) -> float:
        try:
            return float(os.getenv(name, str(default)))
        except (TypeError, ValueError):
            return float(default)

    def __init__(self, orchestrator: Any):
        self.orchestrator   = orchestrator
        self._running       = False
        self._task: asyncio.Task | None = None
        self._report_history: deque = deque(maxlen=100)
        self._tick_samples:   deque[dict[str, Any]] = deque(maxlen=60)
        self._tick_times:     deque[tuple[Any, ...]] = deque(maxlen=60)   # (timestamp, duration_ms[, priority_tick])
        self._loop_lag_samples: deque[tuple[float, float]] = deque(maxlen=60)
        self._last_tick_at:   float = time.time()
        self._extra_checks:   list[Callable] = []
        self._last_repair_at: dict[str, float] = {}
        #: Checks failing on the last pass; a warning is for a check that starts.
        self._failing_checks: frozenset[str] = frozenset()

        try:
            from core.config import config
            self._log_path = config.paths.data_dir / "stability" / "health_log.jsonl"
        except (ImportError, AttributeError):
            self._log_path = state_root() / "stability" / "health_log.jsonl"
            
        self._log_path.parent.mkdir(parents=True, exist_ok=True)

        logger.info("StabilityGuardian initialized.")

    def _runtime_uptime_s(self) -> float:
        candidates = [
            getattr(self.orchestrator, "start_time", None),
            getattr(getattr(self.orchestrator, "status", None), "start_time", None),
        ]
        for candidate in candidates:
            try:
                start = float(candidate or 0.0)
            except (TypeError, ValueError):
                continue
            if start > 0.0:
                return max(0.0, time.time() - start)
        return 0.0

    def _inference_or_foreground_active(self) -> bool:
        try:

            gate = resolve_inference_gate()
            if gate and hasattr(gate, "get_conversation_status"):
                lane = dict(gate.get_conversation_status() or {})
                if bool(lane.get("foreground_owned")) or int(lane.get("active_generations", 0) or 0) > 0:
                    return True
                if bool(lane.get("kernel_lock_held")):
                    return True
                if float(lane.get("request_age_s", 0.0) or 0.0) > 0.0:
                    return True
        except (ImportError, AttributeError, TypeError, ValueError, RuntimeError) as exc:
            logger.debug("StabilityGuardian inference activity probe unavailable: %s", exc)
        return False

    def _event_loop_lag_threshold_ms(self) -> float:
        threshold = self._env_float("AURA_MAX_EVENT_LOOP_LAG_MS", self.MAX_EVENT_LOOP_LAG_MS)
        uptime_s = self._runtime_uptime_s()
        boot_grace_s = self._env_float(
            "AURA_EVENT_LOOP_LAG_BOOT_GRACE_S",
            self.EVENT_LOOP_LAG_BOOT_GRACE_S,
        )
        if boot_grace_s > 0.0 and 0.0 < uptime_s < boot_grace_s:
            threshold = max(
                threshold,
                self._env_float("AURA_MAX_EVENT_LOOP_LAG_BOOT_MS", self.MAX_EVENT_LOOP_LAG_BOOT_MS),
            )
        if self._inference_or_foreground_active():
            threshold = max(
                threshold,
                self._env_float("AURA_MAX_EVENT_LOOP_LAG_ACTIVE_MS", self.MAX_EVENT_LOOP_LAG_ACTIVE_MS),
            )
        return threshold

    def _repair_allowed(self, name: str, cooldown_s: float) -> bool:
        now = time.time()
        last = float(self._last_repair_at.get(name, 0.0) or 0.0)
        if now - last < cooldown_s:
            return False
        self._last_repair_at[name] = now
        return True

    def add_check(self, fn: Callable) -> None:
        """Register an additional health check. fn() -> HealthCheckResult"""
        self._extra_checks.append(fn)

    async def start(self) -> None:
        if self._task is not None and not self._task.done():
            return
        self._report_history.clear()
        self._running = True
        try:
            from core.utils.task_tracker import get_task_tracker

            self._task = get_task_tracker().create_task(
                self._loop(),
                name="aura.stability_guardian",
            )
        except (ImportError, AttributeError, RuntimeError):
            self._task = get_task_tracker().create_task(self._loop(), name="aura.stability_guardian")
        logger.info("StabilityGuardian running (interval=%ds).", int(self.CHECK_INTERVAL_S))

    async def stop(self) -> None:
        self._running = False
        if self._task:
            await cancel_and_join(self._task, owner="core.resilience.stability_guardian")

    # ── Called from kernel tick observer ─────────────────────────────────────

    def record_tick_health(self, tick_entry: Any) -> None:
        """Called after every kernel tick by the FeedbackObserver."""
        now = time.time()
        if hasattr(tick_entry, "tick_duration_ms"):
            duration_ms = float(getattr(tick_entry, "tick_duration_ms", 0.0) or 0.0)
            if duration_ms > 0.0:
                origin = str(getattr(tick_entry, "origin", "") or "")
                priority = bool(getattr(tick_entry, "priority", False))
                priority_tick = bool(getattr(tick_entry, "priority_tick", priority))
                user_facing = bool(getattr(tick_entry, "is_user_facing", False))
                if not user_facing:
                    user_facing = priority or priority_tick or origin.strip().lower() in {
                        "user", "voice", "admin", "api", "gui", "ws", "websocket", "direct", "external",
                    }
                phase_durations = dict(getattr(tick_entry, "phase_durations_ms", {}) or {})
                slowest_phase = ""
                slowest_phase_ms = 0.0
                if phase_durations:
                    slowest_phase, slowest_phase_ms = max(
                        phase_durations.items(),
                        key=lambda item: float(item[1] or 0.0),
                    )
                self._tick_samples.append(
                    {
                        "timestamp": now,
                        "duration_ms": duration_ms,
                        "origin": origin,
                        "priority": priority,
                        "priority_tick": priority_tick,
                        "user_facing": user_facing,
                        "phase_durations_ms": phase_durations,
                        "slowest_phase": str(slowest_phase),
                        "slowest_phase_ms": float(slowest_phase_ms),
                    }
                )
                self._tick_times.append((now, duration_ms, priority_tick))
        self._last_tick_at = now

    def _recent_tick_samples(self, now: float | None = None, window_s: float = 300.0) -> list[dict[str, Any]]:
        current_time = now or time.time()
        samples = [
            sample
            for sample in self._tick_samples
            if (current_time - float(sample.get("timestamp", current_time))) <= window_s
        ]
        if samples:
            return samples

        legacy_samples: list[dict[str, Any]] = []
        for item in self._tick_times:
            try:
                timestamp = float(item[0])
                duration_ms = float(item[1])
                priority_tick = bool(item[2]) if len(item) >= 3 else False
            except (RuntimeError, AttributeError, TypeError, ValueError):
                continue
            if (current_time - timestamp) <= window_s:
                legacy_samples.append(
                    {
                        "timestamp": timestamp,
                        "duration_ms": duration_ms,
                        "priority": priority_tick,
                        "priority_tick": priority_tick,
                        "user_facing": priority_tick,
                    }
                )
        return legacy_samples

    def _recent_tick_entries(
        self,
        now: float | None = None,
        window_s: float = 300.0,
    ) -> list[tuple[float, float, bool]]:
        """Return (timestamp, duration_ms, priority_tick) triples.

        Prefers the rich `_tick_samples` store so origin-aware call sites still
        see priority information; falls back to `_tick_times` for older entries
        that did not carry a sample dict.
        """
        samples = self._recent_tick_samples(now, window_s)
        return [
            (
                float(sample.get("timestamp", 0.0) or 0.0),
                float(sample.get("duration_ms", 0.0) or 0.0),
                bool(sample.get("priority_tick", sample.get("priority", False))),
            )
            for sample in samples
        ]

    def _recent_tick_durations(self, now: float | None = None, window_s: float = 300.0) -> list[float]:
        return [
            float(sample.get("duration_ms", 0.0) or 0.0)
            for sample in self._recent_tick_samples(now, window_s)
            if float(sample.get("duration_ms", 0.0) or 0.0) > 0.0
        ]

    def _loop_lag_window(self, now: float, window_s: float) -> list[tuple[float, float]]:
        """(wall time, lag ms) over the window, from the one instrument.

        The EventLoopMonitor samples the loop once a second and keeps five
        minutes of it. This guardian slept on the same loop and kept its own
        samples, so one stall was measured twice and announced twice. Its
        own samples remain the reading only for a runtime with no monitor.
        """
        try:
            from core.container import ServiceContainer

            monitor = ServiceContainer.get("event_loop_monitor", default=None)
            samples = monitor.lag_samples(window_s) if monitor is not None else None
        # not a failure: no service here, so the caller falls back to its own default.
        except (ImportError, AttributeError, RuntimeError, TypeError, ValueError):
            samples = None
        if samples is not None:
            return [(at, lag_s * 1000.0) for at, lag_s in samples]
        return [
            (timestamp, lag_ms)
            for timestamp, lag_ms in self._loop_lag_samples
            if (now - timestamp) <= window_s
        ]

    def _recent_loop_lags(self, now: float | None = None, window_s: float = 300.0) -> list[float]:
        current_time = now or time.time()
        return [lag_ms for _at, lag_ms in self._loop_lag_window(current_time, window_s)]

    # ── Main check loop ───────────────────────────────────────────────────────

    async def _loop(self) -> None:
        while self._running:
            try:
                expected_wakeup = time.monotonic() + self.CHECK_INTERVAL_S
                await asyncio.sleep(self.CHECK_INTERVAL_S)
                try:
                    from core.runtime.shutdown_coordinator import is_shutdown_requested

                    if is_shutdown_requested():
                        logger.debug("StabilityGuardian loop exiting during runtime shutdown.")
                        break
                except (ImportError, RuntimeError) as exc:
                    logger.debug("StabilityGuardian shutdown probe skipped: %s", exc)
                lag_ms = max(0.0, (time.monotonic() - expected_wakeup) * 1000.0)
                self._loop_lag_samples.append((time.time(), lag_ms))
                report = await self.run_checks()
                self._report_history.append(report)
                await asyncio.to_thread(self._persist_report, report)

                unhealthy = [c for c in report.checks if not c.healthy]
                failing = frozenset(c.name for c in unhealthy)
                started = failing - self._failing_checks
                for name in sorted(self._failing_checks - failing):
                    logger.info("StabilityGuardian: %s is healthy again.", name)
                self._failing_checks = failing
                if unhealthy:
                    summary = "; ".join(f"{c.name}:{c.message}" for c in unhealthy[:3])
                    if not started:
                        # The same checks failing on every pass: a standing
                        # condition, warned when each one started. Until 30
                        # September this warned every interval, 29 times in one
                        # hour of the 29th for one slow tick rate.
                        logger.debug("StabilityGuardian: still degraded. %s", summary)
                        continue
                    logger.warning(
                        "StabilityGuardian: DEGRADED — %d issue(s) detected. %s",
                        len(unhealthy),
                        summary,
                    )
                    try:
                        from core.health.degraded_events import record_degraded_event

                        record_degraded_event(
                            "stability_guardian",
                            "degraded_report",
                            detail=summary,
                            severity="warning",
                            classification="background_degraded",
                            context={"issue_count": len(unhealthy)},
                        )
                    except (ImportError, AttributeError, RuntimeError) as record_exc:
                        _record_guardian_degradation(record_exc)
                        logger.debug("StabilityGuardian degraded event emit failed: %s", record_exc)
            except asyncio.CancelledError:
                break
            except (ImportError, AttributeError, RuntimeError) as e:
                _record_guardian_degradation(e)
                logger.error("StabilityGuardian loop error: %s", e)

    async def run_checks(self) -> SystemHealthReport:
        """Run all health checks and return a full report."""
        observation_started = time.monotonic()
        try:
            memory, compute = await run_blocking_io(copy_context().run, _observe_host_load, label="guardian host load")
        except (ImportError, OSError, RuntimeError, AttributeError, TypeError, ValueError) as exc:
            _record_guardian_degradation(exc, action="left resource readings unavailable")
            memory, compute = None, None
        checks = [self._check_memory(memory)]

        # Run all checks, catching exceptions so one failure doesn't block others
        check_fns = [
            self._check_asyncio_tasks,
            self._check_lock_watchdog,
            self._check_tick_rate,
            self._check_state_integrity,
            self._check_state_repository_pressure,
            self._check_llm_circuit,
            self._check_db_connections,
            self._check_backup_maintenance,
            self._check_runtime_hygiene,
            self._check_background_tasks,
        ]
        extra_checks = list(self._extra_checks)
        for fn in check_fns + extra_checks:
            check_name = getattr(fn, "__name__", "unknown")
            try:
                result = await fn() if inspect.iscoroutinefunction(fn) else fn()
                if isinstance(result, HealthCheckResult):
                    checks.append(result)
            except (RuntimeError, AttributeError, TypeError, ValueError) as e:
                _record_guardian_degradation(
                    e,
                    severity="warning",
                    action="marked failed health check unhealthy and continued remaining checks",
                    extra={"check": check_name},
                )
                checks.append(HealthCheckResult(
                    name    = check_name,
                    healthy = False,
                    message = f"Check raised exception: {e}",
                    severity = "error",
                    action_taken = "continued remaining stability checks",
                ))

        # System metrics
        mem_pct = memory.percent if memory is not None and memory.available else None
        cpu_pct = compute.cpu_percent if compute is not None and compute.cpu_percent_readable else None
        task_count = len(asyncio.all_tasks())

        # Tick stats
        now = time.time()
        recent_samples = self._recent_tick_samples(now)
        recent_ticks = [
            float(sample.get("duration_ms", 0.0) or 0.0)
            for sample in recent_samples
            if float(sample.get("duration_ms", 0.0) or 0.0) > 0.0
        ]
        if recent_ticks and recent_samples:
            oldest_timestamp = min(float(sample.get("timestamp", now) or now) for sample in recent_samples)
            tick_rate = len(recent_ticks) / max(1.0, now - oldest_timestamp)
            mean_tick = sum(recent_ticks) / len(recent_ticks)
        else:
            tick_rate = 0.0
            mean_tick = 0.0

        overall = all(c.healthy or c.severity in ("info",) for c in checks)

        return SystemHealthReport(
            timestamp      = time.time(),
            overall_healthy = overall,
            checks         = checks,
            memory_pct     = mem_pct,
            cpu_pct        = cpu_pct,
            task_count     = task_count,
            tick_rate_hz   = tick_rate,
            mean_tick_ms   = mean_tick,
            observed_monotonic = observation_started,
        )

    # ── Individual checks ─────────────────────────────────────────────────────

    def _dump_thread_stacks(self, label: str) -> bool:
        if not self._repair_allowed("stability_guardian_thread_dump", self.EVENT_LOOP_LAG_DUMP_COOLDOWN_S):
            return False
        # Snapshot live task names cheaply on the loop, then offload the
        # heavy stack-formatting (sys._current_frames + traceback.format_stack
        # for every thread) to a worker thread. The previous implementation
        # ran entirely on the event loop and was itself a frequent source
        # of the 0.5–2.5s lag spikes it was meant to diagnose.
        loop = None
        try:
            loop = asyncio.get_running_loop()
            live_tasks = sorted(
                t.get_name() for t in list(asyncio.all_tasks(loop)) if not t.done()
            )
        except (RuntimeError, AttributeError, TypeError, ValueError):
            live_tasks = []
        if loop is not None:
            try:
                loop.run_in_executor(None, self._dump_thread_stacks_blocking, label, live_tasks)
            except (RuntimeError, AttributeError, TypeError, ValueError) as exc:
                _record_guardian_degradation(exc)
                logger.debug("StabilityGuardian thread dump dispatch failed: %s", exc)
                return False
        else:
            self._dump_thread_stacks_blocking(label, live_tasks)
        return True

    @staticmethod
    def _dump_thread_stacks_blocking(label: str, live_tasks: list[str]) -> None:
        try:
            import traceback

            idle_markers = (
                "threading.py\", line 355, in wait",
                "waiter.acquire()",
                "concurrent/futures/thread.py\", line 90, in _worker",
                "work_queue.get(block=True)",
                "multiprocessing/queues.py\", line 251, in _feed",
                "queue.py\", line",
                "selectors.py\", line",
            )
            thread_map = {thread.ident: thread for thread in threading.enumerate() if thread.ident is not None}
            main_ident = threading.main_thread().ident
            main_block: str | None = None
            blocks: list[str] = []
            frame_items = list(sys._current_frames().items())
            for thread_id, frame in frame_items:
                stack = "".join(traceback.format_stack(frame))
                if thread_id != main_ident and any(marker in stack for marker in idle_markers):
                    continue
                thread = thread_map.get(thread_id)
                thread_name = thread.name if thread else f"thread-{thread_id}"
                block = f"[{thread_name} #{thread_id}]\n{stack.strip()}"
                if thread_id == main_ident:
                    main_block = block
                else:
                    blocks.append(block)

            if main_block is None and not blocks:
                frame = sys._current_frames().get(main_ident)
                if frame is not None:
                    main_block = f"[main-thread #{main_ident}]\n{''.join(traceback.format_stack(frame)).strip()}"

            task_block = ""
            if live_tasks:
                task_block = "\n[asyncio tasks]\n" + "\n".join(f"- {name}" for name in live_tasks[:25])

            ordered_blocks: list[str] = []
            if main_block:
                ordered_blocks.append(main_block)
            ordered_blocks.extend(sorted(blocks, key=len, reverse=True)[:6])
            dump = "\n\n".join(ordered_blocks)
            logger.error("[StabilityGuardian] %s. THREAD DUMP:%s\n%s", label, task_block, dump[:6000])
        except (ImportError, AttributeError, RuntimeError) as exc:
            _record_guardian_degradation(exc)
            logger.debug("StabilityGuardian thread dump failed: %s", exc)

    # ── Public API ────────────────────────────────────────────────────────────

    def _current_health_report(self) -> SystemHealthReport | None:
        if not self._running or self._task is None or self._task.done() or not self._report_history:
            return None
        report = self._report_history[-1]
        age = time.monotonic() - report.observed_monotonic
        return report if 0.0 <= age <= 2 * self.CHECK_INTERVAL_S else None

    def get_latest_report(self) -> dict | None:
        report = self._current_health_report()
        return {**report.to_dict(), "observed_monotonic": report.observed_monotonic} if report is not None else None

    def get_health_summary(self) -> dict:
        """Give callers the same freshness verdict as the runtime health route."""
        r = self._current_health_report()
        if r is None:
            has_history = bool(self._report_history)
            message = ("StabilityGuardian's last report is no longer current." if has_history
                       else "StabilityGuardian has not produced a health report yet.")
            return {
                "status": "unknown" if has_history else "initializing",
                "healthy": None,
                "required_probe_missing": True,
                "checks": {},
                "active_issues": [{
                    "name": "stability_report",
                    "message": message,
                    "severity": "warning",
                    "action_taken": "withhold healthy status until probes run",
                }],
                "message": message,
            }
        active_issues = [
            {
                "name": c.name,
                "message": c.message,
                "severity": c.severity,
                "action_taken": c.action_taken,
            }
            for c in r.checks
            if not c.healthy
        ]
        return {
            "status":     "healthy" if r.overall_healthy else "degraded",
            "healthy":    r.overall_healthy,
            "memory_pct": r.memory_pct,
            "tick_rate":  r.tick_rate_hz,
            "mean_tick":  r.mean_tick_ms,
            "checks":     {c.name: c.healthy for c in r.checks},
            "active_issues": active_issues,
            "timestamp":  r.timestamp,
        }

    _HEALTH_LOG_MAX_BYTES = 10 * 1024 * 1024  # 10MB
    _HEALTH_LOG_BACKUP_COUNT = 3

    def _persist_report(self, report: SystemHealthReport) -> None:
        try:
            from core.governance_context import local_internal_governed_scope
            with local_internal_governed_scope("resilience.stability_guardian.health_report", domain="file_write"):
                get_file_write_gateway().append_text(
                    self._log_path,
                    json.dumps(report.to_dict()) + "\n",
                    source="resilience.stability_guardian.health_report",
                )
            # Rotate if too large
            try:
                if self._log_path.stat().st_size > self._HEALTH_LOG_MAX_BYTES:
                    self._rotate_health_log()
            except OSError as _exc:
                logger.debug("Suppressed OSError: %s", _exc)
        except (json.JSONDecodeError, TypeError, ValueError) as _e:
            _record_guardian_degradation(_e)
            logger.debug('Ignored Exception in stability_guardian.py: %s', _e)

    def _rotate_health_log(self) -> None:
        """Rotate health_log.jsonl to prevent unbounded growth on long-running systems."""
        try:
            for i in range(self._HEALTH_LOG_BACKUP_COUNT, 0, -1):
                src = self._log_path.with_suffix(f".jsonl.{i}") if i > 0 else self._log_path
                dst = self._log_path.with_suffix(f".jsonl.{i + 1}")
                if i == self._HEALTH_LOG_BACKUP_COUNT:
                    # Delete oldest backup
                    dst = self._log_path.with_suffix(f".jsonl.{i}")
                    if dst.exists():
                        dst.unlink()
                    continue
                src = self._log_path.with_suffix(f".jsonl.{i}")
                dst = self._log_path.with_suffix(f".jsonl.{i + 1}")
                if src.exists():
                    src.rename(dst)
            # Rotate current file to .1
            backup_1 = self._log_path.with_suffix(".jsonl.1")
            if self._log_path.exists():
                self._log_path.rename(backup_1)
            logger.info("[StabilityGuardian] Rotated health_log.jsonl (exceeded %dMB).",
                        self._HEALTH_LOG_MAX_BYTES // (1024 * 1024))
        except (RuntimeError, AttributeError, TypeError, ValueError) as e:
            _record_guardian_degradation(e)
            logger.debug("Health log rotation failed: %s", e)
