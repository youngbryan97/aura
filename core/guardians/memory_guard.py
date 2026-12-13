"""Protect the foreground from measured host memory pressure."""

from __future__ import annotations

import asyncio
import gc
import logging

from core.runtime.errors import record_degradation
from core.runtime.service_registry import get_runtime_service
from core.utils.concurrency import cancel_and_join
from core.utils.memory_monitor import (
    MEMORY_PRESSURE_CRITICAL,
    MEMORY_PRESSURE_NORMAL,
    MEMORY_PRESSURE_WARN,
    MemoryPressureSnapshot,
    get_memory_pressure_snapshot,
)
from core.utils.standing_condition import StandingCondition
from core.utils.task_tracker import get_task_tracker

logger = logging.getLogger("Aura.MemoryGuard")


class MemoryGuard:
    """Throttle competing work while the host is short on memory."""

    def __init__(self, threshold_percent: float | None = None):
        self.threshold_percent = threshold_percent
        self._task: asyncio.Task | None = None
        self._running = False
        self._pressure = StandingCondition(logger, ended="Host memory pressure recovered.", step=3.0)
        self._last_sample: MemoryPressureSnapshot | None = None
        self._critical = False
        self._pass_error: str | None = None
        self.consecutive_strikes = 0

    async def start(self):
        if self._task and not self._task.done():
            return
        self._running = True
        self._task = get_task_tracker().create_task(self._watch_loop(), name="MemoryGuard")
        logger.info("MemoryGuard active.")

    async def stop(self):
        self._running = False
        task, self._task = self._task, None
        if task and not task.done():
            await cancel_and_join(task, owner="core.guardians.memory_guard", timeout=2.0)
        logger.info("MemoryGuard disengaged.")

    def get_status(self) -> dict[str, object]:
        sample = self._last_sample
        observed = sample is not None and sample.observation_available
        running = self._running and self._task is not None and not self._task.done()
        if not running:
            status = "stopped"
        elif self._pass_error is not None:
            status = "degraded"
        else:
            status = "ready" if observed else "unknown"
        return {
            "status": status,
            "pressure_observed": observed,
            "pass_error": self._pass_error,
            "high_pressure": self._pressure.active,
            "critical_pressure": self._critical,
            "sample": sample.to_dict() if sample is not None else None,
        }

    async def _apply_sample(self, sample: MemoryPressureSnapshot) -> None:
        self._last_sample = sample
        if not sample.observation_available:
            return
        # Kernel pressure measures contention directly. Allocation floors are
        # binding even when the kernel is comfortable with today's workload.
        # The process-tree budget has its own resident-memory watchdog.
        enter = self.threshold_percent if self.threshold_percent is not None else sample.high_pct
        leave = min(sample.warning_pct, enter)
        pressure_pct = sample.pressure_pct
        kernel = sample.kernel_pressure_level
        headroom_low = sample.available_gb < sample.min_available_gb
        percentile_applies = kernel != MEMORY_PRESSURE_NORMAL
        critical = (
            headroom_low or kernel == MEMORY_PRESSURE_CRITICAL
            or (percentile_applies and pressure_pct >= sample.critical_pct)
        )
        active = (
            critical or kernel == MEMORY_PRESSURE_WARN
            or (percentile_applies and pressure_pct >= (leave if self._pressure.active else enter))
        )
        started = active and not self._pressure.active
        escalated = critical and not self._critical
        self.consecutive_strikes = self.consecutive_strikes + 1 if active else 0
        self._critical = critical
        self._pressure.report(
            active, "Host memory pressure at %.1f%% with %.2f GB available (kernel %s).",
            pressure_pct, sample.available_gb, kernel, level=pressure_pct,
        )

        router = get_runtime_service("llm_router", default=None)
        if router is not None and getattr(router, "high_pressure_mode", active) != active:
            router.high_pressure_mode = active

        if started or escalated:
            await asyncio.to_thread(gc.collect, generation=0 if critical else 1)
        if active:
            optimizer = get_runtime_service("self_optimizer", default=None)
            if optimizer is not None and getattr(optimizer, "_is_optimizing", False):
                abort = getattr(optimizer, "abort", None)
                if callable(abort):
                    abort()
        if critical:
            gate = get_runtime_service("inference_gate", default=None)
            shed = getattr(gate, "_shed_background_workers_for_memory_pressure", None)
            if callable(shed):
                await shed(reason="host_memory_guard")

    async def _watch_loop(self):
        while self._running:
            try:
                sample = await asyncio.to_thread(get_memory_pressure_snapshot)
                await self._apply_sample(sample)
                self._pass_error = None
            except (ImportError, AttributeError, RuntimeError, OSError, TypeError, ValueError) as exc:
                self._pass_error = f"{type(exc).__name__}: {exc}"
                record_degradation("memory_guard", exc)
                logger.error("MemoryGuard could not complete a pressure pass: %s", exc)
            await asyncio.sleep(5 if self._pressure.active else 15)
