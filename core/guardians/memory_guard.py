import asyncio
import logging
from typing import Optional

from core.runtime.errors import record_degradation
from core.runtime.service_registry import get_runtime_service
from core.utils.concurrency import cancel_and_join
from core.utils.standing_condition import StandingCondition
from core.utils.task_tracker import get_task_tracker

logger = logging.getLogger("Aura.MemoryGuard")

class MemoryGuard:
    """
    Zenith Resource Guardian: Monitors system RAM usage and prevents OOM.
    Specifically tuned for 64GB Apple M5 Pro.
    """
    def __init__(self, threshold_percent: float = 82.0):
        self.threshold_percent = threshold_percent
        self._task: Optional[asyncio.Task] = None
        self._running = False
        self.consecutive_strikes = 0

    async def start(self):
        if self._running or self._task:
            return
        self._running = True
        self._task = get_task_tracker().create_task(self._watch_loop())
        logger.info("MemoryGuard active (Threshold: %s%%)", self.threshold_percent)

    async def stop(self):
        self._running = False
        task = self._task
        if task and not task.done():
            self._task = None
            await cancel_and_join(
                task, owner="core.guardians.memory_guard", timeout=2.0
            )
        logger.info("MemoryGuard disengaged.")

    async def _watch_loop(self):
        import gc

        from core.utils.memory_monitor import AppleSiliconMemoryMonitor

        monitor = AppleSiliconMemoryMonitor()
        base_threshold = self.threshold_percent
        adaptive_threshold = base_threshold
        self.consecutive_strikes = 0
        # The first strike and every three points of climb are warnings; the
        # strikes between are debug. The cool-down below says when it ends.
        critical = StandingCondition(logger, ended=None, step=3.0)

        while self._running:
            try:
                pressure = await asyncio.to_thread(monitor._get_pressure_sysctl)
                if pressure is None:
                    await asyncio.sleep(5 if self.consecutive_strikes else 15)
                    continue
                # Check if we are above the ADAPTIVE threshold
                if pressure > adaptive_threshold:
                    self.consecutive_strikes = self.consecutive_strikes + 1
                    critical.report(
                        True,
                        "RAM CRITICAL (%s%%) - Strike %s. Defensive Mode Active.",
                        pressure,
                        self.consecutive_strikes,
                        level=float(pressure),
                    )
                    
                    # 1. Emergency Garbage Collection
                    # GUARD: Focus Area 3 - Building the reference graph for gen-2 GC can cause MemoryError
                    # If we are above 96%, building the graph might be the final blow. Skip deep GC.
                    # v2026 FIX: Reduced to generation=1 to prevent loop stalls during boot
                    if pressure < 94:
                        await asyncio.to_thread(gc.collect, generation=1)
                    else:
                        logger.warning("RAM > 94%: Using minimal GC to avoid stall.")
                        await asyncio.to_thread(gc.collect, generation=0)
                    
                    # 2. Adaptive Throttling: Slightly lower threshold, but don't create a death spiral
                    # v2026 FIX: Increased min adaptive threshold to 85.0 (was 80.0)
                    adaptive_threshold = max(85.0, adaptive_threshold - 0.2)
                    
                    # 3. Component Cache Purging
                    if pressure > 95:
                        try:
                            router = get_runtime_service("llm_router", default=None)
                            gate = get_runtime_service("inference_gate", default=None)
                            foreground_busy = False
                            if gate:
                                try:
                                    foreground_busy = bool(
                                        (hasattr(gate, "_foreground_user_turn_active") and gate._foreground_user_turn_active())
                                        or (hasattr(gate, "_foreground_owner_active") and gate._foreground_owner_active())
                                    )
                                except (RuntimeError, AttributeError, TypeError) as exc:
                                    logger.debug(
                                        "the inference gate would not say whether a person is waiting (%s: %s)",
                                        type(exc).__name__,
                                        exc,
                                    )
                                    foreground_busy = False
                            if foreground_busy:
                                logger.warning(
                                    "MemoryGuard: Skipping router cache purge during active foreground inference (%s%%)",
                                    pressure,
                                )
                            elif router and hasattr(router, "clear_cache"):
                                logger.info("MemoryGuard: Clearing LLM Router cache")
                                router.clear_cache()
                        except (ImportError, AttributeError, RuntimeError) as e:
                            record_degradation('memory_guard', e)
                            logger.error("MemoryGuard: Cache purge failed: %s", e)
                    
                    # 4. LoRA Abort
                    optimizer = get_runtime_service("self_optimizer", default=None)
                    if optimizer and getattr(optimizer, "_is_optimizing", False):
                        logger.critical("MemoryGuard: Aborting LoRA training to prevent system OOM")
                        if hasattr(optimizer, "abort"):
                            optimizer.abort()
                    
                    # 5. Task Throttling (Phase 31: Advanced Throttling)
                    try:
                        router = get_runtime_service("llm_router", default=None)
                        if router and not getattr(router, "high_pressure_mode", False):
                            logger.warning("MemoryGuard: Triggering HIGH PRESSURE mode in LLM Router (%s%%)", pressure)
                            router.high_pressure_mode = True
                    except (ImportError, AttributeError, RuntimeError) as e:
                        record_degradation('memory_guard', e)
                        logger.error("MemoryGuard: Setting high pressure mode failed: %s", e)

                    if pressure > max(adaptive_threshold + 1.5, 84.0):
                        try:
                            gate = get_runtime_service("inference_gate", default=None)
                            if gate and hasattr(gate, "_shed_background_workers_for_memory_pressure"):
                                logger.warning("MemoryGuard: Shedding background MLX workers to protect Cortex (%s%%)", pressure)
                                await gate._shed_background_workers_for_memory_pressure()
                        except (ImportError, AttributeError, RuntimeError) as e:
                            record_degradation('memory_guard', e)
                            logger.error("MemoryGuard: Background MLX shed failed: %s", e)

                else:
                    critical.report(False, "")
                    # Cooling down
                    if self.consecutive_strikes > 0:
                        try:
                            router = get_runtime_service("llm_router", default=None)
                            if router and getattr(router, "high_pressure_mode", False):
                                logger.info("MemoryGuard: System stabilized. Disabling HIGH PRESSURE mode.")
                                router.high_pressure_mode = False
                        except (ImportError, AttributeError, RuntimeError):
                            logger.debug("MemoryGuard: Manual gc.collect() failed.")
                        
                        self.consecutive_strikes = 0
                        logger.info("RAM Stabilized. Cooling down adaptive threshold.")
                    
                    # Slowly restore base threshold
                    if adaptive_threshold < base_threshold:
                        adaptive_threshold = min(base_threshold, adaptive_threshold + 0.1)
                
                # Dynamic sleep: Check more frequently when under pressure
                # v2026 FIX: Increased check interval to reduce overhead
                sleep_time = 5 if self.consecutive_strikes > 0 else 15
                await asyncio.sleep(sleep_time)

            except (ImportError, AttributeError, RuntimeError) as e:
                record_degradation('memory_guard', e)
                # Focus Area 3 - Catch Exception (not BaseException) to allow CancelledError
                # to propagate and shut down the task cleanly.
                if not self._running:
                    break
                logger.critical("MemoryGuard SEIZURE: %s. Attempting auto-restart in 10s...", type(e).__name__)
                await asyncio.sleep(10)
                # Loop continues
