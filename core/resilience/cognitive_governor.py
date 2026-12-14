from core.governance_context import stay_governed_for
from core.runtime.errors import describe_error, record_degradation
from core.runtime.still_getting_somewhere import (
    a_place_to_report_it,
    when_it_last_got_somewhere,
)
from core.utils.task_tracker import get_task_tracker
import asyncio
import logging
import time
from typing import Callable, Any

logger = logging.getLogger(__name__)

class CognitiveGovernor:
    """Ensures Aura's core loops remain stable during API outages or cognitive overload."""
    
    def __init__(self, max_concurrent_tasks: int = 5, base_backoff: float = 1.0):
        self.semaphore = asyncio.Semaphore(max_concurrent_tasks)
        self.base_backoff = base_backoff
        self.circuit_state = "CLOSED"
        self._recovery_at = 0.0
        self.error_count = 0
        self.max_errors = 3
        
    async def execute_safely(
        self,
        task_name: str,
        coroutine: Callable,
        *args,
        timeout_seconds: float = 30.0,
        **kwargs,
    ) -> Any:
        """Wraps critical cognitive tasks in a protective execution layer."""
        if self.circuit_state == "OPEN":
            return self._deferred()

        async with self.semaphore:
            if self.circuit_state == "OPEN":
                return self._deferred()
            budget = float(timeout_seconds or 30.0)
            # Work that is still getting somewhere is not work that is stuck.
            #
            # LIVE 2026-09-20: a game she had been asked to play until the
            # 2048 tile was killed an hour in — "Task computer_use timed
            # out" — while it was landing a move every two seconds and had
            # climbed 32, 64, 128, 256. The deadline answers "has this taken
            # too long"; what matters about long work is whether it has
            # stopped. Work that says it moved within the last budget gets
            # another one; work that says nothing is cancelled, as before.
            # Work that never reports is unchanged: its first budget is its
            # only one.
            slot = a_place_to_report_it()
            running = asyncio.ensure_future(coroutine(*args, **kwargs))
            try:
                while True:
                    # What it is allowed lasts past when it is asked whether it is still moving, or it would have run
                    # out by the time it was given as long again. LIVE 29 November 2026 at 05:30:57 a game was given
                    # longer, and its next click, in that second, was refused as made outside a governed scope.
                    stay_governed_for(2 * budget)
                    try:
                        result = await asyncio.wait_for(
                            asyncio.shield(running), timeout=budget
                        )
                    except asyncio.TimeoutError:
                        since = when_it_last_got_somewhere(slot)
                        if since <= budget:
                            logger.info(
                                "Task %s has run past %.0fs and is still getting "
                                "somewhere (%s %.0fs ago); giving it as long again.",
                                task_name, budget, slot.get("note") or "it moved", since,
                            )
                            continue
                        running.cancel()
                        await asyncio.gather(running, return_exceptions=True)
                        raise
                    self._record_success()
                    return result

            except asyncio.TimeoutError:
                # A bound that held, not a defect: the work is cancelled, the
                # caller is told, and the circuit counts it. Said at ERROR, her
                # terminal monitor read it as code to repair: on the third day
                # run (6 November 2026) one email read that met its 45 s bound
                # at 03:15:10 (the next, two seconds later, took 2 s) became a
                # silent self-modification turn, the turn whose origin stuck.
                logger.warning("Task %s timed out after its %.0fs bound.", task_name, budget)
                record_degradation(
                    "cognitive_governor",
                    TimeoutError(f"{task_name} exceeded its {budget:.0f}s bound"),
                    severity="warning",
                    action="cancelled the task and returned a timeout to its caller",
                    classification="background_degraded",
                )
                await self._record_failure()
                return {"ok": False, "status": "timeout", "error": "Operation took too long"}
                
            except asyncio.CancelledError:
                # The shield lets a progress check time out without ending
                # the work. A caller's stop still owns the child, whose
                # teardown must run before the caller can report it stopped.
                if not running.done():
                    running.cancel()
                    await asyncio.gather(running, return_exceptions=True)
                raise
            except (RuntimeError, TimeoutError, AttributeError) as e:
                record_degradation('cognitive_governor', e)
                # describe_error, not str(e): a bare RuntimeError() renders as
                # nothing, and an empty cause is the same as no report at all.
                logger.error("Task %s failed: %s", task_name, describe_error(e))
                await self._record_failure()
                return {"status": "failed", "error": describe_error(e)}

    def _deferred(self) -> dict[str, Any]:
        result = {"ok": False, "deferred": True, "status": "deferred", "reason": "circuit_open"}
        if (remaining := self._recovery_at - time.monotonic()) > 0:
            result["retry_after_s"] = remaining
        return result

    async def _record_failure(self):
        self.error_count += 1
        if self.error_count >= self.max_errors and self.circuit_state != "OPEN":
            self.circuit_state = "OPEN"
            cooldown = min(self.base_backoff * 2 ** min(self.error_count, 60), 60.0)
            self._recovery_at = time.monotonic() + cooldown
            logger.critical("Cognitive Governor tripped! Entering cool-down phase.")
            # Trigger Aura's background reflection or sleep cycle here instead of crashing
            get_task_tracker().create_task(self._cooldown_recovery(cooldown))

    def _record_success(self):
        self.error_count = max(0, self.error_count - 1)
        if self.circuit_state == "HALF_OPEN":
            self.circuit_state = "CLOSED"

    async def _cooldown_recovery(self, cooldown: float):
        """Asynchronously manages the recovery state without blocking the main loop."""
        await asyncio.sleep(cooldown)
        self._recovery_at = 0.0
        self.circuit_state = "HALF_OPEN"
        logger.info("Cognitive Governor attempting recovery (HALF_OPEN).")
