import asyncio
import logging
import random
import time
from collections.abc import Awaitable, Callable

from core.container import ServiceContainer
from core.event_bus import EventPriority, get_event_bus
from core.runtime.errors import record_degradation
from core.runtime.task_ownership import create_tracked_task
from core.state.aura_state import AuraState, CognitiveMode
from core.utils.concurrency import cancel_and_join

logger = logging.getLogger("Aura.WillEngine")

class WillEngine:
    """Evolve legacy energy and expose measured reserves to the substrate."""

    def __init__(self, tick_interval: float = 60.0):
        self._bus = get_event_bus()
        self._is_active = False
        self._tick_task: asyncio.Task[None] | None = None
        self._tick_interval = tick_interval
        self._last_cycle = time.monotonic()
        self._evolution_registry: dict[
            str,
            Callable[[AuraState, float], Awaitable[None]],
        ] = {}
        
    def register_evolution_handler(
        self,
        name: str,
        handler: Callable[[AuraState, float], Awaitable[None]],
    ) -> None:
        """Register a subsystem handler for autonomous evolution."""
        self._evolution_registry[name] = handler
        logger.debug("[WILL] Registered evolution handler: %s", name)

    async def initialize(self) -> None:
        """Start the metabolic loop (if not managed by scheduler)."""
        if self._is_active:
            return
            
        self._is_active = True
        # Note: If the scheduler in main.py takes over, we might not need this task.
        # But for robustness, we keep it as a fallback or if not registered with scheduler.
        self._tick_task = create_tracked_task(
            self._metabolic_loop(),
            name="aura.will_engine",
        )
        logger.info("[WILL] Metabolic Loop active (interval=%.1fs).", self._tick_interval)
        
    async def shutdown(self) -> None:
        """Cleanly terminate the loop."""
        self._is_active = False
        if self._tick_task:
            await cancel_and_join(self._tick_task, owner="core.self.will_engine")
        logger.info("[WILL] Metabolic Loop offline.")
            
    async def _metabolic_loop(self) -> None:
        """Periodic update of metabolic drives and reflex triggers."""
        while self._is_active:
            try:
                await asyncio.sleep(self._tick_interval)
                await self.process_cycle()
            except asyncio.CancelledError:
                break
            except (RuntimeError, AttributeError, TypeError, ValueError) as e:
                record_degradation('will_engine', e)
                logger.error("[WILL] Error in metabolic loop: %s", e)
                await asyncio.sleep(5.0)

    async def process_cycle(self) -> None:
        """Standard scheduler entry point for metabolic evolution."""
        try:
            repo = ServiceContainer.get("state_repository")
            if not repo:
                return
            
            # Fetch memory truth
            state: AuraState = await repo.get_state()
            if not state:
                return

            # The phase's accounting clock can advance between both scheduler
            # callers. This cursor is owned by the metabolic loop alone.
            now = time.monotonic()
            elapsed = now - self._last_cycle
            if elapsed < self._tick_interval:
                return
            self._last_cycle = now

            motivation = state.motivation
            old_energy = motivation.budgets.get("energy", {}).get("level", 100.0) / 100.0
            curiosity = motivation.budgets.get("curiosity", {}).get("level", 50.0) / 100.0
            tau = 12.5

            # Tier 4 Hardening: Temporal Dilation (Biological Time vs Wall Time)
            # Dilate biological time based on flow state (arousal + curiosity)
            try:
                ls = ServiceContainer.get("liquid_substrate")
                arousal = float((ls.x[ls.idx_arousal] + 1.0) / 2.0) if hasattr(ls, 'x') else 0.5
            except (ImportError, AttributeError, RuntimeError):
                arousal = 0.5
                
            flow_state = curiosity * arousal
            temporal_gain = 1.0 + (flow_state * 2.0)
            dt = min(elapsed, 2.0) * temporal_gain

            # Curiosity informs energy, while the motivation phase owns its reserve.
            dw = (curiosity + 0.7 - 0.8 * old_energy) / tau
            new_energy = max(0.1, min(1.0, old_energy + dw * dt + random.gauss(0, 0.005)))
            energy_params = motivation.budgets.setdefault("energy", {})
            energy_params["level"] = new_energy * 100.0


            # 2. Reflex Responses
            await self._check_reflex_drives(state)
            
            # 3. Scoped Evolution Handlers
            for name, handler in self._evolution_registry.items():
                try:
                    await handler(state, elapsed)
                except (RuntimeError, AttributeError, TypeError, ValueError) as eval_err:
                    record_degradation('will_engine', eval_err)
                    logger.warning("[WILL] Evolution handler '%s' failed: %s", name, eval_err)

            # 4. Cellular Patch Submission (Unification Ph4)
            from core.state.cellular_substrate import get_cellular_substrate
            substrate = get_cellular_substrate()
            if substrate:
                # Submit only the deltas to avoid version lock contention
                substrate.submit_patch({
                    "motivation": {
                        "budgets": {"energy": dict(energy_params)},
                    }
                })
                logger.debug("[WILL] Submitted metabolic patch to cellular substrate.")
            else:
                # Fallback to direct commit if substrate not ready
                await repo.commit(state, cause="metabolic_evolution_fallback")

            # 5. Neural Substrate Coupling (Ph 3 Convergence)
            # This is where 'Metabolism' becomes 'Affect'.
            try:
                ls = ServiceContainer.get("liquid_substrate")
                if ls:
                    with ls.sync_lock:
                        # Drive motivation into neural activations with a gentle 20% alpha blend
                        energy_val = motivation.budgets.get("energy", {}).get("level", 100.0) / 100.0
                        curiosity_val = motivation.budgets.get("curiosity", {}).get("level", 50.0) / 100.0
                        
                        ls.x[ls.idx_energy] = (0.8 * ls.x[ls.idx_energy]) + (0.2 * energy_val)
                        ls.x[ls.idx_curiosity] = (0.8 * ls.x[ls.idx_curiosity]) + (0.2 * curiosity_val)
                        marker = getattr(ls, "mark_state_mutated_locked", None)
                        if callable(marker):
                            marker("will_engine.metabolic_coupling")
                        logger.debug("[WILL] Synced metabolic state to LiquidSubstrate.")
            except (ImportError, AttributeError, RuntimeError) as sub_err:
                record_degradation('will_engine', sub_err)
                logger.debug("[WILL] Substrate coupling failed: %s", sub_err)
            
        except (ImportError, AttributeError, RuntimeError) as e:
            record_degradation('will_engine', e)
            logger.error("[WILL] Failed to process metabolic cycle: %s", e)


    async def _check_reflex_drives(self, state: AuraState) -> bool:
        """Trigger autonomous behaviors based on drive pressure thresholds."""
        energy = state.motivation.budgets.get("energy", {}).get("level", 100.0)
        
        changes = False
        
        # --- ENERGY DRIVE ---
        if energy < 15.0 and state.cognition.current_mode != CognitiveMode.REACTIVE:
            logger.warning("[WILL] Energy CRITICAL (%.1f%%). Forcing REACTIVE mode to conserve cycles.", energy)
            state.cognition.current_mode = CognitiveMode.REACTIVE
            await self._bus.publish("system/will/drive_alert", {
                "drive": "energy", 
                "level": energy, 
                "action": "mode_throttle",
                "reason": "critical_low"
            }, priority=EventPriority.CRITICAL)
            changes = True
            
        # --- GROWTH DRIVE ---
        growth = state.motivation.budgets.get("growth", {}).get("level", 50.0)
        if growth > 90.0:
            # High growth potential -> Propose self-modification or learning cycle
            await self._bus.publish("system/will/growth_opportunity", {
                "level": growth
            }, priority=EventPriority.BACKGROUND)

        return changes

    def get_drive_status(self, state: AuraState) -> dict[str, float]:
        """Utility for UI/Expositor to show current 'organism health'."""
        return {k: v["level"] for k, v in state.motivation.budgets.items()}
