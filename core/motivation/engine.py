
"""core/motivation/engine.py — her resource budgets, kept and ticked.

Until 8 December 2026 this engine also made intentions of its own every minute: a sentence written here for each kind of
need ("Quietly consolidating memory and monitoring system stability.", "Initiating contact to resolve social entropy.",
six growth themes in turn), a subject drawn at random from a list written here, and one minute in twenty a "curiosity
spike". Each went to her output as a goal of hers: 98 from 25 November to 8 December, 49 of them the consolidating
sentence, and 10 curiosity spikes. What she does with a free moment is chosen by her own time
(core/agency/her_own_time.py), on her record of what such acts came to, and her interests are what she wants
(core/conation/what_she_wants.py).
"""
import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from core.container import ServiceContainer
from core.motivation.constants import MOTIVATION_BUDGET_DEFAULTS
from core.runtime.errors import record_degradation
from core.runtime.service_access import resolve_orchestrator
from core.utils.task_tracker import task_tracker

logger = logging.getLogger("Aura.Motivation")


@dataclass
class ResourceBudget:
    name: str
    capacity: float
    level: float
    decay_rate_per_sec: float  # Positive means it goes DOWN per sec
    last_tick: float = field(default_factory=lambda: time.time())

    def tick(self):
        now = time.time()
        dt = now - self.last_tick
        # Limit dt to avoid massive jumps
        if dt > 300: dt = 300
        
        # level = current - (decay * dt)
        self.level = max(0.0, min(self.capacity, self.level - (self.decay_rate_per_sec * dt)))
        self.last_tick = now

class MotivationEngine:
    """Consolidated source of Aura's autonomous will and resource management."""
    name = "motivation_engine"

    def __init__(self, orchestrator=None):
        # 1. Resource Budgets (The "Body")
        self.budgets: Dict[str, ResourceBudget] = {
            name: ResourceBudget(
                name,
                float(values["capacity"]),
                float(values["level"]),
                float(values["decay"]),
            )
            for name, values in MOTIVATION_BUDGET_DEFAULTS.items()
        }
        
        # 2. State
        self.running = False
        self._task: Optional[asyncio.Task] = None
        self._lock = asyncio.Lock()
        
        # 3. Targets
        self.orchestrator = orchestrator
        self.affect = None
        self.cognitive = None
        
    @property
    def latent_interests(self) -> List[str]:
        """The subjects she is drawn to, most wanted first (core/conation/what_she_wants.py, her_interests)."""
        from core.conation.what_she_wants import her_interests

        return her_interests()

    async def start(self):
        """Starts the autonomous will loop."""
        if self.running: return
        
        self.orchestrator = resolve_orchestrator()
        self.affect = ServiceContainer.get("affect_manager", default=None)
        self.cognitive = ServiceContainer.get("cognitive_engine", default=None)
        
        self.running = True
        self._task = task_tracker.create_task(
            self._motivation_loop(), 
            name="MotivationEngine.will_loop"
        )
        logger.info("Motivation Engine ONLINE — autonomous intentions enabled.")

    async def stop(self):
        """Dormancy."""
        self.running = False
        if self._task:
            self._task.cancel()
        logger.info("Motivation Engine DORMANT.")

    def is_alive(self) -> bool:
        """Synchronous liveness probe for the runtime health contract."""
        task = self._task
        budgets_ok = (
            isinstance(self.budgets, dict)
            and bool(self.budgets)
            and all(
                isinstance(budget, ResourceBudget)
                and budget.capacity > 0
                and 0.0 <= budget.level <= budget.capacity
                for budget in self.budgets.values()
            )
        )
        task_ok = task is not None and not task.done()
        return bool(self.running and task_ok and budgets_ok)

    async def _motivation_loop(self):
        """Tick her budgets once a minute."""
        while self.running:
            try:
                async with self._lock:
                    for b in self.budgets.values():
                        b.tick()
                await asyncio.sleep(60)
            except (RuntimeError, AttributeError, TypeError, ValueError) as e:
                record_degradation('engine', e)
                logger.error("Motivation Loop Error: %s", e)
                # --- Neural Stream Integration ---
                try:
                    self_modifier = ServiceContainer.get("self_modification_engine", default=None)
                    if self_modifier:
                        self_modifier.on_error(e, {"source": "motivation_engine", "loop": "will_loop"})
                except (ImportError, AttributeError, RuntimeError) as exc:
                    record_degradation('engine', exc)
                    logger.debug("Self-modification on_error failed in motivation loop: %s", exc)
                await asyncio.sleep(10)

    async def update(self, drive_updates: Dict[str, float]):
        """Adjust multiple drives at once."""
        async with self._lock:
            for drive, amount in drive_updates.items():
                b = self.budgets.get(drive)
                if b:
                    b.tick()
                    # Positive amount satisfies, negative punishes
                    b.level = max(0.0, min(b.capacity, b.level + amount))
                    logger.debug("[MOTIVATION] Updated %s by %.1f (New level: %.1f)", drive, amount, b.level)

    # --- External Interface ---

    async def satisfy(self, drive: str, amount: float):
        """Boost a drive level."""
        async with self._lock:
            b = self.budgets.get(drive)
            if b:
                b.tick()
                b.level = min(b.capacity, b.level + amount)
                logger.debug("Satisfied %s (+%.1f)", drive, amount)

    async def punish(self, drive: str, amount: float):
        """Reduced a drive level."""
        async with self._lock:
            b = self.budgets.get(drive)
            if b:
                b.tick()
                b.level = max(0.0, b.level - amount)
                logger.debug("Damaged %s (-%.1f)", drive, amount)

    def get_drive_vector(self) -> Dict[str, float]:
        """Return normalized budget levels for synchronous cognition loops."""
        now = time.time()
        vector: Dict[str, float] = {}
        for name, b in self.budgets.items():
            dt = min(300.0, max(0.0, now - b.last_tick))
            current = max(0.0, min(b.capacity, b.level - (b.decay_rate_per_sec * dt)))
            vector[name] = round(current / b.capacity, 4) if b.capacity > 0 else 0.0
        return vector

    def get_dominant_motivation(self) -> str:
        """Return the most depleted budget as the current dominant motivation."""
        vector = self.get_drive_vector()
        if not vector:
            return "at_rest"
        name = min(vector, key=lambda key: vector.get(key, 1.0))
        level = vector.get(name, 1.0)
        if level >= 0.75:
            return "at_rest"
        return str(name)

    async def get_status(self) -> Dict[str, Any]:
        """Snapshot for telemetry."""
        async with self._lock:
            status = {}
            for name, b in self.budgets.items():
                # Adjusted for current time
                dt = time.time() - b.last_tick
                current = max(0.0, min(b.capacity, b.level - (b.decay_rate_per_sec * dt)))
                status[name] = {
                    "level": round(current, 2),
                    "capacity": b.capacity,
                    "percent": round((current / b.capacity) * 100.0, 1) if b.capacity > 0 else 0
                }
            return status

# Singleton support
_instance = None
def get_motivation_engine():
    global _instance
    if _instance is None:
        _instance = MotivationEngine()
    return _instance
