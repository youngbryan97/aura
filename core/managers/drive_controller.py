import logging
import time
from typing import Any, Dict

from core.runtime.errors import record_degradation
from core.utils.task_tracker import get_task_tracker

logger = logging.getLogger(__name__)

class DriveController:
    """Keeps her liquid state updating and her neural pulse showing.

    It once also pushed "Impulse: I am bored. I want to research {topic}." into her input,
    with the topic drawn from a fixed list, and a fixed line about frustration. Her own time
    now chooses what she does when idle, from her drives and what her acts have been worth
    (core/agency/her_own_time.py), so those sentences were taken out.
    """
    def __init__(self, orchestrator):
        self.orchestrator = orchestrator
        self._last_pulse = time.time()
        self._tasks = set()
        
    def get_status(self) -> Dict[str, Any]:
        """Provides status for the HUD / Runtime State."""
        if hasattr(self.orchestrator, 'liquid_state') and self.orchestrator.liquid_state:
            return self.orchestrator.liquid_state.get_status()
        return {"energy": 100, "frustration": 0, "curiosity": 50, "focus": 50, "mood": "STABLE"}

    def is_alive(self) -> bool:
        """Synchronous liveness probe for the runtime health contract."""
        try:
            status = self.get_status()
        except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
            logger.debug(
                "the drive controller could not report status, so it counts as not alive (%s: %s)",
                type(exc).__name__,
                exc,
            )
            return False
        return (
            self.orchestrator is not None
            and isinstance(status, dict)
            and "energy" in status
            and isinstance(getattr(self, "_tasks", None), set)
        )

    def update(self):
        """Main update loop for drives."""
        if not hasattr(self.orchestrator, 'liquid_state') or not self.orchestrator.liquid_state:
            return
            
        # liquid_state.update() is async — schedule properly
        try:
            task = get_task_tracker().create_task(
                self.orchestrator.liquid_state.update(),
                name="drive_controller.liquid_state_update",
            )
            self._tasks.add(task)
            task.add_done_callback(self._tasks.discard)
        except RuntimeError as _e:
            logger.debug('Ignored RuntimeError in drive_controller.py: %s', _e)
        
        # v18.0: Metabolic Maintenance
        # Phase 5: Metabolic Maintenance handled by AutonomicCore heartbeat
        pass  # no-op: intentional

        # Visual heartbeat
        if time.time() - self._last_pulse > 5:
            self._emit_neural_pulse()

    def _emit_neural_pulse(self):
        """Emit system health to thought stream."""
        try:
            from core.thought_stream import get_emitter
            mood = self.orchestrator.liquid_state.get_mood() if hasattr(self.orchestrator, 'liquid_state') else "Stable"
            get_emitter().emit("Neural Pulse", f"System Active (Mood: {mood})", level="info")
            self._last_pulse = time.time()
        except (ImportError, AttributeError, RuntimeError) as _e:
            record_degradation('drive_controller', _e)
            logger.debug("Neural pulse emit failed: %s", _e)
