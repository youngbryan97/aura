import logging
import time
from typing import Optional

from core.runtime.errors import record_degradation
from core.runtime.service_registry import get_runtime_service

logger = logging.getLogger("Aura.ReflexEngine")

# Complete emergency control messages supported by the existing text/audio protocol.
_HALT_SIGNALS = frozenset({"STOP", "HALT", "ABORT", "CANCEL", "SHUT UP", "STOP TALKING", "QUIET"})


def emergency_signal(message: str, *, allow_safemode: bool = True) -> str | None:
    signal = message.strip().rstrip(".!?").strip().upper()
    if signal in _HALT_SIGNALS:
        return signal
    if allow_safemode and signal in {"SAFEMODEENGAGE", "SAFEMODE_ENGAGE"}:
        return "SAFEMODE_ENGAGE"
    return None


class ReflexEngine:
    """Explicit control signals and a liveness acknowledgement."""

    def __init__(self, orchestrator=None):
        self.orchestrator = orchestrator
        self.is_safemode = False

    def check(self, message: str) -> str | None:
        """A ping acknowledges the channel that received it."""
        if message.strip().casefold() == "ping":
            return "Pong."
        return None

    async def process_emergency_interrupt(self, signal: str, context: Optional[str] = None) -> bool:
        """Zero-latency handler for critical survival instincts and hardware/audio interrupts."""
        signal = signal.upper().strip()
        logger.warning("[SPINAL CORD] Emergency Interrupt Received: %s (Context: %s)", signal, context)
        
        try:
            agency = get_runtime_service("agency", default=None)
            if agency is None:
                return False
            if signal in _HALT_SIGNALS:
                queue = agency._action_queue
                queue.clear()
                if queue:
                    return False
                logger.info("[SPINAL CORD] Pending agency actions cleared.")
                self._signal_queue_cleared()
                return True
            if signal == "SAFEMODE_ENGAGE":
                agency.state.safemode = True
                self.is_safemode = agency.state.safemode is True
                return self.is_safemode
            if signal == "HYPHA_SEVERED" and context == "cognition":
                agency._last_pulse = time.time() - 1000
                return True
            return False
        except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
            record_degradation("reflex_engine", exc)
            logger.error("[SPINAL CORD] Reflex failure: %s", exc)
            return False

    @staticmethod
    def _signal_queue_cleared() -> None:
        # The pulse informs the network after the observed effect.
        try:
            mycelium = get_runtime_service("mycelial_network", default=None)
            if mycelium is not None:
                mycelium.pulse_hypha("guardian", "skills", success=True)
        except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
            record_degradation("reflex_engine.pulse", exc, action="retained the observed queue clear")
