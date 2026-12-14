"""Escalated initialization of the cognitive integration layer."""
from __future__ import annotations

import logging

from core.runtime.errors import record_degradation
from core.runtime.service_registry import get_runtime_service

logger = logging.getLogger("Aura.Lazarus")


class LazarusBrainstem:
    def __init__(self, orchestrator=None):
        self.orchestrator = orchestrator

    async def attempt_recovery(self) -> bool:
        """Report the observed initialization result.

        Foreground readiness and escalation remain with the caller that
        observes the cognitive connection.
        """
        if self.orchestrator is None:
            return False
        try:
            integration = get_runtime_service("cognitive_integration_layer", default=None)
            if integration is None or await integration.initialize() is not True:
                logger.warning("Cognitive integration initialization was not confirmed.")
                return False
        except (ImportError, AttributeError, RuntimeError, TypeError, ValueError) as exc:
            record_degradation("lazarus_brainstem", exc)
            logger.error("Cognitive integration initialization failed: %s", exc)
            return False

        try:
            bus = get_runtime_service("mycelium", default=None)
            if bus is not None:
                await bus.emit("aura.system.recovery", {
                    "source": "lazarus",
                    "status": "integration_initialized",
                })
        except (ImportError, AttributeError, RuntimeError, TypeError, ValueError) as exc:
            record_degradation("lazarus_brainstem.event", exc, action="kept the observed initialization result")
        logger.info("Cognitive integration initialization confirmed.")
        return True
