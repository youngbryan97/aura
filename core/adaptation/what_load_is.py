"""Admission to the physical memory repair owned by metabolism."""
from __future__ import annotations

import logging
from typing import Any


def memory_repair_is_admitted(metabolism: Any) -> bool:
    """Require a current observation from the owner that could execute the repair."""
    try:
        from core.resource.resource_governor import EvictionTier

        observe = getattr(metabolism, "observe_memory_reclamation_tier", None)
        return callable(observe) and observe() in (EvictionTier.MODERATE, EvictionTier.AGGRESSIVE)
    except (ImportError, AttributeError, RuntimeError, OSError, TypeError, ValueError) as exc:
        logging.getLogger("Aura.AdaptiveImmunity").debug("Memory repair admission unavailable: %s", exc)
        return False
