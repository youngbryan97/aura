"""Validate explicit measurements and read native relational appraisal."""
from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

class _AppraisesWhatHappened:
    """Lifted whole from AffectEngineV2; see damasio_v2.py."""

    @staticmethod
    def _validate_appraisal(appraisal: Mapping[str, Any]) -> dict[str, float]:
        if not isinstance(appraisal, Mapping):
            raise ValueError("affect appraisal must be a mapping")
        required = {"v", "a", "e"}
        if set(appraisal) != required:
            raise ValueError("affect appraisal must contain exactly v, a, and e")
        values: dict[str, float] = {}
        for key, lower, upper in (("v", -1.0, 1.0), ("a", 0.0, 1.0), ("e", 0.0, 1.0)):
            try:
                value = float(appraisal[key])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"affect appraisal {key} must be numeric") from exc
            if not math.isfinite(value) or not lower <= value <= upper:
                raise ValueError(f"affect appraisal {key} outside [{lower}, {upper}]")
            values[key] = value
        return values

    @staticmethod
    def _heuristic_appraisal(trigger: str, context: dict | None) -> dict[str, float]:
        """Read the event against the runtime's relational ledger."""
        from core.interiority.service import get_interiority

        return get_interiority().appraise(trigger, context)
