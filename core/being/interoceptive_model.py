from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .aura_now import BodyState, PredictionState


@dataclass
class InteroceptiveModel:
    """Predicts and compares Aura's internal body/resource state."""

    _last_observed: dict[str, float] = field(default_factory=dict)

    def compare(self, body: BodyState) -> PredictionState:
        """Score the previous observation as a one-step persistence forecast."""
        observed = body.pressure_vector()
        predicted = {key: value for key, value in self._last_observed.items() if key in observed}
        errors = {key: abs(observed[key] - baseline) for key, baseline in predicted.items()}
        free_energy = sum(errors.values()) / max(1, len(errors))
        controllability = max(0.0, min(1.0, 1.0 - (body.total_pressure * 0.65) - (free_energy * 0.35)))
        information_gain = max(0.0, min(1.0, free_energy + body.context_pressure * 0.25))
        self._last_observed = dict(observed)
        return PredictionState(
            predicted={key: round(value, 4) for key, value in predicted.items()},
            observed={key: round(value, 4) for key, value in observed.items()},
            errors={key: round(value, 4) for key, value in errors.items()},
            free_energy=round(free_energy, 4),
            controllability=round(controllability, 4),
            expected_information_gain=round(information_gain, 4),
        )

    def perturb(self, **pressures: Any) -> BodyState:
        return BodyState(**{key: float(value) for key, value in pressures.items()})
