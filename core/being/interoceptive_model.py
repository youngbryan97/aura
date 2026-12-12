from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

from .aura_now import BodyState, PredictionState


@dataclass
class InteroceptiveModel:
    """Predicts and compares Aura's internal body/resource state."""

    _last_observed: dict[str, float] = field(default_factory=dict)
    _last_acquired: dict[str, float] = field(default_factory=dict)
    _last_errors: dict[str, float] = field(default_factory=dict)

    def compare(self, body: BodyState) -> PredictionState:
        """Score the previous observation as a one-step persistence forecast."""
        return self.observe(body)[1]

    def observe(self, body: BodyState) -> tuple[BodyState, PredictionState]:
        """Supply control and calibration with the same acquisition order."""
        observed = body.pressure_vector()
        acquisitions = dict(body.pressure_acquisitions)
        corrected = {}
        for channel, prior in self._last_acquired.items():
            if channel not in observed or acquisitions.get(channel, 0.0) > prior:
                continue
            prior_value = self._last_observed.get(channel)
            if prior_value is None:
                # The channel went away and has not reported anew.
                corrected[channel] = 0.0
                del observed[channel]
                acquisitions.pop(channel, None)
            elif observed[channel] != prior_value or acquisitions.get(channel) != prior:
                corrected[channel] = observed[channel] = prior_value
                acquisitions[channel] = prior
        if corrected:
            body = replace(
                body, **corrected, observed_pressures=tuple(sorted(observed)),
                pressure_acquisitions=tuple(sorted(acquisitions.items())),
            )
        return body, self._compare(body, observed, acquisitions)

    def _compare(
        self, body: BodyState, observed: dict[str, float], acquisitions: dict[str, float],
    ) -> PredictionState:
        fresh = {}
        held_errors = {}
        for key, value in observed.items():
            sampled_at = acquisitions.get(key)
            prior_time = self._last_acquired.get(key)
            if prior_time is not None and (sampled_at is None or sampled_at <= prior_time):
                if sampled_at == prior_time and value == self._last_observed.get(key) and key in self._last_errors:
                    held_errors[key] = self._last_errors[key]
                continue
            if sampled_at is not None:
                self._last_acquired[key] = sampled_at
            fresh[key] = value
        predicted = {key: value for key, value in self._last_observed.items() if key in fresh}
        errors = {key: abs(fresh[key] - baseline) for key, baseline in predicted.items()}
        # A reused acquisition can still inform control. It earns no new
        # calibration credit and cannot clear its measured discrepancy.
        self._last_errors = held_errors | errors
        free_energy = sum(self._last_errors.values()) / max(1, len(self._last_errors))
        controllability = max(0.0, min(1.0, 1.0 - (body.total_pressure * 0.65) - (free_energy * 0.35)))
        information_gain = max(0.0, min(1.0, free_energy + body.context_pressure * 0.25))
        self._last_observed = {key: value for key, value in self._last_observed.items() if key in observed}
        self._last_observed.update(fresh)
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
