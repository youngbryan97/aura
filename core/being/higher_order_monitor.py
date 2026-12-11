from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from .aura_now import AuraNow


@dataclass(frozen=True)
class ForecastObservation:
    """A prior body forecast read back against its acquired outcome."""

    dimension: str
    predicted: float
    observed: float
    absolute_error: float
    prior_comparisons: int
    prior_mean_absolute_error: float | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class HigherOrderMonitor:
    """Track measured reliability by body channel before verbal readout."""

    def __init__(self) -> None:
        self._absolute_error: dict[str, tuple[int, float]] = {}

    def observe(self, now: AuraNow) -> tuple[ForecastObservation, ...]:
        readings = []
        forecast = now.prediction
        for channel, error in forecast.errors.items():
            count, total = self._absolute_error.get(channel, (0, 0.0))
            readings.append(ForecastObservation(
                dimension=channel,
                predicted=forecast.predicted[channel],
                observed=forecast.observed[channel],
                absolute_error=error,
                prior_comparisons=count,
                prior_mean_absolute_error=total / count if count else None,
            ))
            self._absolute_error[channel] = count + 1, total + error
        return tuple(readings)
