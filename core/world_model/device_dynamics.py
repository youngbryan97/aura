"""Forecast the next device acquisition from the measured sequence of changes."""
from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass, field
from math import fsum, isfinite
from threading import Lock
from typing import Any


@dataclass
class _Channel:
    last: float | None = None
    change: float | None = None
    predicted: float | None = None
    pairs: deque[tuple[float, float]] = field(default_factory=lambda: deque(maxlen=128))
    errors: deque[tuple[float, float]] = field(default_factory=lambda: deque(maxlen=128))
    residual: float | None = None

    def observe(self, actual: float | None) -> None:
        if actual is None or not isfinite(actual) or not 0.0 <= actual <= 1.0:
            self.last = self.change = self.predicted = self.residual = None
            return

        if self.last is not None:
            change = actual - self.last
            if self.predicted is not None:
                self.residual = actual - self.predicted
                self.errors.append((abs(self.residual), abs(change)))
            if self.change is not None:
                self.pairs.append((self.change, change))
            self.change = change
        self.last = actual

        # Score a forecast before fitting its replacement. Both approaches
        # receive exactly the same prospective observations for comparison.
        power = fsum(before * before for before, _ in self.pairs)
        self.predicted = None
        if power and self.change is not None:
            coefficient = fsum(before * after for before, after in self.pairs) / power
            self.predicted = max(0.0, min(1.0, actual + coefficient * self.change))

    def reading(self) -> dict[str, Any]:
        error = fsum(error for error, _ in self.errors)
        baseline = fsum(baseline for _, baseline in self.errors)
        uses_fit = self.predicted is not None and error < baseline
        n = len(self.errors)
        return {
            "observed": self.last,
            "expected_next_acquisition": self.predicted if uses_fit else self.last,
            "model": ("increment_regression" if uses_fit else "persistence") if self.last is not None else None,
            "paired_forecasts": n,
            "fit_mean_absolute_error": error / n if n else None,
            "persistence_mean_absolute_error": baseline / n if n else None,
            "fit_residual": self.residual,
        }


class DeviceDynamics:
    """A bounded predictor over normalized acquisitions from one device source."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._channels: dict[str, _Channel] = {}
        self._sample_ns = 0
        self._source = ""
        self._samples = 0

    def observe(self, sampled_ns: int, source: str, channels: Mapping[str, float]) -> None:
        with self._lock:
            if sampled_ns <= self._sample_ns:
                return
            if source != self._source and channels:
                self._channels.clear()
                self._source = source
            self._sample_ns = sampled_ns
            self._samples += 1
            for name in self._channels.keys() | channels.keys():
                self._channels.setdefault(name, _Channel()).observe(channels.get(name))

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "source": self._source,
                "samples": self._samples,
                "sample_monotonic_ns": self._sample_ns,
                "channels": {name: channel.reading() for name, channel in self._channels.items()},
            }
