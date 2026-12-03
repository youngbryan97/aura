"""The health observation produced by a service's own measurement."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from numbers import Real


@dataclass(frozen=True, slots=True)
class ComponentHealth:
    """One measured score or the reason the score could not be observed."""

    score: float | None
    reason: str = ""

    def __post_init__(self) -> None:
        if self.score is None:
            if not self.reason:
                raise ValueError("an unavailable health observation requires a reason")
        elif isinstance(self.score, bool) or not isfinite(self.score) or not 0.0 <= self.score <= 1.0:
            raise ValueError("a health observation requires a finite score in [0, 1]")

    @classmethod
    def from_score(cls, score: object) -> ComponentHealth:
        if isinstance(score, cls):
            return score
        if isinstance(score, bool) or not isinstance(score, Real) or not isfinite(score):
            return cls(None, "the health provider returned no finite measurement")
        return cls(max(0.0, min(1.0, float(score))))
