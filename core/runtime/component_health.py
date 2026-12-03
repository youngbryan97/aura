"""The health observation produced by a service's own measurement."""

from __future__ import annotations

from asyncio import Task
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


def observe_scheduled_check(
    task: Task | None, *, expected_to_run: bool, enabled: bool, observation: ComponentHealth,
) -> ComponentHealth:
    """Read an owner's latest check without inferring progress from task liveness."""
    if not enabled:
        return ComponentHealth(None, "the scheduler is disabled")
    if not expected_to_run or task is None:
        return ComponentHealth(None, "the scheduler is not running")
    if task.done():
        return ComponentHealth(0.0, "the scheduled task stopped while still expected to run")
    return observation
