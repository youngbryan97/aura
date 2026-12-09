"""The health observation produced by a service's own measurement."""

from __future__ import annotations

from asyncio import Task
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace
from math import isfinite
from numbers import Real
from time import monotonic

type HealthProbe = Callable[[], float | ComponentHealth | Awaitable[ComponentHealth]]


@dataclass(frozen=True, slots=True)
class ComponentHealth:
    """One measured score or the reason the score could not be observed."""

    score: float | None
    reason: str = ""
    sampled_at: float | None = None
    valid_until: float | None = None
    measurement_source: str | None = None

    def __post_init__(self) -> None:
        if self.score is None:
            if not self.reason:
                raise ValueError("an unavailable health observation requires a reason")
        elif isinstance(self.score, bool) or not isinstance(self.score, Real) or not 0.0 <= self.score <= 1.0:
            raise ValueError("a health observation requires a finite score in [0, 1]")
        if self.sampled_at is not None and not isfinite(self.sampled_at):
            raise ValueError("a health observation requires a finite sample time")
        if self.valid_until is not None and (
            self.sampled_at is None or not isfinite(self.valid_until) or self.valid_until < self.sampled_at
        ):
            raise ValueError("a health observation must expire at or after its sample time")

    def at_sample(self) -> ComponentHealth:
        """Mark a completed measurement before keeping it for other callers."""
        return self if self.sampled_at is not None else replace(self, sampled_at=monotonic())

    def current(self, *, now: float | None = None) -> ComponentHealth:
        """Read the observation within its owner's declared validity window."""
        now = monotonic() if now is None else now
        if self.sampled_at is not None and self.sampled_at > now:
            return replace(self, score=None, reason="the health sample time is ahead of the runtime clock",
                           sampled_at=None, valid_until=None)
        if self.score is None or self.valid_until is None or now < self.valid_until:
            return self
        return replace(self, score=None, reason="the latest health measurement has expired")

    @classmethod
    def from_score(cls, score: object) -> ComponentHealth:
        if isinstance(score, cls):
            return score
        if isinstance(score, bool) or not isinstance(score, Real) or not 0.0 <= score <= 1.0:
            return cls(None, "the health provider returned no finite measurement in [0, 1]")
        return cls(float(score))


def observe_scheduled_check(
    task: Task | None, *, expected_to_run: bool, enabled: bool, observation: ComponentHealth,
    interval_s: float | None = None,
) -> ComponentHealth:
    """Read an owner's latest check without inferring progress from task liveness."""
    if not enabled:
        return ComponentHealth(None, "the scheduler is disabled")
    if not expected_to_run or task is None:
        return ComponentHealth(None, "the scheduler is not running")
    if task.done():
        return ComponentHealth(0.0, "the scheduled task stopped while still expected to run")
    if interval_s is None or observation.sampled_at is None or observation.valid_until is not None:
        return observation.current()
    expiry = observation.sampled_at + max(0.0, interval_s)
    return replace(observation, valid_until=expiry).current()
