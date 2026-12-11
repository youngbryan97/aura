"""Measurements owned by the action that tried to repair a condition."""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from enum import StrEnum
from inspect import iscoroutinefunction
from math import isfinite

from core.runtime.component_health import HealthProbe


@dataclass(frozen=True, slots=True)
class RecoveryEffect:
    """A change in the repair's target, oriented so positive means progress.

    A missing change means the action had no comparable evidence. A measured
    zero means the action tried and left its target unchanged.
    """

    target: str
    unit: str
    change: int | float | None
    detail: str

    def __post_init__(self) -> None:
        if not self.target or not self.unit or not self.detail:
            raise ValueError("recovery evidence requires a target, unit, and detail")
        if self.change is not None and (isinstance(self.change, bool) or not isfinite(self.change)):
            raise ValueError("a measured recovery effect must be finite")

    @property
    def improved(self) -> bool:
        return self.change is not None and self.change > 0


class RepairStrategy(StrEnum):
    """An operation an owner can authorize through the repair engine."""

    HEAL = "heal"
    CLEAR_CACHE = "clear_cache"
    REDUCE_LOAD = "reduce_load"
    RESTART_COMPONENT = "restart"
    RESTORE_CHECKPOINT = "checkpoint"
    ISOLATE = "isolate"


class RepairDisposition(StrEnum):
    """What the repair owner did in response to this request."""

    EXECUTED = "executed"
    UNAVAILABLE = "repair_unavailable"
    DENIED = "governance_denied"
    COOLDOWN = "repair_on_cooldown"
    IN_PROGRESS = "repair_in_progress"
    SUPERSEDED = "repair_owner_changed"


@dataclass(frozen=True, slots=True)
class RecoveryAction:
    """A service's declared asynchronous repair and its measured result."""

    strategy: RepairStrategy
    perform: Callable[[], Awaitable[RecoveryEffect]]
    target: str | None = None
    measure: HealthProbe | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.strategy, RepairStrategy) or not iscoroutinefunction(self.perform):
            raise TypeError("a recovery action needs a strategy and an asynchronous handler")
        if self.target is not None and (not self.target or self.target.strip() != self.target):
            raise ValueError("a recovery action target needs a canonical component name")
        if self.measure is not None and not callable(self.measure):
            raise TypeError("a recovery measurement needs a callable reader")
