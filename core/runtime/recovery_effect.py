"""Measurements owned by the action that tried to repair a condition."""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from enum import StrEnum
from inspect import iscoroutinefunction
from math import isfinite

from core.runtime.component_health import HealthProbe


class RepairDisposition(StrEnum):
    """What the repair owner did in response to this request."""

    EXECUTED = "executed"
    UNAVAILABLE = "repair_unavailable"
    DENIED = "governance_denied"
    COOLDOWN = "repair_on_cooldown"
    IN_PROGRESS = "repair_in_progress"
    SUPERSEDED = "repair_owner_changed"
    DEFERRED = "repair_deferred"
    NOT_NEEDED = "repair_not_needed"


@dataclass(frozen=True, slots=True)
class RecoveryEffect:
    """A change in the repair's target, oriented so positive means progress.

    The owner can report that it deferred or declined an action. After an
    execution, a missing change means there was no comparable evidence and
    a measured zero means the action left its target unchanged.
    """

    target: str
    unit: str
    change: int | float | None
    detail: str
    disposition: RepairDisposition = RepairDisposition.EXECUTED

    def __post_init__(self) -> None:
        if not self.target or not self.unit or not self.detail:
            raise ValueError("recovery evidence requires a target, unit, and detail")
        if self.change is not None and (isinstance(self.change, bool) or not isfinite(self.change)):
            raise ValueError("a measured recovery effect must be finite")
        if not isinstance(self.disposition, RepairDisposition):
            raise TypeError("a recovery effect requires a typed disposition")
        if self.disposition is not RepairDisposition.EXECUTED and self.change is not None:
            raise ValueError("only an executed repair can report a measured change")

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
