"""Measurements owned by the action that tried to repair a condition."""

from dataclasses import dataclass
from math import isfinite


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
