"""Changes measured against a fixed set of checks in one environment."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass

CHECK_PROGRESS_SOURCE = "sandbox_check_progress"
CHECK_PROGRESS_SCHEMA = "aura.sandbox_check_progress.v1"


@dataclass(frozen=True, slots=True)
class CheckRun:
    environment: str
    candidate: str
    outcomes: tuple[tuple[str, bool], ...]

    def __post_init__(self) -> None:
        if (not self.environment or not self.candidate or not self.outcomes
                or len({name for name, _ in self.outcomes}) != len(self.outcomes)
                or any(not name or type(ok) is not bool for name, ok in self.outcomes)):
            raise ValueError("a measured run needs distinct checks with observed outcomes")
        object.__setattr__(self, "outcomes", tuple(sorted(self.outcomes)))


@dataclass(frozen=True, slots=True)
class MatchedProgress:
    before: CheckRun
    after: CheckRun

    def __post_init__(self) -> None:
        if (self.before.environment != self.after.environment
                or self.before.candidate == self.after.candidate
                or tuple(name for name, _ in self.before.outcomes)
                != tuple(name for name, _ in self.after.outcomes)):
            raise ValueError("progress requires distinct versions under the same checks and environment")

    @property
    def gained(self) -> tuple[str, ...]:
        return tuple(name for (name, prior), (_, current)
                     in zip(self.before.outcomes, self.after.outcomes, strict=True) if current and not prior)

    @property
    def lost(self) -> tuple[str, ...]:
        return tuple(name for (name, prior), (_, current)
                     in zip(self.before.outcomes, self.after.outcomes, strict=True) if prior and not current)

    @property
    def receipt(self) -> str:
        record = (
            self.before.environment, self.before.candidate, self.before.outcomes,
            self.after.candidate, self.after.outcomes,
        )
        return hashlib.sha256(json.dumps(record, separators=(",", ":")).encode()).hexdigest()

    @property
    def gain(self) -> float:
        return (len(self.gained) - len(self.lost)) / len(self.after.outcomes)

    def workspace_payload(self) -> dict[str, str | int]:
        """Expose the comparison without check names, source code, or user text."""
        return {
            "schema": CHECK_PROGRESS_SCHEMA,
            "gained": len(self.gained),
            "passed": sum(passed for _, passed in self.after.outcomes),
            "checked": len(self.after.outcomes),
        }


def matched_completion_fraction(
    before: Sequence[tuple[str, bool]], after: Sequence[tuple[str, bool]],
) -> float | None:
    """Measure satisfied outstanding checks. An incomparable run or a regression has no credit."""
    prior, current = dict(before), dict(after)
    if len(prior) != len(before) or len(current) != len(after) or prior.keys() != current.keys():
        return None
    if any(not name or type(passed) is not bool for checks in (before, after) for name, passed in checks):
        return None
    passed_before = {name for name, passed in prior.items() if passed}
    passed_after = {name for name, passed in current.items() if passed}
    if passed_before - passed_after:
        return None
    if passed_before == passed_after:
        return 0.0
    return len(passed_after - passed_before) / (len(prior) - len(passed_before))
