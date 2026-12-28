"""Summaries of exact integer sets represented by disjoint bounded runs."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class IntegerRegion:
    runs: tuple[tuple[int, int, int], ...]

    @property
    def count(self) -> int:
        return sum(count for _, _, count in self.runs)

    @property
    def total(self) -> int:
        return sum(count * (2 * first + (count - 1) * step) // 2 for first, step, count in self.runs)

    def value_at(self, position: int) -> int:
        for first, step, count in self.runs:
            if 0 <= position < count:
                return first + position * step
            position -= count
        raise IndexError("position outside the integer region")


def integers_in_region(region: Any, *, step: int = 1, residue: int = 0) -> IntegerRegion | None:
    """Intersect a checked real region with a progression without enumeration."""
    import sympy as sp

    if type(step) is not int or not 1 <= step or step.bit_length() > 256 or type(residue) is not int:
        return None
    runs = []
    parts = region.args if isinstance(region, sp.Union) else (region,)
    for part in parts:
        if part is sp.S.EmptySet:
            continue
        if isinstance(part, sp.FiniteSet):
            if any(point.is_integer is None for point in part):
                return None
            runs.extend((int(point), step, 1) for point in part
                        if point.is_integer and (int(point) - residue) % step == 0)
            continue
        if not isinstance(part, sp.Interval) or not part.start.is_finite or not part.end.is_finite:
            return None
        low = int(sp.floor(part.start)) + 1 if part.left_open else int(sp.ceiling(part.start))
        high = int(sp.ceiling(part.end)) - 1 if part.right_open else int(sp.floor(part.end))
        first = low + (residue - low) % step
        if first <= high:
            runs.append((first, step, (high - first) // step + 1))
    runs.sort()
    if any(first + n * (count - 1) >= next_first
           for (first, n, count), (next_first, _, _) in zip(runs, runs[1:])):
        return None
    return IntegerRegion(tuple(runs))
