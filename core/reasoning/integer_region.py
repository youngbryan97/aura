"""Summaries of exact integer sets represented by disjoint bounded runs."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise
from math import gcd
from typing import Any


@dataclass(frozen=True, slots=True)
class IntegerBounds:
    """An inclusive envelope. An absent endpoint is unbounded on that side."""

    first: int | None = None
    last: int | None = None

    @property
    def empty(self) -> bool:
        return self.first is not None and self.last is not None and self.first > self.last

    def intersection(self, other: IntegerBounds) -> IntegerBounds:
        low = max((x for x in (self.first, other.first) if x is not None), default=None)
        high = min((x for x in (self.last, other.last) if x is not None), default=None)
        return IntegerBounds(low, high)

    def union_envelope(self, other: IntegerBounds) -> IntegerBounds:
        if self.empty:
            return other
        if other.empty:
            return self
        low = min(self.first, other.first) if self.first is not None and other.first is not None else None
        high = max(self.last, other.last) if self.last is not None and other.last is not None else None
        return IntegerBounds(low, high)


@dataclass(frozen=True, slots=True)
class IntegerRegion:
    runs: tuple[tuple[int, int, int], ...]

    @property
    def count(self) -> int:
        return sum(count for _, _, count in self.runs)

    @property
    def total(self) -> int:
        return sum(count * (2 * first + (count - 1) * step) // 2 for first, step, count in self.runs)

    def envelope(self) -> IntegerBounds:
        if not self.runs:
            return IntegerBounds(0, -1)
        first, step, many = self.runs[-1]
        return IntegerBounds(self.runs[0][0], first + step*(many - 1))

    def value_at(self, position: int) -> int:
        for first, step, count in self.runs:
            if 0 <= position < count:
                return first + position * step
            position -= count
        raise IndexError("position outside the integer region")

    def intersection(self, other: IntegerRegion) -> IntegerRegion:
        """Intersect disjoint progressions using their bounds and residues."""
        left, right = iter(self.runs), iter(other.runs)
        a, b = next(left, None), next(right, None)
        runs = []
        while a is not None and b is not None:
            x, step_a, count_a = a
            y, step_b, count_b = b
            a_end, b_end = x + step_a*(count_a - 1), y + step_b*(count_b - 1)
            low, high = max(x, y), min(a_end, b_end)
            if low <= high and (common := restrict_progression(x, step_a, 1, y, step_b)) is not None:
                residue, step = common
                first = low + (residue - low) % step
                if first <= high:
                    runs.append((first, step, 1 + (high - first) // step))
            if a_end <= b_end:
                a = next(left, None)
            if b_end <= a_end:
                b = next(right, None)
        return IntegerRegion(tuple(runs))


def restrict_progression(
    first: int, step: int, coefficient: int, target: int, modulus: int,
) -> tuple[int, int] | None:
    """Restrict an integer progression by one affine remainder condition."""
    if step < 1 or modulus < 1:
        raise ValueError("the progression step and modulus must be positive")
    # Substitute first + step*k into coefficient*x ≡ target (mod modulus).
    stride = coefficient * step
    offset = target - coefficient * first
    common = gcd(stride, modulus)
    if offset % common:
        return None
    period = modulus // common
    if period == 1:
        return first, step
    selected = (offset // common * pow(stride // common, -1, period)) % period
    new_step = step * period
    return (first + step * selected) % new_step, new_step


@dataclass(frozen=True, slots=True)
class RemainderTest:
    expression: Any
    remainder: int
    modulus: int

    def __call__(self, known: dict[Any, Any]) -> bool:
        import sympy as sp

        from core.reasoning.numbers_described import OPERATIONS
        from core.reasoning.numbers_that_fit import NoOneValueError

        value = self.expression.subs(known)
        if value.free_symbols:
            raise NoOneValueError("a letter that is left open")
        return bool(value.is_integer and OPERATIONS["remainder"](value, sp.Integer(self.modulus)) == self.remainder)

    def affine_in(self, letter: Any) -> tuple[int, int] | None:
        """Return the exact coefficient and offset in the integer coordinate."""
        from core.reasoning.real_condition import bounded_polynomial

        if self.expression.free_symbols - {letter}:
            return None
        try:
            term = bounded_polynomial(self.expression, letter)
        except ValueError:
            return None
        if term.degree() > 1 or any(not coefficient.is_Integer for coefficient in term.all_coeffs()):
            return None
        return int(term.nth(1)), int(term.nth(0))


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
           for (first, n, count), (next_first, _, _) in pairwise(runs)):
        return None
    return IntegerRegion(tuple(runs))
