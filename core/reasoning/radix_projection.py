"""Evaluate predicates on positional representations over exact integer regions.

Prefixes can be merged when they agree on their bound flags, remainder,
whether a significant digit has occurred and each occurrence statistic.
The two weights are the population and the sum of the prefix values.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from core.reasoning.integer_region import IntegerRegion
from core.reasoning.numbers_described import digits_of
from core.reasoning.numbers_that_fit import NoOneValueError


@dataclass(frozen=True, slots=True)
class Occurrences:
    """Count selected positions or the different symbols at those positions."""

    alphabet: frozenset[int]
    distinct: bool = False

    def select(self, symbols: Sequence[int]) -> tuple[int, ...]:
        kept = tuple(symbol for symbol in symbols if symbol in self.alphabet)
        return tuple(dict.fromkeys(kept)) if self.distinct else kept

    def advance(self, state: int, symbol: int) -> int:
        if symbol not in self.alphabet:
            return state
        return state | (1 << symbol) if self.distinct else state + 1

    def size(self, state: int) -> int:
        return state.bit_count() if self.distinct else state


@dataclass(frozen=True, slots=True)
class RadixCount:
    expression: Any
    projection: Occurrences
    minimum: int = 0
    maximum: int | None = None
    parity: int | None = None
    base: int = 10

    def __post_init__(self) -> None:
        if not 2 <= self.base <= 36 or any(not 0 <= n < self.base for n in self.projection.alphabet):
            raise ValueError("invalid radix or symbol")

    def accepts(self, n: int) -> bool:
        return (self.minimum <= n and (self.maximum is None or n <= self.maximum)
                and (self.parity is None or n % 2 == self.parity))

    def __call__(self, known: dict[Any, Any]) -> bool:
        value = self.expression.subs(known)
        if value.free_symbols:
            raise NoOneValueError("the digit source is unresolved")
        if not value.is_Integer:
            return False
        return self.accepts(len(self.projection.select(digits_of(value, self.base))))


def projected_totals(region: IntegerRegion, predicates: Sequence[RadixCount]) -> tuple[int, int] | None:
    """Return count and sum, or None when a complete traversal exceeds the budget."""
    if not predicates or len(predicates) > 8:
        return None
    base = predicates[0].base
    if any(test.base != base or test.expression != predicates[0].expression for test in predicates):
        return None
    projections = tuple(dict.fromkeys(test.projection for test in predicates))
    positions = tuple(projections.index(test.projection) for test in predicates)
    empty = (0,) * len(projections)
    work = 800_000

    def advance(stats: tuple[int, ...], symbol: int) -> tuple[int, ...]:
        return tuple(item.advance(state, symbol) for item, state in zip(projections, stats, strict=True))

    def segment(low: int, high: int, step: int, residue: int) -> tuple[int, int] | None:
        nonlocal work
        if low > high:
            return 0, 0
        if high.bit_length() > 512:
            return None
        lower, upper = digits_of(low, base), digits_of(high, base)
        lower = [0] * (len(upper) - len(lower)) + lower
        states = {(True, True, False, 0, empty): (1, 0)}
        for a, b in zip(lower, upper, strict=True):
            following: dict[tuple[bool, bool, bool, int, tuple[int, ...]], tuple[int, int]] = {}
            for (bottom, top, started, remainder, stats), (population, total) in states.items():
                first, last = a if bottom else 0, b if top else base - 1
                work -= last - first + 1
                if work < 0:
                    return None
                for digit in range(first, last + 1):
                    visible = started or digit != 0
                    after = advance(stats, digit) if visible else stats
                    key = (bottom and digit == a, top and digit == b, visible, (base * remainder + digit) % step, after)
                    count, subtotal = following.get(key, (0, 0))
                    following[key] = count + population, subtotal + base * total + digit * population
                    if len(following) > 32_768:
                        return None
            states = following
        count = total = 0
        for (_, _, visible, remainder, stats), (population, subtotal) in states.items():
            if remainder != residue:
                continue
            if not visible:
                stats = advance(empty, 0)  # Zero has one digit. Padding has none.
            if all(test.accepts(test.projection.size(stats[i])) for test, i in zip(predicates, positions, strict=True)):
                count += population
                total += subtotal
        return count, total

    count = total = 0
    for first, step, length in region.runs:
        if step < 1 or length < 1:
            return None
        last = first + step * (length - 1)
        positive = segment(max(0, first), last, step, first % step)
        negative = segment(max(1, -last), -first, step, -first % step)
        if positive is None or negative is None:
            return None
        count += positive[0] + negative[0]
        total += positive[1] - negative[1]
    return count, total
