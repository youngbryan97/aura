"""Use a checked expansion as both an algebraic object and a counting measure."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any

from core.cognition.polynomial_domain import PolynomialFrame
from core.cognition.the_floor_she_stands_on import FloorResourceLimit, OutOfFuel, Stuck
from core.reasoning.coefficient_identity import verifies_coefficients


@dataclass(frozen=True)
class Expansion:
    axes: tuple[Any, ...]
    entries: tuple[tuple[tuple[int, ...], int], ...]
    divisor: int

    def project(self, name: str, target: Any = None) -> Any | None:
        import sympy as sp

        if name == "degree":
            return sp.Integer(max(sum(key) for key, _ in self.entries)) if self.entries else None
        if name == "constant":
            return sp.Rational(dict(self.entries).get((0,) * len(self.axes), 0), self.divisor)
        if name == "leading":
            if len(self.axes) != 1 or not self.entries:
                return None
            return sp.Rational(self.entries[-1][1], self.divisor)
        if name == "coefficients":
            # Only supply an ordered collection when there is no ambiguity
            # over omitted zero terms or the choice of monomial order.
            if len(self.axes) != 1 or not self.entries or len(self.entries) != self.entries[-1][0][0] + 1:
                return None
            return tuple(sp.Rational(c, self.divisor) for _, c in reversed(self.entries))
        if name != "coefficient" or (monomial := expansion(target)) is None or len(monomial.entries) != 1:
            return None
        (powers, factor), = monomial.entries
        if factor != monomial.divisor or not monomial.axes or not set(monomial.axes) <= set(self.axes):
            return None
        degrees = dict(zip(monomial.axes, powers, strict=True))
        value = 0
        for key, c in self.entries:
            row = dict(zip(self.axes, key, strict=True))
            if all(row[x] == k for x, k in degrees.items()):
                if any(row[x] for x in self.axes if x not in degrees):
                    return None  # extracting a polynomial in other parameters
                value = c
        return sp.Rational(value, self.divisor)


def expansion(expression: Any) -> Expansion | None:
    frame = PolynomialFrame(max_power=64)
    try:
        terms, divisor = frame.normalize(frame.term(expression))
        axes = tuple(frame.symbols)
        if verifies_coefficients(expression, axes, terms, divisor):
            return Expansion(axes, tuple(sorted(terms.items())), divisor)
    except (ValueError, ArithmeticError, FloorResourceLimit, OutOfFuel, Stuck, RecursionError):
        return None
    return None


def independent_totals(outcomes: tuple[int, ...], repetitions: int) -> dict[int, int] | None:
    """Multiplicity of each possible sum of repeated draws, including ties and negative scores."""
    import sympy as sp

    if (type(repetitions) is not int or not 1 <= repetitions <= 64 or not 1 <= len(outcomes) <= 256
            or any(type(n) is not int or n.bit_length() > 64 for n in outcomes)):
        return None
    offset = min(outcomes)
    weights = Counter(score - offset for score in outcomes)
    if len(weights) > 20 or max(weights) * repetitions > 1024:
        return None
    if len(weights) == 1:
        return {offset * repetitions: len(outcomes) ** repetitions}
    axis = sp.Dummy("score")
    factor = sp.Add(*(n * axis ** power for power, n in weights.items()))
    result = expansion(factor ** repetitions)
    if not result or result.axes != (axis,) or result.divisor != 1:
        return None
    counts = {offset * repetitions + power: n for (power,), n in result.entries}
    if min(counts.values()) <= 0 or sum(counts.values()) != len(outcomes) ** repetitions:
        return None
    return counts
