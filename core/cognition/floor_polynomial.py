"""Normalize Floor integer programs into a metered sparse polynomial."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import gcd

from core.cognition.the_floor_she_stands_on import (
    ARITHMETIC,
    Code,
    FloorResourceLimit,
    Stuck,
    _Meter,
    run,
)

Monomial = tuple[int, ...]
type NamedFloorPolynomial = tuple[tuple[tuple[tuple[str, int], ...], int], ...]


class _UnprovedPolynomialError(Exception):
    """The program is outside this integer polynomial algebra."""


@dataclass(frozen=True, slots=True)
class _Polynomial:
    terms: dict[Monomial, int]


@dataclass(frozen=True, slots=True)
class _PolynomialAlgebra:
    meter: _Meter
    constant: Monomial

    def terms(self, value: object) -> dict[Monomial, int]:
        if type(value) is int:
            return {self.constant: value} if value else {}
        if isinstance(value, _Polynomial):
            return value.terms
        raise _UnprovedPolynomialError

    def truth(self, value: object) -> bool:
        terms = self.terms(value)
        if terms.keys() - {self.constant}:
            raise _UnprovedPolynomialError
        return terms.get(self.constant, 0) != 0

    def compute(self, head: str, left: object, right: object) -> int | _Polynomial:
        if type(left) is int and type(right) is int:
            return ARITHMETIC[head](left, right)
        a, b = self.terms(left), self.terms(right)
        self.meter.step((1 + len(self.constant)) * (len(a) + len(b) + 1))
        if head == "times":
            self.meter.step((1 + len(self.constant)) * len(a) * len(b))
            terms: dict[Monomial, int] = {}
            for alpha, x in a.items():
                for beta, y in b.items():
                    key = tuple(self.meter.check_value(i + j) for i, j in zip(alpha, beta, strict=True))
                    term = self.meter.check_value(x * y)
                    terms[key] = self.meter.check_value(terms.get(key, 0) + term)
            return self._reduced(terms)
        if head in {"plus", "minus", "below", "same as"}:
            sign = 1 if head == "plus" else -1
            terms = a.copy()
            for key, coefficient in b.items():
                terms[key] = self.meter.check_value(terms.get(key, 0) + sign * coefficient)
            result = self._reduced(terms)
            if head in {"below", "same as"}:
                if type(result) is not int:
                    raise _UnprovedPolynomialError
                return ARITHMETIC[head](result, 0)
            return result
        if head not in {"over", "left over"} or b.keys() - {self.constant}:
            raise _UnprovedPolynomialError
        divisor = b.get(self.constant, 0)
        if not divisor:
            return ARITHMETIC[head](0, 0)
        if any(coefficient % divisor for key, coefficient in a.items() if key != self.constant):
            raise _UnprovedPolynomialError
        if head == "left over":
            return a.get(self.constant, 0) % divisor
        return self._reduced({key: self.meter.check_value(value // divisor) for key, value in a.items()})

    def _reduced(self, terms: dict[Monomial, int]) -> int | _Polynomial:
        nonzero = {key: value for key, value in terms.items() if value}
        if nonzero.keys() - {self.constant}:
            return _Polynomial(nonzero)
        return nonzero.get(self.constant, 0)


def polynomial_floor_form(
    code: Code, values: Sequence[int | None], *, meter: _Meter,
) -> dict[Monomial, int] | None:
    """Compute exact coefficients, with a variable for each missing input in evaluator order."""
    width = values.count(None)
    meter.step(len(values) + width * width)
    algebra = _PolynomialAlgebra(meter, (0,) * width)
    basis = iter(_Polynomial({tuple(int(i == j) for j in range(width)): 1}) for i in range(width))
    environment = tuple(next(basis) if value is None else value for value in values)
    meter.algebra = algebra
    try:
        return algebra.terms(run(code, environment, meter=meter))
    except (_UnprovedPolynomialError, FloorResourceLimit, Stuck):
        return None
    finally:
        meter.algebra = None


def primitive_floor_form(
    code: Code, scope: tuple[str, ...], *, meter: _Meter,
) -> tuple[NamedFloorPolynomial, int, int] | None:
    """Write a nonconstant polynomial as a signed integer scale and offset of a primitive form.

    Variables use their names so the representation is independent of frame order.
    The coefficient of the first term is positive and the coefficients are coprime.
    """
    form = polynomial_floor_form(code, (None,) * len(scope), meter=meter)
    if form is None:
        return None
    offset = form.pop((0,) * len(scope), 0)
    if not form:
        return None
    meter.step(len(form) * (len(scope) + len(form).bit_length()))
    order = tuple(reversed(scope))
    terms = sorted(
        (tuple(sorted((name, exponent) for name, exponent in zip(order, powers, strict=True) if exponent)), value)
        for powers, value in form.items()
    )
    scale = gcd(*(value for _, value in terms))
    if terms[0][1] < 0:
        scale = -scale
    return tuple((powers, value // scale) for powers, value in terms), scale, offset
