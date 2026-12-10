"""Normalize Floor integer programs into a metered sparse polynomial."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import product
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
    code: Code, values: Sequence[int | None], *, meter: _Meter, origins: Sequence[int] = (),
) -> dict[Monomial, int] | None:
    """Compute exact coefficients in coordinates displaced from the supplied origins."""
    width = values.count(None)
    if origins and len(origins) != width:
        raise ValueError("each varying input needs one polynomial origin")
    meter.step(len(values) + width * width)
    algebra = _PolynomialAlgebra(meter, (0,) * width)
    basis = []
    for i in range(width):
        terms = {tuple(int(i == j) for j in range(width)): 1}
        if origins and origins[i]:
            terms[algebra.constant] = origins[i]
        basis.append(_Polynomial(terms))
    variables = iter(basis)
    environment = tuple(next(variables) if value is None else value for value in values)
    meter.algebra = algebra
    try:
        return algebra.terms(run(code, environment, meter=meter))
    except (_UnprovedPolynomialError, FloorResourceLimit, Stuck):
        return None
    finally:
        meter.algebra = None


def multiaffine_box_bounds(
    form: Mapping[Monomial, int], bounds: Sequence[tuple[int, int]], *, meter: _Meter,
) -> tuple[int, int] | None:
    """Find exact extrema by checking the corners of each independent term group.

    Holding the other variables fixed makes a multi-affine polynomial linear
    in the remaining variable. An extremum can therefore be moved to a corner
    without worsening it. A group with no shared variables can attain its
    extrema independently of the rest of the polynomial.
    """
    parents = list(range(len(bounds)))
    terms: list[tuple[tuple[int, ...], int]] = []
    constant = 0

    def component(axis: int) -> int:
        while parents[axis] != axis:
            parents[axis] = parents[parents[axis]]
            axis = parents[axis]
            meter.step()
        return axis

    for powers, coefficient in form.items():
        meter.step(len(bounds) + 1)
        if not coefficient:
            continue
        if len(powers) != len(bounds) or any(power not in (0, 1) for power in powers):
            return None
        axes = tuple(axis for axis, power in enumerate(powers) if power)
        if not axes:
            constant = coefficient
            continue
        root = component(axes[0])
        for axis in axes[1:]:
            parents[component(axis)] = root
        terms.append((axes, coefficient))

    groups: dict[int, list[tuple[tuple[int, ...], int]]] = {}
    for axes, coefficient in terms:
        groups.setdefault(component(axes[0]), []).append((axes, coefficient))

    lower = upper = constant
    for group in groups.values():
        axes = sorted({axis for indices, _ in group for axis in indices})
        endpoints = [tuple(dict.fromkeys(bounds[axis])) for axis in axes]
        work = (1 + len(axes) + sum(len(indices) + 1 for indices, _ in group))
        for ends in endpoints:
            work *= len(ends)
        meter.step(work)
        low = high = None
        for vertex in product(*endpoints):
            point = dict(zip(axes, vertex, strict=True))
            result = 0
            for indices, coefficient in group:
                value = coefficient
                for axis in indices:
                    value = meter.check_value(value * point[axis])
                result = meter.check_value(result + value)
            low = result if low is None else min(low, result)
            high = result if high is None else max(high, result)
        assert low is not None and high is not None
        lower = meter.check_value(lower + low)
        upper = meter.check_value(upper + high)
    return lower, upper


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
