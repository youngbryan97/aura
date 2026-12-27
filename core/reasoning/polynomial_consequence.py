"""A requested quantity can be fixed even if none of its inputs is.

Search for coefficients of monomial multiples of the premises whose sum
is the target minus a constant. Check that identity by convolution, then
require an actual simultaneous solution. Neither sampling nor an empty
solution set can establish an answer.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations_with_replacement
from math import prod

from core.reasoning.quadratic_witness import Scalar, Surd, evaluate_exact, multiply, plus, roots, valid

type Powers = tuple[int, ...]
type Polynomial = Mapping[Powers, int]
type _Row = dict[Powers, Fraction]
type _Source = tuple[int, Powers]
type _Trace = dict[_Source, Fraction]

_MAX_DEGREE = 8
_MAX_ROWS = 448
_MAX_BITS = 768


@dataclass(frozen=True, slots=True)
class PolynomialValue:
    value: Fraction
    point: tuple[Scalar, ...]
    multiples: tuple[tuple[int, Powers, Fraction], ...]
    power: int = 1

    def as_dict(self) -> dict[str, object]:
        record = {
            "value": str(self.value), "point": list(map(str, self.point)), "power": self.power,
            "multiples": [[index, list(powers), str(coefficient)] for index, powers, coefficient in self.multiples],
        }
        if any(type(x) is Surd for x in self.point):
            record["coordinates"] = [
                [str(x.base), str(x.scale), x.radicand] if type(x) is Surd else [str(x), "0", 1]
                for x in self.point
            ]
        return record


def _bounded(x: Fraction) -> bool:
    return type(x) is Fraction and max(x.numerator.bit_length(), x.denominator.bit_length()) <= _MAX_BITS


def _valid(powers: Powers, width: int) -> bool:
    return (type(powers) is tuple and len(powers) == width
            and all(type(p) is int and 0 <= p <= _MAX_DEGREE for p in powers)
            and sum(powers) <= _MAX_DEGREE)


def _admitted(premises: tuple[Polynomial, ...], target: Polynomial, width: int) -> bool:
    return (1 <= width <= 10 and 1 <= len(premises) <= 16 and
            all(len(row) <= 96 and all(_valid(p, width) and type(c) is int and c and c.bit_length() <= 256
                                       for p, c in row.items()) for row in (*premises, target)))


def _evaluate(row: Polynomial, at: tuple[Scalar, ...]) -> Fraction | None:
    if any(type(x) is Surd for x in at):
        return evaluate_exact(row, at)
    return sum((c * prod(x**d for x, d in zip(at, powers, strict=True) if d)
                for powers, c in row.items()), Fraction())


def verifies_polynomial_value(
    premises: tuple[Polynomial, ...], target: Polynomial, proof: PolynomialValue,
) -> bool:
    """Verify a real witness and a universal identity without re-running elimination."""
    width = len(proof.point)
    if (not _admitted(premises, target, width) or not _bounded(proof.value)
            or not all(valid(x, _MAX_BITS) for x in proof.point) or len(proof.multiples) > _MAX_ROWS):
        return False
    if any(_evaluate(row, proof.point) != 0 for row in premises) or _evaluate(target, proof.point) != proof.value:
        return False
    if type(proof.power) is not int or proof.power not in (1, 2):
        return False
    check: _Row = {}
    for index, exponents, scalar in proof.multiples:
        if (type(index) is not int or not 0 <= index < len(premises)
                or not _valid(exponents, width) or not _bounded(scalar)):
            return False
        for powers, coefficient in premises[index].items():
            key = tuple(a + b for a, b in zip(exponents, powers, strict=True))
            if sum(key) > _MAX_DEGREE:
                return False
            check[key] = check.get(key, Fraction()) + coefficient * scalar
            if not _bounded(check[key]):
                return False
    zero = (0,) * width
    residual = {p: Fraction(c) for p, c in target.items()}
    residual[zero] = residual.get(zero, Fraction()) - proof.value
    if proof.power == 2:
        squared: _Row = {}
        for left, a in residual.items():
            for right, b in residual.items():
                key = tuple(i + j for i, j in zip(left, right, strict=True))
                squared[key] = squared.get(key, Fraction()) + a * b
        residual = squared
    return {p: c for p, c in check.items() if c} == {p: c for p, c in residual.items() if c}


@dataclass(slots=True)
class _Budget:
    left: int = 80_000

    def spend(self, n: int) -> None:
        self.left -= n
        if self.left < 0:
            raise _LimitError


class _LimitError(Exception):
    pass


def _add[K](a: dict[K, Fraction], b: dict[K, Fraction], scale: Fraction, budget: _Budget) -> None:
    budget.spend(1 + len(b))
    for key, coefficient in b.items():
        value = a.get(key, 0) + scale * coefficient
        if not _bounded(value):
            raise _LimitError
        if value:
            a[key] = value
        else:
            a.pop(key, None)


type _Substitution = dict[Powers, Scalar]


def _point(rows: tuple[Mapping[Powers, Scalar], ...], unbound: tuple[int, ...], known: dict[int, Scalar],
           budget: _Budget) -> tuple[Scalar, ...] | None:
    """Find a point by triangular substitution. Failure says nothing about feasibility."""
    narrowed: list[_Substitution] = []
    choice = None
    fields = tuple(dict.fromkeys(x.radicand for x in known.values() if type(x) is Surd))
    for row in rows:
        budget.spend(3 * len(row) + 1)
        reduced: _Substitution = {}
        for powers, coefficient in row.items():
            value = coefficient
            for i, x in known.items():
                for _ in range(powers[i]):
                    value = multiply(value, x)
            key = tuple(0 if i in known else d for i, d in enumerate(powers))
            value = plus(reduced.get(key, Fraction()), value)
            if not valid(value, _MAX_BITS):
                raise _LimitError
            if value:
                reduced[key] = value
            else:
                reduced.pop(key, None)
        if not reduced:
            continue
        active = {i for p in reduced for i in unbound if p[i]}
        if not active:
            return None
        narrowed.append(reduced)
        if len(active) == 1:
            i, = active
            degree = max(p[i] for p in reduced)
            if degree <= 2 and (choice is None or degree < choice[0]):
                choice = degree, i, {p[i]: c for p, c in reduced.items()}
    if not narrowed:
        return tuple(known.get(i, Fraction()) for i in range(len(known) + len(unbound)))
    if choice:
        _, axis, polynomial = choice
        options = roots(polynomial, fields)
    else:
        # Free coordinates need only one extension. These probes never
        # participate in the proof of uniqueness.
        axis = unbound[-1]
        options = (Fraction(0), Fraction(1), Fraction(-1))
    rest = tuple(i for i in unbound if i != axis)
    for value in options:
        if valid(value, _MAX_BITS):
            found = _point(tuple(narrowed), rest, {**known, axis: value}, budget)
            if found is not None:
                return found
    return None


def _order(powers: Powers) -> tuple[int, Powers]:
    return sum(powers), powers


def _search(premises: tuple[Polynomial, ...], target: Polynomial, width: int) -> PolynomialValue | None:
    budget = _Budget()
    basis: dict[Powers, tuple[_Row, _Trace]] = {}
    zero = (0,) * width

    def reduce_row(row: _Row, trace: _Trace) -> None:
        while row:
            budget.spend(len(row))
            lead = max(row, key=_order)
            if lead not in basis:
                return
            other, source = basis[lead]
            scale = -row[lead] / other[lead]
            _add(row, other, scale, budget)
            _add(trace, source, scale, budget)

    # Generate the bounded Macaulay matrix by degree. Keep traces only
    # for independent rows and stop as soon as both checks can succeed.
    generated = 0
    point = None
    square = None
    for degree in range(1, _MAX_DEGREE + 1):
        for index, premise in enumerate(premises):
            if not premise:
                continue
            original = max(map(sum, premise))
            if original == 0:
                return None
            if original > degree:
                continue
            for axes in combinations_with_replacement(range(width), degree - original):
                generated += 1
                if generated > _MAX_ROWS:
                    return None
                shift = tuple(axes.count(i) for i in range(width))
                row = {tuple(a+b for a, b in zip(p, shift, strict=True)): Fraction(c) for p, c in premise.items()}
                trace = {(index, shift): Fraction(1)}
                reduce_row(row, trace)
                if row:
                    lead = max(row, key=_order)
                    if lead == zero:
                        return None
                    basis[lead] = row, trace
        if any(sum(p) > degree for poly in (*premises, target) for p in poly):
            continue
        remainder = {p: Fraction(c) for p, c in target.items()}
        sources: _Trace = {}
        reduce_row(remainder, sources)
        power = 1
        if remainder.keys() - {zero}:
            # Repeated roots can force a value although its linear
            # residual is outside the ideal. A square vanishes only at zero.
            if any(2 * sum(p) > degree for p in target):
                continue
            power = 2
        if point is None:
            try:
                point = _point(tuple(row for row, _ in basis.values()), tuple(range(width)), {}, budget)
            except ArithmeticError:
                # A monomial multiple can mix otherwise independent
                # radicals. The original equations suffice for existence.
                rows = tuple({p: Fraction(c) for p, c in eq.items()} for eq in premises)
                point = _point(rows, tuple(range(width)), {}, budget)
        if point is None:
            continue
        value = _evaluate(target, point)
        if value is None:
            return None
        if power == 2:
            if square is None:
                difference = {p: Fraction(c) for p, c in target.items()}
                _add(difference, {zero: value}, Fraction(-1), budget)
                square = {}
                for p, c in difference.items():
                    shifted = {tuple(i+j for i, j in zip(p, q, strict=True)): a for q, a in difference.items()}
                    _add(square, shifted, c, budget)
            remainder, sources = square.copy(), {}
            reduce_row(remainder, sources)
            if remainder:
                continue
        return PolynomialValue(value, point, tuple((i, p, -c) for (i, p), c in sorted(sources.items())), power)
    return None


def prove_polynomial_value(
    premises: tuple[Polynomial, ...], target: Polynomial, width: int,
) -> PolynomialValue | None:
    if not _admitted(premises, target, width):
        return None
    try:
        proof = _search(premises, target, width)
    except (_LimitError, ArithmeticError):
        return None
    return proof if proof and verifies_polynomial_value(premises, target, proof) else None
