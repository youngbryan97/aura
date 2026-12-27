"""Lower geometric relationships to exact identities over the coordinates.

Unknowns are simultaneous, so a midpoint can determine either endpoint.
Every requested coordinate or scalar needs a proof over all solutions and
a common example satisfying the entire set. Only generated numeric symbols
are ever passed to the arithmetic compiler.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations
from math import isqrt
from typing import Any

from core.cognition.floor_polynomial import polynomial_in_scope
from core.cognition.the_floor_she_stands_on import FloorResourceLimit, OutOfFuel, Stuck, _Meter
from core.reasoning.arithmetic_on_the_floor import compile_open_integer_expression
from core.reasoning.polynomial_consequence import Polynomial, PolynomialValue, prove_polynomial_value

type Point = tuple[str, ...]
type Span = tuple[int, int]
AXES = ("x", "y", "z", "w", "u", "v")


@dataclass(frozen=True, slots=True)
class Relation:
    kind: str
    names: tuple[str, ...]
    numbers: tuple[Fraction, ...]
    source: Span


@dataclass(frozen=True, slots=True)
class PointProof:
    value: str
    explanation: str
    evidence: dict[str, Any]


def _delta(a: Point, b: Point) -> Point:
    return tuple(f"({u}-{v})" for u, v in zip(a, b, strict=True))


def _dot(a: Point, b: Point) -> str:
    return "(" + "+".join(f"{u}*{v}" for u, v in zip(a, b, strict=True)) + ")"


def _minors(a: Point, b: Point) -> tuple[str, ...]:
    """Components of the exterior product in every coordinate plane."""
    return tuple(f"({a[i]}*{b[j]}-{a[j]}*{b[i]})" for i, j in combinations(range(len(a)), 2))


def _distance_squared(a: Point, b: Point) -> str:
    vector = _delta(a, b)
    return _dot(vector, vector)


def _equations(row: Relation, points: tuple[Point, ...]) -> tuple[str, ...]:
    match row.kind, points, row.numbers:
        case "at", (a,), coordinates if len(a) == len(coordinates):
            return tuple(f"{v}*{n.denominator}-{n.numerator}" for v, n in zip(a, coordinates, strict=True))
        case "mean", (centre, *items), () if 2 <= len(items) <= 4:
            return tuple(f"{len(items)}*{centre[i]}-" + "-".join(v[i] for v in items) for i in range(len(centre)))
        case "offset", (a, b), coordinates if len(a) == len(coordinates):
            return tuple(f"({u}-{v})*{n.denominator}-{n.numerator}"
                         for u, v, n in zip(a, b, coordinates, strict=True))
        case "distance", (a, b), (length,) if length >= 0:
            return (f"{_distance_squared(a, b)}*{length.denominator**2}-{length.numerator**2}",)
        case "equal_distance", (a, b, c), ():
            return (f"{_distance_squared(a, b)}-{_distance_squared(a, c)}",)
        case "collinear", (a, b, c), ():
            return _minors(_delta(a, b), _delta(a, c))
        case "projection", (foot, original, u, v), ():
            line = _delta(u, v)
            return (*_minors(_delta(foot, v), line), _dot(_delta(foot, original), line))
        case "reflection", (image, original, u, v), ():
            line = _delta(u, v)
            moved = tuple(f"({a}+{b}-2*{c})" for a, b, c in zip(image, original, v, strict=True))
            return (*_minors(moved, line), _dot(_delta(image, original), line))
        case _:
            raise ValueError("Unsupported constraint or missing operands.")


def _requested(kind: str, points: tuple[Point, ...]) -> tuple[str, ...]:
    match kind, points:
        case "position", (a,):
            return a
        case "midpoint", (a, b):
            return tuple(f"{u}+{v}" for u, v in zip(a, b, strict=True))
        case ("distance" | "squared_distance"), (a, b):
            return (_distance_squared(a, b),)
        case "area", (a, b, c):
            return _minors(_delta(b, a), _delta(c, a))
        case axis, (a,) if axis in AXES[:len(a)]:
            return (a[AXES.index(axis)],)
        case _:
            raise ValueError("Unsupported quantity or missing operands.")


def _answer(kind: str, values: tuple[Fraction, ...]) -> tuple[str, str]:
    if kind == "area":
        square = sum((value**2 for value in values), Fraction()) / 4
        if not square:
            raise ValueError("A triangle needs three noncollinear points.")
        if len(values) == 1:
            return str(abs(values[0])/2), f"The signed determinant is {values[0]}. Half its magnitude gives the area."
        return _square_root(square), f"The squared area is {square}, one quarter of the sum of the squared minors."
    if kind in {"midpoint", "position"}:
        divisor = 2 if kind == "midpoint" else 1
        point = ", ".join(str(value / divisor) for value in values)
        return f"({point})", "The coordinates are fixed by the stated relationships."
    v, = values
    if kind == "distance":
        if v < 0:
            raise ValueError("A squared length cannot be negative.")
        return _square_root(v), f"The squared coordinate differences add to {v}."
    return str(v), "The indicated value is the same for every solution of the stated relationships."


def _square_root(value: Fraction) -> str:
    root = Fraction(isqrt(value.numerator), isqrt(value.denominator))
    return str(root) if root**2 == value else f"√({value})"


def _solve(rows: tuple[Relation, ...], request: Relation) -> PointProof | None:
    names = tuple(dict.fromkeys(name for row in rows for name in row.names))
    if (not 1 <= len(names) <= 5 or not 1 <= len(rows) <= 16 or request.numbers
            or not set(request.names) <= set(names)
            or any(not name or len(name) > 48 for name in names)
            or any(type(n) is not Fraction or max(n.numerator.bit_length(), n.denominator.bit_length()) > 64
                   for r in rows for n in r.numbers)):
        return None
    dimensions = {len(row.numbers) for row in rows if row.kind in ("at", "offset")}
    if len(dimensions) > 1:
        return None
    dimension = next(iter(dimensions), 2)
    if not 2 <= dimension <= len(AXES) or len(names) * dimension > 10:
        return None
    points = {name: tuple(f"{axis}{i}" for axis in AXES[:dimension]) for i, name in enumerate(names)}
    scope = tuple(v for p in points.values() for v in p)
    meter = _Meter(40_000, integer_bits=256)

    def polynomial(expression: str) -> Polynomial:
        program = compile_open_integer_expression(expression, scope=scope)
        if not program:
            raise ValueError("Incomplete coordinate program.")
        form = polynomial_in_scope(program.code, program.scope, meter=meter)
        if form is None:
            raise ValueError("The expression was not polynomial.")
        return form

    premises = []
    evidence = []
    line_lengths = []
    for row in rows:
        operands = tuple(points[name] for name in row.names)
        expressions = _equations(row, operands)
        if row.kind in {"projection", "reflection"}:
            line_lengths.append(_distance_squared(*operands[-2:]))
        premises.extend(polynomial(expr) for expr in expressions)
        evidence.append({"source": list(row.source), "equations": list(expressions)})
    targets = _requested(request.kind, tuple(points[name] for name in request.names))
    proofs: list[PolynomialValue] = []
    for expr in [*targets, *line_lengths]:
        proof = prove_polynomial_value(tuple(premises), polynomial(expr), len(scope))
        if not proof or (proofs and proofs[0].point != proof.point):
            return None
        proofs.append(proof)
    if any(proof.value <= 0 for proof in proofs[len(targets):]):
        return None
    values = tuple(proof.value for proof in proofs[:len(targets)])
    answer, why = _answer(request.kind, values)
    witness = proofs[0].point
    example = [f"{name} = (" + ", ".join(map(str, witness[i:i + dimension])) + ")"
               for i, name in zip(range(0, len(witness), dimension), names, strict=True)]
    how = why + " One consistent placement is " + ", ".join(example) + "."
    return PointProof(answer, how, {
        "coordinates": {k: list(v) for k, v in points.items()}, "premises": evidence,
        "quantity": request.kind, "targets": list(targets), "line_checks": line_lengths,
        "proofs": [proof.as_dict() for proof in proofs],
    })


def solve_point_constraints(rows: tuple[Relation, ...], request: Relation) -> PointProof | None:
    try:
        return _solve(rows, request)
    except (ValueError, ArithmeticError, FloorResourceLimit, OutOfFuel, Stuck, RecursionError):
        return None
