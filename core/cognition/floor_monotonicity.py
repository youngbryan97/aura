"""Prove integer extrema with one-step differences and exact polynomials."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from core.cognition.floor_classes import OpenFloorProgram
from core.cognition.integer_possibilities import IntegerChoices, IntegerProgressions, choices_size
from core.cognition.the_floor_she_stands_on import ARITHMETIC, FloorResourceLimit, Stuck, _Meter, run

_Bounds = tuple[int, int]


def _add(one: _Bounds, other: _Bounds) -> _Bounds:
    return one[0] + other[0], one[1] + other[1]


def _subtract(one: _Bounds, other: _Bounds) -> _Bounds:
    return one[0] - other[1], one[1] - other[0]


def _multiply(one: _Bounds, other: _Bounds) -> _Bounds:
    corner = tuple(a * b for a in one for b in other)
    return min(corner), max(corner)


@dataclass(frozen=True, slots=True)
class _Difference:
    before: _Bounds
    after: _Bounds
    delta: _Bounds


class _UnprovedExtremum(Exception):
    """The Floor expression is outside the current abstract algebra."""


@dataclass(frozen=True, slots=True)
class _DifferenceAlgebra:
    meter: _Meter

    @staticmethod
    def term(value: object) -> _Difference:
        if type(value) is int:
            return _Difference((value, value), (value, value), (0, 0))
        if isinstance(value, _Difference):
            return value
        raise _UnprovedExtremum

    def truth(self, value: object) -> bool:
        part = self.term(value)
        lower = min(part.before[0], part.after[0])
        upper = max(part.before[1], part.after[1])
        if lower == upper == 0:
            return False
        if lower > 0 or upper < 0:
            return True
        raise _UnprovedExtremum

    def compute(self, head: str, left: object, right: object) -> int | _Difference:
        if type(left) is int and type(right) is int:
            return ARITHMETIC[head](left, right)
        a, b = self.term(left), self.term(right)
        if head == "plus":
            result = _Difference(_add(a.before, b.before), _add(a.after, b.after), _add(a.delta, b.delta))
        elif head == "minus":
            result = _Difference(_subtract(a.before, b.before), _subtract(a.after, b.after), _subtract(a.delta, b.delta))
        elif head == "times":
            # Exact discrete product rule: Δ(ab) = Δ(a)·b + a'·Δ(b).
            delta = _add(_multiply(a.delta, b.before), _multiply(a.after, b.delta))
            result = _Difference(_multiply(a.before, b.before), _multiply(a.after, b.after), delta)
        elif head in {"below", "same as"}:
            before, after = _subtract(a.before, b.before), _subtract(a.after, b.after)
            lo, hi = min(before[0], after[0]), max(before[1], after[1])
            if head == "below" and (hi < 0 or lo >= 0):
                return int(hi < 0)
            if head == "same as" and (hi < 0 or lo > 0 or hi == lo == 0):
                return int(hi == lo == 0)
            raise _UnprovedExtremum
        else:
            raise _UnprovedExtremum
        self.meter.step()
        for span in (result.before, result.after, result.delta):
            for bound in span:
                self.meter.check_value(bound)
        return result


def monotone_extremizing_assignment(
    program: OpenFloorProgram, bounds: Mapping[str, IntegerChoices], objectives: Mapping[str, bool], *, meter: _Meter,
) -> tuple[int, dict[str, int]] | None:
    """Eliminate the last decision first when every adjacent difference has one sign.

    Earlier decisions keep their full domains during each proof. The checked
    endpoint is therefore optimal even after a different earlier choice.
    """
    spans = {}
    for name, choices in bounds.items():
        if isinstance(choices, range):
            pair = choices[0], choices[-1]
        elif isinstance(choices, IntegerProgressions):
            pair = choices.pieces[0][0], choices.pieces[-1][-1]
        else:
            meter.step(2 * len(choices))
            pair = min(choices), max(choices)
        spans[name] = tuple(map(meter.check_value, pair))

    result = {}
    algebra = _DifferenceAlgebra(meter)
    try:
        for current, maximize in reversed(tuple(objectives.items())):
            meter.step()
            lo, hi = spans[current]
            endpoint = lo
            if lo != hi:
                env = []
                for name in reversed(program.scope):
                    meter.step()
                    if name == current:
                        env.append(_Difference((lo, hi - 1), (lo + 1, hi), (1, 1)))
                    else:
                        known = spans[name]
                        env.append(known[0] if known[0] == known[1] else _Difference(known, known, (0, 0)))
                meter.algebra = algebra
                difference = algebra.term(run(program.code, env, meter=meter)).delta
                if difference[0] < 0 < difference[1]:
                    return None
                if (difference[0] >= 0 and difference[1] > 0 and maximize) or (difference[0] < 0 and not maximize):
                    endpoint = hi
            result[current] = endpoint
            spans[current] = endpoint, endpoint
    except (_UnprovedExtremum, FloorResourceLimit, Stuck):
        return None
    finally:
        meter.algebra = None
    value = run(program.code, tuple(result[name] for name in reversed(program.scope)), meter=meter)
    return (value, result) if type(value) is int else None


_Polynomial = tuple[int, int, int]


@dataclass(frozen=True, slots=True)
class _Quadratic:
    coefficients: _Polynomial


@dataclass(frozen=True, slots=True)
class _QuadraticAlgebra:
    meter: _Meter

    @staticmethod
    def coefficients(value: object) -> _Polynomial:
        if type(value) is int:
            return value, 0, 0
        if isinstance(value, _Quadratic):
            return value.coefficients
        raise _UnprovedExtremum

    def truth(self, value: object) -> bool:
        constant, linear, squared = self.coefficients(value)
        if linear or squared:
            raise _UnprovedExtremum
        return constant != 0

    def compute(self, head: str, left: object, right: object) -> int | _Quadratic:
        if type(left) is int and type(right) is int:
            return ARITHMETIC[head](left, right)
        a, b = self.coefficients(left), self.coefficients(right)
        self.meter.step()
        if head == "plus":
            coefficients = tuple(x + y for x, y in zip(a, b, strict=True))
        elif head == "minus":
            coefficients = tuple(x - y for x, y in zip(a, b, strict=True))
        elif head == "times":
            product = [0] * 5
            for i, x in enumerate(a):
                for j, y in enumerate(b):
                    product[i + j] += x * y
            if any(product[3:]):
                raise _UnprovedExtremum
            coefficients = tuple(product[:3])
        else:
            if a[1:] != (0, 0) or b[1:] != (0, 0):
                raise _UnprovedExtremum
            return ARITHMETIC[head](a[0], b[0])
        return _Quadratic(tuple(map(self.meter.check_value, coefficients)))


def _quadratic_extremum(
    program: OpenFloorProgram, pieces: tuple[range, ...], *, name: str, fixed: Mapping[str, int],
    maximize: bool, meter: _Meter,
) -> tuple[int, dict[str, int], int] | None:
    """Prove a degree bound and check only endpoints and integers beside the vertex."""
    algebra = _QuadraticAlgebra(meter)
    meter.step(len(program.scope))
    try:
        meter.algebra = algebra
        value = run(program.code, tuple(_Quadratic((0, 1, 0)) if key == name else fixed[key]
                                       for key in reversed(program.scope)), meter=meter)
        _, slope, curvature = algebra.coefficients(value)
    except (_UnprovedExtremum, FloorResourceLimit, Stuck):
        return None
    finally:
        meter.algebra = None

    best: tuple[int, int] | None = None
    evaluations = 0
    for part in pieces:
        meter.step()
        last = choices_size(part) - 1
        indices = {0, last}
        if curvature and (curvature < 0) == maximize:
            # Express -slope/(2*curvature) in progression coordinates,
            # so rounding and clamping never convert a large integer to float.
            vertex = -(slope + 2 * curvature * part.start) // (2 * curvature * part.step)
            indices.update(max(0, min(last, index)) for index in (vertex, vertex + 1))
        for index in sorted(indices):
            meter.step(len(program.scope))
            point = part[index]
            score = run(program.code, tuple(point if key == name else fixed[key]
                                            for key in reversed(program.scope)), meter=meter)
            if type(score) is not int:
                return None
            evaluations += 1
            candidate = (score if maximize else -score, -point)
            if best is None or candidate > best:
                best = candidate
    if best is None:
        return None
    score, opposite_point = best
    return (score if maximize else -score), {**fixed, name: -opposite_point}, evaluations


def piecewise_integer_extremum(
    program: OpenFloorProgram, choices: range | IntegerProgressions, *, maximize: bool, meter: _Meter,
    name: str | None = None, fixed: Mapping[str, int] | None = None,
) -> tuple[int, dict[str, int], int] | None:
    """Prove the extrema along one decision axis, with the other inputs fixed."""
    if name is None:
        (name,) = program.scope
    given = {} if fixed is None else fixed
    if name not in program.scope or {name} | given.keys() != set(program.scope) or name in given:
        raise ValueError("piecewise optimization requires one varying input and fixed values for the rest")
    pieces = choices.pieces if isinstance(choices, IntegerProgressions) else (choices,)
    meter.step(len(pieces))
    quadratic = _quadratic_extremum(program, pieces, name=name, fixed=given, maximize=maximize, meter=meter)
    if quadratic is not None:
        return quadratic
    bounds = {key: frozenset({value}) for key, value in given.items()}
    objectives = {**dict.fromkeys(given, False), name: maximize}
    pending = list(reversed(pieces))
    bound: int | None = None
    winner = evaluations = 0
    while pending:
        meter.step()
        piece = pending.pop()
        settled = monotone_extremizing_assignment(program, {**bounds, name: piece}, objectives, meter=meter)
        if settled is None:
            half = choices_size(piece) // 2
            if half == 0:
                return None
            pending.extend((piece[half:], piece[:half]))
            continue
        evaluations += 1
        amount, at = settled
        if bound is None or (amount > bound if maximize else amount < bound):
            bound, winner = amount, at[name]
    return (bound, {**given, name: winner}, evaluations) if bound is not None else None
