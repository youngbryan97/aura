"""Prove exact integer monotonicity by bounding one-step differences."""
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


class _UnprovedDifference(Exception):
    """The Floor expression is outside the supported difference algebra."""


@dataclass(frozen=True, slots=True)
class _DifferenceAlgebra:
    meter: _Meter

    @staticmethod
    def term(value: object) -> _Difference:
        if type(value) is int:
            return _Difference((value, value), (value, value), (0, 0))
        if isinstance(value, _Difference):
            return value
        raise _UnprovedDifference

    def truth(self, value: object) -> bool:
        part = self.term(value)
        lower = min(part.before[0], part.after[0])
        upper = max(part.before[1], part.after[1])
        if lower == upper == 0:
            return False
        if lower > 0 or upper < 0:
            return True
        raise _UnprovedDifference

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
            raise _UnprovedDifference
        else:
            raise _UnprovedDifference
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
    except (_UnprovedDifference, FloorResourceLimit, Stuck):
        return None
    finally:
        meter.algebra = None
    value = run(program.code, tuple(result[name] for name in reversed(program.scope)), meter=meter)
    return (value, result) if type(value) is int else None


def piecewise_integer_extremum(
    program: OpenFloorProgram, choices: range | IntegerProgressions, *, maximize: bool, meter: _Meter,
) -> tuple[int, dict[str, int], int] | None:
    """Refine only unsigned difference intervals, then compare exact local extrema."""
    (name,) = program.scope
    pieces = choices.pieces if isinstance(choices, IntegerProgressions) else (choices,)
    meter.step(len(pieces))
    pending = list(reversed(pieces))
    bound: int | None = None
    winner = evaluations = 0
    while pending:
        meter.step()
        piece = pending.pop()
        settled = monotone_extremizing_assignment(program, {name: piece}, {name: maximize}, meter=meter)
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
    return (bound, {name: winner}, evaluations) if bound is not None else None
