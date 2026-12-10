"""Prove integer extrema with one-step differences and exact polynomials."""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from math import comb

from core.cognition.floor_classes import OpenFloorProgram
from core.cognition.floor_polynomial import Monomial, multiaffine_box_bounds, polynomial_floor_form
from core.cognition.integer_possibilities import IntegerChoices, IntegerProgressions, choices_size
from core.cognition.the_floor_she_stands_on import (
    ARITHMETIC,
    FloorResourceLimit,
    OutOfFuel,
    Stuck,
    _Meter,
    run,
)

_Bounds = tuple[int, int]


def _add(one: _Bounds, other: _Bounds) -> _Bounds:
    return one[0] + other[0], one[1] + other[1]


def _subtract(one: _Bounds, other: _Bounds) -> _Bounds:
    return one[0] - other[1], one[1] - other[0]


def _multiply(one: _Bounds, other: _Bounds) -> _Bounds:
    corner = tuple(a * b for a in one for b in other)
    return min(corner), max(corner)


def _power_bounds(bounds: _Bounds, exponent: int, meter: _Meter) -> _Bounds:
    lo, hi = bounds
    # Charge the expanded power before allocating it, even when no bit
    # limit was set by the caller.
    bits_per_factor = max(abs(lo), abs(hi)).bit_length()
    meter.step(1 + exponent * bits_per_factor)
    if meter.integer_bits is not None and exponent * max(0, bits_per_factor - 1) >= meter.integer_bits:
        raise FloorResourceLimit("a polynomial difference exceeds the integer budget")
    ends = (meter.check_value(lo**exponent), meter.check_value(hi**exponent))
    return (0 if exponent and exponent % 2 == 0 and lo <= 0 <= hi else min(ends), max(ends))


@dataclass(frozen=True, slots=True)
class _Difference:
    before: _Bounds
    after: _Bounds
    delta: _Bounds


class _UnprovedExtremumError(Exception):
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
        raise _UnprovedExtremumError

    def truth(self, value: object) -> bool:
        part = self.term(value)
        lower = min(part.before[0], part.after[0])
        upper = max(part.before[1], part.after[1])
        if lower == upper == 0:
            return False
        if lower > 0 or upper < 0:
            return True
        raise _UnprovedExtremumError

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
            raise _UnprovedExtremumError
        else:
            raise _UnprovedExtremumError
        self.meter.step()
        for span in (result.before, result.after, result.delta):
            for bound in span:
                self.meter.check_value(bound)
        return result


def monotone_extremizing_assignment(
    program: OpenFloorProgram, bounds: Mapping[str, IntegerChoices], objectives: Mapping[str, bool], *, meter: _Meter,
    normalise: bool = False,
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
                try:
                    difference = algebra.term(run(program.code, env, meter=meter)).delta
                except _UnprovedExtremumError:
                    difference = None
                finally:
                    meter.algebra = None
                if difference is None or difference[0] < 0 < difference[1]:
                    if not normalise:
                        return None
                    difference = _normalised_difference(program, spans, current, meter)
                    if difference is None or difference[0] < 0 < difference[1]:
                        return None
                if (difference[0] >= 0 and difference[1] > 0 and maximize) or (difference[0] < 0 and not maximize):
                    endpoint = hi
            result[current] = endpoint
            spans[current] = endpoint, endpoint
    except (_UnprovedExtremumError, FloorResourceLimit, Stuck):
        return None
    finally:
        meter.algebra = None
    value = run(program.code, tuple(result[name] for name in reversed(program.scope)), meter=meter)
    return (value, result) if type(value) is int else None


def _probe_polynomial(
    program: OpenFloorProgram, values: tuple[int | None, ...], meter: _Meter,
    *, origins: tuple[int, ...] = (),
) -> dict[Monomial, int] | None:
    # Reserve work for other exact solving methods if normalization grows too large.
    probe = _Meter((meter.limit - meter.used) // 4, integer_bits=meter.integer_bits)
    try:
        return polynomial_floor_form(program.code, values, meter=probe, origins=origins)
    except OutOfFuel:
        return None
    finally:
        meter.step(probe.used)


def _normalised_difference(
    program: OpenFloorProgram, bounds: Mapping[str, _Bounds], axis: str, meter: _Meter,
) -> _Bounds | None:
    """Prove the sign of a discrete difference after exact polynomial cancellation."""
    ordered = tuple(bounds[name] for name in reversed(program.scope))
    varying = tuple(name for name in reversed(program.scope) if bounds[name][0] != bounds[name][1])
    source = _probe_polynomial(program, tuple(lo if lo == hi else None for lo, hi in ordered), meter)
    if source is None:
        return None
    coordinate = varying.index(axis)
    domains = tuple((bounds[name][0], bounds[name][1] - (name == axis)) for name in varying)
    difference: dict[Monomial, int] = {}
    for powers, coefficient in source.items():
        exponent = powers[coordinate]
        # (x+1)^n - x^n. Collect equal powers before taking bounds.
        meter.step((1 + len(varying)) * (1 + exponent))
        for power in range(exponent):
            monomial = (*powers[:coordinate], power, *powers[coordinate + 1:])
            amount = meter.check_value(coefficient * comb(exponent, power))
            difference[monomial] = meter.check_value(difference.get(monomial, 0) + amount)
    total = (0, 0)
    for powers, coefficient in difference.items():
        if not coefficient:
            continue
        term = (coefficient, coefficient)
        for domain, exponent in zip(domains, powers, strict=True):
            if exponent:
                term = tuple(map(meter.check_value, _multiply(term, _power_bounds(domain, exponent, meter))))
        total = tuple(map(meter.check_value, _add(total, term)))
    if total[0] < 0 < total[1]:
        # Test the shared variable assignments only after the cheaper
        # independent term bounds fail. Keep work for other proof methods.
        probe = _Meter((meter.limit - meter.used) // 4, integer_bits=meter.integer_bits)
        try:
            exact = multiaffine_box_bounds(difference, domains, meter=probe)
        except (OutOfFuel, FloorResourceLimit):
            exact = None
        finally:
            meter.step(probe.used)
        if exact is not None:
            return exact
    return total


def _coordinate_origin(domain: IntegerChoices, meter: _Meter) -> int:
    """Use a nearby origin without expanding a range."""
    if isinstance(domain, range):
        first, last = domain[0], domain[-1]
    elif isinstance(domain, IntegerProgressions):
        first, last = domain.pieces[0][0], domain.pieces[-1][-1]
    else:
        meter.step(2 * len(domain))
        first, last = min(domain), max(domain)
    return first if first > 0 else min(0, last)


def _quadratic_points(
    choices: IntegerChoices, slope: int, curvature: int, maximize: bool, meter: _Meter, *, origin: int = 0,
) -> Iterable[int]:
    """Yield endpoints and, where it can improve them, points beside the vertex."""
    if isinstance(choices, frozenset):
        meter.step(len(choices))
        yield from choices
        return
    pieces = choices.pieces if isinstance(choices, IntegerProgressions) else (choices,)
    for part in pieces:
        meter.step()
        last = choices_size(part) - 1
        indices = {0, last}
        if curvature and (curvature < 0) == maximize:
            # Express -slope/(2*curvature) in progression coordinates,
            # so rounding and clamping never convert a large integer to float.
            vertex = -(slope + 2 * curvature * (part.start - origin)) // (2 * curvature * part.step)
            indices.update(max(0, min(last, index)) for index in (vertex, vertex + 1))
        for index in sorted(indices):
            meter.step()
            yield part[index]


def separable_quadratic_assignment(
    program: OpenFloorProgram, domains: Mapping[str, IntegerChoices], objectives: Mapping[str, bool], *, meter: _Meter,
) -> tuple[int, dict[str, int]] | None:
    """Discover independent axes after cancellation and solve their ordered objectives exactly."""
    meter.step(len(domains))
    assignment = {name: next(iter(values)) for name, values in domains.items() if choices_size(values) == 1}
    order = tuple(reversed(program.scope))
    axes = tuple(name for name in order if name not in assignment)
    origins = {name: _coordinate_origin(domains[name], meter) for name in axes}
    form = _probe_polynomial(program, tuple(assignment.get(name) for name in order), meter,
                             origins=tuple(origins.values()))
    if form is None:
        return None
    coefficients: dict[tuple[str, int], int] = {}
    constant = (0,) * len(axes)
    expected = form.get(constant, 0)
    for powers, coefficient in form.items():
        meter.step(len(axes))
        support = [(axis, power) for axis, power in zip(axes, powers, strict=True) if power]
        if support:
            if len(support) != 1 or support[0][1] > 2:
                return None
            coefficients[support[0]] = coefficient
    try:
        for axis in axes:
            slope = coefficients.get((axis, 1), 0)
            curvature = coefficients.get((axis, 2), 0)
            maximize = objectives[axis]
            direction = -1 if maximize else 1
            origin = origins[axis]
            offsets = (point - origin for point in
                       _quadratic_points(domains[axis], slope, curvature, maximize, meter, origin=origin))
            optimum, best_offset = min(
                (direction * meter.check_value(offset * (offset * curvature + slope)), offset)
                for offset in offsets
            )
            assignment[axis] = origin + best_offset
            expected = meter.check_value(expected + direction * optimum)
        witnessed = run(program.code, tuple(assignment[name] for name in order), meter=meter)
    except FloorResourceLimit:
        # A representation may exhaust the bit budget while other solving
        # methods can still prove the same payoff inside its actual domain.
        return None
    return (expected, assignment) if type(witnessed) is int and witnessed == expected else None


def _quadratic_extremum(
    program: OpenFloorProgram, choices: range | IntegerProgressions, *, name: str, fixed: Mapping[str, int],
    maximize: bool, meter: _Meter,
) -> tuple[int, dict[str, int], int] | None:
    """Prove a degree bound and check only endpoints and integers beside the vertex."""
    values = tuple(None if key == name else fixed[key] for key in reversed(program.scope))
    origin = _coordinate_origin(choices, meter)
    form = _probe_polynomial(program, values, meter, origins=(origin,))
    if form is None or any(power > 2 for (power,) in form):
        return None
    best: tuple[int, int] | None = None
    evaluations = 0
    for point in _quadratic_points(choices, form.get((1,), 0), form.get((2,), 0), maximize, meter, origin=origin):
        meter.step(len(program.scope))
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
    quadratic = _quadratic_extremum(program, choices, name=name, fixed=given, maximize=maximize, meter=meter)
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
