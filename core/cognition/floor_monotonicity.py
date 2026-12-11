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


def separable_polynomial_assignment(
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
    coefficients: dict[str, dict[Monomial, int]] = {axis: {} for axis in axes}
    constant = (0,) * len(axes)
    expected = form.get(constant, 0)
    for powers, coefficient in form.items():
        meter.step(len(axes))
        support = [(axis, power) for axis, power in zip(axes, powers, strict=True) if power]
        if support:
            if len(support) != 1:
                return None
            axis, power = support[0]
            coefficients[axis][(power,)] = coefficient
    try:
        for axis in axes:
            domain, origin = domains[axis], origins[axis]
            terms = coefficients[axis]
            degree = max((power for (power,) in terms), default=0)
            maximize = objectives[axis]
            direction = -1 if maximize else 1
            if degree <= 2:
                slope, curvature = terms.get((1,), 0), terms.get((2,), 0)
                points = _quadratic_points(domain, slope, curvature, maximize, meter, origin=origin)
                optimum, best = min(
                    (direction * meter.check_value((point - origin) * ((point - origin) * curvature + slope)), point)
                    for point in points
                )
            else:
                points = _higher_polynomial_points(terms, domain, origin, meter)
                if points is None:
                    return None
                meter.step(degree + 1)
                dense = [terms.get((power,), 0) for power in range(degree + 1)]
                optimum, best = min(
                    (direction * _polynomial_value(dense, point - origin, meter), point) for point in points
                )
            assignment[axis] = best
            expected = meter.check_value(expected + direction * optimum)
        witnessed = run(program.code, tuple(assignment[name] for name in order), meter=meter)
    except FloorResourceLimit:
        # A representation may exhaust the bit budget while other solving
        # methods can still prove the same payoff inside its actual domain.
        return None
    return (expected, assignment) if type(witnessed) is int and witnessed == expected else None


def _polynomial_value(coefficients: list[int], x: int, meter: _Meter) -> int:
    meter.step(len(coefficients))
    value = 0
    for coefficient in reversed(coefficients):
        value = meter.check_value(meter.check_value(value * x) + coefficient)
    return value


def _forward_difference(coefficients: list[int], stride: int, meter: _Meter) -> list[int]:
    degree = len(coefficients) - 1
    meter.step((degree + 1) * degree)
    powers = [1]
    for _ in range(degree):
        powers.append(meter.check_value(powers[-1] * stride))
    difference = [0] * degree
    for exponent, coefficient in enumerate(coefficients[1:], start=1):
        if not coefficient:
            continue
        for power in range(exponent):
            term = meter.check_value(coefficient * comb(exponent, power) * powers[exponent - power])
            difference[power] = meter.check_value(difference[power] + term)
    return difference


def _sign_runs(
    coefficients: list[int], start: int, stride: int, count: int, meter: _Meter,
) -> list[tuple[int, int, int]]:
    """Partition integer indices into exact negative, zero and positive runs."""
    levels = []
    while len(coefficients) > 1 and count > 1:
        levels.append((coefficients, count))
        coefficients = _forward_difference(coefficients, stride, meter)
        count -= 1
    value = _polynomial_value(coefficients, start, meter)
    runs = [(0, count, (value > 0) - (value < 0))]

    for coefficients, count in reversed(levels):
        def value_at(index: int, terms: list[int] = coefficients) -> int:
            return _polynomial_value(terms, start + index * stride, meter)

        def first_at_least(left: int, right: int, direction: int, threshold: int) -> int:
            while left < right:
                mid = (left + right) // 2
                if direction * value_at(mid) < threshold:
                    left = mid + 1
                else:
                    right = mid
            return left

        signs = []
        for left, right, direction in runs:
            meter.step()
            # Difference runs describe edges. Give each vertex to the
            # run of its outgoing edge, appending the final vertex once.
            if right == count - 1:
                right += 1
            if direction:
                zero = first_at_least(left, right, direction, 0)
                positive = first_at_least(zero, right, direction, 1)
                intervals = ((left, zero, -direction), (zero, positive, 0), (positive, right, direction))
            else:
                value = value_at(left)
                intervals = ((left, right, (value > 0) - (value < 0)),)
            for low, high, sign in intervals:
                if low == high:
                    continue
                if signs and signs[-1][2] == sign:
                    low = signs.pop()[0]
                signs.append((low, high, sign))
        runs = signs
    return runs


def _higher_polynomial_points(
    form: Mapping[Monomial, int], choices: IntegerChoices, origin: int, meter: _Meter,
) -> Iterable[int] | None:
    if isinstance(choices, frozenset):
        meter.step(len(choices))
        return choices
    probe = _Meter((meter.limit - meter.used) // 4, integer_bits=meter.integer_bits)
    try:
        degree = max(power for (power,) in form)
        probe.step(degree + 1)
        coefficients = [form.get((power,), 0) for power in range(degree + 1)]
        points = []
        for part in choices.pieces if isinstance(choices, IntegerProgressions) else (choices,):
            count = choices_size(part)
            points.append(part[0])
            if count > 1:
                difference = _forward_difference(coefficients, part.step, probe)
                runs = _sign_runs(difference, part.start - origin, part.step, count - 1, probe)
                points.extend(part[end] for _, end, _ in runs)
        return tuple(points)
    except (OutOfFuel, FloorResourceLimit):
        return None
    finally:
        meter.step(probe.used)


def _polynomial_extremum(
    program: OpenFloorProgram, choices: range | IntegerProgressions, *, name: str, fixed: Mapping[str, int],
    maximize: bool, meter: _Meter,
) -> tuple[int, dict[str, int], int] | None:
    """Check endpoints and exact turning points for a proved integer polynomial."""
    values = tuple(None if key == name else fixed[key] for key in reversed(program.scope))
    origin = _coordinate_origin(choices, meter)
    form = _probe_polynomial(program, values, meter, origins=(origin,))
    if form is None:
        return None
    if any(power > 2 for (power,) in form):
        points = _higher_polynomial_points(form, choices, origin, meter)
        if points is None:
            return None
    else:
        points = _quadratic_points(choices, form.get((1,), 0), form.get((2,), 0), maximize, meter, origin=origin)
    best: tuple[int, int] | None = None
    evaluations = 0
    for point in points:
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
    polynomial = _polynomial_extremum(program, choices, name=name, fixed=given, maximize=maximize, meter=meter)
    if polynomial is not None:
        return polynomial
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
