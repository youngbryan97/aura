"""Exact affine images over retained integer supports."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from itertools import product
from math import gcd, lcm, prod
from types import MappingProxyType

from core.cognition.integer_possibilities import (
    IntegerAffineCoordinate, IntegerChoices, IntegerPossibilities, IntegerProgressions, affine_congruence, choices_size,
)


class AffineProofLimit(RuntimeError):
    """The image or its conditioning could not be established within the proof fragment."""


class AffineCalibrationGap(AffineProofLimit):
    """The unmeasured directions of a consistent incomplete calibration."""

    def __init__(self, rank: int, directions: tuple[AffineExpression, ...]) -> None:
        super().__init__("the calibration pairs do not span every source direction")
        self.rank = rank
        self.directions = directions


class AffineSymmetryRefutation(RuntimeError):
    """A retained point whose image lies outside the visible affine frame."""

    def __init__(self, point: dict[str, int]) -> None:
        super().__init__("the transformation sends a retained state outside the current affine frame")
        self.point = point


@dataclass(slots=True)
class AffineWork:
    remaining: int
    max_bits: int
    spent: int = 0

    def charge(self, amount: int) -> None:
        if amount > self.remaining:
            raise AffineProofLimit("coupled affine proof exceeded the computation budget")
        self.remaining -= amount
        self.spent += amount

    def check(self, *values: int) -> None:
        if any(value.bit_length() > self.max_bits for value in values):
            raise AffineProofLimit("coupled affine proof exceeded the integer budget")


def _reduced_rows(
    rows: Sequence[Sequence[int]], columns: int, work: AffineWork,
) -> tuple[list[list[Fraction]], tuple[int, ...]]:
    """Reduce an exact matrix while charging for row operations."""
    result = [[Fraction(value) for value in row] for row in rows]
    width = len(result[0]) if result else columns
    pivots = []
    for column in range(columns):
        at = len(pivots)
        work.charge(len(result))
        pivot = next((index for index in range(at, len(result)) if result[index][column]), None)
        if pivot is None:
            continue
        work.charge(width)
        divisor = result[pivot][column]
        result[at], result[pivot] = result[pivot], result[at]
        result[at] = [value / divisor for value in result[at]]
        for value in result[at]:
            work.check(value.numerator, value.denominator)
        for index, row in enumerate(result):
            if index == at or not row[column]:
                continue
            work.charge(width)
            factor = row[column]
            result[index] = [left - factor * right for left, right in zip(row, result[at], strict=True)]
            for value in result[index]:
                work.check(value.numerator, value.denominator)
        pivots.append(column)
    return result, tuple(pivots)



def require_injective_integer_frame(rows: Sequence[Sequence[int]], axes: int, work: AffineWork) -> None:
    """Prove that the map cannot identify two different source coordinates."""
    if len(rows) < axes or any(len(row) != axes for row in rows):
        raise ValueError("the coordinate map must have one column per source axis and enough output axes")
    work.charge(len(rows) * axes)
    work.check(*(value for row in rows for value in row))
    _, pivots = _reduced_rows(rows, axes, work)
    if len(pivots) != axes:
        raise ValueError("the coordinate map merges distinct source positions")

def _bounds(axis: IntegerChoices) -> tuple[int, int]:
    if isinstance(axis, IntegerProgressions):
        return axis.pieces[0][0], axis.pieces[-1][-1]
    if isinstance(axis, range):
        return axis[0], axis[-1]
    return min(axis), max(axis)


@dataclass(frozen=True, slots=True)
class AffineExpression:
    terms: tuple[tuple[str, int], ...]
    offset: int

    def bounds(self, domains: Mapping[str, IntegerChoices], work: AffineWork) -> tuple[int, int]:
        low = high = self.offset
        for name, coefficient in self.terms:
            axis = domains[name]
            work.charge(len(axis) if isinstance(axis, frozenset) else 1)
            first, last = _bounds(axis)
            a, b = first * coefficient, last * coefficient
            work.check(a, b)
            low += min(a, b)
            high += max(a, b)
            work.check(low, high)
        return low, high


def infer_integer_affine_coordinates(
    inputs: tuple[str, ...], outputs: tuple[str, ...],
    anchors: Sequence[tuple[Mapping[str, int], Mapping[str, int]]], work: AffineWork,
) -> dict[str, AffineExpression]:
    """Determine the unique integer-coefficient affine map through the supplied pairs."""
    if any(before.keys() != set(inputs) or after.keys() != set(outputs) for before, after in anchors):
        raise ValueError("each calibration pair needs every input and output coordinate")
    width = len(inputs) + 1
    work.charge(len(anchors) * (width + len(outputs)))
    rows = [[*(before[name] for name in inputs), 1, *(after[name] for name in outputs)]
            for before, after in anchors]
    for row in rows:
        work.check(*row)
    reduced, pivots = _reduced_rows(rows, width, work)
    if any(any(row[width:]) for row in reduced[len(pivots):]):
        raise AffineProofLimit("the calibration pairs disagree with an affine coordinate map")
    if len(pivots) != width:
        directions = []
        for free in sorted(set(range(width)) - set(pivots)):
            # An affine expression in the null space vanishes at every
            # measured source position, regardless of the target readings.
            work.charge(width)
            vector = [Fraction(int(column == free)) for column in range(width)]
            for row, pivot in enumerate(pivots):
                vector[pivot] = -reduced[row][free]
            unit = lcm(*(value.denominator for value in vector))
            work.check(unit)
            weights = [int(value * unit) for value in vector]
            work.check(*weights)
            directions.append(AffineExpression(tuple(
                (axis, weight) for axis, weight in zip(inputs, weights[:-1], strict=True) if weight
            ), weights[-1]))
        raise AffineCalibrationGap(len(pivots), tuple(directions))
    coordinates = {}
    for column, name in enumerate(outputs, width):
        coefficients = [row[column] for row in reduced[:width]]
        if any(value.denominator != 1 for value in coefficients):
            raise AffineProofLimit("the calibration requires a nonintegral coordinate coefficient")
        terms = tuple((axis, int(weight)) for axis, weight in zip(inputs, coefficients[:-1], strict=True) if weight)
        coordinates[name] = AffineExpression(terms, int(coefficients[-1]))
    return coordinates


def _identity_coordinate(name: str) -> AffineExpression:
    return AffineExpression(((name, 1),), 0)


def _substitute_affine(
    expression: AffineExpression, prior: Mapping[str, AffineExpression], work: AffineWork,
    fixed: Mapping[str, int] | None = None,
) -> AffineExpression:
    work.charge(1 + len(expression.terms))
    offset = expression.offset
    work.check(offset)
    terms: dict[str, int] = {}
    for source, scale in expression.terms:
        coordinate = prior.get(source)
        if coordinate is None:
            coordinate = _identity_coordinate(source)
        work.charge(1 + len(coordinate.terms))
        offset += scale * coordinate.offset
        work.check(offset)
        for axis, weight in coordinate.terms:
            if fixed is not None and axis in fixed:
                offset += scale * weight * fixed[axis]
                work.check(offset)
            else:
                terms[axis] = terms.get(axis, 0) + scale * weight
                work.check(terms[axis])
    return AffineExpression(tuple(sorted((axis, weight) for axis, weight in terms.items() if weight)), offset)


def _signed_permutation_period(changes: Mapping[str, AffineExpression]) -> int | None:
    """Return a period of the linear part when it permutes and signs coordinates."""
    edges = {name: change.terms[0] for name, change in changes.items()
             if len(change.terms) == 1 and abs(change.terms[0][1]) == 1}
    if len(edges) != len(changes) or {source for source, _ in edges.values()} != edges.keys():
        return None

    period = 1
    visited: set[str] = set()
    for start in edges:
        if start in visited:
            continue
        axis = start
        length = 0
        sign = 1
        while axis not in visited:
            visited.add(axis)
            axis, weight = edges[axis]
            length += 1
            sign *= weight
        period = lcm(period, length if sign == 1 else 2 * length)
    return period


def repeat_affine_map(
    changes: Mapping[str, AffineExpression], applications: int, work: AffineWork,
) -> dict[str, AffineExpression]:
    """Power a total simultaneous affine map. Omitted coordinates stay fixed."""
    if applications < 1:
        raise ValueError("an affine step needs at least one application")
    work.check(applications)
    if not changes:
        return {}
    if applications.bit_length() >= 16:
        period = _signed_permutation_period(changes)
        if period is not None and 2 * period.bit_length() < applications.bit_length():
            # One full linear period leaves only a translation. Multiply its
            # drift by the number of periods and compose the short remainder.
            turns, remainder = divmod(applications, period)
            work.charge(3 * len(changes))
            translation = _power_affine_by_squaring(changes, period, work)
            trailing = _power_affine_by_squaring(changes, remainder, work)
            result = {}
            for axis in changes:
                tail = trailing.get(axis) or _identity_coordinate(axis)
                drift = turns * translation[axis].offset
                offset = drift + tail.offset
                work.check(drift, offset)
                result[axis] = AffineExpression(tail.terms, offset)
            return result
    return _power_affine_by_squaring(changes, applications, work)


def _power_affine_by_squaring(
    changes: Mapping[str, AffineExpression], applications: int, work: AffineWork,
) -> dict[str, AffineExpression]:
    power = dict(changes)
    result: dict[str, AffineExpression] = {}
    while applications:
        work.charge(1)
        if applications & 1:
            composed = {}
            for name, expression in power.items():
                composed[name] = _substitute_affine(expression, result, work)
            result.update(composed)
        applications >>= 1
        if applications:
            power = {name: _substitute_affine(expression, power, work) for name, expression in power.items()}
    return result


@dataclass(frozen=True, slots=True)
class _RationalCoordinate:
    source: str
    scale: Fraction
    offset: Fraction

    def integer_residue(self, axis: IntegerAffineCoordinate, work: AffineWork) -> tuple[int, int] | None:
        scale = self.scale * axis.scale
        offset = self.scale * axis.offset + self.offset
        unit = lcm(scale.denominator, offset.denominator)
        factor = scale.numerator * (unit // scale.denominator)
        target = -offset.numerator * (unit // offset.denominator)
        work.charge(1)
        work.check(unit, factor, target)
        return affine_congruence(factor, target, unit)


def _observed_equalities(
    conditions: Sequence[tuple[AffineExpression, int]], work: AffineWork,
) -> tuple[dict[str, int], ...]:
    """Recover coefficients of equalities proved by opposite inclusive bounds."""
    bounds = set(conditions)
    equations = []
    for expression, upper in conditions:
        work.charge(1 + len(expression.terms))
        if not expression.terms or expression.terms[0][1] < 0:
            continue
        opposite = AffineExpression(tuple((axis, -weight) for axis, weight in expression.terms), -expression.offset)
        if (opposite, -upper) in bounds:
            equations.append(dict(expression.terms))
    return tuple(equations)


def lift_integer_symmetry(
    worlds: IntegerPossibilities,
    coordinates: Mapping[str, AffineExpression],
    motion: Mapping[str, IntegerAffineCoordinate],
    work: AffineWork,
    *,
    conditions: Sequence[tuple[AffineExpression, int]] = (),
) -> dict[str, IntegerAffineCoordinate]:
    """Solve the visible motion in the free coordinates of an injective frame."""
    fixed = {name: next(iter(axis)) for name, axis in worlds.unknowns.items() if choices_size(axis) == 1}
    axes = tuple(name for name in worlds.unknowns if name not in fixed)
    visible = {}
    for name, expression in coordinates.items():
        work.charge(len(expression.terms) + len(axes) + 1)
        coefficients = dict(expression.terms)
        offset = expression.offset + sum(coefficients.get(axis, 0) * value for axis, value in fixed.items())
        work.check(offset)
        visible[name] = tuple(coefficients.get(axis, 0) for axis in axes), offset

    # If the frame is y = A*x + b and the requested motion is P*y + c,
    # solve A*G = P*A and A*d = P*b + c - b together over exact rationals.
    rows = []
    for name, (coefficients, offset) in visible.items():
        change = motion.get(name, IntegerAffineCoordinate(name, 1, 0))
        source, origin = visible[change.source]
        translation = change.scale * origin + change.offset - offset
        work.check(translation)
        work.charge(2 * len(axes) + 1)
        rows.append([*coefficients, *(change.scale * weight for weight in source), translation])
    # A lift between two retained points also preserves their measured equalities.
    for equation in _observed_equalities(conditions, work):
        work.charge(2 * len(axes) + 1)
        coefficients = [equation.get(axis, 0) for axis in axes]
        rows.append([*coefficients, *coefficients, 0])
    reduced, pivots = _reduced_rows(rows, len(axes), work)
    if len(pivots) != len(axes):
        raise AffineProofLimit("the retained affine frame has no checked inverse")
    surviving_conditions = [row[len(axes):] for row in reduced[len(pivots):] if any(row[len(axes):])]
    if surviving_conditions:
        from core.cognition.integer_affine_count import witness_affine_region

        for condition in surviving_conditions:
            work.charge(len(axes) + 1)
            denominator = lcm(*(weight.denominator for weight in condition))
            weights = tuple(int(value * denominator) for value in condition)
            work.check(denominator, *weights)
            # An inconsistent lifting equation can refute the motion only
            # at a point which also satisfies every retained reading.
            for direction in (1, -1):
                failure = AffineExpression(
                    tuple((axis, direction * weight) for axis, weight in zip(axes, weights[:-1], strict=True) if weight),
                    direction * weights[-1],
                )
                witness = witness_affine_region((*conditions, (failure, -1)), worlds, work=work)
                if witness is None:
                    continue
                point = {}
                for name, (coefficients, offset) in visible.items():
                    work.charge(len(axes) + 1)
                    point[name] = offset + sum(weight * witness[axis] for weight, axis in zip(coefficients, axes, strict=True))
                    work.check(point[name])
                raise AffineSymmetryRefutation(point)
        raise AffineProofLimit("the motion could not be transported through the retained affine frame")

    lifted = {}
    for name, row in zip(axes, reduced[:len(axes)], strict=True):
        work.charge(len(axes) + 1)
        nonzero = [(axis, weight) for axis, weight in zip(axes, row[len(axes):-1], strict=True) if weight]
        if len(nonzero) != 1 or nonzero[0][1] not in (-1, 1) or row[-1].denominator != 1:
            raise AffineProofLimit("the retained motion is not a signed affine permutation of the free coordinates")
        source, scale = nonzero[0]
        lifted[name] = IntegerAffineCoordinate(source, int(scale), int(row[-1]))
    if {axis.source for axis in lifted.values()} != set(axes):
        raise AffineProofLimit("the motion does not permute the retained free coordinates")
    return lifted


def _weighted_sum_domain(
    terms: tuple[tuple[str, int], ...], domains: Mapping[str, IntegerChoices], work: AffineWork,
) -> IntegerChoices:
    """Calculate a sum of independent axes, using one progression when the intervals join."""
    if len(terms) == 1 and terms[0][1] == 1:
        return domains[terms[0][0]]
    inputs = [(domains[name], coefficient) for name, coefficient in terms]
    work.charge(len(inputs))
    if all(isinstance(axis, range) for axis, _ in inputs):
        pieces = []
        for axis, coefficient in inputs:
            ends = (axis[0] * coefficient, axis[-1] * coefficient)
            stride = axis.step * abs(coefficient)
            work.check(*ends, stride)
            pieces.append((stride, min(ends), max(ends)))
        pieces.sort()
        stride, low, high = pieces[0]
        for next_stride, first, last in pieces[1:]:
            # The translates share a residue, and each reaches the next translate.
            if next_stride % stride or next_stride > high - low + stride:
                break
            low += first
            high += last
            work.check(low, high)
        else:
            return range(low, high + 1, stride)

    totals = {0}
    for axis, coefficient in sorted(inputs, key=lambda item: choices_size(item[0])):
        work.charge(len(totals) * choices_size(axis))
        totals = {prior + coefficient * value for prior in totals for value in axis}
        work.check(min(totals), max(totals))
    return frozenset(totals)


def _separable_rank_one_image(
    worlds: IntegerPossibilities, coordinates: Mapping[str, AffineExpression], work: AffineWork,
) -> tuple[IntegerPossibilities, Mapping[str, AffineExpression]] | None:
    """Factor a product image into disjoint sums, each with one independent coordinate."""
    envelope, retained = worlds.retained_worlds_key()
    if retained != {(envelope, 1)}:
        return None
    axes = {}
    groups = {}
    used: set[str] = set()
    visible = {}
    for name, expression in coordinates.items():
        work.charge(1 + len(expression.terms))
        if not expression.terms:
            visible[name] = expression
            continue
        scale = gcd(*(coefficient for _, coefficient in expression.terms))
        if expression.terms[0][1] < 0:
            scale = -scale
        weights = tuple((axis, coefficient // scale) for axis, coefficient in expression.terms)
        parameter = groups.get(weights)
        if parameter is None:
            sources = {axis for axis, _ in weights}
            if used.intersection(sources):
                return None
            used.update(sources)
            parameter = groups[weights] = name
            axes[parameter] = weights
        visible[name] = AffineExpression(((parameter, scale),), expression.offset)
    domains = {name: _weighted_sum_domain(weights, worlds.unknowns, work) for name, weights in axes.items()}
    return IntegerPossibilities(domains), MappingProxyType(visible)


def _combine_collinear_inputs(
    worlds: IntegerPossibilities, axes: Sequence[str], coordinates: Mapping[str, AffineExpression], work: AffineWork,
) -> tuple[IntegerPossibilities, Mapping[str, AffineExpression]] | None:
    """Replace independent inputs that move every output in the same ratio by their exact sum."""
    envelope, retained = worlds.retained_worlds_key()
    if retained != {(envelope, 1)} or not axes:
        return None
    outputs = tuple(coordinates.items())
    rows = [dict(expression.terms) for _, expression in outputs]
    work.charge(len(axes) * len(rows))
    groups: dict[tuple[int, ...], list[tuple[str, int]]] = {}
    for axis in axes:
        column = tuple(row.get(axis, 0) for row in rows)
        scale = gcd(*column)
        if next(weight for weight in column if weight) < 0:
            scale = -scale
        direction = tuple(weight // scale for weight in column)
        groups.setdefault(direction, []).append((axis, scale))
    if len(groups) == len(axes):
        return None

    domains = {}
    terms: list[list[tuple[str, int]]] = [[] for _ in outputs]
    for direction, members in groups.items():
        parameter, scale = members[0]
        work.charge(len(direction))
        if len(members) > 1:
            domains[parameter] = _weighted_sum_domain(tuple(members), worlds.unknowns, work)
            scale = 1
        else:
            domains[parameter] = worlds.unknowns[parameter]
        for output, weight in zip(terms, direction, strict=True):
            if weight:
                output.append((parameter, weight * scale))
    return IntegerPossibilities(domains), MappingProxyType({
        name: AffineExpression(tuple(weights), expression.offset)
        for (name, expression), weights in zip(outputs, terms, strict=True)
    })


def _preceding_lattice_cell(
    direction: Mapping[str, Fraction], domains: Mapping[str, range], work: AffineWork,
) -> tuple[tuple[str, range], ...] | None:
    """Find the product cell whose points have a predecessor along a kernel direction."""
    # One free coordinate is 1. Clear denominators, then use the smallest
    # further multiple that stays on every participating axis's lattice.
    work.charge(len(direction) * 4)
    denominator = 1
    for value in direction.values():
        denominator = lcm(denominator, value.denominator)
        work.check(denominator)
    integral = {name: int(value * denominator) for name, value in direction.items()}
    alignment = 1
    for name, displacement in integral.items():
        step = domains[name].step
        alignment = lcm(alignment, step // gcd(step, displacement))
        work.check(alignment, displacement)

    overlap = []
    for name, displacement in integral.items():
        domain = domains[name]
        shift = displacement * alignment
        first = max(domain[0], domain[0] + shift)
        last = min(domain[-1], domain[-1] + shift)
        work.check(shift, first, last)
        if first > last:
            return None
        overlap.append((name, range(first, last + 1, domain.step)))
    return tuple(overlap)


def _quotient_independent_directions(
    worlds: IntegerPossibilities, axes: Sequence[str], reduced: Sequence[Sequence[Fraction]],
    pivots: Sequence[int], work: AffineWork,
) -> IntegerPossibilities | None:
    """Keep one representative where the kernel splits into disjoint lattice directions."""
    envelope, retained = worlds.retained_worlds_key()
    if retained != {(envelope, 1)}:
        return None
    domains = {name: domain for name in axes if isinstance(domain := worlds.unknowns[name], range)}
    if len(domains) != len(axes):
        return None

    directions = []
    taken: set[str] = set()
    for free in (index for index in range(len(axes)) if index not in pivots):
        work.charge(1 + len(pivots))
        direction = {axes[free]: Fraction(1)}
        for row, pivot in enumerate(pivots):
            if reduced[row][free]:
                direction[axes[pivot]] = -reduced[row][free]
        if taken.intersection(direction):
            return None
        taken.update(direction)
        directions.append(direction)

    projected = worlds.project(axes, max_work=work.remaining)
    work.charge(projected.work)
    canonical = projected.worlds
    if canonical is None:
        raise AffineProofLimit(projected.reason)
    # Each fiber splits into independent intervals of lattice multiples.
    # Keep the minimum along each. A cut along one direction leaves the
    # other directions unchanged because their coordinate supports are disjoint.
    for direction in directions:
        overlap = _preceding_lattice_cell(direction, domains, work)
        if overlap is not None:
            cut = canonical.exclude_product_within(
                overlap, "the same image has a preceding lattice representative", max_work=work.remaining,
            )
            work.charge(cut.work)
            if cut.reason:
                raise AffineProofLimit(cut.reason)
    return canonical


def _enumerated_affine_image(
    worlds: IntegerPossibilities, axes: Sequence[str], coordinates: Mapping[str, AffineExpression], work: AffineWork,
) -> IntegerPossibilities | None:
    """Retain one source point for each distinct output when the exact scan fits."""
    volume = prod(choices_size(worlds.unknowns[name]) for name in axes)
    output_work = sum(1 + len(expression.terms) for expression in coordinates.values())
    scan_work = volume * (1 + len(axes) + output_work)
    if scan_work > work.remaining:
        return None
    projection = worlds.project(axes, max_work=work.remaining - scan_work)
    work.charge(projection.work)
    retained = projection.worlds
    if retained is None:
        return None
    domains = retained.unknowns
    envelope, terms = retained.retained_worlds_key()
    check_membership = terms != {(envelope, 1)}
    if check_membership:
        scan_work += volume * retained.term_count * (1 + len(axes))
        if scan_work > work.remaining:
            return None
    work.charge(scan_work)

    representatives: dict[tuple[int, ...], tuple[int, ...]] = {}
    for point in product(*(sorted(values) if isinstance(values, frozenset) else values for values in domains.values())):
        assignment = dict(zip(domains, point, strict=True))
        if check_membership and not retained.count(**assignment):
            continue
        image = tuple(expression.offset + sum(assignment[name] * coefficient for name, coefficient in expression.terms)
                      for expression in coordinates.values())
        representatives.setdefault(image, point)
    result = retained.retain_points_within(representatives.values(), max_work=work.remaining)
    work.charge(result.work)
    if result.worlds is None:
        raise AffineProofLimit(result.reason)
    return result.worlds


def _preserves_visible_coordinates(
    old: Mapping[str, AffineExpression], axes: Sequence[str], fixed: Mapping[str, int],
    reduced: Sequence[Sequence[Fraction]], pivots: Sequence[int], work: AffineWork,
) -> bool:
    """Prove that equal new coordinates imply equal earlier visible coordinates."""
    accounted = set(axes) | fixed.keys()
    for expression in old.values():
        if any(axis not in accounted for axis, _ in expression.terms):
            return False
        coefficients = dict(expression.terms)
        weights = [coefficients.get(axis, 0) for axis in axes]
        work.charge(len(axes) * (len(pivots) + 1))
        for column, expected in enumerate(weights):
            actual = sum(weights[pivot] * reduced[row][column] for row, pivot in enumerate(pivots))
            work.check(actual.numerator, actual.denominator)
            if actual != expected:
                return False
    return True


def _eliminate_integer_axis(
    rows: dict[AffineExpression, int], axis: str, domain: IntegerChoices, work: AffineWork,
) -> dict[AffineExpression, int] | None:
    """Existentially eliminate a contiguous integer axis with integral unit bounds."""
    first, last = _bounds(domain)
    work.charge(choices_size(domain) if isinstance(domain, frozenset) else 1)
    if choices_size(domain) != last - first + 1:
        return None

    lower = [({}, -first)]
    upper = [({}, last)]
    projected = {}
    for expression, limit in rows.items():
        work.charge(1 + len(expression.terms))
        weights = dict(expression.terms)
        coefficient = weights.pop(axis, 0)
        if coefficient == 1:
            upper.append((weights, limit))
        elif coefficient == -1:
            lower.append((weights, limit))
        elif coefficient:
            return None
        else:
            projected[expression] = limit

    # Each lower bound must meet each upper bound. Unit coefficients
    # make all these bounds integers at every retained lattice point.
    work.charge(len(lower) * len(upper))
    for negative, lower_limit in lower:
        for positive, upper_limit in upper:
            work.charge(1 + len(negative) + len(positive))
            weights = {name: negative.get(name, 0) + positive.get(name, 0)
                       for name in sorted(negative.keys() | positive.keys())}
            expression = AffineExpression(tuple((name, weight) for name, weight in weights.items() if weight), 0)
            limit = lower_limit + upper_limit
            work.check(limit, *weights.values())
            if expression.terms:
                projected[expression] = min(limit, projected.get(expression, limit))
            elif limit < 0:
                raise AffineProofLimit("the projected bounds contradict a previously retained observation")
    return projected


def _project_observed_box(
    worlds: IntegerPossibilities, conditions: tuple[tuple[AffineExpression, int], ...],
    fixed: Mapping[str, int], used: set[str], work: AffineWork,
) -> tuple[IntegerPossibilities, tuple[tuple[AffineExpression, int], ...], int] | None:
    """Count distinct retained coordinates when existential elimination is exact."""
    domain, components = worlds.retained_worlds_key()
    if components != {(domain, 1)}:
        return None
    rows: dict[AffineExpression, int] = {}
    for expression, bound in conditions:
        work.charge(1 + len(expression.terms))
        limit = bound - expression.offset - sum(fixed.get(name, 0) * weight for name, weight in expression.terms)
        remaining = AffineExpression(tuple((name, weight) for name, weight in expression.terms if name not in fixed), 0)
        work.check(limit)
        rows[remaining] = min(limit, rows.get(remaining, limit))
    for name in sorted(worlds.unknowns.keys() - fixed.keys() - used):
        work.charge(sum(1 + len(expression.terms) for expression in rows))
        if any(name == term for expression in rows for term, _ in expression.terms):
            updated = _eliminate_integer_axis(rows, name, worlds.unknowns[name], work)
            if updated is None:
                return None
            rows = updated

    from core.cognition.integer_affine_count import count_affine_region

    visible = IntegerPossibilities({name: choices for name, choices in domain if name in used})
    projected = tuple(rows.items())
    count = count_affine_region(projected, visible, work=work)
    if count is None or count == 0:
        return None
    return visible, projected, count


@dataclass(frozen=True, slots=True)
class LinearIntegerFrame:
    """A visible coordinate system over an injective image of a factored support."""

    worlds: IntegerPossibilities
    coordinates: Mapping[str, AffineExpression]
    conditions: tuple[tuple[AffineExpression, int], ...] = ()
    conditioned_count: int | None = None

    def count(self) -> int:
        return self.worlds.count() if self.conditioned_count is None else self.conditioned_count

    @classmethod
    def from_worlds(cls, worlds: IntegerPossibilities) -> LinearIntegerFrame:
        return cls(worlds, MappingProxyType({
            name: AffineExpression(((name, 1),), 0) for name in worlds.unknowns
        }))

    def advance(self, changes: Mapping[str, AffineExpression], work: AffineWork) -> LinearIntegerFrame:
        fixed = {name: next(iter(axis)) for name, axis in self.worlds.unknowns.items() if choices_size(axis) == 1}
        composed = {}
        used = set()
        for name in self.coordinates:
            change = changes.get(name)
            if change is None:
                change = _identity_coordinate(name)
            expression = _substitute_affine(change, self.coordinates, work, fixed)
            expression.bounds(self.worlds.unknowns, work)
            used.update(key for key, _ in expression.terms)
            composed[name] = expression

        worlds = self.worlds
        axes = sorted(worlds.unknowns.keys() - fixed.keys() if self.conditions else used)
        matrix = [dict(expression.terms) for expression in composed.values()]
        # Two points with the same new coordinates have the same earlier readings.
        # Their difference lies in both kernels, so a joint full rank proves injectivity.
        matrix.extend(_observed_equalities(self.conditions, work))
        work.charge(len(axes) * len(matrix))
        reduced, pivots = _reduced_rows([[row.get(axis, 0) for axis in axes] for row in matrix], len(axes), work)
        if len(pivots) != len(axes) and not _preserves_visible_coordinates(
            self.coordinates, axes, fixed, reduced, pivots, work,
        ):
            if self.conditions and used < set(axes):
                columns = sorted(used)
                work.charge(len(columns) * len(composed))
                visible_matrix = [dict(expression.terms) for expression in composed.values()]
                _, visible_pivots = _reduced_rows(
                    [[row.get(axis, 0) for axis in columns] for row in visible_matrix], len(columns), work,
                )
                if len(visible_pivots) == len(columns):
                    projected = _project_observed_box(worlds, self.conditions, fixed, used, work)
                    if projected is not None:
                        visible, conditions, count = projected
                        return LinearIntegerFrame(visible, MappingProxyType(composed), conditions, count)
            if not self.conditions:
                image = _separable_rank_one_image(worlds, composed, work)
                if image is not None:
                    return LinearIntegerFrame(*image)
                canonical = _quotient_independent_directions(worlds, axes, reduced, pivots, work)
                if canonical is None and (combined := _combine_collinear_inputs(worlds, axes, composed, work)) is not None:
                    worlds, composed = combined
                    axes = sorted(worlds.unknowns)
                    visible_matrix = [dict(expression.terms) for expression in composed.values()]
                    work.charge(len(axes) * len(visible_matrix))
                    reduced, pivots = _reduced_rows(
                        [[row.get(axis, 0) for axis in axes] for row in visible_matrix], len(axes), work,
                    )
                    if len(pivots) == len(axes):
                        return LinearIntegerFrame(worlds, composed)
                    canonical = _quotient_independent_directions(worlds, axes, reduced, pivots, work)
                if canonical is None:
                    from core.cognition.affine_flow_quotient import quotient_balance_placements

                    canonical = quotient_balance_placements(worlds, axes, composed, work)
                if canonical is None:
                    canonical = _enumerated_affine_image(worlds, axes, composed, work)
                if canonical is not None:
                    return LinearIntegerFrame(canonical, MappingProxyType(composed))
            raise AffineProofLimit("the coupled image has a kernel and its distinct states have not been counted")
        if not self.conditions and used != worlds.unknowns.keys():
            projection = worlds.project(used, max_work=work.remaining)
            work.charge(projection.work)
            if projection.worlds is None:
                raise AffineProofLimit(projection.reason)
            worlds = projection.worlds
        return LinearIntegerFrame(worlds, MappingProxyType(composed), self.conditions, self.conditioned_count)

    def _condition_by_counting(self, observed: Mapping[str, int], work: AffineWork) -> LinearIntegerFrame | None:
        from core.cognition.integer_affine_count import count_affine_region

        conditions = self.conditions
        for name, value in observed.items():
            expression = self.coordinates[name]
            work.charge(1 + len(expression.terms))
            bound = value - expression.offset
            work.check(bound)
            terms = expression.terms
            inverse = AffineExpression(tuple((axis, -weight) for axis, weight in terms), 0)
            conditions += ((AffineExpression(terms, 0), bound), (inverse, -bound))
        conditions = tuple(dict.fromkeys(conditions))
        population = count_affine_region(conditions, self.worlds, work=work)
        if population is None:
            raise AffineProofLimit("the observation retains coupled free inputs whose support has not been counted")
        if not population:
            return None
        return LinearIntegerFrame(self.worlds, self.coordinates, conditions, population)

    def conditioned(self, observed: Mapping[str, int], work: AffineWork) -> LinearIntegerFrame | None:
        """Intersect with measured coordinates without enumerating the compatible states."""
        if not observed:
            return self
        if self.conditions:
            return self._condition_by_counting(observed, work)
        axes = sorted(self.worlds.unknowns)
        equations = []
        for name, value in observed.items():
            expression = self.coordinates[name]
            low, high = expression.bounds(self.worlds.unknowns, work)
            if value < low or value > high:
                return None
            terms = dict(expression.terms)
            target = value - expression.offset
            work.check(target)
            work.charge(len(axes) + 1)
            equations.append([*(terms.get(axis, 0) for axis in axes), target])
        rows, pivots = _reduced_rows(equations, len(axes), work)
        if any(row[-1] for row in rows[len(pivots):]):
            return None
        bindings = {}
        dependent = {}
        free = tuple(index for index in range(len(axes)) if index not in pivots)
        unsupported = False
        for row, pivot in zip(rows[:len(pivots)], pivots, strict=True):
            work.charge(len(axes) + 1)
            dependencies = [(axes[index], -row[index]) for index in free if row[index]]
            if len(dependencies) > 1:
                unsupported = True
                continue
            value = row[-1]
            name = axes[pivot]
            if dependencies:
                source, scale = dependencies[0]
                dependent[name] = _RationalCoordinate(source, scale, value)
                continue
            if value.denominator != 1 or value.numerator not in self.worlds.unknowns[name]:
                return None
            bindings[name] = value.numerator
        if unsupported:
            return self._condition_by_counting(observed, work)
        if not dependent:
            worlds, spent = self.worlds.conditioned_within(bindings, max_work=work.remaining)
            work.charge(spent)
            if worlds is None:
                raise AffineProofLimit("measured bindings exceeded the computation budget")
            return LinearIntegerFrame(worlds, self.coordinates)

        parameters = {axes[index]: IntegerAffineCoordinate(axes[index], 1, 0) for index in free}
        for coordinate in dependent.values():
            axis = parameters[coordinate.source]
            congruence = coordinate.integer_residue(axis, work)
            if congruence is None:
                return None
            residue, period = congruence
            scale, offset = axis.scale * period, axis.scale * residue + axis.offset
            work.check(scale, offset)
            parameters[coordinate.source] = IntegerAffineCoordinate(coordinate.source, scale, offset)

        lifted = {**parameters, **{name: IntegerAffineCoordinate(None, 0, value) for name, value in bindings.items()}}
        for name, coordinate in dependent.items():
            work.charge(1)
            axis = parameters[coordinate.source]
            scale, offset = coordinate.scale * axis.scale, coordinate.scale * axis.offset + coordinate.offset
            if scale.denominator != 1 or offset.denominator != 1:
                raise AffineProofLimit("the integer lattice could not be established")
            work.check(scale.numerator, offset.numerator)
            lifted[name] = IntegerAffineCoordinate(coordinate.source, scale.numerator, offset.numerator)

        support = self.worlds.pullback_affine(lifted, max_work=work.remaining)
        work.charge(support.work)
        worlds = support.worlds
        if worlds is None:
            raise AffineProofLimit(support.reason)
        if not worlds.term_count:
            return None
        coordinates = {}
        for name, coordinate in self.coordinates.items():
            terms: dict[str, int] = {}
            offset = coordinate.offset
            for axis, coefficient in coordinate.terms:
                work.charge(1)
                lift = lifted[axis]
                offset += coefficient * lift.offset
                work.check(offset)
                if lift.source is not None:
                    terms[lift.source] = terms.get(lift.source, 0) + coefficient * lift.scale
                    work.check(terms[lift.source])
            expression = AffineExpression(tuple(sorted((axis, weight) for axis, weight in terms.items() if weight)), offset)
            expression.bounds(worlds.unknowns, work)
            coordinates[name] = expression
        return LinearIntegerFrame(worlds, MappingProxyType(coordinates))


def affine_frame_from_pairs(
    pairs: Sequence[tuple[Sequence[int], Sequence[int]]],
    axes: int,
    work: AffineWork,
) -> tuple[tuple[tuple[int, ...], ...], tuple[int, ...]] | None:
    """Infer a unique integer coordinate map from exact correspondences.

    Insufficient independent points leave the map open. Inconsistent pairs
    or a map outside the integer lattice contract are rejected.
    """
    if not pairs:
        return None
    outputs = len(pairs[0][1])
    if not 1 <= axes <= 32 or not axes <= outputs <= 32:
        raise ValueError("the correspondence dimensions cannot form an embedding")
    if any(len(before) != axes or len(after) != outputs for before, after in pairs):
        raise ValueError("correspondences must share source and target dimensions")
    work.charge(len(pairs) * (axes + outputs + 1))
    work.check(*(coordinate for pair in pairs for point in pair for coordinate in point))
    rows, pivots = _reduced_rows([(*before, 1, *after) for before, after in pairs], axes + 1, work)
    if any(not any(row[:axes + 1]) and any(row[axes + 1:]) for row in rows):
        raise ValueError("the coordinate correspondences are inconsistent")
    if len(pivots) != axes + 1:
        return None
    transposed = tuple(zip(*(row[axes + 1:] for row in rows[:axes + 1]), strict=True))
    if any(value.denominator != 1 for column in transposed for value in column):
        raise ValueError("the observed affine map has noninteger coefficients")
    matrix = tuple(tuple(int(value) for value in column[:-1]) for column in transposed)
    shift = tuple(int(column[-1]) for column in transposed)
    require_injective_integer_frame(matrix, axes, work)
    return matrix, shift
