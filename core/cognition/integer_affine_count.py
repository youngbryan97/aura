"""Count integer affine constraints on compressed, signed supports."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator, Sequence
from fractions import Fraction
from itertools import product
from math import comb, gcd, prod

from core.cognition.integer_affine_frame import AffineExpression, AffineProofLimit, AffineWork, _bounds
from core.cognition.integer_possibilities import (
    IntegerChoices,
    IntegerPossibilities,
    IntegerProgressions,
    _axis_work,
    _intersect_axis,
    choices_size,
)


def _floor_sum(length: int, divisor: int, scale: int, offset: int, work: AffineWork) -> int:
    """Sum floor((scale*i + offset)/divisor) by transposing the lattice."""
    total = 0
    while length:
        work.charge(1)
        quotient, scale = divmod(scale, divisor)
        total += quotient * length * (length - 1) // 2
        quotient, offset = divmod(offset, divisor)
        total += quotient * length
        length, offset = divmod(scale * length + offset, divisor)
        if length:
            divisor, scale = scale, divisor
    return total


def _count_rectangle(
    nx: int, ny: int, inequalities: Sequence[tuple[int, int, int]], work: AffineWork,
) -> int:
    """Sum the piecewise rational bounds on the second integer coordinate."""
    start, stop = 0, nx
    # Each line is (slope numerator, intercept numerator, positive denominator).
    lower, upper = [(0, 0, 1)], [(0, ny - 1, 1)]
    for dx, dy, limit in inequalities:
        work.charge(1)
        if dy > 0:
            upper.append((-dx, limit, dy))
        elif dy < 0:
            lower.append((dx, -limit, -dy))
        elif dx > 0:
            stop = min(stop, limit // dx + 1)
        elif dx < 0:
            start = max(start, -(-limit // dx))
        elif limit < 0:
            return 0
    if start >= stop:
        return 0

    lines = lower + upper
    cuts = {start, stop}
    for index, (m1, c1, d1) in enumerate(lines):
        work.charge(index)
        for m2, c2, d2 in lines[:index]:
            slope = m1 * d2 - m2 * d1
            if slope:
                crossing = (c2 * d1 - c1 * d2) // slope
                # At an integral crossing, a point can survive on the
                # common boundary even when the preceding slice is empty.
                cuts.update(edge for edge in (crossing, crossing + 1) if start < edge < stop)
    work.charge(len(cuts) * len(cuts).bit_length())
    edges = sorted(cuts)
    total = 0
    for left, right in zip(edges, edges[1:]):
        work.charge(len(lines))

        def value(line: tuple[int, int, int]) -> Fraction:
            scale, offset, divisor = line
            return Fraction(scale * left + offset, divisor)

        lo = max(lower, key=value)
        hi = min(upper, key=value)
        if value(lo) > value(hi):
            continue
        length = right - left
        a, b, d = hi
        total += length + _floor_sum(length, d, a, a * left + b, work)
        a, b, d = lo
        total += _floor_sum(length, d, -a, -a * left - b, work)
    return total


def _components(domain: IntegerChoices) -> Iterator[tuple[int, int, int]]:
    """Yield (cardinality, first value, stride) for each progression."""
    if isinstance(domain, frozenset):
        for choice in domain:
            yield 1, choice, 0
        return
    parts = domain.pieces if isinstance(domain, IntegerProgressions) else (domain,)
    for axis in parts:
        yield choices_size(axis), axis[0], axis.step


def count_affine_region(
    inequalities: Sequence[tuple[AffineExpression, int]], worlds: IntegerPossibilities, *, work: AffineWork,
) -> int | None:
    """Count a conjunction of closed affine half-spaces over retained worlds.

    Rectangles wholly inside or outside each constraint need only extrema.
    At an intersecting boundary, count two coordinates with rational lines,
    or bounds on a shared integer sum with bounded compositions.
    Singleton and inactive axes contribute without expansion.
    """
    rows = []
    for expression, limit in inequalities:
        work_needed = 1 + len(expression.terms)
        if work_needed > work.remaining:
            return None
        work.charge(work_needed)
        weights: dict[str, int] = {}
        for name, weight in expression.terms:
            if name not in worlds.unknowns:
                raise ValueError("affine interval reads a different possibility space")
            weights[name] = weights.get(name, 0) + weight
        weights = {name: weight for name, weight in weights.items() if weight}
        rows.append((expression, limit, weights))
    rows.sort(key=lambda row: len(row[2]) > 1)
    _, terms = worlds.retained_worlds_key()
    total = 0
    try:
        for domain, weight in terms:
            work.charge(1 + len(domain))
            axes = dict(domain)
            boundary = []
            for expression, limit, weights in rows:
                first, last = expression.bounds(axes, work)
                if first > limit:
                    break
                if last <= limit:
                    continue
                available = limit - expression.offset
                if len(weights) == 1:
                    (name, coefficient), = weights.items()
                    axis = axes[name]
                    work.charge(2 + _axis_work(axis))
                    low, high = (
                        (first - expression.offset) // coefficient, available // coefficient
                    ) if coefficient > 0 else (-(-available // coefficient), (first - expression.offset) // coefficient)
                    axes[name] = _intersect_axis(axis, range(low, high + 1))
                    if not axes[name]:
                        break
                else:
                    boundary.append((weights, available))
            else:
                total += weight * _count_product_region(axes, boundary, work)
    except AffineProofLimit:
        return None
    return total


def witness_affine_region(
    inequalities: Sequence[tuple[AffineExpression, int]], worlds: IntegerPossibilities, *, work: AffineWork,
) -> dict[str, int] | None:
    """Extract one retained lattice point by bisecting exact positive slice counts."""
    conditions = tuple(inequalities)

    def count(bounds: tuple[tuple[AffineExpression, int], ...]) -> int:
        size = count_affine_region(bounds, worlds, work=work)
        if size is None:
            raise AffineProofLimit("the witness region could not be counted")
        return size

    if not count(conditions):
        return None
    witness = {}
    for axis, choices in worlds.unknowns.items():
        work.charge(choices_size(choices) if isinstance(choices, frozenset) else 1)
        first, last = _bounds(choices)
        upper = AffineExpression(((axis, 1),), 0)
        lower = AffineExpression(((axis, -1),), 0)
        while first < last:
            work.charge(1)
            middle = (first + last) // 2
            if count((*conditions, (upper, middle))):
                last = middle
            else:
                first = middle + 1
        witness[axis] = first
        conditions += ((upper, first), (lower, -first))
    return witness


def _bounded_sum_upto(lengths: tuple[int, ...], high: int, work: AffineWork) -> int:
    """Count bounded compositions up to a total, grouping equal capacities."""
    dimensions = len(lengths)
    work.charge(1 + dimensions)
    population = prod(lengths)
    maximum = sum(length - 1 for length in lengths)
    if high < 0:
        return 0
    if high >= maximum:
        return population
    if high > (maximum - 1) // 2:
        return population - _bounded_sum_upto(lengths, maximum - high - 1, work)
    shifts = _bounded_numerator(lengths, high, work)
    work.charge(len(shifts) * (1 + dimensions))
    return sum(weight * comb(high - shift + dimensions, dimensions) for shift, weight in shifts.items())


def _bounded_numerator(exponents: tuple[int, ...], high: int, work: AffineWork) -> dict[int, int]:
    """Expand the in-range terms of the product of (1 - z**exponent)."""
    shifts = {0: 1}
    for exponent, multiplicity in Counter(exponents).items():
        most = min(multiplicity, high // exponent)
        work.charge(1 + most * (1 + multiplicity))
        coefficients = tuple(comb(multiplicity, i) * (-1 if i % 2 else 1) for i in range(most + 1))
        grouped: dict[int, int] = {}
        for shift, weight in shifts.items():
            limit = min(most, (high - shift) // exponent)
            work.charge(limit + 1)
            for i in range(limit + 1):
                moved = shift + i * exponent
                grouped[moved] = grouped.get(moved, 0) + weight * coefficients[i]
        shifts = {shift: weight for shift, weight in grouped.items() if weight}
    return shifts


def _count_weighted_interval(
    lengths: tuple[int, ...], weights: tuple[int, ...], low: int, high: int, work: AffineWork,
) -> int:
    from core.reasoning.counting import rational_coefficient
    from core.reasoning.read_as_mathematics import TooLargeError

    maximum = sum(weight * (length - 1) for weight, length in zip(weights, lengths, strict=True))
    population = prod(lengths)
    # Accumulation adds one factor of 1/(1-z). Reflecting all axes together
    # lets either endpoint use the smaller tail with exactly the same weights.
    denominator = [1, -1]
    coefficients: dict[int, int] = {}

    def upto(cut: int) -> int:
        if cut < 0:
            return 0
        if cut >= maximum:
            return population
        if cut > (maximum - 1) // 2:
            return population - upto(maximum - cut - 1)
        return sum(sign * coefficient(cut - shift) for shift, sign in _bounded_numerator(
            tuple(weight * length for weight, length in zip(weights, lengths, strict=True)), cut, work,
        ).items())

    def coefficient(index: int) -> int:
        if index not in coefficients:
            try:
                coefficients[index] = rational_coefficient(
                    (1,), denominator, index, charge=work.charge,
                    max_bits=work.max_bits * len(lengths) + len(denominator),
                )
            except TooLargeError as exc:
                raise AffineProofLimit("weighted series exceeded its coefficient size budget") from exc
        return coefficients[index]

    for weight in weights:
        # Multiply in place by (1 - z**weight), visiting source terms before
        # any shifted term can change them.
        width = len(denominator)
        work.charge(width + weight)
        denominator.extend([0] * weight)
        for i in range(width - 1, -1, -1):
            denominator[i + weight] -= denominator[i]
    return upto(high) - upto(low - 1)


def _count_shared_sum(
    axes: Sequence[range], constraints: Sequence[tuple[tuple[int, ...], int]], work: AffineWork,
) -> int:
    weights = constraints[0][0]
    directions = tuple(-1 if weight < 0 else 1 for weight in weights)
    lengths = tuple(choices_size(axis) for axis in axes)
    origins = tuple(axis[0] if sign > 0 else axis[-1] for axis, sign in zip(axes, directions, strict=True))
    strides = tuple(sign * axis.step for axis, sign in zip(axes, directions, strict=True))
    steps = tuple(weight * stride for weight, stride in zip(weights, strides, strict=True))
    if not all(steps):
        raise AffineProofLimit("the coupled axes have no shared weighted sum")
    common = gcd(*steps)
    normalized = tuple(step // common for step in steps)
    low, high = 0, sum(weight * (length - 1) for weight, length in zip(normalized, lengths, strict=True))
    for weights, limit in constraints:
        work.charge(1 + 2 * len(axes))
        coefficients = tuple(weight * stride for weight, stride in zip(weights, strides, strict=True))
        scale = coefficients[0] // normalized[0]
        if not scale or any(coefficient != scale * unit
                            for coefficient, unit in zip(coefficients, normalized, strict=True)):
            raise AffineProofLimit("the coupled axes have no shared weighted sum")
        available = limit - sum(weight * origin for weight, origin in zip(weights, origins, strict=True))
        if scale > 0:
            high = min(high, available // scale)
        else:
            low = max(low, -(-available // scale))
    if low > high:
        return 0
    if all(weight == 1 for weight in normalized):
        return _bounded_sum_upto(lengths, high, work) - _bounded_sum_upto(lengths, low - 1, work)
    return _count_weighted_interval(lengths, normalized, low, high, work)


def _count_product_region(
    axes: dict[str, IntegerChoices], boundary: Sequence[tuple[dict[str, int], int]], work: AffineWork,
) -> int:
    active = {name for weights, _ in boundary for name, scale in weights.items() if scale}
    varying = [name for name in axes if name in active and choices_size(axes[name]) > 1]
    static = {name: next(iter(axes[name])) for name in active.difference(varying)}
    factor = prod(choices_size(axis) for name, axis in axes.items() if name not in active)
    if not boundary:
        return factor
    work.charge(sum(_axis_work(axes[name]) for name in varying) + len(boundary) * (1 + len(static)))
    constraints = []
    for weights, limit in boundary:
        work.charge(1 + len(varying))
        coefficients = tuple(weights.get(name, 0) for name in varying)
        offset = sum(weights.get(name, 0) * value for name, value in static.items())
        constraints.append((coefficients, limit - offset))
    if any(limit < 0 and not any(coefficients) for coefficients, limit in constraints):
        return 0
    if not varying:
        return factor

    # Each signed product has its own independent axes. Factor its constraints
    # before summing the products so exclusions can still link those groups.
    parents = list(range(len(varying)))

    def representative(index: int) -> int:
        while parents[index] != index:
            work.charge(1)
            index = parents[index]
        return index

    for coefficients, _ in constraints:
        work.charge(len(coefficients))
        linked = [index for index, value in enumerate(coefficients) if value]
        if linked:
            root = representative(linked[0])
            for index in linked[1:]:
                parents[representative(index)] = root
    axes_by_group: dict[int, list[int]] = {}
    for index in range(len(varying)):
        axes_by_group.setdefault(representative(index), []).append(index)
    rows_by_group: dict[int, list[tuple[tuple[int, ...], int]]] = {}
    for coefficients, limit in constraints:
        work.charge(len(coefficients))
        active_index = next((index for index, value in enumerate(coefficients) if value), None)
        if active_index is not None:
            group = representative(active_index)
            rows_by_group.setdefault(group, []).append((tuple(coefficients[i] for i in axes_by_group[group]), limit))

    for group, indices in axes_by_group.items():
        coordinates = tuple(axes[varying[i]] for i in indices)
        factor *= _count_coupled_product(coordinates, rows_by_group[group], work)
    return factor


def _count_coupled_product(
    axes: Sequence[IntegerChoices], constraints: Sequence[tuple[tuple[int, ...], int]], work: AffineWork,
) -> int:
    if len(axes) > 2:
        ranges = tuple(axis for axis in axes if isinstance(axis, range))
        if len(ranges) == len(axes):
            return _count_shared_sum(ranges, constraints, work)
        # A signed exclusion can leave isolated points or disjoint strides
        # on an axis. Count the Cartesian product of its components. Each
        # component is a range, so the recursion cannot take this branch.
        names = tuple(map(str, range(len(axes))))
        boundaries = [(dict(zip(names, weights, strict=True)), high) for weights, high in constraints]
        total = 0
        for components in product(*map(_components, axes)):
            work.charge(1 + len(axes))
            piece = {
                name: range(first, first + length * (stride or 1), stride or 1)
                for name, (length, first, stride) in zip(names, components, strict=True)
            }
            total += _count_product_region(piece, boundaries, work)
        return total
    rectangle = [((*coefficients, 0, 0)[:2], limit) for coefficients, limit in constraints]
    parts = [tuple(_components(axis)) for axis in axes]
    while len(parts) < 2:
        parts.append(((1, 0, 0),))
    total = 0
    for (nx, x0, sx), (ny, y0, sy) in product(*parts):
        work.charge(1 + len(constraints))
        total += _count_rectangle(nx, ny, [
            (dx * sx, dy * sy, limit - dx * x0 - dy * y0) for (dx, dy), limit in rectangle
        ], work)
    return total


def count_affine_intervals(
    intervals: Sequence[tuple[AffineExpression, int, int]], worlds: IntegerPossibilities, *, work: AffineWork,
) -> int | None:
    """Count the points whose integer affine images lie in the given closed intervals."""
    bounds = []
    for expression, low, high in intervals:
        if low > high:
            return 0
        negative = AffineExpression(tuple((name, -weight) for name, weight in expression.terms), -expression.offset)
        bounds.extend(((expression, high), (negative, -low)))
    return count_affine_region(bounds, worlds, work=work)
