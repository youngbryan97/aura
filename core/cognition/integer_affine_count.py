"""Count integer affine constraints on compressed, signed supports."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from fractions import Fraction
from itertools import product
from math import prod

from core.cognition.integer_affine_frame import AffineExpression, AffineProofLimit, AffineWork
from core.cognition.integer_possibilities import IntegerChoices, IntegerPossibilities, IntegerProgressions, _axis_work, choices_size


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
    At an intersecting boundary, count up to two varying inputs using exact
    rational lines. Singleton and inactive axes contribute without expansion.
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
        rows.append((expression, limit, weights))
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
                if last > limit:
                    boundary.append((weights, limit - expression.offset))
            else:
                total += weight * _count_product_region(axes, boundary, work)
    except AffineProofLimit:
        return None
    return total


def _count_product_region(
    axes: dict[str, IntegerChoices], boundary: Sequence[tuple[dict[str, int], int]], work: AffineWork,
) -> int:
    active = {name for weights, _ in boundary for name, scale in weights.items() if scale}
    varying = [name for name in axes if name in active and choices_size(axes[name]) > 1]
    if len(varying) > 2:
        raise AffineProofLimit("the affine region exceeds two coupled coordinates")
    static = {name: next(iter(axes[name])) for name in active.difference(varying)}
    factor = prod(choices_size(axis) for name, axis in axes.items() if name not in active)
    if not boundary:
        return factor
    work.charge(sum(_axis_work(axes[name]) for name in varying) + len(boundary) * (1 + len(static)))
    constraints = []
    for weights, limit in boundary:
        first = weights.get(varying[0], 0) if varying else 0
        second = weights.get(varying[1], 0) if len(varying) == 2 else 0
        offset = sum(weights.get(name, 0) * value for name, value in static.items())
        constraints.append((first, second, limit - offset))
    parts = [tuple(_components(axes[name])) for name in varying]
    while len(parts) < 2:
        parts.append(((1, 0, 0),))
    total = 0
    for (nx, x0, sx), (ny, y0, sy) in product(*parts):
        work.charge(1 + len(constraints))
        total += _count_rectangle(nx, ny, [
            (dx * sx, dy * sy, limit - dx * x0 - dy * y0) for dx, dy, limit in constraints
        ], work)
    return factor * total


def count_affine_interval(
    expression: AffineExpression, worlds: IntegerPossibilities, low: int, high: int, *, work: AffineWork,
) -> int | None:
    """Count the points whose integer affine image lies in this closed interval."""
    if low > high:
        return 0
    negative = AffineExpression(tuple((name, -weight) for name, weight in expression.terms), -expression.offset)
    return count_affine_region(((expression, high), (negative, -low)), worlds, work=work)
