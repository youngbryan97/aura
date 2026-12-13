"""Count integer affine constraints on compressed, signed supports."""

from __future__ import annotations

from collections.abc import Iterator
from itertools import product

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


def _at_most(nx: int, ny: int, dx: int, dy: int, limit: int, work: AffineWork) -> int:
    """Count index pairs in a rectangle under dx*i + dy*j <= limit."""
    if limit < 0:
        return 0
    if limit >= dx * (nx - 1) + dy * (ny - 1):
        return nx * ny
    if not dx:
        return nx * min(ny, limit // dy + 1)
    if not dy:
        return min(nx, limit // dx + 1) * ny
    occupied = min(nx, limit // dx + 1)
    full = max(0, (limit - dy * (ny - 1)) // dx + 1)
    partial = occupied - full
    return full * ny + partial + _floor_sum(partial, dy, -dx, limit - dx * full, work)


def _components(domain: IntegerChoices, scale: int) -> Iterator[tuple[int, int, int]]:
    """Yield (cardinality, minimum contribution, slope) for each progression."""
    if isinstance(domain, frozenset):
        for choice in domain:
            yield 1, scale * choice, 0
        return
    parts = domain.pieces if isinstance(domain, IntegerProgressions) else (domain,)
    for axis in parts:
        yield choices_size(axis), (axis[0] if scale >= 0 else axis[-1]) * scale, abs(scale) * axis.step


def count_affine_interval(
    expression: AffineExpression, worlds: IntegerPossibilities, low: int, high: int, *, work: AffineWork,
) -> int | None:
    """Count low <= expression <= high exactly, or leave an unsupported count open.

    Rectangles wholly inside or outside the strip need only extrema. On a
    boundary, up to two varying inputs are counted by arithmetic progressions.
    Inactive coordinates and singleton contributions never expand the lattice.
    """
    if expression.terms and any(name not in worlds.unknowns for name, _ in expression.terms):
        raise ValueError("affine interval reads a different possibility space")
    if low > high:
        return 0
    _, terms = worlds.retained_worlds_key()
    weights: dict[str, int] = {}
    for name, weight in expression.terms:
        weights[name] = weights.get(name, 0) + weight
    total = 0
    try:
        for domain, weight in terms:
            work.charge(1 + len(domain))
            first, last = expression.bounds(dict(domain), work)
            if high < first or last < low:
                continue
            factor, offset = weight, expression.offset
            varying = []
            inside = low <= first and last <= high
            for name, axis in domain:
                size = choices_size(axis)
                scale = weights.get(name, 0)
                if inside or not scale:
                    factor *= size
                elif size == 1:
                    offset += scale * next(iter(axis))
                else:
                    varying.append((axis, scale))
            if inside:
                total += factor
                continue
            if len(varying) > 2:
                return None
            work.charge(sum(_axis_work(axis) for axis, _ in varying))
            parts = [tuple(_components(axis, scale)) for axis, scale in varying]
            while len(parts) < 2:
                parts.append(((1, 0, 0),))
            for (nx, x0, dx), (ny, y0, dy) in product(*parts):
                work.charge(1)
                origin = offset + x0 + y0
                total += factor * (_at_most(nx, ny, dx, dy, high - origin, work)
                                   - _at_most(nx, ny, dx, dy, low - origin - 1, work))
    except AffineProofLimit:
        return None
    return total
