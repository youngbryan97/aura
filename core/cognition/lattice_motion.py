"""Coordinate stencils for bounded rectangular lattices."""

from __future__ import annotations

from collections.abc import Iterator
from functools import lru_cache

Cell = tuple[int, int]


def _axis_reach(value: int, step: int, size: int) -> int:
    if step > 0:
        return (size - 1 - value) // step
    return value // -step


@lru_cache(maxsize=1024)
def _offsets(direction: Cell, count: int) -> tuple[Cell, ...]:
    dr, dc = direction
    return tuple((dr * k, dc * k) for k in range(1, count + 1))


def lattice_ray(origin: Cell, direction: Cell, shape: Cell, *, limit: int = 0) -> Iterator[Cell]:
    """Translate a relative ray and clip it against the named grid boundaries.

    Occupancy and movement rules belong to the caller. The same stencil
    applies to any position with that direction and reachable length.
    """
    row, column = origin
    rows, columns = shape
    dr, dc = direction
    if not (dr or dc) or not (0 <= row < rows and 0 <= column < columns):
        return
    # A zero component places no bound on the other dimension.
    bounds = [_axis_reach(value, step, size) for value, step, size in zip(origin, direction, shape, strict=True) if step]
    length = min(bounds)
    if limit:
        length = min(length, limit)
    offsets = _offsets(direction, length) if length <= 128 else ((dr * k, dc * k) for k in range(1, length + 1))
    for y, x in offsets:
        yield row + y, column + x
