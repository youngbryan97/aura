"""Coordinate stencils for bounded rectangular lattices."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from functools import lru_cache

Cell = tuple[int, int]


def affine_step_interval(origin: int, stride: int, low: int, high: int) -> tuple[int, int] | None:
    """Finite inclusive preimage under a nonconstant integer axis map."""
    if stride < 0:
        origin, stride, low, high = -origin, -stride, -high, -low
    first = -((origin - low) // stride)
    last = (high - origin) // stride
    return (first, last) if first <= last else None


def _axis_reach(value: int, step: int, size: int) -> int:
    interval = affine_step_interval(value, step, 0, size - 1)
    return interval[1] if interval is not None else 0


#: Squares of a line kept at the most; a longer one is gone along as it is asked for, since most of it may never be.
KEPT_AT_MOST = 128


def _reachable(origin: Cell, direction: Cell, shape: Cell, limit: int) -> int:
    row, column = origin
    if not any(direction) or not (0 <= row < shape[0] and 0 <= column < shape[1]):
        return 0
    # A zero component places no bound on the other dimension.
    length = min(_axis_reach(value, step, size)
                 for value, step, size in zip(origin, direction, shape, strict=True) if step)
    return min(length, limit) if limit else length


@lru_cache(maxsize=16384)
def _kept_ray(origin: Cell, direction: Cell, shape: Cell, limit: int) -> tuple[Cell, ...] | None:
    length = _reachable(origin, direction, shape, limit)
    if length > KEPT_AT_MOST:
        return None
    (row, column), (dr, dc) = origin, direction
    return tuple((row + dr * k, column + dc * k) for k in range(1, length + 1))


def lattice_ray(origin: Cell, direction: Cell, shape: Cell, *, limit: int = 0) -> Iterable[Cell]:
    """The cells from ``origin`` along ``direction`` to the edge of a grid of ``shape``, no more than ``limit`` of them
    where one is given.

    Occupancy and movement rules belong to the caller: a line is the same whatever stands on it, so it is worked out
    once and kept."""
    ray = _kept_ray(origin, direction, shape, limit)
    if ray is not None:
        return ray
    (row, column), (dr, dc) = origin, direction
    return ((row + dr * k, column + dc * k) for k in range(1, _reachable(origin, direction, shape, limit) + 1))


@lru_cache(maxsize=16384)
def _kept_rays(origin: Cell, directions: tuple[Cell, ...], facing: int, shape: Cell,
               limit: int) -> tuple[tuple[Cell, ...], ...] | None:
    rays = tuple(_kept_ray(origin, (dr * facing, dc * facing), shape, limit) for dr, dc in directions)
    return None if None in rays else rays  # type: ignore[return-value]


def lattice_rays(origin: Cell, directions: tuple[Cell, ...], facing: int, shape: Cell, *,
                 limit: int = 0) -> Iterable[Iterable[Cell]]:
    """``lattice_ray`` along each of ``directions``, turned round where ``facing`` is -1: all that a piece could reach
    of an empty grid by one way of moving, found at once."""
    rays = _kept_rays(origin, directions, facing, shape, limit)
    if rays is not None:
        return rays
    return (lattice_ray(origin, (dr * facing, dc * facing), shape, limit=limit) for dr, dc in directions)


def lattice_window_offsets(point: Cell, direction: Cell, shape: Cell, length: int) -> range:
    """Offsets of all bounded windows of this length that contain a changed point."""
    if (length < 1 or not any(direction)
            or not all(0 <= value < size for value, size in zip(point, shape, strict=True))):
        return range(0)
    end = length - 1
    backward = tuple(-step for step in direction)
    return range(max(0, end - _reachable(point, direction, shape, end)),
                 min(end, _reachable(point, backward, shape, end)) + 1)


def lattice_line_starts(direction: Cell, shape: Cell) -> Iterator[Cell]:
    """Start each maximal ray once, where its predecessor is off the grid."""
    dr, dc = direction
    rows, columns = shape
    if not (dr or dc):
        return
    row_inside = range(max(0, dr), rows + min(0, dr))
    column_inside = range(max(0, dc), columns + min(0, dc))
    for row in range(rows):
        if row not in row_inside:
            for column in range(columns):
                yield row, column
        else:
            for column in range(min(columns, max(0, dc))):
                yield row, column
            for column in range(max(0, column_inside.stop), columns):
                yield row, column
