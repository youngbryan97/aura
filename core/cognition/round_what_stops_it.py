"""Where a mover can be, and how soon, going round what stops it: the field of arrival of core/cognition/
where_each_can_be.py, which reaches through walls, bent round them.

Games find a creature's way round walls on a grid of cells with a search that may cut corners wherever the straight
line is clear: any-angle path planning (Theta*, Nash, Daniel, Koenig and Felner 2007; Lazy Theta*, Nash, Koenig and
Tovey 2010). Whether the straight line between two places is clear is told by walking it cell by cell (Amanatides and
Woo, "A fast voxel traversal algorithm for ray tracing", 1987), as the first ray-cast games drew their walls. Here the
time a straight way takes is the mover's own: the least time in which its reach (a convex hull of what it was seen to
do in a second, ``Capability``) holds the way, so a mover that only falls reaches below and never above.

Cells are tuples of whole numbers in any number of dimensions; a cell's middle is its numbers plus a half. Nothing here
knows a game, a wall or a floor.
"""
from __future__ import annotations

import heapq
import itertools
import math
from collections.abc import Callable, Iterable, Sequence

import numpy as np

from core.cognition.swept_boxes import SweptBoxes

__all__ = ["blocked_by", "cells_crossed", "clear_between", "round_what_stops_it", "time_to_cross"]

Cell = tuple[int, ...]


def cells_crossed(a: Sequence[float], b: Sequence[float]) -> list[Cell]:
    """The cells a straight line from ``a`` to ``b`` passes through, in order (Amanatides and Woo, 1987). Places are
    in cells: a place's cell is its numbers rounded down."""
    a, b = [float(v) for v in a], [float(v) for v in b]
    cell = [math.floor(v) for v in a]
    last = [math.floor(v) for v in b]
    step, across, next_at = [], [], []
    for start, end, c in zip(a, b, cell, strict=True):
        way = end - start
        if way > 0.0:
            step.append(1)
            across.append(1.0 / way)
            next_at.append((c + 1 - start) / way)
        elif way < 0.0:
            step.append(-1)
            across.append(-1.0 / way)
            next_at.append((start - c) / -way)
        else:
            step.append(0)
            across.append(math.inf)
            next_at.append(math.inf)
    found = [tuple(cell)]
    while cell != last:
        unfinished = [axis for axis, (current, end) in enumerate(zip(cell, last, strict=True)) if current != end]
        crossing = min(next_at[axis] for axis in unfinished)
        # A simultaneous crossing visits the cells on either side in time.
        # A side cell touched only at the intersection has no traversed interior.
        for axis in unfinished:
            if next_at[axis] == crossing:
                cell[axis] += step[axis]
                next_at[axis] += across[axis]
        found.append(tuple(cell))
    return found


def clear_between(a: Sequence[float], b: Sequence[float], blocked: Callable[[Cell], bool]) -> bool:
    """Whether the straight line from ``a`` to ``b`` crosses no blocked cell."""
    return not any(blocked(cell) for cell in cells_crossed(a, b))


def time_to_cross(ways: np.ndarray, support: np.ndarray, way: Sequence[float]) -> float:
    """The least time in which a mover whose reach in a second is the hull with ``support`` along ``ways`` can go
    ``way``: the most, over the ways, of how far along each it must go over how far it can (infinite where it must go
    along one it cannot go along at all)."""
    along = ways @ np.asarray(way, dtype=float)
    need = along > 1e-12
    if not need.any():
        return 0.0
    if (support[need] <= 0.0).any():
        return math.inf
    return float((along[need] / support[need]).max())


def round_what_stops_it(
    ways: np.ndarray,
    support: np.ndarray,
    at: Sequence[float],
    blocked: Callable[[Cell], bool],
    within: float,
    inside: Callable[[Cell], bool],
    scale: Sequence[float] | None = None,
    *,
    geometry: SweptBoxes | None = None,
) -> dict[Cell, float]:
    """Times on verified paths, using the mover's speed along each segment.

    The lattice is anchored at the observed position. It never forces the
    mover to shift first to a cell center it may be unable to reach.
    """
    start_at = tuple(float(v) for v in at)
    dims = len(start_at)
    scale = np.ones(dims) if scale is None else np.asarray(scale, dtype=float)
    start = tuple(math.floor(v) for v in start_at)
    fraction = tuple(v - c for v, c in zip(start_at, start, strict=True))

    def place(cell: Cell) -> tuple[float, ...]:
        return tuple(c + offset for c, offset in zip(cell, fraction, strict=True))

    def clear(a: Cell, b: Cell) -> bool:
        source, target = place(a), place(b)
        if not clear_between(source, target, lambda cell: not inside(cell) or blocked(cell)):
            return False
        return geometry is None or geometry.clear(np.asarray(source) * scale, np.asarray(target) * scale)

    costs: dict[tuple[int, ...], float] = {}

    def cost(a: Cell, b: Cell) -> float:
        way = tuple(y - x for x, y in zip(a, b, strict=True))
        if way not in costs:
            costs[way] = time_to_cross(ways, support, np.asarray(way) * scale)
        return costs[way]

    if not clear(start, start):
        return {}
    # Face adjacency suffices for connectivity in higher-dimensional grids.
    # Verified straight segments supply diagonals without a 3^d fan-out.
    if dims <= 3:
        near = [offset for offset in itertools.product((-1, 0, 1), repeat=dims) if any(offset)]
    else:
        near = [tuple(step if i == axis else 0 for i in range(dims))
                for axis in range(dims) for step in (-1, 1)]
    soonest = {start: 0.0}
    parent = {start: start}
    done: set[Cell] = set()
    waiting = [(0.0, start)]
    while waiting:
        when, cell = heapq.heappop(waiting)
        if when > within:
            break
        if cell in done or when > soonest[cell]:
            continue
        done.add(cell)
        origin = parent[cell]
        for offset in near:
            other = tuple(c + o for c, o in zip(cell, offset, strict=True))
            if other in done or not inside(other) or blocked(other):
                continue
            best = soonest.get(other, math.inf)
            straight = soonest[origin] + cost(origin, other)
            if straight < best and straight <= within and clear(origin, other):
                soonest[other], parent[other] = straight, origin
                heapq.heappush(waiting, (straight, other))
            elif cell != origin:
                around = when + cost(cell, other)
                if around < best and around <= within and clear(cell, other):
                    soonest[other], parent[other] = around, cell
                    heapq.heappush(waiting, (around, other))
    return {cell: soonest[cell] for cell in done}


def blocked_by(boxes: Iterable[tuple[Sequence[float], Sequence[float]]], size: Sequence[float],
               scale: Sequence[float]) -> Callable[[Cell], bool]:
    """Cells a mover of ``size`` cannot have its middle in: those whose middle is inside a box (middle, extent) grown by
    half the mover, all in the world's own measure, ``scale`` of it to a cell. A mover touching a box is not in it."""
    boxes = [(np.asarray(m, dtype=float), np.asarray(e, dtype=float)) for m, e in boxes]
    half = np.asarray(size, dtype=float) / 2.0
    scale = np.asarray(scale, dtype=float)
    kept: dict[Cell, bool] = {}

    def blocked(cell: Cell) -> bool:
        found = kept.get(cell)
        if found is None:
            middle = (np.asarray(cell, dtype=float) + 0.5) * scale
            found = kept[cell] = any(bool((np.abs(middle - m) < e / 2.0 + half).all()) for m, e in boxes)
        return found

    return blocked
