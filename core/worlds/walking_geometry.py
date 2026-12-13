"""Clearance in the realized static scene for an embodied walking route."""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections.abc import Sequence
from functools import lru_cache
from itertools import pairwise
from typing import NamedTuple

import numpy as np

from core.cognition.swept_boxes import SweptBoxes, centered_box_segment_key
from core.worlds.physics import Body, PhysicsWorld

Point = tuple[float, float]


def _box_passes_local_segment(
    shape: SweptBoxes, start: tuple[float, ...], end: tuple[float, ...], radius: float,
) -> bool:
    return shape.ball_clear(start, end, radius)


class _TerrainColumn(NamedTuple):
    center: Point
    half_size: Point
    top: float


class WalkingGeometry:
    """Supports and obstacles as they were when a navigation command began."""

    def __init__(self, world: PhysicsWorld, agent: Body) -> None:
        self.radius = agent.radius
        static = tuple(body for body in world.bodies.values() if body.is_static)
        self._plane = max((body.plane_height for body in static if body.shape == "plane"), default=0.0)
        self._terrain = tuple(
            _TerrainColumn(
                (float(body.position[0]), float(body.position[1])),
                (float(body.half_extents[0]), float(body.half_extents[1])),
                float(body.position[2] + body.half_extents[2]),
            )
            for body in static if body.terrain_column
        )
        self._boundaries = tuple(
            sorted({column.center[axis] + side * column.half_size[axis]
                    for column in self._terrain for side in (-1, 1)})
            for axis in (0, 1)
        )
        self._ordinary_boxes = SweptBoxes(
            ((body.position, 2.0 * body.half_extents) for body in static
             if body.shape == "box" and not body.oriented and not body.terrain_column),
            (0.0, 0.0, 0.0),
        )
        shared_shapes: dict[tuple[float, ...], SweptBoxes] = {}
        oriented = []
        for body in static:
            if body.shape != "box" or not body.oriented:
                continue
            size = tuple(float(length) for length in 2.0 * body.half_extents)
            shape = shared_shapes.get(size)
            if shape is None:
                shape = shared_shapes[size] = SweptBoxes(((np.zeros(3), size),), (0.0, 0.0, 0.0))
            # One local-frame shape is all translated and rotated copies need.
            # Each query still transports its segment into the body's frame.
            oriented.append((body.position.copy(), body.rotation_matrix().T, shape, size))
        self._oriented = tuple(oriented)
        self._checked_in_local_frame = lru_cache(maxsize=2048)(_box_passes_local_segment)
        spheres = tuple(body for body in static if body.shape == "sphere")
        self._centers = np.asarray([body.position for body in spheres], dtype=float).reshape(-1, 3)
        self._squared = np.asarray([(body.radius + self.radius) ** 2 for body in spheres])

    def support(self, position: Point) -> float:
        """Top of the declared terrain surface below this horizontal position."""
        x, y = position
        return max(
            self._plane,
            max((column.top for column in self._terrain
                 if abs(x - column.center[0]) <= column.half_size[0]
                 and abs(y - column.center[1]) <= column.half_size[1]), default=self._plane),
        )

    def crossing(self, start: Point, end: Point, start_support: float, end_support: float) -> float | None:
        """Sum of height changes for an admitted walk, or no admitted crossing.

        A grounded sphere driven horizontally cannot step onto a vertical face
        reaching its center. Check every terrain cell the segment crosses,
        including cells lying strictly between the sampled endpoints.
        """
        dx, dy = end[0] - start[0], end[1] - start[1]
        boundaries = {0.0, 1.0}
        for axis, distance in enumerate((dx, dy)):
            if distance:
                lo, hi = sorted((start[axis], end[axis]))
                edges = self._boundaries[axis]
                crossed = edges[bisect_right(edges, lo):bisect_left(edges, hi)]
                boundaries.update((coordinate - start[axis]) / distance for coordinate in crossed)

        def at(fraction: float, height: float) -> tuple[float, float, float]:
            return start[0] + dx * fraction, start[1] + dy * fraction, height + self.radius

        last = at(0.0, start_support)
        climb = 0.0
        for lo, hi in pairwise(sorted(boundaries)):
            support = (start_support if len(boundaries) == 2 and start_support == end_support
                       else self.support(at((lo + hi) / 2.0, 0.0)[:2]))
            entry, exit = at(lo, support), at(hi, support)
            step = abs(last[2] - entry[2])
            if step >= self.radius or (step and not self.clear(last, entry)) or not self.clear(entry, exit):
                return None
            last = exit
            climb += step
        target = at(1.0, end_support)
        step = abs(last[2] - target[2])
        if step >= self.radius or (step and not self.clear(last, target)):
            return None
        return climb + step

    def clear(self, start: Sequence[float], end: Sequence[float]) -> bool:
        """Check the spherical body along a 3D segment against static obstacles."""
        if not self._ordinary_boxes.ball_clear(start, end, self.radius):
            return False
        a, b = np.asarray(start), np.asarray(end)
        for center, local, box, size in self._oriented:
            start_local = tuple(float(coordinate) for coordinate in local @ (a - center))
            end_local = tuple(float(coordinate) for coordinate in local @ (b - center))
            start_key, end_key = centered_box_segment_key(start_local, end_local, size)
            if not self._checked_in_local_frame(box, start_key, end_key, self.radius):
                return False
        delta = b - a
        norm = float(delta @ delta)
        fractions = np.clip((self._centers - a) @ delta / norm, 0.0, 1.0) if norm else np.zeros(len(self._centers))
        residual = a + fractions[:, None] * delta - self._centers
        return bool((np.einsum("ij,ij->i", residual, residual) >= self._squared).all())
