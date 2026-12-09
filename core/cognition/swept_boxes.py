"""Exact segment intersection with observed axis-aligned occupancy.

A translating body's footprint is represented by growing the stationary
boxes by its half extents. Then one slab intersection tests the whole
motion. The interiors are open so a body can move along a flush surface
and contact at one instant does not count as penetration.
"""
from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np


def _axis_intervals(
    lower: np.ndarray, upper: np.ndarray, position: np.ndarray, direction: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    with np.errstate(over="ignore"):
        first = (lower - position) / direction
        second = (upper - position) / direction
    return np.minimum(first, second), np.maximum(first, second)


def ray_box_distance(origin: np.ndarray, direction: np.ndarray, half_extents: np.ndarray) -> float | None:
    """First positive surface distance in the box's local frame.

    For an origin inside the solid, the visible surface is the exit face.
    The direction must already be normalized in that frame.
    """
    moving = direction != 0.0
    if not moving.any() or (np.abs(origin[~moving]) > half_extents[~moving]).any():
        return None
    near, far = _axis_intervals(-half_extents[moving], half_extents[moving], origin[moving], direction[moving])
    entry, exit = float(near.max()), float(far.min())
    if entry > exit or exit <= 0.0:
        return None
    return entry if entry > 0.0 else exit


@dataclass(frozen=True, slots=True)
class SweepEntry:
    """Entry into one obstacle, measured as a fraction of the proposed motion."""

    box_index: int
    fraction: float
    axes: tuple[int, ...]


class SweptBoxes:
    """One geometric snapshot, in a common frame of reference."""

    def __init__(
        self,
        boxes: Iterable[tuple[Sequence[float], Sequence[float]]],
        size: Sequence[float],
    ) -> None:
        footprint = np.asarray(size, dtype=float)
        self._dims = footprint.size
        if footprint.ndim != 1 or not self._dims or not np.isfinite(footprint).all() or (footprint < 0).any():
            raise ValueError("the mover needs finite nonnegative extents")
        centers = []
        extents = []
        for center, size_of_box in boxes:
            centers.append(center)
            extents.append(size_of_box)
        shape = (len(centers), self._dims)
        centers = np.asarray(centers, dtype=float) if centers else np.empty(shape)
        extents = np.asarray(extents, dtype=float) if extents else np.empty(shape)
        if (centers.shape != shape or extents.shape != shape
                or not np.isfinite(centers).all() or not np.isfinite(extents).all()):
            raise ValueError("box geometry must be finite and in the mover's coordinate frame")
        if (extents <= 0).any():
            raise ValueError("each box must enclose a positive extent on every axis")
        half = (extents + footprint) / 2
        self._lower, self._upper = centers - half, centers + half

    def clear(self, start: Sequence[float], end: Sequence[float], *, observed_free_start: bool = False) -> bool:
        """Whether the body avoids the recorded interiors along the segment.

        A measured free pose can be inside an inflated voxel from a coarse
        occupancy map. From such a voxel the mover may leave through a nearest
        face or move parallel to it. It may never move deeper toward its center.
        Only callers with an observed free pose may use this contact model.
        """
        a, b, candidates = self._sweep(start, end)
        if observed_free_start:
            inside = ((self._lower < a) & (a < self._upper)).all(axis=1)
            if inside.any():
                to_lower = a - self._lower[inside]
                to_upper = self._upper[inside] - a
                nearest = np.minimum(to_lower, to_upper).min(axis=1, keepdims=True)
                delta = b - a
                along_face = ((to_lower == nearest) & (delta <= 0.0)) | ((to_upper == nearest) & (delta >= 0.0))
                if not along_face.any(axis=1).all():
                    return False
                candidates &= ~inside
        if not candidates.any():
            return True
        if (a == b).all():
            return False
        enter, leave, _ = self._slabs(a, b, candidates)
        return not bool((enter < leave).any())

    def first_entries(self, start: Sequence[float], end: Sequence[float]) -> tuple[SweepEntry, ...]:
        """First new contacts, including simultaneous faces and obstacles.

        A box already intersecting the start is a current overlap for the
        caller's contact solver. An exact tangent does not enter an interior.
        """
        a, b, candidates = self._sweep(start, end)
        candidates &= ~((self._lower < a) & (a < self._upper)).all(axis=1)
        if not candidates.any() or (a == b).all():
            return ()
        enter, leave, near = self._slabs(a, b, candidates)
        earliest = np.where(enter < leave, enter, np.inf).min()
        if not np.isfinite(earliest):
            return ()
        boxes = np.flatnonzero(candidates)
        axes = np.flatnonzero(a != b)
        return tuple(
            SweepEntry(int(boxes[row]), float(earliest),
                       tuple(int(axis) for axis in axes[near[row] == earliest]))
            for row in np.flatnonzero((enter == earliest) & (enter < leave))
        )

    def _sweep(
        self, start: Sequence[float], end: Sequence[float],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        a, b = np.asarray(start, dtype=float), np.asarray(end, dtype=float)
        if (a.shape != (self._dims,) or b.shape != a.shape
                or not np.isfinite(a).all() or not np.isfinite(b).all()):
            raise ValueError("the segment must be finite and in the box coordinate frame")
        candidates = ((np.minimum(a, b) < self._upper) & (np.maximum(a, b) > self._lower)).all(axis=1)
        return a, b, candidates

    def _slabs(
        self, a: np.ndarray, b: np.ndarray, candidates: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        moving = a != b
        near, far = _axis_intervals(
            self._lower[candidates][:, moving], self._upper[candidates][:, moving], a[moving], b[moving] - a[moving],
        )
        enter = np.maximum(near.max(axis=1), 0.0)
        leave = np.minimum(far.min(axis=1), 1.0)
        return enter, leave, near
