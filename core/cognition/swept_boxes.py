"""Exact segment intersection with observed axis-aligned occupancy.

A translating body's footprint is represented by growing the stationary
boxes by its half extents. Then one slab intersection tests the whole
motion. The interiors are open so a body can move along a flush surface
and contact at one instant does not count as penetration.
"""
from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np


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
        a, b = np.asarray(start, dtype=float), np.asarray(end, dtype=float)
        if (a.shape != (self._dims,) or b.shape != a.shape
                or not np.isfinite(a).all() or not np.isfinite(b).all()):
            raise ValueError("the segment must be finite and in the box coordinate frame")
        # Swept envelope excludes boxes before solving entry and exit times.
        candidates = ((np.minimum(a, b) < self._upper) & (np.maximum(a, b) > self._lower)).all(axis=1)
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
        moving = a != b
        if not moving.any():
            return False
        delta = b[moving] - a[moving]
        one = (self._lower[candidates][:, moving] - a[moving]) / delta
        other = (self._upper[candidates][:, moving] - a[moving]) / delta
        enter = np.maximum(np.minimum(one, other).max(axis=1), 0.0)
        leave = np.minimum(np.maximum(one, other).min(axis=1), 1.0)
        return not bool((enter < leave).any())
