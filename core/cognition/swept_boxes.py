"""Exact segment intersection with observed axis-aligned occupancy.

A translating body's footprint is represented by growing the stationary
boxes by its half extents. Then one slab intersection tests the whole
motion. The interiors are open so a body can move along a flush surface
and contact at one instant does not count as penetration.
"""
from __future__ import annotations

import math
from fractions import Fraction
from functools import lru_cache
from itertools import pairwise
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np


def covered_segment(
    start: Sequence[int | float],
    end: Sequence[int | float],
    boxes: Iterable[tuple[Sequence[int | float], Sequence[int | float]]],
) -> bool:
    """Whether a whole segment lies in the union of half-open boxes in its frame.

    Box coordinates are lower and upper corners. The upper faces are open.
    Exact crossing parameters preserve the difference between a shared face and
    a gap, including a gap consisting of one excluded point.
    """
    if not len(start) or len(start) != len(end):
        raise ValueError("the segment needs a common coordinate frame")
    origin = tuple(map(Fraction, start))
    direction = tuple(Fraction(to) - at for at, to in zip(origin, end, strict=True))
    inverse = tuple(1 / delta if delta else Fraction(0) for delta in direction)
    zero, one = Fraction(0), Fraction(1)
    intervals = []
    for lower, upper in boxes:
        if len(lower) != len(origin) or len(upper) != len(origin):
            raise ValueError("the boxes and segment need a common coordinate frame")
        edges = []
        for at, scale, lower_face, upper_face in zip(origin, inverse, lower, upper, strict=True):
            low, high = Fraction(lower_face), Fraction(upper_face)
            if low >= high or (scale == 0 and not low <= at < high):
                break
            if scale > 0:
                edges.append(((low - at) * scale, (high - at) * scale, True))
            elif scale < 0:
                edges.append(((high - at) * scale, (low - at) * scale, False))
        else:
            interval = _relative_coverage(tuple(sorted(edges)))
            if interval is not None:
                intervals.append(interval)
    reached, included = zero, False
    for left, open_left, right, right_included in sorted(intervals):
        if left > reached or (left == reached and open_left and not included):
            return False
        if right >= reached:
            included = right_included or (right == reached and included)
            reached = right
        if reached == one and included:
            return True
    return False


@lru_cache(maxsize=2048)
def _relative_coverage(
    edges: tuple[tuple[Fraction, Fraction, bool], ...],
) -> tuple[Fraction, bool, Fraction, bool] | None:
    """Reuse clipping in the path's parameter frame, with the original open faces."""
    left, right = Fraction(0), Fraction(1)
    left_included, right_included = True, True
    for entry, exit, entry_included in edges:
        if entry >= left:
            left_included = entry_included and (entry > left or left_included)
            left = entry
        if exit <= right:
            right_included = not entry_included and (exit < right or right_included)
            right = exit
        if right < left:
            return None
    if left < right or (left_included and right_included):
        return left, not left_included, right, right_included
    return None


def centered_box_segment_key(
    start: Sequence[float], end: Sequence[float], dimensions: Sequence[float],
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Canonical endpoints under the exact symmetries of a centered box.

    Reflection along any axis preserves clearance. Axes may exchange only
    with axes of identical length. Keep world-space vectors at the caller.
    """
    grouped: dict[float, list[tuple[float, float]]] = {}
    for size, first, last in zip(dimensions, start, end, strict=True):
        grouped.setdefault(size, []).append(min((first, last), (-first, -last)))
    axes = {size: iter(sorted(pairs)) for size, pairs in grouped.items()}
    first, last = zip(*(next(axes[size]) for size in dimensions), strict=True)
    return first, last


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


@dataclass(frozen=True, slots=True)
class BallEntry:
    """A ball touches a box, with the normal pointing from ball to box."""

    box_index: int
    fraction: float
    normal: np.ndarray


def _ball_entry(
    a: np.ndarray, delta: np.ndarray, lower: np.ndarray, upper: np.ndarray, radius_squared: float,
) -> float | None:
    # The nearest point on a box changes affine form only as a coordinate
    # crosses a face. Within each span the squared distance is a quadratic.
    moving = delta != 0.0
    near, far = _axis_intervals(lower[moving], upper[moving], a[moving], delta[moving])
    boundaries = sorted({0.0, 1.0, *(float(t) for t in np.r_[near, far] if 0.0 < t < 1.0)})
    for left, right in pairwise(boundaries):
        middle = a + delta * ((left + right) / 2)
        clipped = np.clip(middle, lower, upper)
        outside = middle != clipped
        offset = (a + delta * left)[outside] - clipped[outside]
        velocity = delta[outside]
        square = float(velocity @ velocity)
        cross = float(offset @ velocity)
        constant = float(offset @ offset) - radius_squared
        if square == 0.0:
            if constant < 0.0:
                return left
            continue
        discriminant = cross * cross - square * constant
        if discriminant <= 0.0:
            continue
        pivot = -cross - math.copysign(math.sqrt(discriminant), cross)
        first, second = sorted((pivot / square, constant / pivot))
        entry = max(0.0, first)
        if entry < min(right - left, second):
            return left + entry
    return None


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
                if not self._leaves_overlap(a, b - a, inside):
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
        if not candidates.any():
            return ()
        return self._first_entries(a, b, candidates)

    def _first_entries(self, a: np.ndarray, b: np.ndarray, candidates: np.ndarray) -> tuple[SweepEntry, ...]:
        candidates = candidates & ~((self._lower < a) & (a < self._upper)).all(axis=1)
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

    def slide(self, start: Sequence[float], displacement: Sequence[float], *,
              observed_free_start: bool = False) -> tuple[np.ndarray, frozenset[int]]:
        """Advance to each first contact and spend the remaining motion along its faces.

        A blocked coordinate stays at the exact face. Every contact removes
        at least one remaining component, bounding the number of sweeps by
        the dimension of the geometry.
        """
        origin = np.asarray(start, dtype=float)
        remaining = np.asarray(displacement, dtype=float)
        if remaining.shape != (self._dims,):
            raise ValueError("displacement must be in the box coordinate frame")
        position, destination, candidates = self._sweep(origin, origin + remaining)
        if not candidates.any() or not remaining.any():
            return destination, frozenset()
        blocked: set[int] = set()
        inside = ((self._lower < position) & (position < self._upper)).all(axis=1)
        if inside.any():
            if not observed_free_start:
                return position, frozenset(int(axis) for axis in np.flatnonzero(remaining))
            if not self._leaves_overlap(position, remaining, inside):
                for axis in np.flatnonzero(remaining):
                    component = np.zeros_like(remaining)
                    component[axis] = remaining[axis]
                    if not self._leaves_overlap(position, component, inside):
                        blocked.add(int(axis))
                remaining = remaining.copy()
                remaining[list(blocked)] = 0.0
                if not self._leaves_overlap(position, remaining, inside):
                    return position, frozenset(int(axis) for axis in np.flatnonzero(displacement))
                position, destination, candidates = self._sweep(position, position + remaining)
        while remaining.any():
            entries = self._first_entries(position, destination, candidates)
            if not entries:
                return position + remaining, frozenset(blocked)
            fraction = entries[0].fraction
            position = position + remaining * fraction
            axes: set[int] = set()
            for entry in entries:
                for axis in entry.axes:
                    faces = self._lower if remaining[axis] > 0 else self._upper
                    position[axis] = faces[entry.box_index, axis]
                    axes.add(axis)
            if not axes:
                # Numerical coincidence at the origin cannot prove a safe
                # continuation along an unclassified face.
                blocked.update(int(axis) for axis in np.flatnonzero(remaining))
                break
            blocked.update(axes)
            remaining = remaining * (1.0 - fraction)
            remaining[list(axes)] = 0.0
            position, destination, candidates = self._sweep(position, position + remaining)
        return position, frozenset(blocked)

    def touches_toward(self, at: Sequence[float], direction: Sequence[float]) -> bool:
        """Whether motion in this direction would immediately enter a touching box."""
        position = np.asarray(at, dtype=float)
        delta = np.asarray(direction, dtype=float)
        if (position.shape != (self._dims,) or delta.shape != position.shape
                or not np.isfinite(position).all() or not np.isfinite(delta).all()):
            raise ValueError("contact needs finite coordinates in the box frame")
        inner = (self._lower < position) & (position < self._upper)
        inward = ((self._lower == position) & (delta > 0.0)) | ((self._upper == position) & (delta < 0.0))
        return bool(((inner | inward).all(axis=1) & inward.any(axis=1)).any())

    def _leaves_overlap(self, at: np.ndarray, delta: np.ndarray, inside: np.ndarray) -> bool:
        to_lower = at - self._lower[inside]
        to_upper = self._upper[inside] - at
        nearest = np.minimum(to_lower, to_upper).min(axis=1, keepdims=True)
        along_face = ((to_lower == nearest) & (delta <= 0.0)) | ((to_upper == nearest) & (delta >= 0.0))
        return bool(along_face.any(axis=1).all())

    def ball_clear(self, start: Sequence[float], end: Sequence[float], radius: float) -> bool:
        """Whether the translating ball avoids the box interiors at all poses."""
        if not math.isfinite(radius) or radius <= 0.0:
            raise ValueError("the ball needs a finite positive radius")
        a, b, candidates = self._sweep(start, end, margin=radius)
        lower, upper = self._lower[candidates], self._upper[candidates]
        limit = radius * radius
        for point in (a, b):
            offset = point - np.clip(point, lower, upper)
            if (np.einsum("ij,ij->i", offset, offset) < limit).any():
                return False
        delta = b - a
        return not any(_ball_entry(a, delta, low, high, limit) is not None
                       for low, high in zip(lower, upper, strict=True))

    def first_ball_entries(
        self, start: Sequence[float], end: Sequence[float], radius: float, *, tunneling_only: bool = False,
    ) -> tuple[BallEntry, ...]:
        """Continuous contact with a translating ball in any dimension.

        An initial overlap remains a current contact. If the caller is using
        a discrete solver at the endpoint, it can ask only for the intervals
        that would otherwise cross a box between two non-overlapping poses.
        """
        if not math.isfinite(radius) or radius <= 0.0:
            raise ValueError("the ball needs a finite positive radius")
        a, b, candidates = self._sweep(start, end, margin=radius)
        if not candidates.any() or (a == b).all():
            return ()
        indices = np.flatnonzero(candidates)
        lower, upper = self._lower[candidates], self._upper[candidates]
        radius_squared = radius * radius
        offset = a - np.clip(a, lower, upper)
        eligible = np.einsum("ij,ij->i", offset, offset) >= radius_squared
        if tunneling_only:
            offset = b - np.clip(b, lower, upper)
            eligible &= np.einsum("ij,ij->i", offset, offset) >= radius_squared

        delta = b - a
        entries: list[BallEntry] = []
        earliest = math.inf
        for row in np.flatnonzero(eligible):
            hit = _ball_entry(a, delta, lower[row], upper[row], radius_squared)
            if hit is None or hit > earliest:
                continue
            center = a + delta * hit
            toward = np.clip(center, lower[row], upper[row]) - center
            norm = float(np.linalg.norm(toward))
            if norm == 0.0:
                continue
            if hit < earliest:
                earliest = hit
                entries.clear()
            entries.append(BallEntry(int(indices[row]), hit, toward / norm))
        return tuple(entries)

    def _sweep(
        self, start: Sequence[float], end: Sequence[float], *, margin: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        a, b = np.asarray(start, dtype=float), np.asarray(end, dtype=float)
        if (a.shape != (self._dims,) or b.shape != a.shape
                or not np.isfinite(a).all() or not np.isfinite(b).all()):
            raise ValueError("the segment must be finite and in the box coordinate frame")
        candidates = ((np.minimum(a, b) - margin < self._upper)
                      & (np.maximum(a, b) + margin > self._lower)).all(axis=1)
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
