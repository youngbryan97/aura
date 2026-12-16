"""Exact reach along a translated polynomial path on an integer lattice."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from itertools import zip_longest
from math import comb, prod

from pydantic import BaseModel, ConfigDict, Field

from core.cognition.integer_affine_frame import (
    AffineProofLimit,
    AffineWork,
    affine_frame_from_pairs,
    require_injective_integer_frame,
)
from core.cognition.lattice_motion import affine_step_interval

Interval = tuple[int, int]
Box = tuple[Interval, ...]
Polynomial = tuple[int, ...]


def _merge(runs: list[Interval]) -> list[Interval]:
    merged: list[Interval] = []
    for lower, upper in sorted(runs):
        if merged and lower <= merged[-1][1] + 1:
            merged[-1] = merged[-1][0], max(upper, merged[-1][1])
        else:
            merged.append((lower, upper))
    return merged


def _evaluate(coefficients: Polynomial, at: int, work: AffineWork) -> int:
    work.charge(len(coefficients))
    value = 0
    for coefficient in reversed(coefficients):
        value = value * at + coefficient
        work.check(value)
    return value


def _first_at_least(
    coefficients: Polynomial, target: int, lower: int, upper: int, sign: int, work: AffineWork,
) -> int:
    stop = upper + 1
    while lower < stop:
        mid = (lower + stop) // 2
        if sign * _evaluate(coefficients, mid, work) >= target:
            stop = mid
        else:
            lower = mid + 1
    return lower


def _inside(
    coefficients: Polynomial, band: Interval, lower: int, upper: int, work: AffineWork,
) -> list[Interval]:
    if lower > upper or band[0] > band[1]:
        return []
    while len(coefficients) > 1 and coefficients[-1] == 0:
        coefficients = coefficients[:-1]
    if lower == upper or len(coefficients) == 1:
        return [(lower, upper)] if band[0] <= _evaluate(coefficients, lower, work) <= band[1] else []
    if len(coefficients) == 2:
        work.charge(2)
        interval = affine_step_interval(*coefficients, *band)
        if interval is None:
            return []
        left, right = max(lower, interval[0]), min(upper, interval[1])
        return [(left, right)] if left <= right else []

    pieces = _monotone_pieces(coefficients, lower, upper, work)
    hits = []
    for left, right, sign in pieces:
        low, high = band if sign == 1 else (-band[1], -band[0])
        first = _first_at_least(coefficients, low, left, right, sign, work)
        last = _first_at_least(coefficients, high + 1, first, right, sign, work) - 1
        if first <= last:
            hits.append((first, last))
    return _merge(hits)



def _monotone_pieces(
    coefficients: Polynomial, lower: int, upper: int, work: AffineWork,
) -> list[tuple[int, int, int]]:
    if len(coefficients) <= 2 or lower == upper:
        return [(lower, upper, 1 if len(coefficients) == 1 or coefficients[-1] >= 0 else -1)]
    # Split at sign changes of P(k+1)-P(k). The degree drops at each
    # recursion. Monotonicity is on integer samples and includes plateaus.
    delta = tuple(sum(coefficients[j] * comb(j, i) for j in range(i + 1, len(coefficients)))
                  for i in range(len(coefficients) - 1))
    work.charge(len(coefficients) ** 2)
    work.check(*delta)
    bound = _evaluate(tuple(map(abs, delta)), max(abs(lower), abs(upper)), work)
    ascending = _inside(delta, (0, bound), lower, upper - 1, work)
    pieces = []
    cursor = lower
    for left, right in ascending:
        if cursor < left:
            pieces.append((cursor, left - 1, -1))
        pieces.append((left, right, 1))
        cursor = right + 1
    if cursor < upper:
        pieces.append((cursor, upper - 1, -1))
    pieces.append((upper, upper, 1))
    return pieces


def _extrema(coefficients: Polynomial, upper: int, work: AffineWork) -> Interval:
    values = [_evaluate(coefficients, step, work)
              for low, high, _ in _monotone_pieces(coefficients, 0, upper, work)
              for step in (low, high)]
    return min(values), max(values)


def _boundary_origin_box(
    paths: tuple[tuple[Polynomial, ...], ...],
    origin: list[int],
    bounds: Box,
    horizon: int,
    blockers: tuple[Box, ...],
    work: AffineWork,
) -> dict[str, object]:
    """Invert a whole path against fixed world bounds for all its origins."""
    period = len(paths)
    extents = []
    for axis, old in enumerate(origin):
        extrema = [_extrema((path[axis][0] - old, *path[axis][1:]), (horizon - phase) // period, work)
                   for phase, path in enumerate(paths) if phase <= horizon]
        extents.append((min(lo for lo, _ in extrema), max(hi for _, hi in extrema)))
    admissible = tuple((low - lo, high - hi) for (low, high), (lo, hi) in zip(bounds, extents, strict=True))
    if any(low > high for low, high in admissible):
        return {"boundary_origin_box": None, "boundary_origin_count": 0, "status": "empty"}

    # If any possible origin intersects a blocker at a step, the same step
    # moves the origin box into contact with that blocker. Pull the contact
    # back to a concrete origin. Without such a witness the whole box is safe.
    earliest: tuple[int, tuple[int, ...]] | None = None
    for phase, path in enumerate(paths):
        last = (horizon - phase) // period
        if last < 0:
            continue
        displacement = tuple((poly[0] - old, *poly[1:]) for poly, old in zip(path, origin, strict=True))
        for blocker in blockers:
            target = tuple((low - hi, high - lo) for (low, high), (lo, hi)
                           in zip(blocker, admissible, strict=True))
            if hits := _box_runs(displacement, target, (0, last), work):
                cycle = hits[0][0]
                step = cycle * period + phase
                if earliest is None or step < earliest[0]:
                    values = [_evaluate(poly, cycle, work) for poly in displacement]
                    witness = tuple(max(lo, low - value) for (lo, _), (low, _), value
                                    in zip(admissible, blocker, values, strict=True))
                    earliest = step, witness
    count = prod(hi - lo + 1 for lo, hi in admissible)
    work.check(count)
    result = {"boundary_origin_box": admissible, "boundary_origin_count": count, "status": "proved" if earliest is None else "mixed_or_blocked"}
    if earliest is not None:
        result["blocked_example"] = {"step": earliest[0], "origin": earliest[1]}
    return result

def _box_runs(
    path: tuple[Polynomial, ...], box: Box, steps: Interval, work: AffineWork,
) -> list[Interval]:
    kept = [steps] if steps[0] <= steps[1] else []
    for coordinate, band in zip(path, box, strict=True):
        kept = [run for left, right in kept for run in _inside(coordinate, band, left, right, work)]
        if not kept:
            break
    return kept


@dataclass(frozen=True, slots=True)
class LatticeReach:
    """One reusable formula and its proved prefix under the supplied geometry."""

    coordinates: tuple[Polynomial, ...]
    last_step: int
    stopped_at: int | None
    reason: str
    proof_steps: int

    def at(self, step: int) -> tuple[int, ...]:
        if type(step) is not int or not 0 <= step <= self.last_step:
            raise ValueError("the position is outside the proved prefix")
        work = AffineWork(1024, 4096)
        return tuple(_evaluate(axis, step, work) for axis in self.coordinates)


def lattice_reach(
    origin: tuple[int, ...],
    offsets: tuple[Polynomial, ...],
    bounds: Box,
    blockers: tuple[Box, ...],
    horizon: int,
    *,
    work: AffineWork,
) -> LatticeReach:
    """Find the first forbidden integer sample without enumerating the path.

    Each axis supplies polynomial coefficients of its displacement in ascending
    order. Boundary and occupancy apply to samples. Continuous collision
    between samples requires a separate swept-volume proof.
    """
    dimensions = len(origin)
    if not 1 <= dimensions <= 32 or len(offsets) != dimensions or len(bounds) != dimensions:
        raise ValueError("path and bounds must agree on a supported dimension")
    if type(horizon) is not int or horizon < 0 or len(blockers) > 256:
        raise ValueError("a bounded path needs a nonnegative horizon and bounded blockers")
    if any(not 1 <= len(axis) <= 9 or axis[0] != 0 for axis in offsets):
        raise ValueError("each displacement must start at zero and have degree at most eight")
    if any(len(box) != dimensions or any(lo > hi for lo, hi in box) for box in (bounds, *blockers)):
        raise ValueError("each box needs ordered boundaries on every axis")
    work.charge(dimensions * (1 + len(blockers)))
    work.check(horizon, *origin, *(v for axis in offsets for v in axis),
               *(v for box in (bounds, *blockers) for pair in box for v in pair))
    path = tuple((value, *polynomial[1:]) for value, polynomial in zip(origin, offsets, strict=True))
    last, reason = _reachable_prefix(path, bounds, blockers, horizon, work)
    return LatticeReach(path, last, last + 1 if last < horizon else None, reason, work.spent)


def _reachable_prefix(
    path: tuple[Polynomial, ...], bounds: Box, blockers: tuple[Box, ...], horizon: int, work: AffineWork,
) -> tuple[int, str]:
    inside = _box_runs(path, bounds, (0, horizon), work)
    last = inside[0][1] if inside and inside[0][0] == 0 else -1
    reason = "boundary" if last < horizon else "horizon"
    for box in blockers:
        if hits := _box_runs(path, box, (0, last), work):
            last = hits[0][0] - 1
            reason = "blocker"
    return last, reason


def _periodic_reach(
    origin: tuple[int, ...],
    offsets: tuple[Polynomial, ...],
    phases: tuple[tuple[Polynomial, ...], ...],
    bounds: Box,
    blockers: tuple[Box, ...],
    horizon: int,
    work: AffineWork,
) -> tuple[LatticeReach, tuple[tuple[Polynomial, ...], ...]]:
    """Interleave exact polynomial pieces by their position in the cycle."""
    period = 1 + len(phases)
    first = lattice_reach(origin, offsets, bounds, blockers, horizon // period, work=work)
    stop = first.stopped_at * period if first.stopped_at is not None else horizon + 1
    reason = first.reason
    paths = [first.coordinates]
    for phase, polys in enumerate(phases, start=1):
        if len(polys) != len(origin) or any(not 1 <= len(poly) <= 9 for poly in polys):
            raise ValueError("every phase needs one supported polynomial per axis")
        work.charge(sum(map(len, polys)))
        work.check(*(v for poly in polys for v in poly))
        path = tuple((value + poly[0], *poly[1:]) for value, poly in zip(origin, polys, strict=True))
        paths.append(path)
        end = (stop - 1 - phase) // period
        if end < 0:
            continue
        last, cause = _reachable_prefix(path, bounds, blockers, end, work)
        if last < end:
            stop, reason = (last + 1) * period + phase, cause
    return LatticeReach(first.coordinates, stop - 1, stop if stop <= horizon else None,
                        reason, work.spent), tuple(paths)



def _map_paths(
    phases: tuple[tuple[Polynomial, ...], ...], matrix: Sequence[Sequence[int]],
    shift: Sequence[int], work: AffineWork,
) -> tuple[tuple[Polynomial, ...], ...]:
    require_injective_integer_frame(matrix, len(phases[0]), work)
    mapped = []
    for path in phases:
        columns = tuple(zip_longest(*path, fillvalue=0))
        work.charge(len(columns) * len(matrix) * len(path))
        image = tuple(
            tuple(sum(a * b for a, b in zip(row, column, strict=True)) + (offset if power == 0 else 0)
                  for power, column in enumerate(columns))
            for row, offset in zip(matrix, shift, strict=True)
        )
        work.check(*(value for poly in image for value in poly))
        mapped.append(image)
    return tuple(mapped)

def describe_lattice_reach(result: dict[str, object], *, show_plot: bool = False) -> str:
    last = result["last_step"]
    reason = result["reason"]
    if last == -1:
        summary = ("The starting position is blocked." if reason == "blocker"
                   else "The starting position lies outside the domain.")
    elif reason == "horizon":
        summary = f"All samples through step {last} are reachable under the supplied bounds and blockers."
    else:
        stop = result["stopped_at"]
        obstruction = "a blocked region" if reason == "blocker" else "the domain boundary"
        summary = f"The reachable samples run through step {last}. Step {stop} meets {obstruction}."
    if result.get("coordinate_transport"):
        summary += " The same prefix is proved in the image of the supplied coordinate map."
    if (placements := result.get("placement_count")) is not None:
        summary += f" This step interval applies to all {placements} shifts of the entire frame."
    origins = result.get("origins_for_full_horizon")
    if isinstance(origins, dict):
        count = origins["boundary_origin_count"]
        if origins["status"] == "empty":
            summary += " No starting position keeps the full path inside the fixed boundary."
        elif origins["status"] == "proved":
            summary += f" All {count} starting positions in the reported box can follow the full path."
        else:
            witness = origins["blocked_example"]
            summary += (f" There are {count} starts that fit the boundary. A blocker rules out "
                        f"the start {tuple(witness['origin'])} at step {witness['step']}.")
    if show_plot and (plot := lattice_path_plot(result)) is not None:
        summary += f"\n\n```aura-plot\n{json.dumps(plot, ensure_ascii=False, separators=(',', ':'))}\n```"
    return summary


def lattice_path_plot(result: dict[str, object]) -> dict[str, object] | None:
    """Sample a proved prefix for display, with no interpolation or proof reuse."""
    last = result.get("last_step")
    paths = result.get("phase_coordinates")
    if (result.get("status") != "proved" or type(last) is not int or last < 0
            or not paths or len(paths[0]) not in {2, 3}):
        return None
    # Avoid sending numbers that lose integer precision in the browser.
    if last.bit_length() > 53:
        return None
    steps = range(last + 1) if last < 96 else (last * slot // 95 for slot in range(96))
    points, labels = [], []
    work = AffineWork(3000, 4096)
    try:
        for step in steps:
            cycle, phase = divmod(step, len(paths))
            point = tuple(_evaluate(axis, cycle, work) for axis in paths[phase])
            if any(abs(value).bit_length() > 53 for value in point):
                return None
            points.append(point)
            labels.append(f"Step {step} · ({', '.join(map(str, point))})")
    except AffineProofLimit:
        return None
    excerpt = "Selected samples from the proved prefix." if last >= 96 else "All samples in the proved prefix."
    return {
        "title": "Reachable positions",
        "caption": f"{excerpt} Each dot is one lattice position.",
        "basis": "computed", "axes": list("xyz"[:len(paths[0])]), "interactive": True,
        "series": [{"label": "Reachable samples", "mode": "points", "points": points, "labels": labels}],
    }


class FrameCorrespondence(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    before: list[int] = Field(min_length=1, max_length=32)
    after: list[int] = Field(min_length=1, max_length=32)


class LatticePathSpec(BaseModel):
    """An explicitly supplied sampled path. Coordinates are in one lattice frame."""

    model_config = ConfigDict(extra="forbid", strict=True)
    origin: list[int] = Field(min_length=1, max_length=32)
    offsets: list[list[int]] = Field(min_length=1, max_length=32)
    bounds: list[list[int]] = Field(min_length=1, max_length=32)
    blockers: list[list[list[int]]] = Field(default_factory=list, max_length=256)
    horizon: int = Field(ge=0)
    # Later residues use separate displacement polynomials in the cycle index.
    following_phases: list[list[list[int]]] = Field(default_factory=list, max_length=31)
    check_fixed_frame_origins: bool = False
    co_moving_linear_map: list[list[int]] | None = Field(default=None, max_length=32)
    frame_correspondences: list[FrameCorrespondence] | None = Field(default=None, max_length=64)
    co_moving_shifts: list[list[int]] | None = Field(default=None, max_length=32)

    def prove(self, *, fuel: int, max_bits: int = 4096) -> dict[str, object]:
        work = AffineWork(fuel, max_bits)
        try:
            result, paths = _periodic_reach(
                tuple(self.origin), tuple(map(tuple, self.offsets)),
                tuple(tuple(map(tuple, phase)) for phase in self.following_phases),
                tuple(map(tuple, self.bounds)), tuple(tuple(map(tuple, box)) for box in self.blockers),
                self.horizon, work,
            )
            cycle, residue = divmod(result.last_step, len(paths))
            last_position = (tuple(_evaluate(axis, cycle, work) for axis in paths[residue])
                             if result.last_step >= 0 else None)
            family = {}
            if self.check_fixed_frame_origins:
                family["origins_for_full_horizon"] = _boundary_origin_box(
                    paths, self.origin, tuple(map(tuple, self.bounds)), self.horizon,
                    tuple(tuple(map(tuple, box)) for box in self.blockers), work,
                )
            placement_end = last_position
            output_axes = len(self.origin)
            matrix = self.co_moving_linear_map
            shift = (0,) * (len(matrix) if matrix is not None else 0)
            if self.frame_correspondences is not None:
                if matrix is not None:
                    raise ValueError("supply a frame map or paired points")
                inferred = affine_frame_from_pairs(
                    [(pair.before, pair.after) for pair in self.frame_correspondences],
                    len(self.origin), work,
                )
                if inferred is None:
                    return {
                        "status": "unresolved",
                        "reason": "the paired positions do not determine a unique frame",
                        "proof_steps": work.spent,
                    }
                inferred_matrix, shift = inferred
                matrix = [list(row) for row in inferred_matrix]
            if matrix is not None:
                mapped = _map_paths(paths, matrix, shift, work)
                output_axes = len(mapped[0])
                placement_end = (tuple(_evaluate(axis, cycle, work) for axis in mapped[residue])
                                 if last_position is not None else None)
                family["coordinate_transport"] = {
                    "linear_map": matrix, "offset": shift,
                    "inferred_from_pairs": self.frame_correspondences is not None,
                    "phase_coordinates": mapped,
                    "last_position": placement_end,
                    "scope": "Image of the whole frame, including bounds and every blocker. "
                             "Membership is preserved on the image of the source lattice.",
                }
            if self.co_moving_shifts is not None:
                shifts = self.co_moving_shifts
                if len(shifts) != output_axes or any(len(axis) != 2 or axis[0] > axis[1] for axis in shifts):
                    raise ValueError("the shifts need an ordered interval for every coordinate")
                work.charge(len(shifts))
                work.check(*(coordinate for axis in shifts for coordinate in axis))
                placements = prod(hi - lo + 1 for lo, hi in shifts)
                total = placements * (result.last_step + 1)
                work.check(total)
                family.update({
                    "co_moving_shifts": shifts,
                    "placement_count": placements,
                    "placement_sample_pairs": total,
                    "last_position_box": (
                        [(point + lo, point + hi) for point, (lo, hi) in zip(placement_end, shifts, strict=True)]
                        if placement_end is not None else None
                    ),
                    "translation_rule": "Add each shift to the base path, bounds, and all blockers. "
                                        "The same step interval applies to every shifted frame.",
                })
        except AffineProofLimit as exc:
            return {"status": "unresolved", "reason": str(exc), "proof_steps": work.spent}
        return {"status": "proved", **asdict(result), "samples": result.last_step + 1,
                "last_position": last_position, "period": len(paths), "phase_coordinates": paths,
                "proof_steps": work.spent, **family}
