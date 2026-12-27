"""Minimize the worst-case number of measurements over a finite candidate set."""

from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import dataclass
from functools import cache, reduce
from operator import or_

OBSERVATION_CANDIDATE_LIMIT = 12
_MAX_OUTCOMES = 512


@dataclass(frozen=True, slots=True)
class ObservationSeparation:
    status: str
    first: int | None = None
    worst_case_observations: int | None = None
    subsets_checked: int = 0


def minimum_observation_plan(
    candidate_count: int, observations: Sequence[Collection[int]],
) -> ObservationSeparation:
    """Each observation supplies its possible survivor masks.

    Masks may overlap when an outcome is compatible with several candidates.
    A measurement that can leave every current candidate alive cannot lower
    the worst case. All useful branches shrink the candidate set, so that
    set alone determines the optimal continuation for a fixed scene.
    """
    if candidate_count < 0:
        raise ValueError("Candidate counts must be nonnegative.")
    if candidate_count <= 1:
        return ObservationSeparation("already_separated", worst_case_observations=0)
    if candidate_count > OBSERVATION_CANDIDATE_LIMIT or sum(map(len, observations)) > _MAX_OUTCOMES:
        return ObservationSeparation("budget_exceeded")

    initial = (1 << candidate_count) - 1
    outcomes = tuple(tuple(sorted(set(masks))) for masks in observations)
    if any(any(mask <= 0 or mask & ~initial for mask in masks) or reduce(or_, masks, 0) != initial
           for masks in outcomes):
        raise ValueError("Each measurement must cover the full candidate set.")
    arity = max(map(len, outcomes), default=1)
    if arity < 2:
        return ObservationSeparation("unresolved", subsets_checked=1)

    unresolved = candidate_count + 1

    @cache
    def solve(remaining: int) -> tuple[int, int | None]:
        size = remaining.bit_count()
        if size <= 1:
            return 0, None
        best, first = unresolved, None
        lower_bound, leaves = 1, arity
        while leaves < size:
            leaves *= arity
            lower_bound += 1
        for index, masks in enumerate(outcomes):
            branches = {mask & remaining for mask in masks}
            if remaining in branches:
                continue
            depth = 1 + max(solve(branch)[0] for branch in branches)
            if depth < best:
                best, first = depth, index
                if best == lower_bound:
                    break
        return best, first

    worst_case, chosen = solve(initial)
    checked = solve.cache_info().currsize
    if chosen is None:
        return ObservationSeparation("unresolved", subsets_checked=checked)
    return ObservationSeparation("bounded_strategy", chosen, worst_case, checked)
