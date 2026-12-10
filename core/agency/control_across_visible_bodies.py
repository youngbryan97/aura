"""Distinguish shared control responses from movement of the view."""
from __future__ import annotations

import itertools
import math
import statistics
from collections import defaultdict
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class JointControlObservation:
    key: str
    bodies: tuple[int, int]
    epoch: int
    neutral_trials: tuple[float, ...]
    active_trials: tuple[float, ...]


def _synchronized_velocities(first: Any, second: Any, trial: tuple[str, float]) -> tuple | None:
    if trial in first.interrupted or trial in second.interrupted:
        return None
    if trial[0] and (trial in first.pinned_in or trial in second.pinned_in):
        return None
    paired = [{t: (x, y) for t, x, y in evidence.timed[trial] if t > trial[1]
               and all(math.isfinite(v) for v in (t, x, y))}
              for evidence in (first, second)]
    times = sorted(paired[0].keys() & paired[1].keys())
    if len(times) < 2:
        return None
    speeds = tuple(tuple(statistics.fmean(by_time[t][axis] for t in times) for axis in (0, 1))
                   for by_time in paired)
    relative = tuple(a - b for a, b in zip(*speeds, strict=True))
    return (*speeds, relative)


def shared_control_observations(
    histories: dict[int, Any], births: dict[int, float], *, epoch: int, since: float,
    statistic_over: float, effect_over: float,
) -> tuple[JointControlObservation, ...]:
    """Use repeated, simultaneous responses against matched neutral trials.

    Each track must respond and the pair must change relative motion. A
    translation of the whole view cannot establish such a contrast. The
    trials must belong to both tracks' current lifetimes and the current
    scene. Other tracks entering the scene cannot invalidate the pair.
    """
    from core.agency.which_one_answers_to_her import _contingency

    observations = []
    for pair in itertools.combinations(sorted(histories), 2):
        first, second = (histories[number] for number in pair)
        jointly_visible_since = max(since, *(births[number] for number in pair))
        by_key: dict[str, dict[float, tuple]] = defaultdict(dict)
        for trial in sorted(first.timed.keys() & second.timed.keys()):
            key, began = trial
            if (math.isfinite(began) and began >= jointly_visible_since
                    and (speeds := _synchronized_velocities(first, second, trial))):
                by_key[key][began] = speeds
        neutral = by_key.pop("", {})
        if len(neutral) < 2:
            continue
        for key, active in by_key.items():
            if len(active) < 2:
                continue
            contrasts = (_contingency({"": [sample[part] for sample in neutral.values()],
                                       key: [sample[part] for sample in active.values()]}) for part in range(3))
            if all(statistic > statistic_over and effect > effect_over for statistic, effect in contrasts):
                observations.append(JointControlObservation(key, pair, epoch, tuple(neutral), tuple(active)))
    return tuple(observations)
