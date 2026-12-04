"""Which of them it is: another party read as one of several it could be, by how well each foretold what it did.

Something else acts in the world, and it could be one of several: a program at one of its settings, a person in one of
their habits, a machine in one of its modes. Each candidate can be asked what it would do in a situation (a copy of it
run there, a model of it). What the party really did, situation after situation, weighs each candidate by how often it
foretold that (core/cognition/what_could_still_be.py).

How alike a candidate and the party are when the candidate is the party is measured, not set: a copy of a program run
as the world runs it foretold the world's own answer 126 times in 150 (3 December 2026, a board program at its full
setting, core/skills/a_judge_her_world_keeps.py). So an answer a candidate did not foretell lowers it and does not rule it
out, and an answer no candidate foretold says nothing of which it is.

Where a candidate misses, what the party did instead is one of the few acts that are plausible there, those some
candidate foretold, not any act at all. Spread over every act open, one miss weighed 150 to 1, and a board program's
game at its full setting was read, measured 3 December 2026, as one setting below it, certain at 1.0 after twelve
answers: a copy run as the world runs it differs from itself one answer in six, and when it does, it answers as the
setting next to it would.

Measured 4 December 2026 on 45 recorded games against that program at a setting the world's own lines show (1,228
replies; settings 1, 6, 12 and 24 among eight candidates, each a copy run three times as the world runs it). A copy
differs from itself: with four threads its runs gave one reply on 99% of positions at the lowest setting, on half of
them at settings 4 to 8, and on 78% at the deepest. So the setting was named rightly in 25 games, no more, since
neighbouring settings of such a program foretell much the same. What it would do next was foretold as well as by a copy
at its true setting: the likeliest reply was the one made 0.832 of the time, against 0.835 for a copy at its true
setting, 0.776 for one at its strongest, and 0.768 with every setting weighed alike. Each reply counted fully, a
game's replies named a setting at 0.9 or more in 14 games, 4 of them wrongly. Counted at 0.4 each (fitted on the other
games: 0.4 in 42 of 45), all 5 so named were right.

Nothing here knows what the party or the situations are.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Hashable, Iterable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from core.cognition.floor_classes import FloorPartition
from core.cognition.what_could_still_be import WhatCouldStillBe

__all__ = ["ReplyRuns", "THE_PARTY", "calibrate_reply_sampling", "what_it_would_do", "which_it_is"]

THE_PARTY = "which of them it is"


@dataclass(frozen=True, slots=True)
class ReplyRuns:
    """Independent repeated trials of one candidate in the same situation."""

    counts: Mapping[Hashable, int]

    def __post_init__(self) -> None:
        counts = dict(self.counts)
        if not counts or any(type(count) is not int or count < 1 for count in counts.values()):
            raise ValueError("reply trials require positive integer counts")
        object.__setattr__(self, "counts", MappingProxyType(counts))


def calibrate_reply_sampling(situations: Iterable[Mapping[Hashable, ReplyRuns]]) -> float:
    """Fit the uniform mixing share by predicting each trial from the others.

    The held-out log likelihood is concave in a uniform mixing share. This
    fits its maximum without looking at the party's replies. Exact class
    counts are excluded because their cardinality measures possible choices.
    """
    rows = []
    for candidates in situations:
        if any(not isinstance(runs, ReplyRuns) for runs in candidates.values()):
            raise TypeError("reply calibration requires repeated observed trials")
        support = {act for runs in candidates.values() for act in runs.counts}
        if len(support) < 2:
            continue
        uniform = 1.0 / len(support)
        for runs in candidates.values():
            total = sum(runs.counts.values())
            if total > 1:
                for count in runs.counts.values():
                    leave_one_out = (count - 1) / (total - 1)
                    rows.append((count, leave_one_out, uniform - leave_one_out))
    if not rows:
        raise ValueError("no repeated reply trials can distinguish sampling calibration")

    def slope(weight: float) -> float:
        return math.fsum(
            count * delta / chance if (chance := observed + weight * delta) > 0 else math.inf
            for count, observed, delta in rows
        )

    if slope(0.0) <= 0.0:
        return 0.0
    if slope(1.0) >= 0.0:
        return 1.0
    low, high = 0.0, 1.0
    for _ in range(48):
        middle = (low + high) / 2.0
        if slope(middle) > 0.0:
            low = middle
        else:
            high = middle
    return (low + high) / 2.0


def which_it_is(
    candidates: Mapping[Hashable, Callable[[Any], Any]],
    seen: Iterable[tuple[Any, Hashable]],
    *,
    alike: float,
    held: WhatCouldStillBe | None = None,
    sampled_mix: float = 0.0,
    each_counts: float = 1.0,
) -> WhatCouldStillBe:
    """Weigh each candidate once per observed reply under its stated distribution. ``each_counts`` is how much one
    reply counts, as a power on how likely it was under each candidate: the replies of one party are not each a fresh
    look at which it is."""
    _validate_parameters(alike, sampled_mix)
    if not each_counts > 0.0:
        raise ValueError("a reply counts for something")
    held = held if held is not None else WhatCouldStillBe.of({THE_PARTY: list(candidates)})
    names = held.could_be(THE_PARTY)
    for situation, did in seen:
        acts, forecasts = _forecasts(candidates, names, situation, alike, sampled_mix)
        if did not in acts or not forecasts:
            continue
        likelihoods = {name: shares[did] ** each_counts for name, shares in forecasts.items()}
        if len(set(likelihoods.values())) > 1:
            held.observe((THE_PARTY,), lambda name, known=likelihoods: known.get(name, 1.0),
                         because=f"it did {did}")
    return held


def what_it_would_do(
    held: WhatCouldStillBe,
    candidates: Mapping[Hashable, Callable[[Any], Any]],
    situation: Any,
    *,
    alike: float,
    sampled_mix: float = 0.0,
) -> dict[Hashable, float]:
    """Mix supported predictions without claiming a unique identity for the party."""
    _validate_parameters(alike, sampled_mix)
    if not held.exact():
        return {}
    weights = held.spread(THE_PARTY)
    acts, forecasts = _forecasts(candidates, weights, situation, alike, sampled_mix)
    if not forecasts:
        return {}
    mass = {act: math.fsum(weights[name] * shares[act] for name, shares in forecasts.items()) for act in acts}
    total = math.fsum(mass.values())
    return {act: value / total for act, value in sorted(mass.items(), key=lambda row: -row[1])}


def _validate_parameters(alike: float, sampled_mix: float) -> None:
    if not 0.0 < alike < 1.0 or not 0.0 <= sampled_mix <= 1.0:
        raise ValueError("invalid reply fidelity or sampling calibration")


def _forecasts(
    candidates: Mapping[Hashable, Callable[[Any], Any]], names: Iterable[Hashable], situation: Any,
    alike: float, sampled_mix: float,
) -> tuple[tuple[Hashable, ...], dict[Hashable, dict[Hashable, float]]]:
    eligible = set(names)
    reported = {name: ask(situation) for name, ask in candidates.items() if name in eligible}
    if reported.keys() != eligible:
        return (), {}
    predictions = {name: _shares(answer) for name, answer in reported.items()}
    if not predictions or any(not shares for shares in predictions.values()):
        return (), {}
    acts = tuple(dict.fromkeys(act for shares in predictions.values() for act in shares))
    if len(acts) == 1:
        return acts, {name: {acts[0]: 1.0} for name in predictions}
    mistakes = (1.0 - alike) / (len(acts) - 1)
    forecasts = {}
    for name, shares in predictions.items():
        mix = sampled_mix if isinstance(reported[name], ReplyRuns) else 0.0
        forecast = {}
        for act in acts:
            share = (1.0 - mix) * shares.get(act, 0.0) + mix / len(acts)
            forecast[act] = alike * share + mistakes * (1.0 - share)
        forecasts[name] = forecast
    return acts, forecasts


def _shares(answer: Any) -> dict[Hashable, float]:
    if answer is None:
        return {}
    if isinstance(answer, FloorPartition):
        if not answer.complete:
            return {}
        counts = dict(answer.counts)
    elif isinstance(answer, ReplyRuns):
        counts = answer.counts
    elif isinstance(answer, Mapping):
        counts = {act: float(value) for act, value in answer.items()}
        if any(not math.isfinite(value) or value < 0 for value in counts.values()):
            return {}
        scale = max(counts.values(), default=0)
        if not scale:
            return {}
        counts = {act: value / scale for act, value in counts.items() if value > 0}
    else:
        return {answer: 1.0}
    total = sum(counts.values())
    return {act: count / total for act, count in counts.items()} if total else {}
