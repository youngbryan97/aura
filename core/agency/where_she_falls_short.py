"""Where she falls short, measured from her own record, and whether that has changed since.

An objective of hers (core/agency/her_objectives.py) began as a question put to her model: was there something it
wanted to bring about? It was asked four times by 29 November 2026, and each came to nothing. Bryan, 28 November:
"aura shouldnt be reduce to her model. real systems engineering to find solutions for issues and gaps first."

What she could set out to bring about is read here from what came of what she did, with no model asked:

- A sort of act of hers that comes to little and is not getting better. Every act she chooses on her own time is kept
  with what came of it (core/agency/what_she_does_next.py), where nothing in particular is 0. A sort falls short where
  its outcomes are below that beyond chance, and its later outcomes are not better than its earlier ones beyond chance.
  One that is getting better already is left to.
- A way her own work keeps failing: the same stop on goal after goal (core/agency/what_keeps_failing_her.py).

Each says what it is measured by and where it stands, so it can be told later whether it changed:

- A sort of act is better where what came of it since ranks above what came of it before, beyond chance (Mann and
  Whitney's test). Outcomes are cut off at -1 and many are alike, so what is read is their order and their sign, never
  their spread: by a t-test, three outcomes of about -1.00 said a sort of act fell short.
- A way of failing has stopped where as many goals as have gone by without it would be unlikely, were it as common as
  it was: (1 - share) to the power of that many.

What is lost to each a day is how far short it falls, times how often that happens: in worth for a sort of act, and in
goals stopped for a way of failing. The two are not the same unit, and one is never ranked against the other by it.
Measured on
29 November 2026, going on with what people asked was the one sort of act that fell short without getting better (22
outcomes, a mean of -0.68, -0.70 in the first half and -0.66 in the second), while her goals, what she looked into and
what she made were all getting better.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

__all__ = ["NOT_HERS_TO_BETTER", "Outcome", "Shortfall", "WRONG", "acts_that_fall_short", "has_improved", "has_stopped",
           "outcomes_of", "ways_that_fall_short"]

#: The chance of calling a difference real that is not: the conventional level.
WRONG = 0.05
#: Sorts of act that are not a thing to get better at here: setting out, whose worth is its steps', and resting.
NOT_HERS_TO_BETTER = frozenset({"objective", "rest"})
_DAY_S = 86400.0


@dataclass(frozen=True)
class Outcome:
    """What one act came to: when, of what sort, and its worth, -1 to 1, where nothing in particular is 0."""

    at: float
    kind: str
    worth: float


@dataclass(frozen=True)
class Shortfall:
    """Something of hers that comes to less than it could, and what it is measured by."""

    #: ``act:<sort>`` or ``way:<how>``: the same words each time, so it is one shortfall however often it is read.
    key: str
    #: How it is measured: "act" by what its outcomes come to, "way" by how many goals it stops.
    measure: str
    #: What it is of: the sort of act, or the way of failing.
    of: str
    #: Where it stands: the mean outcome of a sort of act, or the share of her goals a way of failing stopped.
    stands: float
    #: How many outcomes, or goals, say so.
    said_by: int
    #: How much is lost to it a day, in the unit of its measure: worth for "act", goals stopped for "way".
    lost_a_day: float


def outcomes_of(choices: Iterable[Any]) -> list[Outcome]:
    """What came of her choices, oldest first. One put down, or whose outcome was never read, says nothing of its sort."""
    out = []
    for chosen in choices:
        worth = getattr(chosen, "reward", None)
        if worth is None or math.isnan(float(worth)):
            continue
        out.append(Outcome(float(chosen.at), str(chosen.kind), float(worth)))
    return sorted(out, key=lambda outcome: outcome.at)


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values)


def _below_nothing(values: Sequence[float]) -> bool:
    """Whether outcomes are below nothing in particular beyond chance, by the exact sign test: how often as many of them
    would fall below 0, were above and below as likely. Five below and none above is the fewest that can say so."""
    below, told = sum(value < 0.0 for value in values), sum(value != 0.0 for value in values)
    return told > 0 and sum(math.comb(told, k) for k in range(below, told + 1)) / 2.0 ** told < WRONG


def has_improved(before: Sequence[float], since: Sequence[float]) -> bool:
    """Whether what came since ranks above what came before, beyond chance (Mann and Whitney's test)."""
    if not before or not since or len({*before, *since}) == 1:
        return False
    from scipy.stats import mannwhitneyu

    return float(mannwhitneyu(since, before, alternative="greater").pvalue) < WRONG


def has_stopped(share: float, gone_by: int) -> bool:
    """Whether a way of failing that stopped ``share`` of her goals has stopped: ``gone_by`` goals without it would be
    unlikely were it as common as it was."""
    if gone_by <= 0 or share <= 0.0:
        return False
    return share >= 1.0 or (1.0 - share) ** gone_by < WRONG


def acts_that_fall_short(outcomes: Iterable[Outcome]) -> list[Shortfall]:
    """Each sort of act that comes to less than nothing in particular and is not getting better, the most lost first."""
    by_kind: dict[str, list[Outcome]] = {}
    for outcome in outcomes:
        if outcome.kind not in NOT_HERS_TO_BETTER:
            by_kind.setdefault(outcome.kind, []).append(outcome)
    out = []
    for kind, held in by_kind.items():
        held.sort(key=lambda outcome: outcome.at)
        worths = [outcome.worth for outcome in held]
        half = len(worths) // 2
        if not _below_nothing(worths) or has_improved(worths[:half], worths[half:]):
            continue
        # Outcomes a day over the time they cover, and over a day where they cover less: a burst is not a rate.
        days = max(1.0, (held[-1].at - held[0].at) / _DAY_S)
        out.append(Shortfall(f"act:{kind}", "act", kind, _mean(worths), len(worths), -_mean(worths) * len(worths) / days))
    return sorted(out, key=lambda shortfall: -shortfall.lost_a_day)


def ways_that_fall_short(records: Iterable[Any]) -> list[Shortfall]:
    """Each way her work keeps failing, with the share of her goals it stopped, the most lost first."""
    from core.agency.what_keeps_failing_her import ways_she_fails

    held = list(records)
    if not held:
        return []
    began = [float(getattr(record, "started_at", 0.0) or 0.0) for record in held]
    days = max(1.0, (max(began) - min(began)) / _DAY_S)
    out = [Shortfall(f"way:{way.how}", "way", way.how, len(way.goals) / len(held), len(held), len(way.goals) / days)
           for way in ways_she_fails(held)]
    return sorted(out, key=lambda shortfall: -shortfall.lost_a_day)
