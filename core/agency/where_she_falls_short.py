"""Where she falls short, measured from her own record, and whether that has changed since.

An objective of hers (core/agency/her_objectives.py) began as a question put to her model: was there something it
wanted to bring about? It was asked four times by 29 November 2026, and each came to nothing. Bryan, 28 November:
"aura shouldnt be reduce to her model. real systems engineering to find solutions for issues and gaps first."

What she could set out to bring about is read here from what came of what she did, with no model asked:

- A sort of act of hers that gets nowhere more often than not, and is not getting better. Every act she chooses on her
  own time is kept with how far it got (core/agency/what_she_does_next.py). A sort falls short where more than half of
  its acts got nowhere at all, beyond chance, and its later ones did not do so less often than its earlier ones, beyond
  chance. One that is getting better already is left to.
- A way her own work keeps failing: the same stop on goal after goal (core/agency/what_keeps_failing_her.py).

Whether an act got anywhere is what is read, and never what it was worth. Its worth is twice how far it got, less one,
so an act that did a fifth of what was left of something large comes to -0.6, and by the mean of their worths getting
somewhere slowly could not be told from getting nowhere.

Each says what it is measured by and where it stands, so it can be told later whether it changed:

- A sort of act is better where those since got nowhere less often than those before, beyond chance (Fisher's exact
  test, which is right for as few as there are).
- A way of failing has stopped where as many goals as have gone by without it would be unlikely, were it as common as
  it was: (1 - share) to the power of that many.

What is lost to each a day is how many times it happens, for both: acts that got nowhere, and goals stopped.

Measured on 29 November 2026, going on with what people asked was the one sort of act that fell short: 17 of 23 got
nowhere, 9 of the first 11 and 8 of the last 12. Finding out got nowhere 6 times in 10, 5 of the first 5 and 1 of the
last 5. Her goals did 4 times in 20, all of them in the first 10.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

__all__ = ["NOT_HERS_TO_BETTER", "Outcome", "Shortfall", "WRONG", "acts_that_fall_short", "has_improved", "has_stopped",
           "mostly", "outcomes_of", "ways_that_fall_short"]

#: The chance of calling a difference real that is not: the conventional level.
WRONG = 0.05
#: Sorts of act that are not a thing to get better at here: setting out, whose worth is its steps', and resting.
NOT_HERS_TO_BETTER = frozenset({"objective", "rest"})
_DAY_S = 86400.0


@dataclass(frozen=True)
class Outcome:
    """What one act came to: when, of what sort, and whether it got nowhere at all."""

    at: float
    kind: str
    nowhere: bool


@dataclass(frozen=True)
class Shortfall:
    """Something of hers that fails more than it should, and what it is measured by."""

    #: ``act:<sort>`` or ``way:<how>``: the same words each time, so it is one shortfall however often it is read.
    key: str
    #: How it is measured: "act" by how often it gets nowhere, "way" by how many goals it stops.
    measure: str
    #: What it is of: the sort of act, or the way of failing.
    of: str
    #: Where it stands: the share of acts of the sort that got nowhere, or of her goals a way of failing stopped.
    stands: float
    #: How many acts, or goals, say so.
    said_by: int
    #: How many times it happens a day.
    lost_a_day: float


def outcomes_of(choices: Iterable[Any]) -> list[Outcome]:
    """What came of her choices, oldest first. One put down, one whose outcome was never read, and one where she was
    asked and chose to do nothing, say nothing of how far that sort of act gets."""
    out = []
    for chosen in choices:
        came = getattr(chosen, "came", None) or {}
        got = came.get("got")
        if getattr(chosen, "reward", None) is None or got is None or math.isnan(float(got)) or came.get("put_down") or came.get("declined"):
            continue
        out.append(Outcome(float(chosen.at), str(chosen.kind), float(got) <= 0.0))
    return sorted(out, key=lambda outcome: outcome.at)


def mostly(happened: int, of: int) -> bool:
    """Whether something happens more often than not, beyond chance, by the exact sign test: how often as many of them
    would, were it as likely as not. Five of five is the fewest that can say so."""
    return of > 0 and sum(math.comb(of, k) for k in range(happened, of + 1)) / 2.0 ** of < WRONG


def has_improved(before: Sequence[bool], since: Sequence[bool]) -> bool:
    """Whether acts since got nowhere less often than acts before, beyond chance (Fisher's exact test). Each is whether
    one got nowhere.

    Worked out in whole numbers: of all the ways the acts that got nowhere could fall among them, how many leave as few
    or fewer since. Two good ones after 19 of 23 that got nowhere is one way in twenty exactly, which is not beyond
    chance. In floating point it came to a little less, and two would have been enough to be done on.
    """
    if not before or not since:
        return False
    nowhere, total, after = sum(before) + sum(since), len(before) + len(since), len(since)
    as_few = sum(math.comb(nowhere, k) * math.comb(total - nowhere, after - k) for k in range(sum(since) + 1))
    return Fraction(as_few, math.comb(total, after)) < Fraction(str(WRONG))


def has_stopped(share: float, gone_by: int) -> bool:
    """Whether a way of failing that stopped ``share`` of her goals has stopped: ``gone_by`` goals without it would be
    unlikely were it as common as it was."""
    if gone_by <= 0 or share <= 0.0:
        return False
    return share >= 1.0 or (1.0 - share) ** gone_by < WRONG


def acts_that_fall_short(outcomes: Iterable[Outcome]) -> list[Shortfall]:
    """Each sort of act that gets nowhere more often than not and is not getting better, the most often a day first."""
    by_kind: dict[str, list[Outcome]] = {}
    for outcome in outcomes:
        if outcome.kind not in NOT_HERS_TO_BETTER:
            by_kind.setdefault(outcome.kind, []).append(outcome)
    out = []
    for kind, held in by_kind.items():
        held.sort(key=lambda outcome: outcome.at)
        nowhere = [outcome.nowhere for outcome in held]
        half = len(nowhere) // 2
        if not mostly(sum(nowhere), len(nowhere)) or has_improved(nowhere[:half], nowhere[half:]):
            continue
        # How many a day over the time they cover, and over a day where they cover less: a burst is not a rate.
        days = max(1.0, (held[-1].at - held[0].at) / _DAY_S)
        out.append(Shortfall(f"act:{kind}", "act", kind, sum(nowhere) / len(nowhere), len(nowhere), sum(nowhere) / days))
    return sorted(out, key=lambda shortfall: -shortfall.lost_a_day)


def ways_that_fall_short(records: Iterable[Any]) -> list[Shortfall]:
    """Each way her work keeps failing, with the share of her goals it stopped, the most often a day first."""
    from core.agency.what_keeps_failing_her import ways_she_fails

    held = list(records)
    if not held:
        return []
    began = [float(getattr(record, "started_at", 0.0) or 0.0) for record in held]
    days = max(1.0, (max(began) - min(began)) / _DAY_S)
    out = [Shortfall(f"way:{way.how}", "way", way.how, len(way.goals) / len(held), len(held), len(way.goals) / days)
           for way in ways_she_fails(held)]
    return sorted(out, key=lambda shortfall: -shortfall.lost_a_day)
