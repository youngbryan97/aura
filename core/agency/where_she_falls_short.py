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

Each says what it is measured by and where it stands. Whether it has changed is told by one exact test (Fisher's, which
is right for as few as there are), and how often that test is wrong was measured on made-up acts that never changed
(29 November 2026). Looked at after each outcome, against the record the shortfall was found in, it called one better
that fails half the time 72% of the time, and 99% of the time with three causes tried in turn. Looked at once, it was
still wrong 38% of the time: what is found because its record is bad is found in part by bad luck, which does not
last. So what a change is judged by:

- is looked at once, at a number of outcomes settled beforehand: as many as would show it happening half as often four
  times in five (``tries_to_tell``), and no fewer than it is held against;
- is held against outcomes that came after it was found and before anything changed (``enough_to_go_by``), which were
  not picked for being bad;
- and shares one chance of being wrong among every cause that is tried.

So held, of 2,044 to 12,000 made-up objectives at each rate from a half to nine in ten, with one cause or three, 0.4% to
3.0% were called better where nothing had changed, and of those judged 81.5% to 92.9% were where it had halved. With the
number after it settled by the fresh ones alone, as few as 77.0% were. Some are never judged, and end with nothing
changed: an act that fails 74% of the time was not so measured afresh 2.7% to 2.9% of the time, and 3.4% to 3.8% of the
time too near a half for a change to it to be told. A way of failing is found by what it stopped too, and needs no fresh goals: by the same test, held against all there were, it was said to
have stopped when it had not 3.0% to 4.7% of the time. By (1 - share) to the power of the goals since, which takes the
share for exactly what it was seen to be, that was 10.7% to 12.4%.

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

__all__ = ["NOT_HERS_TO_BETTER", "Outcome", "Shortfall", "WRONG", "acts_that_fall_short", "enough_to_go_by", "goals_to_tell",
           "happens_less", "has_improved", "mostly", "outcomes_of", "tries_to_tell", "ways_that_fall_short"]

#: The chance of calling a difference real that is not: the conventional level.
WRONG = 0.05
#: How often a difference worth having is to be found where there is one, and what that difference is: it happens half
#: as often. The first is the conventional level, and less than the second would hardly be seen in what she does.
FOUND, WORTH_HAVING = 0.8, 0.5
#: The most outcomes a change is waited on for. One that needs more than this cannot be told in what she does.
MOST_TRIES = 400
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


def _as_few(before: int, of: int, since: int, after: int) -> Fraction:
    """The chance that as few as ``since`` of the ``after`` outcomes since would be those it happened in, were it no less
    common than in the ``of`` before, where it happened ``before`` times (Fisher's exact test, in whole numbers)."""
    happened, total = before + since, of + after
    ways = sum(math.comb(happened, k) * math.comb(total - happened, after - k) for k in range(since + 1) if after - k <= total - happened)
    return Fraction(ways, math.comb(total, after))


def happens_less(before: int, of: int, since: int, after: int, *, wrong: Fraction | float = WRONG) -> bool:
    """Whether what happened ``before`` times of ``of`` happens less often since, ``since`` times of ``after``, beyond
    chance. ``wrong`` is how often it may be called so where it is not.

    It is worked out in whole numbers. Two good ones after 19 of 23 that got nowhere is one way in twenty exactly, which
    is not beyond chance. In floating point it came to a little less, and two would have been enough to be done on.
    """
    if of <= 0 or after <= 0:
        return False
    return _as_few(before, of, since, after) < Fraction(str(wrong))


def has_improved(before: Sequence[bool], since: Sequence[bool]) -> bool:
    """Whether acts since got nowhere less often than acts before, beyond chance. Each is whether one got nowhere. It is
    for what is looked at once, as two halves of a record are: looked at again as more comes, it is wrong far more often."""
    return happens_less(sum(before), len(before), sum(since), len(since))


def _chance_of(k: int, of: int, rate: float) -> float:
    return math.comb(of, k) * rate ** k * (1.0 - rate) ** (of - k)


def _most_that_shows_it(before: int, of: int, after: int, wrong: Fraction | float) -> int:
    """The most times it can happen in ``after`` outcomes and be told to happen less, or -1 where none would."""
    most = -1
    while most < after and happens_less(before, of, most + 1, after, wrong=wrong):
        most += 1
    return most


def tries_to_tell(before: int, of: int, *, wrong: Fraction | float = WRONG) -> int:
    """How many outcomes after a change it is judged by, settled before any has come: the fewest that would show, FOUND
    of the time, that what happened ``before`` times of ``of`` happens WORTH_HAVING as often. 0 where MOST_TRIES would
    not."""
    if not 0 < before <= of:
        return 0
    rate = before / of * WORTH_HAVING
    for after in range(1, MOST_TRIES + 1):
        most = _most_that_shows_it(before, of, after, wrong)
        if most >= 0 and sum(_chance_of(k, after, rate) for k in range(most + 1)) >= FOUND:
            return after
    return 0


def enough_to_go_by(failed: int, of: int, *, wrong: Fraction | float = WRONG) -> int:
    """How many fresh outcomes to take before a change, for as many after it to show FOUND of the time that it happens
    WORTH_HAVING as often as ``failed`` of ``of``: the two are the same size, which takes the fewest in all. 0 where
    MOST_TRIES of each would not."""
    if not 0 < failed <= of:
        return 0
    rate = failed / of
    for size in range(1, MOST_TRIES + 1):
        found = 0.0
        for before in range(size + 1):
            chance = _chance_of(before, size, rate)
            # What is this unlikely cannot change whether it is enough.
            if chance < 1e-6:
                continue
            most = _most_that_shows_it(before, size, size, wrong)
            found += chance * sum(_chance_of(k, size, rate * WORTH_HAVING) for k in range(most + 1))
        if found >= FOUND:
            return size
    return 0


def goals_to_tell(stopped: int, of: int, *, wrong: Fraction | float = WRONG) -> int:
    """How many goals, none of them stopped this way, it takes to say that a way of failing has stopped, where it
    stopped ``stopped`` of ``of`` before. 0 where it stopped none."""
    if not 0 < stopped <= of:
        return 0
    after = 1
    while not happens_less(stopped, of, 0, after, wrong=wrong):
        after += 1
    return after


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
