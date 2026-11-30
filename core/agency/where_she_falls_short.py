"""Where she falls short, measured from her own record, and whether that has changed since.

An objective of hers (core/agency/her_objectives.py) began as a question put to her model: was there something it
wanted to bring about? It was asked four times by 29 November 2026, and each came to nothing. Bryan, 28 November:
"aura shouldnt be reduce to her model. real systems engineering to find solutions for issues and gaps first."

What she could set out to bring about is read here from what came of what she did, with no model asked:

- A sort of act of hers that gets nowhere more often than not, and is not getting better. Every act she chooses on her
  own time is kept with how far it got (core/agency/what_she_does_next.py). A sort falls short where more than half of
  its acts got nowhere at all, beyond chance, and its later ones did not do so less often than its earlier ones, beyond
  chance. One that is getting better already is left to.
- A sort of act that falls short some other way. Each is a yes or no of one act, so all are told by the same test:
  - it gets nowhere more often than it did (``worse``);
  - it gets nowhere more often for one kind of thing than for the rest (``part``): what she can do does not carry over;
  - where it gets somewhere, it takes longer than it did (``slower``), by how many take longer than half of all did;
  - what she expects of it is further from what it comes to than the average of its sort till then (``expects``). That
    average is the simplest thing to expect, and is known before the act as her expectation is, so each is held to
    what neither has seen.
- A way her own work keeps failing: the same stop on goal after goal (core/agency/what_keeps_failing_her.py).

Some of what falls short cannot be read from this record, and is not guessed at. How far an act got is of what that act
set out to do, and a goal is carried out over many, so getting part of the way is not doing it by halves. What is put
down when somebody speaks is not kept with what was lost by it. What another choice would have come to was never seen.

Whether an act got anywhere is what is read, and never what it was worth. Its worth is twice how far it got, less one,
so an act that did a fifth of what was left of something large comes to -0.6, and by the mean of their worths getting
somewhere slowly could not be told from getting nowhere.

Each says what it is measured by and where it stands. Whether it has changed is told by one exact test (Fisher's, which
is right for as few as there are), and how often that test is wrong was measured on made-up acts that never changed
(29 November 2026). Looked at after each outcome, against the record the shortfall was found in, it called one better
that fails half the time 72% of the time, and 99% of the time with three causes tried in turn. Looked at once, it was
still wrong 38% of the time: what is found because its record is bad is found in part by bad luck, which does not
last. So what a change is judged by:

- is looked at once, when as many outcomes have come as were settled when she set out (``enough_to_go_by``);
- is held against as many that came after it was found and before anything changed, which were not picked for being bad;
- allows for those being held against only where they bear it out (``happens_less``). That is picking them too. Not
  allowed for, what would seldom have borne it out was called better nearly every time it did;
- and shares one chance of being wrong among every cause that is tried.

How often what never changed is called better, of all that a change was made for, is then worked out and not drawn: over
every way that 16, 25, 31, 40 and 51 before and as many since could fall, at nineteen rates from 5% to 95%, held to be
worse than nothing, than 1 in 15 and than 4 in 30, it is never more than 3.4%. From being found to its end, of made-up
acts that were judged, what had halved was found 76.5% of the time where it happened 74% of the time, 91.6% at 90%,
84.7% of those that had got worse, 82.5% of those worse for one kind, 83.1% of those she expected wrongly, and 99.3% of
those that took three times as long and then no longer than at first. Some are never judged, and end with nothing
changed: 1.5% of those that happened 74% of the time, and 7.4% of those worse for one kind.

A way of failing is found by what it stopped, and needs no fresh goals: by the same test, held against all there were,
it was said to have stopped when it had not 3.0% to 4.7% of the time. By (1 - share) to the power of the goals since,
which takes the share for exactly what it was seen to be, that was 10.7% to 12.4%.

What each costs her is told in time, since acts of different sorts are not of one size. It is the time of the acts that
got nowhere; where they are only worse than something else, of as many as are more than there; where they take longer,
how much longer each does; and of a way her goals fail, of the passes the goals it stopped took, no fewer than one
each. Told by how many acts it is, telling somebody more slowly came before three or four
requests a day that got nowhere, of nine minutes each. What it costs her to expect the wrong thing is in what she did
instead, which was never seen, so that is told as nothing and comes last.

Measured on 29 November 2026, two sorts of act fell short. Telling somebody what she found always got somewhere, and
took longer than half of all did 0 times of the first 10 and 10 of the last 11. Half of them took more than 30.5
seconds until 13:23 on 28 November, and half more than 103.6 since how it is done was next changed. Going on with what people asked got nowhere 17 times of
23, 9 of the first 11 and 8 of the last 12. Finding out got nowhere 6 times in 10, 5 of the first 5 and 1 of the
last 5. Her goals did 4 times in 20, all of them in the first 10.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from statistics import median
from typing import Any

from core.agency.what_she_does_next import OUTCOMES_KEPT

__all__ = ["ACT", "EXPECTS", "NOT_HERS_TO_BETTER", "PART", "SLOWER", "WAY", "WORSE", "WRONG", "acts_that_fall_short",
           "Began", "can_be_told", "enough_to_go_by", "expected_nearer", "goals_to_tell", "got_somewhere", "happened",
           "happens_less", "has_improved", "is_so", "least_that_is_so", "mostly", "Outcome", "outcomes_of",
           "short_in_nothing", "Shortfall", "ways_that_fall_short", "when_it_began"]

#: How a shortfall is measured. All but the last are of one sort of act: it gets nowhere; it gets nowhere more often than
#: it did, or for one kind of thing than for the rest; it takes longer than it did; what she expects of it is further off
#: than its average. The last is of her goals, by what stops them.
ACT, WORSE, PART, SLOWER, EXPECTS, WAY = "act", "worse", "part", "slower", "expects", "way"

#: The chance of calling a difference real that is not: the conventional level.
WRONG = 0.05
#: How often a difference worth having is to be found where there is one, and what that difference is: it happens half
#: as often. The first is the conventional level, and less than the second would hardly be seen in what she does.
FOUND, WORTH_HAVING = 0.8, 0.5
#: The most outcomes a change is waited on for. One that needs more than this cannot be told in what she does. It is half
#: of what is kept of each sort, so those a change is judged by are still kept when the last of them comes.
MOST_TRIES = OUTCOMES_KEPT // 2
#: Sorts of act that are not a thing to get better at here: setting out, whose worth is its steps', and resting.
NOT_HERS_TO_BETTER = frozenset({"objective", "rest"})
_DAY_S = 86400.0


@dataclass(frozen=True)
class Outcome:
    """What one act came to."""

    at: float
    kind: str
    #: Whether it got nowhere at all; None where, asked, she chose to do nothing, which says nothing of how far it gets.
    nowhere: bool | None
    #: How long it took, and 0 where that is not known.
    seconds: float = 0.0
    #: Whether what was expected of it was further from what it came to than the average of its sort till then; None where
    #: there was none, or neither was nearer.
    further_off: bool | None = None
    #: What kind of thing it was for, as her own code names the kinds, and how it was done, as a mark of the code that does it.
    about: str = ""
    way: str = ""


@dataclass(frozen=True)
class Shortfall:
    """Something of hers that fails more than it should, and what it is measured by."""

    #: ``<measure>:<of>``, and ``:<about>`` where it is of one kind of thing: the same words each time, so it is one
    #: shortfall however often it is read.
    key: str
    #: How it is measured: one of the measures above.
    measure: str
    #: What it is of: the sort of act, or the way of failing.
    of: str
    #: Where it stands: the share of the acts it is of that it happened in, or of her goals a way of failing stopped.
    stands: float
    #: How many acts, or goals, say so.
    said_by: int
    #: How many times it happens a day.
    a_day: float
    #: How much of her time it costs a day, in seconds, and 0 where that is not known.
    lost_s: float = 0.0
    #: The kind of thing it is for, where it is of one kind.
    about: str = ""
    #: How long an act takes when it takes longer than half of all did, where it is measured by that.
    mark: float = 0.0
    #: How many times it happens, and of how many, in what it is held to be worse than; where it is held to none, that is
    #: as often as not.
    beside: tuple[int, int] = (0, 0)


@dataclass(frozen=True)
class Began:
    """Where something began to happen more often: between the last act done as it was before and the first done as it was
    changed to."""

    last_before: float
    first_after: float
    before: tuple[int, int]
    since: tuple[int, int]


def outcomes_of(done: Iterable[Any]) -> list[Outcome]:
    """What her acts came to, oldest first, from what is kept of each (what_she_does_next.Done)."""
    out = []
    for one in done:
        if math.isnan(one.got) or math.isnan(one.reward):
            continue
        expected, plain = abs(one.expected - one.reward), abs((one.plain if one.plain is not None else one.expected) - one.reward)
        out.append(Outcome(one.at, one.kind, None if one.declined else one.got <= 0.0, one.seconds,
                           None if one.plain is None or math.isclose(expected, plain, abs_tol=1e-9) else expected > plain, one.about, one.way))
    return sorted(out, key=lambda outcome: outcome.at)


def happened(measure: str, outcome: Outcome, *, mark: float = 0.0, about: str = "") -> bool | None:
    """Whether what a measure counts happened in one outcome; None where the outcome says nothing of it."""
    if measure == EXPECTS:
        return outcome.further_off
    if measure == SLOWER:
        # How long it takes to get nowhere says nothing of how long it takes.
        return outcome.seconds > mark if outcome.nowhere is False and outcome.seconds > 0.0 else None
    if measure == PART and outcome.about != about:
        return None
    return outcome.nowhere


def mostly(happened: int, of: int) -> bool:
    """Whether something happens more often than not, beyond chance, by the exact sign test: how often as many of them
    would, were it as likely as not. Five of five is the fewest that can say so."""
    return of > 0 and sum(math.comb(of, k) for k in range(happened, of + 1)) / 2.0 ** of < WRONG


def _as_few(before: int, of: int, since: int, after: int, *, least: int = 0) -> Fraction:
    """The chance that as few as ``since`` of the ``after`` outcomes since would be those it happened in, were it no less
    common than in the ``of`` before, where it happened ``before`` times (Fisher's exact test, in whole numbers).

    ``least`` is how often it had to happen before, for anything to be held against that. What is kept only where it
    happened often is kept in part by bad luck, which does not last, so the chance is taken among those that would have
    been kept, and no others: how likely as few as this are, over how likely it is that any would be held against it."""
    happened, total = before + since, of + after

    def ways(most: int) -> int:
        return sum(math.comb(happened, k) * math.comb(total - happened, after - k)
                   for k in range(max(0, after - total + happened), min(most, after, happened) + 1))

    return Fraction(ways(since), ways(happened - least))


def happens_less(before: int, of: int, since: int, after: int, *, wrong: Fraction | float = WRONG, least: int = 0) -> bool:
    """Whether what happened ``before`` times of ``of`` happens less often since, ``since`` times of ``after``, beyond
    chance. ``wrong`` is how often it may be called so where it is not, and ``least`` how often it had to have happened
    before to be held against at all (``_as_few``).

    It is worked out in whole numbers. Two good ones after 19 of 23 that got nowhere is one way in twenty exactly, which
    is not beyond chance. In floating point it came to a little less, and two would have been enough to be done on.
    """
    if of <= 0 or after <= 0 or before < least:
        return False
    return _as_few(before, of, since, after, least=least) < Fraction(str(wrong))


def has_improved(before: Sequence[bool], since: Sequence[bool]) -> bool:
    """Whether acts since got nowhere less often than acts before, beyond chance. Each is whether one got nowhere. It is
    for what is looked at once, as two halves of a record are: looked at again as more comes, it is wrong far more often."""
    return happens_less(sum(before), len(before), sum(since), len(since))


def is_so(times: int, of: int, beside: Sequence[int] = (0, 0)) -> bool:
    """Whether it is so when it is measured again. It is where it happens more often than what it was held to be worse
    than, beyond chance; and where it was held to nothing, more often than not."""
    then, of_then = int(beside[0]), int(beside[1])
    return happens_less(times, of, then, of_then) if of_then else 2 * times > of


def least_that_is_so(of: int, beside: Sequence[int] = (0, 0)) -> int:
    """The fewest times of ``of`` it can happen and be so when it is measured again; one more than there are where none
    would be."""
    return next((times for times in range(of + 1) if is_so(times, of, beside)), of + 1)


def can_be_told(before: int, of: int, after: int, *, wrong: Fraction | float = WRONG, least: int = 0) -> bool:
    """Whether anything that could come of ``after`` outcomes would show that it happens less: its not happening at all
    would, or nothing would."""
    return happens_less(before, of, 0, after, wrong=wrong, least=least)


def _found_by(size: int, rate: float, wrong: Fraction | float, beside: Sequence[int]) -> float:
    """Of those held against, how often it is found to happen WORTH_HAVING as often, where it happens at ``rate`` and
    ``size`` are measured before a change and as many after."""
    least, kept, found, most = least_that_is_so(size, beside), 0.0, 0.0, -1
    for before in range(least, size + 1):
        chance = math.comb(size, before) * rate ** before * (1.0 - rate) ** (size - before)
        kept += chance
        # The more often it happened before, the more often it can since and be told to be less.
        while most < size and happens_less(before, size, most + 1, size, wrong=wrong, least=least):
            most += 1
        after = rate * WORTH_HAVING
        found += chance * sum(math.comb(size, k) * after ** k * (1.0 - after) ** (size - k) for k in range(most + 1))
    return found / kept if kept > 0.0 else 0.0


def enough_to_go_by(failed: int, of: int, *, wrong: Fraction | float = WRONG, beside: Sequence[int] = (0, 0)) -> int:
    """How many outcomes to measure afresh before a change, and as many again after it, for it to be found FOUND of the
    time that it happens WORTH_HAVING as often as ``failed`` of ``of``. 0 where MOST_TRIES of each would not.

    Both are settled before any has come. Were how many come after settled by what came before, what came after would be
    held against what was partly picked for it. As few are taken as are found by doubling until there are enough and
    halving what is between, so a few less may now and then have done."""
    if not 0 < failed <= of:
        return 0
    # What is found because its record is bad happens a little less than its record says: five of five is not always.
    rate, too_few, enough = (failed + 1) / (of + 2), 0, 1
    while _found_by(enough, rate, wrong, beside) < FOUND:
        if enough == MOST_TRIES:
            return 0
        too_few, enough = enough, min(2 * enough, MOST_TRIES)
    while enough - too_few > 1:
        between = (too_few + enough) // 2
        if _found_by(between, rate, wrong, beside) < FOUND:
            too_few = between
        else:
            enough = between
    return enough


def goals_to_tell(stopped: int, of: int, *, wrong: Fraction | float = WRONG) -> int:
    """How many goals, none of them stopped this way, it takes to say that a way of failing has stopped, where it
    stopped ``stopped`` of ``of`` before. 0 where it stopped none."""
    if not 0 < stopped <= of:
        return 0
    after = 1
    while not happens_less(stopped, of, 0, after, wrong=wrong):
        after += 1
    return after


def _later_than_earlier(held: Sequence[tuple[Outcome, bool]]) -> tuple[tuple[int, int], tuple[int, int]] | None:
    """How often something happens in the earlier half and in the later, where it does so more in the later beyond chance."""
    half = len(held) // 2
    earlier, later = [one for _outcome, one in held[:half]], [one for _outcome, one in held[half:]]
    if not happens_less(sum(later), len(later), sum(earlier), len(earlier)):
        return None
    return (sum(earlier), len(earlier)), (sum(later), len(later))


def _read(measure: str, held: Iterable[Outcome], **how: Any) -> list[tuple[Outcome, bool]]:
    """Those outcomes that say something of a measure, each with whether what it counts happened."""
    return [(outcome, said) for outcome in held if (said := happened(measure, outcome, **how)) is not None]


def _worst_first(found: Iterable[Shortfall]) -> list[Shortfall]:
    """What costs her the most time first, and of those it is not known of, what happens the most often."""
    return sorted(found, key=lambda shortfall: (-shortfall.lost_s, -shortfall.a_day))


def _short_in(kind: str, held: Sequence[Outcome]) -> list[Shortfall]:
    """Every way one sort of act falls short, from what it came to, oldest first."""
    # How many a day over the time they cover, and over a day where they cover less: a burst is not a rate.
    days = max(1.0, (held[-1].at - held[0].at) / _DAY_S)
    out: list[Shortfall] = []

    def wasted(these: Iterable[Outcome], share: float = 1.0) -> float:
        """The time a day of those that got nowhere, or of that share of them."""
        return share * sum(outcome.seconds for outcome in these if outcome.nowhere) / days

    said = _read(ACT, held)
    nowhere = [one for _outcome, one in said]
    half = len(nowhere) // 2
    fails = mostly(sum(nowhere), len(nowhere))
    if fails and not has_improved(nowhere[:half], nowhere[half:]):
        out.append(Shortfall(f"{ACT}:{kind}", ACT, kind, sum(nowhere) / len(nowhere), len(nowhere), sum(nowhere) / days, wasted(held)))
    if not fails:
        # Where it gets nowhere more often than not, that it is worse than it was, or for one kind than another, is part
        # of finding out why, and not one more thing to better.
        worse = _later_than_earlier(said)
        if worse is not None:
            (then, of_then), (now, of_now) = worse
            later = [outcome for outcome, _one in said[of_then:]]
            lasted = max(1.0, (later[-1].at - later[0].at) / _DAY_S)
            more = now - of_now * then / of_then
            out.append(Shortfall(f"{WORSE}:{kind}", WORSE, kind, now / of_now, of_now, now / lasted,
                                 wasted(later, more / now) * days / lasted, beside=worse[0]))
        kinds = sorted({outcome.about for outcome, _one in said if outcome.about})
        for about in kinds:
            these = [one for outcome, one in said if outcome.about == about]
            rest = [one for outcome, one in said if outcome.about != about]
            # However many kinds are looked at, being wrong is one chance between them.
            if rest and happens_less(sum(these), len(these), sum(rest), len(rest), wrong=Fraction(str(WRONG)) / len(kinds)):
                more = sum(these) - len(these) * sum(rest) / len(rest)
                out.append(Shortfall(f"{PART}:{kind}:{about}", PART, kind, sum(these) / len(these), len(these), sum(these) / days,
                                     wasted((outcome for outcome, _one in said if outcome.about == about), more / sum(these)),
                                     about=about, beside=(sum(rest), len(rest))))

    took = [outcome for outcome in held if happened(SLOWER, outcome) is not None]
    if took:
        mark = float(median(outcome.seconds for outcome in took))
        slower = _later_than_earlier(_read(SLOWER, took, mark=mark))
        if slower is not None:
            at = len(took) // 2
            lasted = max(1.0, (took[-1].at - took[at].at) / _DAY_S)
            longer = median(outcome.seconds for outcome in took[at:]) - median(outcome.seconds for outcome in took[:at])
            above, of_later = slower[1]
            out.append(Shortfall(f"{SLOWER}:{kind}", SLOWER, kind, above / of_later, of_later, above / lasted,
                                 max(0.0, longer) * of_later / lasted, mark=mark))

    off = [one for _outcome, one in _read(EXPECTS, held)]
    half = len(off) // 2
    if mostly(sum(off), len(off)) and not has_improved(off[:half], off[half:]):
        out.append(Shortfall(f"{EXPECTS}:{kind}", EXPECTS, kind, sum(off) / len(off), len(off), sum(off) / days))
    return out


def acts_that_fall_short(outcomes: Iterable[Outcome]) -> list[Shortfall]:
    """Every way each sort of act falls short, what costs her the most first."""
    by_kind: dict[str, list[Outcome]] = {}
    for outcome in outcomes:
        if outcome.kind not in NOT_HERS_TO_BETTER:
            by_kind.setdefault(outcome.kind, []).append(outcome)
    return _worst_first(one for kind, held in by_kind.items() for one in _short_in(kind, sorted(held, key=lambda outcome: outcome.at)))


def when_it_began(measure: str, outcomes: Iterable[Outcome], **how: Any) -> Began | None:
    """The change in how a sort of act is done since which something happens more often, where there is one beyond
    chance: of all such changes, the one it is clearest at. Every one looked at shares the one chance of being wrong.

    What else changed at that time changed with it, so it is where to look first, and not yet why.
    """
    held = _read(measure, sorted(outcomes, key=lambda outcome: outcome.at), **how)
    changes = [at for at in range(1, len(held)) if held[at][0].way != held[at - 1][0].way and held[at][0].way and held[at - 1][0].way]
    clearest: tuple[Fraction, Began] | None = None
    for at in changes:
        before, since = [one for _outcome, one in held[:at]], [one for _outcome, one in held[at:]]
        chance = _as_few(sum(since), len(since), sum(before), len(before))
        if chance < Fraction(str(WRONG)) / len(changes) and (clearest is None or chance < clearest[0]):
            clearest = chance, Began(held[at - 1][0].at, held[at][0].at, (sum(before), len(before)), (sum(since), len(since)))
    return clearest[1] if clearest is not None else None


def ways_that_fall_short(records: Iterable[Any], *, a_pass_s: float = 0.0) -> list[Shortfall]:
    """Each way her work keeps failing, with the share of her goals it stopped, what costs her the most first.
    ``a_pass_s`` is how long a pass at a goal takes, where that is known."""
    from core.agency.what_keeps_failing_her import ways_she_fails

    held = list(records)
    if not held:
        return []
    began = [float(getattr(record, "started_at", 0.0) or 0.0) for record in held]
    days = max(1.0, (max(began) - min(began)) / _DAY_S)
    # A goal stopped before her model was given a pass at it was worked on by her own code, so it took no less than one.
    passes = {str(record.slug): max(1, int(getattr(record, "passes", 0) or 0)) for record in held}
    return _worst_first(Shortfall(f"{WAY}:{way.how}", WAY, way.how, len(way.goals) / len(held), len(held), len(way.goals) / days,
                                  sum(passes.get(slug, 1) for slug in way.goals) * a_pass_s / days)
                        for way in ways_she_fails(held))


# ── as her model of her own faculties reads it (declared in core/cognition/invoking_herself.py) ──────────────────────


def _now() -> list[Outcome]:
    from core.agency.what_she_does_next import get_what_she_does_next

    return [outcome for outcome in outcomes_of(get_what_she_does_next().outcomes()) if outcome.kind not in NOT_HERS_TO_BETTER]


def _share(of: Iterable[bool]) -> float | None:
    """The share that are so; None where there are none, which is not none of them."""
    held = list(of)
    return sum(held) / len(held) if held else None


def got_somewhere() -> float | None:
    """The share of her acts that got anywhere, of those that say."""
    return _share(not outcome.nowhere for outcome in _now() if outcome.nowhere is not None)


def expected_nearer() -> float | None:
    """The share of her acts that her expectation was nearer than the average of their sort till then."""
    return _share(not outcome.further_off for outcome in _now() if outcome.further_off is not None)


def short_in_nothing() -> float | None:
    """The share of the sorts of act she does that fall short in no way that is measured."""
    outcomes = _now()
    short = {shortfall.of for shortfall in acts_that_fall_short(outcomes)}
    return _share(kind not in short for kind in {outcome.kind for outcome in outcomes})
