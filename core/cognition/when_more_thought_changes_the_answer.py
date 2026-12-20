"""When more thought changes the answer: the chance that thinking one pass further would change what she has decided,
learned from her own decisions that went on thinking.

A decision made by thinking longer and longer (a search that looks a ply deeper each pass, a plan worked out a step
further each time) leaves a record: after each pass, what it would decide now and how it judges that. Some passes
change the decision; most do not. Whether the next one will is what a thinker on a clock must judge to know when to
stop, and it can be learned. Each pass she completes is a case: how often the answer has changed lately, how many
passes it has held, how far its judgement just fell, how far it has looked, what share of the pass's work went to the
answer it gave (where the thinking counts its work by answer), and whether the pass after it changed the answer. A
logistic curve is fitted to the cases.

Each kind of thinking she does this way keeps its own record and curve, since what a pass is and how far a judgement
moves differ between them. Her searches over a board (core/agency/searching_by_kind.py) add their passes, and her
compiled search reads the curve as habits (rust_extensions/aura_board_search, Habits, the flip_ ones). Her looks ahead
in a world she acts in (core/agency/looking_ahead.py) add theirs and stop by theirs. Either way the time meant is
scaled by the chance the next pass changes the answer against a level: steady decisions give their time to unsteady
ones. A curve is fitted again and kept when what she played is kept.

The level is how often a pass changes an answer, or, for a decision given a time to take, the one at which decisions
like it take that time on average. The two come apart. LIVE 18 December 2026 she meant to think 67 seconds a move
against Stockfish at full strength and her searches took 5: the passes she had kept were mostly from practice
searches ending ten deep, where one pass in thirteen changes the answer, and past twenty-five deep, where one in two
hundred does, every answer looked settled. Her searches had taken 3 to 53 seconds a move from one game to the next by
what she had practised in between. So each decision given a time is kept with when each of its passes ended, and the
level for a time is worked out from them: each is followed pass by pass to where a level would stop it, on past its
last pass at the pace its passes were growing, and the level is the one that brings the average to the time meant.

Measured 23 November 2026: fitted on 40,650 of her passes from clocked games (a pass changed her answer 10.8 per cent
of the time; recent changes and a falling judgement raise the chance, holding and depth lower it), then 160 games each
on a 30-second clock against Stockfish held to depth 6: 0.450 +- 0.029 spending by the curve, 0.391 +- 0.030 by the
rule set by hand.

Which way each sign points is learned, the share of the work's too. MEASURED 4 December 2026 on 60,000 passes of her
clocked games against Stockfish held to depth 6 (her compiled search, which counts its positions by first move): a
curve with the share foretold passes it was not fitted on better than one without (log-loss 0.2399 against 0.2439),
and a pass whose answer took more of its work was more likely, not less, to be changed by the next. A score that falls
has the answer looked at again inside the same pass, and that work is counted to it.

A curve is fitted to the passes of decisions given a time, from the first that took a part of it worth counting
(``COUNTS_FROM``), and to every pass only where there are too few of those. LIVE 19 December 2026 she took 80 seconds or
more over nearly every move against Stockfish, 2.9 minutes a move: of the 20,000 passes kept, the latest, 4 had changed
an answer. The end of a drawn game, searched 64 deep in a second or two a move, had put the rest out of the record, no
curve could be fitted, and her searches went by the rule set by hand, which gives a settled answer all the time meant.
A curve once fitted is kept until there is another, and a decision that came to the end of what it could look at in a
moment is not kept as one given a time.

With no clock running, time kept is worth nothing, and time spent on an answer that will not change is worth nothing
either: there a decision takes the time meant, and ends sooner where the chance that any pass still to come would change
it is under ``SETTLED_UNDER``. MEASURED 20 December 2026 on 138 of her searches against Stockfish, each judged by a curve
fitted to the others: they take 37 of their 75 minutes, and 7 had gone on to change. On the 121 searches of her next
game, which the curve had not seen: 88 of 249 minutes, and 2. Over 88 games from 44 openings against the rule set by
hand, meant 3 seconds a move, it scored 0.483, give or take 0.032, in 3.5 seconds a move for 4.9.

Nothing here knows what is decided: a pass is a depth, a judgement, whether the answer changed, and how its work was
shared.
"""
from __future__ import annotations

import json
import logging
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger("Aura.WhenMoreThoughtChanges")

__all__ = ["BOARD_SEARCHES", "COUNTS_FROM", "ENOUGH_CASES", "ENOUGH_TIMED", "FADES", "LOOKS_AHEAD", "SETTLED_UNDER",
           "WhenMoreThoughtChanges", "cases_from", "how_far_apart", "kept", "noted", "settled", "signs_of", "timed_from"]

#: Cases kept at most, the latest: a search adds one for each pass after its first but its last.
KEPT_AT_MOST = 20_000
#: Cases, at least, before the curve is used, and passes that changed the answer among them: fewer is a few stories.
ENOUGH_CASES = 300
ENOUGH_CHANGES = 30
#: Decisions given a time kept at most, the latest, and the fewest a level is worked out from. A level is asked of as
#: many as that fewest five times over, those given the time nearest to the one now meant.
TIMED_AT_MOST = 400
ENOUGH_TIMED = 20
TIMED_ASKED = 5 * ENOUGH_TIMED
#: The part of the time given by which a pass has ended for the curve to count it: whether to go on past one that took
#: next to nothing is never asked.
COUNTS_FROM = 1 / 1000
#: With no clock, the chance that any pass to come changes the answer under which it is settled.
SETTLED_UNDER = 0.05
#: How much of an earlier change still counts at each later pass: the compiled search's own (Habits.unsteady_kept).
FADES = 0.5
#: How far a judgement's fall counts, in the search's margins, either way.
FALL_COUNTED = 4.0
#: Passes held counted at most: past this, holding longer says little more.
HELD_COUNTED = 6

#: The kinds of thinking a record is kept for, each with its own curve.
BOARD_SEARCHES = "board-searches"
LOOKS_AHEAD = "looks-ahead"

#: Where the records are kept beside her other records (core/runtime/what_she_learned.py).
_KEPT_FOR = "her own searches"
_KEPT_AS = "when-more-thought-changes"


#: The signs a case holds, and where the share of the work stands among them.
SIGNS = 5
_SHARE = 4


def _signs(rows: list[tuple[float, float, bool, float]], unit: float) -> list[tuple[float, float, float, float, float]]:
    """The signs at each pass but the first: how often the answer has changed lately, passes held, how far the
    judgement fell in margins, how far it had looked, and the share of its work that went to its answer (NaN where
    the thinking did not count it)."""
    signs = []
    changes, held = 0.0, 0
    for i in range(1, len(rows)):
        depth, judged, changed, share = rows[i]
        changes = changes * FADES + (1.0 if changed else 0.0)
        held = 0 if changed else held + 1
        fell = max(-FALL_COUNTED, min(FALL_COUNTED, (rows[i - 1][1] - judged) / unit))
        signs.append((changes, float(min(held, HELD_COUNTED)), fell, depth, share))
    return signs


def _share_of(one_pass: Sequence[Any]) -> float:
    """The share of a pass's work that went to its answer: the fifth of (depth, judgement, whether the answer
    changed, milliseconds by then, share), where it is there and lies between nought and one; NaN where it is not."""
    try:
        share = float(one_pass[4]) if len(one_pass) > 4 and one_pass[4] is not None else math.nan
    except (TypeError, ValueError):
        return math.nan
    return share if 0.0 <= share <= 1.0 else math.nan


def _rows(passes: Sequence[Sequence[Any]]) -> list[tuple[float, float, bool, float]]:
    return [(float(p[0]), float(p[1]), bool(p[2]), _share_of(p)) for p in passes if len(p) >= 3]


def _as_case(case: Sequence[Any]) -> tuple[float, float, float, float, float, int]:
    """A case as kept now: one kept before the share was counted (four signs and the outcome) has it NaN."""
    if len(case) == SIGNS:
        return float(case[0]), float(case[1]), float(case[2]), float(case[3]), math.nan, int(case[4])
    return (float(case[0]), float(case[1]), float(case[2]), float(case[3]),
            float(case[4]) if case[4] is not None else math.nan, int(case[5]))


def how_far_apart(worths: Sequence[float]) -> float:
    """How far apart the worths of a pass's choices stood, finite ones only: the unit a judgement's move is counted in
    where nothing else gives one."""
    finite = [float(w) for w in worths if math.isfinite(float(w))]
    return max(1e-6, max(finite) - min(finite)) if len(finite) > 1 else 1.0


def signs_of(passes: Sequence[Sequence[Any]], margin: float) -> tuple[float, float, float, float, float] | None:
    """The signs at the last of ``passes``, for asking whether to go on after it; None before a second pass."""
    signs = _signs(_rows(passes), max(1e-9, float(margin or 0)))
    return signs[-1] if signs else None


def cases_from(passes: Sequence[Sequence[Any]], margin: float) -> list[tuple[float, float, float, float, float, int]]:
    """Each pass of one decision but its first and its last, as (changes lately, passes held, how far its judgement
    fell in margins, how far it had looked, the share of its work that went to its answer, whether the next pass
    changed the answer). ``passes`` are (depth, judgement, whether the answer changed at it, milliseconds by then,
    share of the work) in order; the last two may be missing."""
    rows = _rows(passes)
    signs = _signs(rows, max(1e-9, float(margin or 0)))
    # The sign at pass i + 1 (the second pass on) with whether the pass after it changed the answer; the last has none.
    return [(*signs[i - 1], int(rows[i + 1][2])) for i in range(1, len(rows) - 1)]


def timed_from(passes: Sequence[Sequence[Any]], margin: float) -> list[tuple[float, ...]]:
    """Each pass of one decision but its first, as its signs and the seconds gone when it ended; nothing where the
    passes were not timed, or took no longer one after another."""
    rows = [p for p in passes if len(p) >= 3]
    try:
        ended = [float(p[3]) / 1000.0 for p in rows]
    except (IndexError, TypeError, ValueError):
        return []
    if len(rows) < 3 or any(later < sooner for sooner, later in zip(ended, ended[1:], strict=False)) or ended[-1] <= 0:
        return []
    return [(*signs, at) for signs, at in zip(_signs(_rows(rows), max(1e-9, float(margin or 0))), ended[1:],
                                              strict=True)]


@dataclass
class WhenMoreThoughtChanges:
    """Her passes of thought with whether the next changed the answer, and the curve fitted to them."""

    cases: list[tuple[float, ...]] = field(default_factory=list)
    #: The curve: chance = 1 / (1 + exp(-(level + changes, held, fell, depth and share each by its weight))). The
    #: share's weight is nought where too few cases counted it; a curve kept before it was counted has none.
    weights: tuple[float, ...] | None = None
    #: How often a pass changed the answer, over the cases fitted.
    mean: float = 0.0
    #: The mean share of the work over the cases fitted with it: what a pass that did not count it is taken to have.
    share_mean: float = 0.0
    added: int = 0
    #: The decisions given a time to take: that time in seconds, and each pass but the first with when it ended
    #: (``timed_from``).
    timed: list[tuple[float, list[tuple[float, ...]]]] = field(default_factory=list)
    #: Whether the curve was fitted to decisions given a time.
    by_time: bool = False

    def passed(self, passes: Sequence[Sequence[Any]], margin: float, meant: float = 0.0) -> None:
        """One decision's passes, as its search recorded them, and the time it was given to take, where it was."""
        new = cases_from(passes, margin)
        if new:
            self.cases.extend(new)
            del self.cases[:-KEPT_AT_MOST]
            self.added += len(new)
        timed = timed_from(passes, margin) if meant > 0 else []
        if timed and timed[-1][-1] >= meant * COUNTS_FROM:
            self.timed.append((float(meant), timed))
            del self.timed[:-TIMED_AT_MOST]

    @staticmethod
    def _enough(cases: Any) -> bool:
        changed = int(cases[:, -1].sum())
        return len(cases) >= ENOUGH_CASES and changed >= ENOUGH_CHANGES and changed < len(cases)

    def _given_a_time(self) -> list[tuple[float, ...]]:
        """The passes of decisions given a time, as cases: those that ended once a part of it worth counting had gone,
        with whether the next changed the answer, which is then one no pass has held."""
        return [(*one[:SIGNS], int(after[1] == 0)) for given, passes in self.timed
                for one, after in zip(passes, passes[1:], strict=False) if one[-1] >= given * COUNTS_FROM]

    def fit(self) -> bool:
        """The curve, by Newton's method on the log-likelihood with each sign scaled to its own spread; False where
        there are too few cases, or too few that changed, to say anything, and the curve there was stands. Fitted to
        decisions given a time where there are enough of those, else to every case. The share of the work is a sign only
        where enough cases counted it, and then the curve is fitted on those alone."""
        import numpy as np

        given = np.asarray(self._given_a_time(), dtype=float).reshape(-1, SIGNS + 1)
        by_time = self._enough(given)
        cases = given if by_time else np.asarray([_as_case(c) for c in self.cases], dtype=float).reshape(-1, SIGNS + 1)
        counted = cases[np.isfinite(cases[:, _SHARE])]
        with_share = self._enough(counted)
        if with_share:
            cases = counted
        elif not self._enough(cases):
            return False
        used = SIGNS if with_share else SIGNS - 1
        signs = cases[:, :used]
        spreads = np.maximum(1e-9, np.sqrt((signs ** 2).mean(axis=0)))
        xs = np.hstack([np.ones((len(cases), 1)), signs / spreads])
        ys = cases[:, SIGNS]
        changed = int(ys.sum())
        # A pull toward a flat curve, so a sign seen rarely does not decide alone; the level is not pulled.
        pull = np.diag([0.0] + [1.0] * used)
        w = np.zeros(used + 1)
        for _ in range(30):
            p = 1.0 / (1.0 + np.exp(-np.clip(xs @ w, -30.0, 30.0)))
            grad = xs.T @ (ys - p) - pull @ w
            hess = (xs * (p * (1 - p))[:, None]).T @ xs + pull
            try:
                step = np.linalg.solve(hess, grad)
            except np.linalg.LinAlgError:
                break
            w = w + step
            if np.abs(step).sum() < 1e-7:
                break
        by = [float(w[k + 1] / spreads[k]) for k in range(used)]
        self.weights = (float(w[0]), *by, *([0.0] * (SIGNS - used)))
        self.mean = changed / len(cases)
        self.share_mean = float(cases[:, _SHARE].mean()) if with_share else 0.0
        self.by_time = by_time
        return True

    def goes_on(self, passes: Sequence[Sequence[Any]], margin: float, spent: float, meant: float) -> bool | None:
        """Whether to think another pass after ``passes``, having spent ``spent`` of the ``meant`` time: while what has
        gone is short of the time meant scaled by the chance the next pass changes the answer against how often one
        does. None where the curve says nothing yet."""
        signs = signs_of(passes, margin)
        chance = None if signs is None else self.chance(*signs)
        if chance is None or self.mean <= 0:
            return None
        return spent < meant * chance / self.mean

    def chance(self, changes: float, held: float, fell: float, depth: float, share: float = math.nan) -> float | None:
        """The chance the next pass changes the answer, given these signs; None until fitted. A pass that did not
        count its share of the work is taken to have the mean share of the cases fitted."""
        if self.weights is None:
            return None
        level, *by = self.weights
        share = share if math.isfinite(share) else self.share_mean
        # A curve fitted before the share was counted has a weight for four signs: the share is not read.
        z = level + sum(b * s for b, s in zip(by, (changes, held, fell, depth, share), strict=False))
        return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))

    def level_for(self, meant: float, most: float) -> float | None:
        """The level at which decisions of hers take ``meant`` seconds on average, none past ``most``: the chance a
        pass has of changing the answer where one stops just as that time is gone. None until the curve is fitted and
        enough decisions have been given a time."""
        import numpy as np

        if self.weights is None or meant <= 0 or len(self.timed) < ENOUGH_TIMED:
            return None
        most = max(most, meant)
        nearest = sorted(self.timed, key=lambda one: abs(math.log(one[0] / meant)))[:TIMED_ASKED]
        grows = [later[-1] / sooner[-1] for _given, passes in nearest for sooner, later in
                 zip(passes[len(passes) // 2:], passes[len(passes) // 2 + 1:], strict=False) if sooner[-1] > 0]
        grows_by = max(1.01, float(np.median(grows))) if grows else 2.0
        ends, chances = [], []
        for _given, passes in nearest:
            changes, held, _fell, depth, share, at = passes[-1]
            went_on = list(passes)
            while at < most:
                # On past where it stopped: each pass takes as much longer as passes do, and its answer holds.
                changes, held, depth, at = changes * FADES, min(held + 1, float(HELD_COUNTED)), depth + 1, at * grows_by
                went_on.append((changes, held, 0.0, depth, share, at))
            ends.append([one[-1] for one in went_on])
            chances.append([self.chance(*one[:-1]) for one in went_on])
        longest = max(map(len, ends))
        # A decision with fewer passes than the longest has all of them past the most it may take from its last on.
        at = np.array([row + [math.inf] * (longest - len(row)) for row in ends])
        chance = np.array([row + [0.0] * (longest - len(row)) for row in chances])

        def takes(level: float) -> float:
            stops = at >= np.minimum(meant * chance / level, most)
            return float(np.minimum(at[np.arange(len(at)), stops.argmax(axis=1)], most).mean())

        low, high = 1e-9, 1.0
        for _ in range(60):
            middle = math.sqrt(low * high)
            low, high = (middle, high) if takes(middle) > meant else (low, middle)
        return math.sqrt(low * high)

    def as_habits(self, meant: float = 0.0, most: float = 0.0) -> dict[str, float]:
        """The curve as the compiled search reads it, for a search given ``meant`` seconds to take and ``most`` at the
        most; nothing until fitted. Where too few of her searches have been given a time to say what level spends it,
        nothing either: the search then takes the time it was given by the rule set by hand."""
        if self.weights is None or self.mean <= 0:
            return {}
        against = self.level_for(meant, most) if meant > 0 else self.mean
        if against is None:
            return {}
        level, changes, held, fell, depth, *share = self.weights
        habits = {"flip_mean": against, "flip_level": level, "flip_changes": changes, "flip_held": held,
                  "flip_fell": fell, "flip_depth": depth}
        if share and share[0]:
            habits["flip_share"] = share[0]
        return habits

    def as_settled(self) -> dict[str, float]:
        """The curve as the compiled search reads it where no clock runs: the time meant is taken, and given back where the
        answer is settled. Nothing where the curve was not fitted to decisions given a time, which says too little of
        how late an answer changes."""
        if self.weights is None or not self.by_time:
            return {}
        level, changes, held, fell, depth, share = (*self.weights, 0.0)[:SIGNS + 1]
        return {"flip_enough": SETTLED_UNDER, "flip_level": level, "flip_changes": changes, "flip_held": held,
                "flip_fell": fell, "flip_depth": depth, "flip_share": share}

    def as_bytes(self) -> bytes:
        def kept_as(c: tuple[float, ...]) -> list:
            share = c[_SHARE]
            return [round(c[0], 3), c[1], round(c[2], 2), c[3], round(share, 3) if math.isfinite(share) else None,
                    round(c[5], 3)]

        return json.dumps({"cases": [kept_as(_as_case(c)) for c in self.cases],
                           "timed": [[round(given, 3), [kept_as(one) for one in passes]]
                                     for given, passes in self.timed],
                           "curve": None if self.weights is None else {
                               "weights": self.weights, "mean": self.mean, "share_mean": self.share_mean,
                               "by_time": self.by_time}}).encode()

    @classmethod
    def from_bytes(cls, data: bytes) -> WhenMoreThoughtChanges:
        held = json.loads(data)
        kept_now = cls(cases=[_as_case(c) for c in held.get("cases", [])][-KEPT_AT_MOST:],
                       timed=[(float(given), [(*map(float, one[:_SHARE]),
                                               float(one[_SHARE]) if one[_SHARE] is not None else math.nan,
                                               float(one[-1])) for one in passes])
                              for given, passes in held.get("timed", [])][-TIMED_AT_MOST:])
        if curve := held.get("curve"):
            kept_now.weights, kept_now.by_time = tuple(map(float, curve["weights"])), bool(curve["by_time"])
            kept_now.mean, kept_now.share_mean = float(curve["mean"]), float(curve["share_mean"])
        kept_now.fit()
        return kept_now


_KEPT: dict[str, WhenMoreThoughtChanges] = {}


def kept(what: str = BOARD_SEARCHES) -> WhenMoreThoughtChanges:
    """Her record of her own passes of one kind of thinking, read back once."""
    if what not in _KEPT:
        _KEPT[what] = WhenMoreThoughtChanges()
        try:
            from core.runtime.what_she_learned import recall_beside

            data = recall_beside(_KEPT_FOR, f"{_KEPT_AS}-{what}")
            if data:
                _KEPT[what] = WhenMoreThoughtChanges.from_bytes(data)
        # not a failure: a record that cannot be read back is gathered afresh.
        except (OSError, TypeError, ValueError, KeyError) as why:
            logger.info("her record of when more thought changed her answer was not read back (%s)", why)
    return _KEPT[what]


def noted(passes: Sequence[Sequence[Any]], margin: float, what: str = BOARD_SEARCHES, *, meant: float = 0.0) -> None:
    """A decision's passes, added to the record in memory, with the time it was given to take where it was given one;
    the curve is not fitted again until ``settled``, so the decisions of one game all spend their time by the same
    curve. The level it is read against takes each timed decision in as it comes."""
    kept(what).passed(passes, margin, meant)


def settled(what: str = BOARD_SEARCHES) -> dict[str, float]:
    """Fit the curve again on what has been added, and keep the record: called where what she played is kept, off
    the event loop. Returns the curve as habits."""
    record = kept(what)
    if record.added:
        record.fit()
        record.added = 0
        try:
            from core.runtime.what_she_learned import remember_beside

            remember_beside(_KEPT_FOR, f"{_KEPT_AS}-{what}", record.as_bytes())
        # not a failure: an unkept record is gathered again.
        except OSError as why:
            logger.info("her record of when more thought changed her answer was not kept (%s)", why)
    return record.as_habits()
