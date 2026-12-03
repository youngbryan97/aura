"""Who judges better: what each judge of her situations said, beside what the situations came to, and which judge
foretold it best.

She is not the only judge of the situations she meets. Her quick look judges a situation, a longer look of hers judges
it again, and the world may hold others who can be asked: a program the world comes with, another player. Which of them
to learn from is read off her own record, never from what a judge is called or says of itself. In undertakings of hers
whose end is known, each judge's judgements of the same situations are kept with what the undertaking came to, and a
judge whose judgements foretold those endings better than hers did is a better one.

Each judge's numbers are on a scale of its own, so each judge's judgements are read through a curve fitted from them to
the endings (the curve of core/cognition/how_far_her_judgement_holds.py): the chance a judgement of that judge has
turned out to be worth here. The curve that reads an undertaking is fitted on the others only, in folds, so that no
judge is flattered by the games it was fitted on. How far an undertaking's chances sat from its ending, squared and
averaged (Brier 1950), is that judge's error there. Two judges are compared undertaking by undertaking, on the
situations both judged, and one is better where the mean of those differences is more than twice its standard error
below nought.

A judge may call a few situations settled with a number far beyond the rest (a search that sees a forced end says so
with the largest number it has), and a curve fitted through those few is bent flat by them. So each judge's judgements
are first held within its own far-out fences: three times the spread of its middle half beyond its quarters (Tukey
1977). Which side of the fence a judgement falls on still says what it said.

A better judge's numbers are put on her scale by what her record shows each is worth: the slope of the teacher's curve
over the slope of hers, both fitted on the same undertakings. A teacher's judgement is then read as the judgement of
hers that her record shows worth the same chance. Measured 2 December 2026 on 76 games of hers, the outside judge's
curve against her first look's gave 0.81 of her units for one of its own; teaching her quick judgement at 0.79,
measured beforehand by the spread of the two judges' scores, made her moves better.

Nothing here knows what a situation, a judge or an undertaking is: a judgement is a number, an ending a share.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from core.cognition.how_far_her_judgement_holds import _curve, _read

__all__ = ["Compared", "FOLDS", "UNDERTAKINGS_KEPT_AT_MOST", "WhoJudgesBetter"]

#: Undertakings kept at most, the latest: enough that a difference of a few per cent in error shows past its spread.
UNDERTAKINGS_KEPT_AT_MOST = 2000
#: Folds the undertakings are held out in: each is read by a curve fitted on the rest.
FOLDS = 10


@dataclass(frozen=True)
class Compared:
    """One judge's error less another's, undertaking by undertaking: the mean, its standard error, over how many."""

    difference: float
    error: float
    undertakings: int

    @property
    def better(self) -> bool:
        """Whether the first judge's error is lower by more than twice the standard error of the difference."""
        return self.undertakings >= 2 and self.difference < -2.0 * self.error


@dataclass
class WhoJudgesBetter:
    """What each judge said of situations of her undertakings, and what the undertakings came to."""

    #: For each undertaking, its situations in order, each a judge -> judgement mapping of whoever judged it.
    judged: dict[int, list[dict[str, float]]] = field(default_factory=dict)
    #: What each undertaking came to, as a share of its goal: 1 won, 0 lost, a half drawn.
    ended: dict[int, float] = field(default_factory=dict)

    def heard(self, undertaking: int, judgements: Mapping[str, float]) -> None:
        """What each judge said of one situation of an undertaking."""
        said = {str(judge): float(value) for judge, value in judgements.items() if value is not None}
        if said:
            self.judged.setdefault(int(undertaking), []).append(said)

    def came_to(self, undertaking: int, outcome: float) -> None:
        """What an undertaking came to; the oldest undertakings are let go past the most kept."""
        undertaking = int(undertaking)
        if undertaking not in self.judged:
            return
        self.ended[undertaking] = float(outcome)
        for old in sorted(self.ended)[:-UNDERTAKINGS_KEPT_AT_MOST]:
            self.ended.pop(old, None)
            self.judged.pop(old, None)

    def judges(self) -> list[str]:
        return sorted({judge for u in self.ended for said in self.judged.get(u, []) for judge in said})

    def errors(self, judge: str, *, among: Sequence[str] = ()) -> dict[int, float]:
        """Each ended undertaking's error for ``judge``: how far the chances its judgements were read as sat from the
        ending, squared and averaged, read by a curve fitted on the other folds. Only situations every judge of
        ``among`` also judged are counted, so that judges are compared on the same situations."""
        rows = self._fenced(judge, among)
        undertakings = sorted(rows)
        if len(undertakings) < 2:
            return {}
        folds = min(FOLDS, len(undertakings))
        errors: dict[int, float] = {}
        for fold in range(folds):
            held = undertakings[fold::folds]
            held_set = set(held)
            pairs = [(j, self.ended[u], u) for u in undertakings if u not in held_set for j in rows[u]]
            if len({o for _j, o, _u in pairs}) < 2:
                # Every undertaking it would be fitted on came to the same: a curve there says the ending whatever the
                # judgement, and every judge reads alike.
                level, slope = _laplace(pairs), 0.0
            else:
                level, slope = _curve(pairs)
            for u in held:
                outcome = self.ended[u]
                errors[u] = sum((_read(level, slope, j) - outcome) ** 2 for j in rows[u]) / len(rows[u])
        return errors

    def _fenced(self, judge: str, among: Sequence[str] = ()) -> dict[int, list[float]]:
        """Each ended undertaking's judgements by ``judge``, of the situations every judge of ``among`` also judged,
        held within the judge's own far-out fences over every situation it judged."""
        wanted = (judge, *among)
        every = [said[judge] for u in self.ended for said in self.judged.get(u, []) if judge in said]
        if not every:
            return {}
        lower, upper = np.percentile(np.asarray(every, dtype=np.float64), [25, 75])
        low, high = lower - 3.0 * (upper - lower), upper + 3.0 * (upper - lower)
        rows: dict[int, list[float]] = {}
        for u in self.ended:
            values = [min(high, max(low, said[judge])) for said in self.judged.get(u, [])
                      if all(w in said for w in wanted)]
            if values:
                rows[u] = values
        return rows

    def on_the_scale_of(self, teacher: str, hers: str) -> float | None:
        """How many of ``hers`` units one of ``teacher``'s is worth: the slope of the teacher's curve over the slope of
        hers, both fitted on every ended undertaking, on the situations both judged. None where either curve does not
        rise, for a judgement that does not foretell cannot be put on any scale."""
        slopes = []
        for judge, other in ((teacher, hers), (hers, teacher)):
            rows = self._fenced(judge, (other,))
            pairs = [(j, self.ended[u], u) for u, values in rows.items() for j in values]
            if len({o for _j, o, _u in pairs}) < 2:
                return None
            slopes.append(_curve(pairs)[1])
        if slopes[0] <= 0 or slopes[1] <= 0:
            return None
        return slopes[0] / slopes[1]

    def chance(self, judge: str) -> Callable[[float], float] | None:
        """What a judgement of ``judge`` has turned out worth: the chance of the ending its curve reads it as, the curve
        fitted on every ended undertaking. None where the curve does not rise, for then a judgement says nothing of
        what a situation comes to."""
        rows = self._fenced(judge)
        pairs = [(j, self.ended[u], u) for u, values in rows.items() for j in values]
        if len({o for _j, o, _u in pairs}) < 2:
            return None
        level, slope = _curve(pairs)
        if slope <= 0:
            return None
        return lambda judgement: _read(level, slope, judgement)

    def compared(self, one: str, other: str) -> Compared:
        """``one``'s error less ``other``'s, undertaking by undertaking, on the situations both judged."""
        mine = self.errors(one, among=(other,))
        theirs = self.errors(other, among=(one,))
        differences = [mine[u] - theirs[u] for u in mine if u in theirs]
        n = len(differences)
        if n < 2:
            return Compared(0.0, math.inf, n)
        mean = sum(differences) / n
        spread = math.sqrt(sum((d - mean) ** 2 for d in differences) / (n - 1))
        return Compared(mean, spread / math.sqrt(n), n)

    def better_than(self, judge: str) -> list[tuple[str, Compared]]:
        """The judges her record shows better than ``judge``, the lowest error first."""
        found = []
        for other in self.judges():
            if other == judge:
                continue
            compared = self.compared(other, judge)
            if compared.better:
                found.append((other, compared))
        return sorted(found, key=lambda pair: pair[1].difference)

    def as_dict(self) -> dict[str, Any]:
        return {"judged": {str(u): said for u, said in self.judged.items() if u in self.ended},
                "ended": {str(u): o for u, o in self.ended.items()}}

    @classmethod
    def from_dict(cls, held: Any) -> WhoJudgesBetter:
        if not isinstance(held, dict):
            return cls()
        ended = {int(u): float(o) for u, o in (held.get("ended") or {}).items()}
        judged = {int(u): [{str(j): float(v) for j, v in said.items()} for said in situations]
                  for u, situations in (held.get("judged") or {}).items() if int(u) in ended}
        return cls(judged=judged, ended=ended)


def _laplace(pairs: Sequence[tuple[float, float, int]]) -> float:
    """The level of a flat curve at the rule of succession's chance: one more of each ending than were seen."""
    outcomes = {u: o for _j, o, u in pairs}
    chance = (sum(outcomes.values()) + 1.0) / (len(outcomes) + 2.0)
    return math.log(chance / (1.0 - chance))

