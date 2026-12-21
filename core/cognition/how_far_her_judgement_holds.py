"""How far her judgement holds: what her judgements of situations have gone on to come to, so that a judgement can be
read as the chance it is.

A judgement she makes ("I'm ahead by about a piece") is a number on her own scale. Whether that number means anything
depends on where she is: against one opponent her "ahead by a piece" may win most games, against a far stronger one
it may lose most of them. LIVE 23 November 2026 she judged herself about even, and ahead, through games Stockfish was
winning by six pieces from the fifth move; nothing kept what her judgements went on to come to, so nothing could tell
her that her "even" there meant a loss.

So every judgement she makes in an undertaking is kept with what the undertaking came to (1 won, 0 lost, a half drawn,
or whatever share of the goal it reached), and a curve is fitted from judgement to outcome: the chance a judgement of
x has turned out to be worth. Fitted where it was gathered, it says three things: the chance her judgement now is
worth here; how far apart her judgements are worth anything (how steep the curve is); and how far off the curve sits
from the chances themselves (its error), which is how much she should trust it.

A curve read on the games it was fitted on flatters itself, and most where the games are few. So each game is also read
by the curve fitted on all the others, and how far off that is (its held-out error) is what says whether the curve is
worth telling anyone: only where it foretells games it was not fitted on better than a coin does is it told
(suggestions of 23 November 2026: small samples and held-out calibration).

What a judgement is worth depends on who the other side is, and one other side can be set to many strengths. So each
undertaking is kept with how strong the other side was, where that is known, and the curve falls as the other side grows
stronger, by as much as the undertakings show. LIVE 13 December 2026 sixteen games lost to a program at full strength and
seven at a fraction of it were read as one: a drawn game was held worth 2.6 of her commonest piece, and against the
program at a sixth of its strength, ahead by about two, she moved a piece to and fro until the game was drawn. Each of
those 23 games foretold from the ones before it, the squared error was 0.158 read as one and 0.088 read by strength.

Few undertakings say little, so a curve starts from what an equal would make of it: one more undertaking won and one more
lost, both judged even, and, where she has measured what her judgements come to against herself, that slope. Each
starting guess counts for one undertaking, and is outweighed by as many as she has.

Nothing here knows what is judged: a judgement is a number, an outcome a share, a strength a number larger for a stronger
other side.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from core.cognition.what_comes_back import WhatComesBack

__all__ = ["ENOUGH_TO_SAY", "HowFarItHolds"]

#: Judgements kept at most, the latest: an undertaking adds one for each decision in it.
KEPT_AT_MOST = 4000
#: Undertakings whose outcome is known, at least, before the curve says anything: fewer is one or two stories.
ENOUGH_TO_SAY = 3
#: The error of a coin's half for every judgement: a curve no nearer than this foretells nothing.
A_COINS_ERROR = 0.25


def _curve(pairs: Sequence[tuple[float, float, int]], strengths: Mapping[int, float] | None = None,
           facing: float | None = None, scale: float = 0.0) -> tuple[float, float]:
    """The curve's level and slope against another side as strong as ``facing``, from (judgement, outcome, undertaking)
    pairs and how strong the other side was in each undertaking (``strengths``), by Newton's method on the
    log-likelihood. Each undertaking is weighed as one, however many judgements it had.

    It is held toward what an equal would make of it, so that a few undertakings that all went one way do not make it a
    cliff: one more undertaking won and one more lost, judged even, against this other side; a slope of one in ``scale``
    where that is known, else a flat one; and a strength that makes no difference, a doubling of it counted as one step.
    A stronger other side is never read as an easier one: where the undertakings would have it so, strength is left
    out."""
    by_strength = facing is not None and strengths is not None
    judged = np.array([p[0] for p in pairs], dtype=np.float64)
    came_to = np.array([p[1] for p in pairs] + [1.0, 0.0], dtype=np.float64)
    _, which, counts = np.unique(np.array([p[2] for p in pairs]), return_inverse=True, return_counts=True)
    weigh = np.concatenate([1.0 / counts[which], [1.0, 1.0]])
    unit = scale if scale > 0 else (max(1e-9, float(np.sqrt(np.mean(judged * judged)))) if len(judged) else 1.0)
    stronger = (np.array([math.log2(strengths[p[2]] / facing) for p in pairs], dtype=np.float64) if by_strength
                else np.zeros(len(judged)))
    x = np.column_stack([np.ones(len(judged) + 2), np.append(judged / unit, [0.0, 0.0]),
                         np.append(stronger, [0.0, 0.0])])
    start = np.array([0.0, 1.0 if scale > 0 else 0.0, 0.0])
    held = np.diag([0.0, 1.0 if scale > 0 else 0.01, 1.0])
    at = start.copy()
    for _ in range(100):
        p = 1.0 / (1.0 + np.exp(-np.clip(x @ at, -30.0, 30.0)))
        uphill = x.T @ (weigh * (came_to - p)) - held @ (at - start)
        bend = (x * (weigh * p * (1 - p) + 1e-9)[:, None]).T @ x + held
        # A step no longer than one: far from the top the bend says less than it seems to, and a full step overshoots.
        step = np.clip(np.linalg.solve(bend, uphill), -1.0, 1.0)
        at = at + step
        if float(np.abs(step).sum()) < 1e-7:
            break
    if by_strength and at[2] > 0:
        return _curve(pairs, scale=scale)
    return float(at[0]), float(at[1]) / unit


def _read(level: float, slope: float, judgement: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, level + slope * float(judgement)))))


@dataclass
class HowFarItHolds:
    """Her judgements with what each undertaking came to, and the curve fitted between them, as it stands against the
    other side she faces now (``now_against``)."""

    #: (judgement, outcome, which undertaking) for each judgement kept.
    pairs: list[tuple[float, float, int]] = field(default_factory=list)
    undertakings: int = 0
    #: How strong the other side was in an undertaking, where that was known.
    against: dict[int, float] = field(default_factory=dict)
    #: How strong the other side she faces now is, where that is known; and the judgement that reads as about three
    #: chances in four in her undertakings against herself, nought where she has not measured it.
    facing: float | None = None
    scale: float = 0.0
    #: The curve: chance = 1 / (1 + exp(-(level + slope * judgement))).
    level: float = 0.0
    slope: float = 0.0
    #: How far off each undertaking's judgements were, read by the curve fitted on all the others, on average: None
    #: until there are enough to leave one out.
    held_out: float | None = None
    #: The curve fitted on all the undertakings but one, by which one it was, and what they show of falls coming back.
    _without: dict[int, tuple[float, float]] = field(default_factory=dict, repr=False, compare=False)
    _comes_back: WhatComesBack | None = field(default=None, repr=False, compare=False)

    def now_against(self, strength: float | None, scale: float = 0.0) -> None:
        """She faces another side this strong (None where it is not known), and ``scale`` is what her judgement moves her
        chance on against herself: the curve is read for that from here on."""
        self.facing = float(strength) if strength is not None and strength > 0 else None
        self.scale = max(0.0, float(scale))
        self.fit()

    def came_to(self, judgements: Sequence[float], outcome: float) -> None:
        """One undertaking against the other side she faces: the judgements she made in it, in order, and what it came
        to."""
        if not judgements:
            return
        self.undertakings += 1
        if self.facing is not None:
            self.against[self.undertakings] = self.facing
        self.pairs.extend((float(j), float(outcome), self.undertakings) for j in judgements)
        del self.pairs[:-KEPT_AT_MOST]
        kept = {u for _j, _o, u in self.pairs}
        self.against = {u: s for u, s in self.against.items() if u in kept}
        self.fit()

    def _by_strength(self) -> bool:
        """Whether the undertakings are read by how strong the other side was: where she knows it now and knew it in any
        of them. One whose strength was not known then says nothing of this side."""
        return self.facing is not None and bool(self.against)

    def bearing(self) -> dict[int, float]:
        """The undertakings that bear on the side she faces now, each with what it came to."""
        by_strength = self._by_strength()
        return {u: o for _j, o, u in self.pairs if not by_strength or u in self.against}

    def record(self) -> tuple[float, int] | None:
        """What her undertakings against a side as strong as this one have come to, as a share, and how many there were:
        all that bear on it where none was as strong. None before the first."""
        bearing = self.bearing()
        alike = {u: o for u, o in bearing.items() if self._by_strength() and self.against[u] == self.facing} or bearing
        return (sum(alike.values()) / len(alike), len(alike)) if alike else None

    def _fitted(self, *, facing: float | None, without: int | None = None) -> tuple[float, float]:
        bearing = self.bearing()
        return _curve([pair for pair in self.pairs if pair[2] in bearing and pair[2] != without],
                      self.against if self._by_strength() else None, facing if self._by_strength() else None, self.scale)

    def fit(self) -> None:
        """The curve from judgement to outcome (_curve) against the side she faces, and its held-out error: each
        undertaking's judgements read by the curve fitted on all the others, at the strength it was against, each
        undertaking weighed as one."""
        undertakings = sorted(self.bearing())
        self.level, self.slope, self.held_out = 0.0, 0.0, None
        self._without, self._comes_back = {}, None
        if not undertakings:
            return
        self.level, self.slope = self._fitted(facing=self.facing)
        if len(undertakings) < ENOUGH_TO_SAY:
            return
        errors = []
        for left_out in undertakings:
            level, slope = self._without[left_out] = self._fitted(facing=self.against.get(left_out), without=left_out)
            mine = [(j, o) for j, o, u in self.pairs if u == left_out]
            errors.append(sum((_read(level, slope, j) - o) ** 2 for j, o in mine) / len(mine))
        self.held_out = sum(errors) / len(errors)

    def chance(self, judgement: float) -> float | None:
        """What a judgement of this much has turned out to be worth against this side, as a share; None until she has
        seen enough."""
        if len(self.bearing()) < ENOUGH_TO_SAY:
            return None
        return _read(self.level, self.slope, judgement)

    def comes_back(self, was: float, now: float) -> float | None:
        """How likely her chance, fallen from ``was`` to ``now``, is to get back there before the end, as her undertakings
        have shown (core/cognition/what_comes_back.py); None where it did not fall or they do not say. Each undertaking's
        judgements are read by the curve fitted on all the others."""
        if self._comes_back is None:
            levels: dict[int, list[float]] = {}
            came_to: dict[int, float] = {}
            for judgement, outcome, undertaking in self.pairs:
                if undertaking in self._without:
                    levels.setdefault(undertaking, []).append(_read(*self._without[undertaking], judgement))
                    came_to[undertaking] = outcome
            self._comes_back = WhatComesBack.seen_in([seen + [came_to[u]] for u, seen in levels.items()])
        return self._comes_back.chance(was, now)

    def even_at(self, scale: float) -> float:
        """The judgement at which her chance against this side is even: what a drawn game is worth to her, in her
        judgement's units, where her judgement moves her chance on ``scale`` against herself. With no games here it is
        nought, as against an equal. LIVE 26 November 2026 her ten games against Stockfish and the 350 judgements in
        them all came to a loss: a draw there is worth more than anything she judged, and her search held it worth
        nothing."""
        if not self.bearing() or scale <= 0:
            return 0.0
        if scale != self.scale:
            self.scale = float(scale)
            self.fit()
        # Where her judgement has foretold nothing here, it moves her chance as it does against herself.
        return -self.level / (self.slope if self.slope > 0 else 1.0 / scale)

    def error(self) -> float | None:
        """How far the curve's chances sit from what happened, as the mean squared difference (0 perfect, a quarter
        no better than a coin), each undertaking read at the strength it was against."""
        bearing = self.bearing()
        if len(bearing) < ENOUGH_TO_SAY:
            return None
        at = {strength: self._fitted(facing=strength) for strength in {self.against.get(u) for u in bearing}}
        errors = [(_read(*at[self.against.get(u)], j) - o) ** 2 for j, o, u in self.pairs if u in bearing]
        return sum(errors) / len(errors)

    def says(self, judgement: float) -> str:
        """The chance a judgement has turned out to be worth, where the curve has foretold games it was not fitted on
        better than a coin; nothing where it has not."""
        chance = self.chance(judgement)
        if chance is None or self.held_out is None or self.held_out >= A_COINS_ERROR:
            return ""
        return (f"situations I've judged like this have come to about {chance:.0%} for me "
                f"(over {len(self.bearing())} games)")

    def as_memory(self) -> dict[str, Any]:
        return {"pairs": [[round(j, 1), o, u] for j, o, u in self.pairs], "undertakings": self.undertakings,
                "against": {str(u): s for u, s in self.against.items()}}

    @classmethod
    def from_memory(cls, held: Any) -> HowFarItHolds:
        if not isinstance(held, dict):
            return cls()
        kept = cls(pairs=[(float(j), float(o), int(u)) for j, o, u in (held.get("pairs") or [])][-KEPT_AT_MOST:],
                   undertakings=int(held.get("undertakings") or 0),
                   against={int(u): float(s) for u, s in (held.get("against") or {}).items() if float(s) > 0})
        kept.fit()
        return kept
