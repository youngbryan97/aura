"""Whether what a fall took comes back: how often a level that fell has been seen to get back up before the end.

A level is anything she reads as she goes, from nought (none of it) to one (all of it): her chance of a game is one. Where
it falls from ``was`` to ``now``, the most often it can get back is ``now / was``, if the level is a chance and is right
(Doob's inequality: a fair chance reaches ``was`` from ``now`` no more often than that). Her levels are not always right,
and what she is against can be stronger than she is, so the ratio is bent by one number learned from how her undertakings
went on, ``(now / was) ** bend``: a bend of one is a chance that is right, and a larger one is a level that comes back less
often than it should.

The bend starts from one, held there by one undertaking that came back and one that did not, and each undertaking counts
as one however many falls it had. It is told only where, on the undertakings it was not fitted on, it has been nearer
than how often falls come back at all.

Measured 21 December 2026 on her 43 kept games, each read by the others: over 237 falls of her chance the squared error
was 0.190 bent, 0.246 by the ratio alone, and 0.259 by how often falls come back. Over 195 rises, whether a gain was lost
again, it was 0.186 against 0.179, no better, so of a rise it says nothing.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

__all__ = ["ENOUGH_TO_SAY", "WhatComesBack", "falls_in"]

#: Undertakings with a fall in them, at least, before anything is told: leaving one out must leave two.
ENOUGH_TO_SAY = 3
#: How far a level moves, at least, to be a fall: less is the reading's own unsteadiness.
A_FALL = 0.02
#: The bends tried, from a level that comes back far more than the ratio allows to one that hardly ever does.
_BENDS = np.exp(np.linspace(np.log(0.2), np.log(20.0), 160))
_LEAST = 1e-6


def falls_in(levels: Sequence[float]) -> list[tuple[float, bool]]:
    """Each fall in one undertaking's levels, its last being what it came to: how much was left of what there was, and
    whether it was back before the end. A fall to the end itself is no fall that could have come back."""
    found = []
    for at in range(1, len(levels) - 1):
        was, now = float(levels[at - 1]), float(levels[at])
        if was - now > A_FALL:
            found.append((now / was, max(levels[at + 1:]) >= was))
    return found


def _bend(left: np.ndarray, back: np.ndarray, weigh: np.ndarray) -> float:
    chance = np.clip(np.clip(left, _LEAST, 1.0 - _LEAST)[None, :] ** _BENDS[:, None], 1e-9, 1.0 - 1e-9)
    likely = (weigh * np.where(back, np.log(chance), np.log(1.0 - chance))).sum(axis=1)
    half = 0.5 ** _BENDS
    return float(_BENDS[int(np.argmax(likely + np.log(half) + np.log(1.0 - half)))])


@dataclass(frozen=True)
class WhatComesBack:
    """How often a fall comes back, as her undertakings have shown it."""

    bend: float = 1.0
    undertakings: int = 0
    #: How far off it was on the undertakings left out, and how far off how often falls come back at all was.
    held_out: float | None = None
    plain: float | None = None

    @classmethod
    def seen_in(cls, undertakings: Sequence[Sequence[float]]) -> WhatComesBack:
        """Read from the levels of each undertaking, in order, the last of each being what it came to."""
        falls = [found for found in map(falls_in, undertakings) if found]
        if not falls:
            return cls()
        left = np.array([share for found in falls for share, _ in found])
        back = np.array([came for found in falls for _, came in found])
        which = np.repeat(np.arange(len(falls)), [len(found) for found in falls])
        weigh = np.repeat([1.0 / len(found) for found in falls], [len(found) for found in falls])
        held_out = plain = None
        if len(falls) >= ENOUGH_TO_SAY:
            bent, rate = np.zeros(len(left)), np.zeros(len(left))
            for one in range(len(falls)):
                rest, mine = which != one, which == one
                bent[mine] = left[mine] ** _bend(left[rest], back[rest], weigh[rest])
                rate[mine] = ((weigh[rest] * back[rest]).sum() + 1.0) / (weigh[rest].sum() + 2.0)
            held_out = float((weigh * (bent - back) ** 2).sum() / weigh.sum())
            plain = float((weigh * (rate - back) ** 2).sum() / weigh.sum())
        return cls(_bend(left, back, weigh), len(falls), held_out, plain)

    def chance(self, was: float, now: float) -> float | None:
        """The chance that a level that fell from ``was`` to ``now`` is back before the end. None where it did not fall,
        or where her undertakings have not yet foretold one another better than a plain rate does."""
        if was - now <= A_FALL or self.held_out is None or self.plain is None or self.held_out >= self.plain:
            return None
        return max(0.0, min(1.0, now / was)) ** self.bend
