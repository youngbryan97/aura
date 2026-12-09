"""What meeting a thing of one kind does to the going of a thing of another, learned from meetings seen: whether it
turns back, stops, loses some of its speed, or goes on through. The contact response of a physics engine
(Ericson, *Real-Time Collision Detection*, 2004; Catto's Box2D talks): a moving body that meets another keeps a share of
its going along the way they met, from as fast back the other way (-1) through stopping (0) to going on as it was (1).
Here the share is not set but read off what was seen, for each pair of kinds.

A kind is solid to a mover where the movers of its kind that met it mostly kept no going into it: they stopped or
turned back. Nothing here knows a wall, a platform or a game; places have any number of dimensions.
"""
from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Hashable, Sequence

import numpy as np

__all__ = ["MeetingsSeen", "met_along"]


class MeetingsSeen:
    """For each pair of kinds, the share of its going a mover of the first kept along the way it met one of the second.

    ``kept`` bounds memory: the meetings kept for each pair."""

    def __init__(self, *, kept: int = 200) -> None:
        self._shares: dict[tuple[Hashable, Hashable], deque] = defaultdict(lambda: deque(maxlen=kept))

    def met(self, mover: Hashable, other: Hashable, before: float, after: float) -> None:
        """A mover of kind ``mover`` going ``before`` toward one of kind ``other`` along the way they met, and going
        ``after`` along the same way once they had met."""
        if before == 0.0:
            return
        self._shares[(mover, other)].append(float(np.clip(after / before, -1.0, 1.0)))

    def keeps(self, mover: Hashable, other: Hashable) -> tuple[float, int] | None:
        """The share of its going a mover of kind ``mover`` keeps on meeting one of kind ``other``, as the middle of
        what was seen, and how many meetings that is read from. None where none was seen."""
        shares = self._shares.get((mover, other))
        if not shares:
            return None
        return float(np.median(shares)), len(shares)

    def solid_to(self, mover: Hashable) -> dict[Hashable, float]:
        """The kinds a mover of kind ``mover`` does not go through, with the share of its going it keeps on meeting each
        (nought where it stops, below nought where it turns back)."""
        found = {}
        for (who, other), shares in self._shares.items():
            if who == mover and shares:
                share = float(np.median(shares))
                if share <= 0.0:
                    found[other] = share
        return found


def met_along(mover_at: Sequence[float], mover_size: Sequence[float], mover_going: Sequence[float],
              other_at: Sequence[float], other_size: Sequence[float], dt: float) -> int | None:
    """The dimension along which a mover going ``mover_going`` met another between two sightings ``dt`` apart: of the
    dimensions along which their boxes overlap now, the one it overlapped along last, run back by its going; None where
    the boxes do not touch."""
    at, other = np.asarray(mover_at, dtype=float), np.asarray(other_at, dtype=float)
    reach = (np.asarray(mover_size, dtype=float) + np.asarray(other_size, dtype=float)) / 2.0
    apart = np.abs(at - other)
    if not (apart <= reach).all():
        return None
    before = np.abs(at - np.asarray(mover_going, dtype=float) * dt - other)
    # Along the way they met, they were apart a moment ago and are touching now; where several, the one apart most.
    # Where they were touching a moment ago too, they did not meet now.
    newly = before - reach
    if (newly <= 0.0).all():
        return None
    return int(np.argmax(newly))
