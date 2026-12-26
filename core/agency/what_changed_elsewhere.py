"""What an act of hers changed away from her, and has not been looked into: a door that opened, a bridge that came, a wall that
cracked where she ran against it.

What changed there may let her in now, whatever things that look like it have done before. So it is gone to once, before anything
that has been tried is tried again (curiosity about what one's own act brought about: Oudeyer and Kaplan, 2007).

Nothing here knows a game.
"""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

import numpy as np

from core.agency.the_rules_of_a_waiting_world import Place, Shape

__all__ = ["ChangedElsewhere"]

#: A change over more of the picture than this is another view of it, and nowhere to go to.
A_VIEW = 0.25
#: Less than this share of her own size is a bit of something.
HALF = 0.5


@dataclass
class ChangedElsewhere:
    """The places of one stage that changed at an act of hers, those she has not been at since and how each there has been has looked."""

    news: list[frozenset[Place]] = field(default_factory=list)
    #: How each place looked at first, and how it has looked as she came there; and every way it has been seen to look.
    told: set[tuple[frozenset[Place], bytes]] = field(default_factory=set)
    seen: dict[frozenset[Place], list[bytes]] = field(default_factory=dict)
    #: What was last seen at the places between her parts, where it went from sight as she came.
    under_her: dict[Place, int] = field(default_factory=dict)

    def begin(self) -> None:
        self.news.clear()
        self.told.clear()
        self.seen.clear()
        self.under_her.clear()

    def between_her_parts(self, was: Iterable[Place], now: Iterable[Place], before: np.ndarray, after: np.ndarray) -> set[Place]:
        """The places between the parts of her, where she was and where she is, at which nothing is new: what went from sight there as
        she came, and what was there before she came and shows again once she has gone. What shows there otherwise she has left there."""
        within = {place for place in (*was, *now) if 0 <= place[0] < before.shape[0] and 0 <= place[1] < before.shape[1]}
        here = within.intersection(now)
        for place in here:
            if before[place] != after[place]:
                self.under_her.setdefault(place, int(before[place]))
        left = within - here
        same = {place for place in left if place not in self.under_her or self.under_her[place] == after[place]}
        for place in left:
            self.under_her.pop(place, None)
        return here | same

    def saw(self, before: np.ndarray, after: np.ndarray, but: Iterable[Place], counts: np.ndarray, touched: set[Place], body: Shape,
            ground: int | None) -> list[frozenset[Place]]:
        """Each piece that an act changed, but for her own squares and those of what went somewhere. One that has not looked so
        before is news, but for a bit too small for her, out of her reach, of something that is there still: so does a bar run down."""
        from scipy import ndimage

        if before.shape != after.shape:
            return []
        changed = (before != after) & ~counts
        for place in but:
            if 0 <= place[0] < changed.shape[0] and 0 <= place[1] < changed.shape[1]:
                changed[place] = False
        if not changed.any() or changed.sum() > A_VIEW * changed.size:
            return []
        numbered, many = ndimage.label(changed)
        pieces = []
        for number in range(1, many + 1):
            where = numbered == number
            piece = frozenset((int(down), int(across)) for down, across in zip(*np.nonzero(where), strict=True))
            if len(piece) < HALF * len(body.drawn) and touched.isdisjoint(piece) and self._only_a_bit(where, before, body, ground):
                continue
            pieces.append(piece)
            looks = self.seen.setdefault(piece, [])
            if not looks:
                self.told.add((piece, before[where].tobytes()))
            looks.append(after[where].tobytes())
            # What has gone back to how it was is no news any more. What looks as it did while she was not there still is.
            self.news = [one for one in self.news if one != piece]
            if (piece, looks[-1]) not in self.told:
                self.news.append(piece)
        return pieces

    def only_counts(self, counts: np.ndarray) -> None:
        """What has turned out only to count was never news."""
        self.news = [piece for piece in self.news if not all(counts[place] for place in piece)]

    def been_at(self, squares: Iterable[Place]) -> None:
        """She has gone there, or tried to."""
        squares = set(squares)
        self.told |= {(piece, self.seen[piece][-1]) for piece in self.news if piece in self.seen and not piece.isdisjoint(squares)}
        self.news = [piece for piece in self.news if piece.isdisjoint(squares)]

    @staticmethod
    def _only_a_bit(where: np.ndarray, before: np.ndarray, body: Shape, ground: int | None) -> bool:
        """Whether what changed was part of something of one colour that is longer or wider than she is, and no ground."""
        from scipy import ndimage

        for colour in {int(one) for one in before[where]} - {ground}:
            patches, _many = ndimage.label(before == colour)
            down, across = np.nonzero(np.isin(patches, patches[where & (before == colour)]))
            if np.ptp(down) >= body.tall or np.ptp(across) >= body.wide:
                return True
        return False
