"""A thing whose size her keys set, brought to be as large as what is shown and to lie just where that is.

A key may take a thing along, and a key may make it larger or smaller, on one side or on all of them. Either way it moves the four
edges of the thing by so much, and that is all there is to know of it. Where the picture holds a frame, what the keys do to the
edges says how often each has to be used for the thing to lie just inside.

Nothing here knows a game.
"""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field

import numpy as np

__all__ = ["Edges", "Growing", "frames", "whole_boxes"]

#: The first row and column of a thing, and those just past its last.
Edges = tuple[int, int, int, int]

#: The least a side of a frame's inside measures, and the most places a thing's edges may be in that are looked through.
LEAST, MOST = 2, 3000
#: How many ways of lying as near to a frame as can be are tried before it is taken to be no frame for this.
OFTEN = 3


def _pieces(picture: np.ndarray, colour: int) -> list[tuple[Edges, np.ndarray]]:
    from scipy import ndimage

    lies, _many = ndimage.label(picture == colour)
    return [((down.start, across.start, down.stop, across.stop), lies[down, across] == number)
            for number, box in enumerate(ndimage.find_objects(lies), start=1) if box is not None for down, across in [box]]


def whole_boxes(picture: np.ndarray) -> set[tuple[int, Edges]]:
    """The oblongs of one colour that nothing is missing of, each by its colour and its edges."""
    return {(int(colour), edges) for colour in np.unique(picture) for edges, mask in _pieces(picture, int(colour)) if mask.all()}


def frames(picture: np.ndarray, before_it: int | None = None) -> set[Edges]:
    """The insides of the closed frames: what a line of one colour goes round, a side as wide as the next. What is of the colour
    ``before_it`` may hide a part of the line."""
    found = set()
    for colour in np.unique(picture):
        for (top, left, low, past), shows in _pieces(picture, int(colour)) if colour != before_it else ():
            mask = shows | (picture[top:low, left:past] == before_it) if before_it is not None else shows
            wide = 0
            while min(mask.shape) - 2 * wide > LEAST and mask[wide, wide:mask.shape[1] - wide].all() and mask[-1 - wide, wide:mask.shape[1] - wide].all() \
                    and mask[wide:mask.shape[0] - wide, wide].all() and mask[wide:mask.shape[0] - wide, -1 - wide].all():
                wide += 1
            if wide and min(mask.shape) - 2 * wide >= LEAST and not shows[wide:mask.shape[0] - wide, wide:mask.shape[1] - wide].any():
                found.add((top + wide, left + wide, low - wide, past - wide))
    return found


@dataclass
class Growing:
    """What each key does to the edges of the thing it sets, and where that thing is to lie."""

    #: How often each key has moved the four edges by so much.
    does: dict[str, Counter[Edges]] = field(default_factory=dict)
    colour: int | None = None
    #: The thing as it lies now.
    now: Edges | None = None
    #: The frames seen on this stage, which she may since have covered.
    shown: set[Edges] = field(default_factory=set)
    #: Where it has lain with nothing coming of it.
    been: set[Edges] = field(default_factory=set)

    def begin(self) -> None:
        self.now = None
        self.shown.clear()
        self.been.clear()

    def saw(self, key: str, before: np.ndarray, after: np.ndarray, counts: np.ndarray) -> None:
        """What a key did, where all that changed is one oblong of one colour."""
        if (went := self._went(before, after, counts)) is not None:
            self.colour, one, self.now = went
            self.been.add(self.now)
            by = self.now[0] - one[0], self.now[1] - one[1], self.now[2] - one[2], self.now[3] - one[3]
            self.does.setdefault(key, Counter())[by] += 1

    def _went(self, before: np.ndarray, after: np.ndarray, counts: np.ndarray) -> tuple[int, Edges, Edges] | None:
        """The one oblong that all of the change is of: its colour, and its edges before and after."""
        if before.shape != after.shape or before.shape != counts.shape:
            return None
        was, now, different = whole_boxes(before), whole_boxes(after), (before != after) & ~counts
        for colour, one in was - now:
            for other, two in now - was:
                changed = different.copy()
                for top, left, low, past in (one, two):
                    changed[top:low, left:past] = False
                if colour == other and not changed.any() and (self.colour is None or colour == self.colour) and self._over_bare_floor(before, after, one, two, colour):
                    return colour, one, two
        return None

    @staticmethod
    def _over_bare_floor(before: np.ndarray, after: np.ndarray, one: Edges, two: Edges, colour: int) -> bool:
        """Whether what it has come over and what it has left is floor for the most part, and no other piece of one figure with it."""
        was, now = np.zeros(before.shape, bool), np.zeros(before.shape, bool)
        for (top, left, low, past), there in ((one, was), (two, now)):
            there[top:low, left:past] = True
        shown = np.concatenate([before[now & ~was], after[was & ~now]])
        colours, many = np.unique(before[before != colour], return_counts=True)
        return bool(shown.size and many.size and (shown == colours[many.argmax()]).mean() > 1 / 2)

    def is_all_that_went(self, before: np.ndarray, after: np.ndarray, counts: np.ndarray) -> bool:
        """Whether the thing her keys set is all that has gone anywhere: then what shows has not gone along with it."""
        return bool(self.by) and self._went(before, after, counts) is not None

    @property
    def by(self) -> dict[str, Edges]:
        """What each key does to the edges, as it has done most often; nothing where none of them makes the thing larger or smaller.
        What becomes shorter by the same whatever she does is no thing her keys set."""
        most = {key: seen.most_common(1)[0][0] for key, seen in self.does.items()}
        return most if len(set(most.values())) > 1 and any(low - top or past - left for top, left, low, past in most.values()) else {}

    def next(self, picture: np.ndarray) -> list[str] | None:
        """The keys that bring it as near to lying just in a frame as they can, in the fewest acts."""
        if not (by := self.by):
            return None
        self.shown |= frames(picture, self.colour)
        here = [edges for colour, edges in whole_boxes(picture) if colour == self.colour]
        now = self.now if self.now in here else here[0] if len(here) == 1 else None
        if now is None or not self.shown:
            return None
        self.been.add(now)
        came = self._ways(now, by, picture.shape)
        reached = np.array(list(came))
        for off, frame in sorted((np.abs(reached - frame).sum(1).min(), frame) for frame in self.shown):
            nearest = [(int(top), int(left), int(low), int(past)) for top, left, low, past in reached[np.abs(reached - frame).sum(1) == off]]
            open_ones = [at for at in nearest if at not in self.been]
            if open_ones and len(nearest) - len(open_ones) < OFTEN:
                # The first that was come to is the one that takes the fewest acts.
                at, keys = open_ones[0], []
                while (step := came[at]) is not None:
                    at, key = step
                    keys.append(key)
                return keys[::-1]
        return None

    @staticmethod
    def _ways(now: Edges, by: dict[str, Edges], shape: tuple[int, ...]) -> dict[Edges, tuple[Edges, str] | None]:
        """Every place its edges can be brought to, with where from and by which key, the nearest first."""
        came: dict[Edges, tuple[Edges, str] | None] = {now: None}
        ahead = deque([now])
        while ahead and len(came) < MOST:
            at = ahead.popleft()
            for key, step in by.items():
                to = at[0] + step[0], at[1] + step[1], at[2] + step[2], at[3] + step[3]
                if to not in came and 0 <= to[0] < to[2] <= shape[0] and 0 <= to[1] < to[3] <= shape[1]:
                    came[to] = at, key
                    ahead.append(to)
        return came
