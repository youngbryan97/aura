"""What answers as one, wherever on it she presses.

A card with its marks and a glass with what is in it are each one thing to press. She presses on a mark, the mark stays as it is and
the card it is drawn on changes: then it was the card that answered, and a press anywhere on it is the same press. And where a second
press on the same thing has taken back what the first did, it will do so again.

Nothing here knows a game.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Hashable
from dataclasses import dataclass, field

import numpy as np

from core.perception.a_picture_that_waits import Patch, patches, whole_things

__all__ = ["AnswersAsOne", "PartsOfFigures", "lies_in"]

Place = tuple[int, int]
#: How often a second press has to have taken the first one back, and never have done anything else, before it is taken to do so.
TAKEN_BACK = 2


def lies_in(inner: Patch, outer: Patch) -> bool:
    top, left, low, right = inner.box
    return outer.top <= top and outer.left <= left and low <= outer.box[2] and right <= outer.box[3] and inner.mask.shape != outer.mask.shape


@dataclass
class AnswersAsOne:
    """How large those things are drawn that answer as one, and whether a second press takes back the first."""

    sizes: set[tuple[int, int]] = field(default_factory=set)
    #: For what a press did, how often the same press after it took that back, and how often it did not.
    second: dict[str, Counter[bool]] = field(default_factory=lambda: defaultdict(Counter))
    last: tuple[Hashable, Hashable, Hashable, str] | None = None

    def pressed(self, at: Place, before: np.ndarray, after: np.ndarray, ground: int, largest: int) -> bool:
        """What a press showed of it. True where a size has come to be known by it."""
        found = patches(before)
        on = next((patch for patch in found if patch.colour == before[at] and _covers(patch, at)), None)
        if on is None or on.colour == ground or (after[on.places] != on.colour).any():
            return False
        round_it = min((patch for patch in found if patch.colour != ground and patch.size <= largest and lies_in(on, patch)),
                       key=lambda patch: patch.mask.size, default=None)
        if round_it is None or round_it.mask.shape in self.sizes or (after[round_it.places] == round_it.colour).any():
            return False
        self.sizes.add(round_it.mask.shape)
        return True

    def those(self, picture: np.ndarray, ground: int) -> list[Patch]:
        """All in the picture that answer as one."""
        return [patch for patch in patches(picture) if patch.mask.shape in self.sizes and patch.colour != ground] if self.sizes else []

    def whole(self, picture: np.ndarray, at: Place, ground: int) -> Patch | None:
        """The one that is pressed by a press there."""
        return next((patch for patch in self.those(picture, ground) if patch.box[0] <= at[0] < patch.box[2] and patch.box[1] <= at[1] < patch.box[3]), None)

    def came_of(self, was: Hashable, act: Hashable, now: Hashable, did: str) -> bool:
        """Told what a press has made of what. True where the same press again is sure to take it back."""
        if self.last is not None and self.last[1:3] == (act, was) and self.last[0] != was:
            self.second[self.last[3]][now == self.last[0]] += 1
        self.last = was, act, now, did
        return was != now and self.second[did][True] >= TAKEN_BACK and not self.second[did][False]


@dataclass
class PartsOfFigures:
    """The eyes, the buttons and the hat of a figure are drawn on it. She presses the figure, on the most of it that is of one colour, and
    leaves its other parts for when nothing else is left, until two parts of one figure have done different things."""

    tell: bool = False
    #: By how things stood and which figure it was: what presses on it have made of it, each by the colour pressed.
    came: dict[tuple[Hashable, Place], dict[int, Hashable]] = field(default_factory=lambda: defaultdict(dict))

    @staticmethod
    def _figures(picture: np.ndarray, ground: int, largest: float) -> list[tuple[dict[Place, int], int]]:
        """Each with the colour most of it is, where the rest lies on that or within it. Several things side by side are no figure."""
        found = []
        for squares in whole_things(picture, ground):
            down, across = zip(*squares, strict=True)
            if (max(down) - min(down) + 1) * (max(across) - min(across) + 1) <= largest:
                (colour, often), *others = Counter(squares.values()).most_common()
                if others and (2 * often > len(squares) or _all_within(squares, colour)):
                    found.append((squares, colour))
        return found

    def those(self, picture: np.ndarray, ground: int, largest: float) -> set[Place]:
        """The middles of what is only part of a figure."""
        if self.tell:
            return set()
        figures = self._figures(picture, ground, largest)
        only: set[Place] = set()
        if not figures:
            return only
        whose = {place: number for number, (squares, _colour) in enumerate(figures) for place in squares}
        body: dict[int, Patch] = {}
        parts = [(patch, number) for patch in patches(picture) if patch.colour != ground and (number := whose.get(patch.middle)) is not None]
        for patch, number in parts:
            if patch.colour == figures[number][1] and (number not in body or patch.size > body[number].size):
                body[number] = patch
        return {patch.middle for patch, number in parts if patch is not body[number]}

    def pressed(self, at: Place, before: np.ndarray, was: Hashable, now: Hashable, ground: int, largest: float) -> None:
        """Whether it has come out otherwise than a press on another part of the same figure, with everything as it is."""
        if self.tell:
            return
        squares = next((squares for squares, _colour in self._figures(before, ground, largest) if at in squares), None)
        if squares is None:
            return
        came = self.came[was, min(squares)]
        came[squares[at]] = now
        self.tell = len(set(came.values())) > 1


def _all_within(squares: dict[Place, int], colour: int) -> bool:
    """Whether what is of that colour goes round all the rest."""
    down, across = zip(*(place for place, one in squares.items() if one == colour), strict=True)
    return all(min(down) < place[0] < max(down) and min(across) < place[1] < max(across) for place, one in squares.items() if one != colour)


def _covers(patch: Patch, at: Place) -> bool:
    down, across = at[0] - patch.top, at[1] - patch.left
    return 0 <= down < patch.mask.shape[0] and 0 <= across < patch.mask.shape[1] and bool(patch.mask[down, across])
