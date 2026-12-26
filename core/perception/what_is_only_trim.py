"""Small marks that a wall is drawn with: the light stones in a dark one, studs, cracks, the dots of a frame.

They are small, of one colour, there are several of them, and each lies in one large stretch of another colour that nothing stands on.
A picture says less about what is where when each of them is a thing of its own. So they are shown as what they lie in, for as long as
none of them does anything. One that changes was no trim, and from then on its colour is shown as it is drawn.

What lies on the ground itself is left as it is: a dot there may be there to be taken.

Nothing here knows a game.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from core.perception.a_picture_that_waits import Patch, ground_of_the_place, patches

__all__ = ["OnlyTrim", "without_small_marks"]

#: How large a mark is at the most, as a share of the picture, and how small it may be in any.
SMALL, SMALLEST = 1 / 400, 4
#: How many marks of a colour there have to be, and how large a share of the picture the stretch is that they lie in.
SEVERAL, STRETCH = 3, 0.05
#: How many squares a view goes on by at a time at the most.
FURTHEST = 16
#: How large a share of the picture a view into a place is at the least.
A_VIEW = 0.25


def _round_it(patch: Patch, picture: np.ndarray) -> Counter[int]:
    """The colours against the sides of a patch, by how many squares of each."""
    tall, wide = picture.shape
    own = {(patch.top + int(down), patch.left + int(across)) for down, across in np.argwhere(patch.mask)}
    beside = {(down + one, across + two) for down, across in own for one, two in ((-1, 0), (1, 0), (0, -1), (0, 1))} - own
    return Counter(int(picture[down, across]) for down, across in beside if 0 <= down < tall and 0 <= across < wide)


def without_small_marks(picture: np.ndarray) -> np.ndarray:
    """The picture with everything very small in it in the colour of most of what lies against it: how the place is laid out."""
    out, most = picture.copy(), max(SMALLEST, int(SMALL * picture.size))
    for patch in patches(picture):
        if patch.size <= most:
            (colour, often), *_others = (round_it := _round_it(patch, picture)).most_common(1) or [(patch.colour, 0)]
            if 2 * often > round_it.total():
                out[patch.places] = colour
    return out


def the_view_went_on(before: np.ndarray, picture: np.ndarray) -> bool:
    """Whether the picture is more the one before a way up, down or to a side than the one before where it was. Marks in rows as far
    apart as the view goes at a time lie on one another then."""
    if before.shape != picture.shape:
        return False
    down, across = np.nonzero(before != picture)
    other = len(down)
    if not other:
        return False
    # What is round the view stays where it is. A thing that goes a step is no view.
    view = slice(down.min(), down.max() + 1), slice(across.min(), across.max() + 1)
    if before[view].size < A_VIEW * before.size:
        return False
    for axis in (0, 1):
        was, now = (np.moveaxis(one[view], axis, 0) for one in (before, picture))
        for by in range(1, min(FURTHEST, len(now) // 2) + 1):
            for one, two in ((was[by:], now[:-by]), (was[:-by], now[by:])):
                if 2 * int((one != two).sum()) < other:
                    return True
    return False


@dataclass
class OnlyTrim:
    """What of each stage of one world is only trim."""

    #: By stage: the colour of the marks, with the colour they lie in, and the squares where they lay as it began.
    there: dict[int, dict[int, int]] = field(default_factory=dict)
    lay: dict[int, dict[int, np.ndarray]] = field(default_factory=dict)
    ground: dict[int, int] = field(default_factory=dict)
    #: The picture as it was last seen.
    last: np.ndarray | None = None
    #: The colours of marks that turned out to do something.
    does: set[int] = field(default_factory=set)
    #: How marks were cut, and what they lay in, where one came or went. Such marks are what a thing is known by, whatever their colour.
    goes: set[tuple[Any, int]] = field(default_factory=set)

    def begins(self, picture: np.ndarray, stage: int, ground: int | None = None) -> None:
        """``ground`` is what she is known to stand on, if anything is."""
        from scipy import ndimage

        ground = ground_of_the_place(picture) if ground is None else ground
        if stage not in self.ground:
            self.last = picture
        self.ground[stage] = ground
        most = self._most(picture)
        found: Counter[tuple[int, int]] = Counter()
        large: dict[int, np.ndarray] = {}
        for patch in patches(picture):
            if patch.size > most or patch.colour in self.does or patch.colour == ground:
                continue
            round_it = _round_it(patch, picture)
            if len(round_it) != 1 or ground in round_it:
                continue
            (under,) = round_it
            if (patch.shape, under) in self.goes:
                continue
            if under not in large:
                numbered, _many = ndimage.label(picture == under)
                often = np.bincount(numbered.ravel())
                often[0] = 0
                large[under] = np.isin(numbered, np.flatnonzero(often >= STRETCH * picture.size))
            down, across = np.argwhere(patch.mask)[0] + (patch.top, patch.left)
            if any(large[under][at] for at in ((max(down - 1, 0), across), (down, max(across - 1, 0)))):
                found[patch.colour, under] += 1
        self.there[stage] = {colour: under for (colour, under), many in reversed(found.most_common()) if many >= SEVERAL
                             and not self._tells_two_apart(picture, colour, under)}
        self.lay[stage] = self._marks(picture, stage)
        if self.lay[stage] and not any(patch.colour != ground and patch.size < STRETCH * picture.size for patch in patches(self.without(picture, stage))):
            # They are all there is besides the place itself.
            self.there[stage], self.lay[stage] = {}, {}

    @staticmethod
    def _tells_two_apart(picture: np.ndarray, colour: int, under: int) -> bool:
        """Whether there are two stretches cut alike, and the marks do not lie in both of them alike: they are what is on the one."""
        from scipy import ndimage

        numbered, _many = ndimage.label((picture == under) | (picture == colour))
        cut: dict[tuple[int, int], np.ndarray] = {}
        for number, where in enumerate(ndimage.find_objects(numbered), start=1):
            inside = numbered[where] == number
            if inside.sum() >= STRETCH * picture.size and inside.all():
                marks = picture[where] == colour
                if (cut.setdefault(marks.shape, marks) != marks).any():
                    return True
        return False

    @staticmethod
    def _most(picture: np.ndarray) -> int:
        return max(SMALLEST, int(SMALL * picture.size))

    def _marks(self, picture: np.ndarray, stage: int) -> dict[int, np.ndarray]:
        """The squares of the marks of each colour. One at the side of its stretch may lie against something else as well."""
        marks = {}
        for colour, under in self.there.get(stage, {}).items():
            marks[colour] = squares = np.zeros(picture.shape, bool)
            for patch in patches(picture, (colour,)):
                if patch.size <= self._most(picture):
                    round_it = _round_it(patch, picture)
                    if 2 * round_it[under] >= round_it.total():
                        squares[patch.top:patch.top + patch.mask.shape[0], patch.left:patch.left + patch.mask.shape[1]] |= patch.mask
        return marks

    def holds(self, picture: np.ndarray, stage: int) -> bool:
        """Whether every mark is as it was. Where most of them are elsewhere it is the view that has gone on."""
        before, self.last = self.last, picture
        if before is not None:
            self._see_what_goes(before, picture)
        changed = {colour: int((picture[squares] != colour).sum()) for colour, squares in self.lay.get(stage, {}).items()
                   if squares.shape == picture.shape and (picture[squares] != colour).any()}
        if not changed or 2 * sum(changed.values()) > sum(int(squares.sum()) for squares in self.lay[stage].values()):
            return True
        if before is not None and the_view_went_on(before, picture):
            self.lay[stage] = self._marks(picture, stage)
            return True
        self.does |= changed.keys()
        for colour in changed:
            for coloured in self.there.values():
                coloured.pop(colour, None)
            for lain in self.lay.values():
                lain.pop(colour, None)
        return False

    def _see_what_goes(self, before: np.ndarray, picture: np.ndarray) -> None:
        """Marks that came or went between two pictures."""
        if before.shape != picture.shape or not (other := before != picture).any():
            return
        most, new = self._most(picture), set()
        for one in (before, picture):
            for patch in patches(one, {int(colour) for colour in np.unique(one[other])}):
                if patch.size <= most and other[patch.places].all() and len(round_it := _round_it(patch, one)) == 1:
                    new.add((patch.shape, next(iter(round_it))))
        if not new <= self.goes and not the_view_went_on(before, picture):
            self.goes |= new

    def without(self, picture: np.ndarray, stage: int) -> np.ndarray:
        """The picture with each mark in the colour it lies in."""
        marks = self._marks(picture, stage)
        if not marks:
            return picture
        out = picture.copy()
        for colour, squares in marks.items():
            out[squares] = self.there[stage][colour]
        return out
