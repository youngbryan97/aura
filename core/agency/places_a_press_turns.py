"""Places that a press turns from one look to the next, each for itself: a lamp, a tile that takes the next colour, a square a piece stands on.

What a press does to such a place is kept as it looks, whole, so one of them turned all the way round tells what any of them can show. Others of
the same size, in line with it, that look as it has looked are taken to turn too, until a press on one does nothing.

Where a press on one place also changes what shows in others that were set before, in a colour that no place takes for itself, that colour says that
they do not go together. Which places it shows in is kept, with how all of them stood.

Nothing here knows a game.
"""
from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field

import numpy as np

from core.agency.the_rules_of_a_waiting_world import Place
from core.perception.a_picture_that_waits import whole_things

__all__ = ["Box", "PlacesThatTurn", "Seen", "Thing"]

#: The largest share of a picture that one place takes up.
ONE_PLACE = 1 / 8
#: How many looks one place may have before turning it is given up as a way of learning what it can show, and how many ways of standing are kept.
LOOKS, KEPT = 12, 60
#: Stands for a square whose own colour is hidden by one that says two do not go together.
HIDDEN = -1

#: Top, left, and the first row and column past it.
Box = tuple[int, int, int, int]
#: What stands on the ground, square by square.
Thing = dict[Place, int]
#: How the places of a board stood: row, column and look of each, and those in which it showed that they do not go together.
Seen = tuple[tuple[tuple[int, int, int], ...], frozenset[tuple[int, int]]]


def box_of(squares: Thing) -> Box:
    down, across = zip(*squares, strict=True)
    return min(down), min(across), max(down) + 1, max(across) + 1


def _in(box: Box, at: Place) -> bool:
    return box[0] <= at[0] < box[2] and box[1] <= at[1] < box[3]


@dataclass
class PlacesThatTurn:
    """What presses have turned in one world. The looks, and what follows on what, are kept from stage to stage."""

    looks: list[np.ndarray] = field(default_factory=list)
    onward: dict[int, int] = field(default_factory=dict)
    #: The looks that a press leaves as they are, once a place has come to them.
    lasts: set[int] = field(default_factory=set)
    #: Whether one look has gone on to two others in one stage: then it is not the look that says what comes next.
    wavers: bool = False
    #: The looks that places had before anything was pressed.
    begins: set[int] = field(default_factory=set)
    #: The colours that say that two do not go together, and how places have stood while such a colour could show.
    against: set[int] = field(default_factory=set)
    stood: list[Seen] = field(default_factory=list)
    #: In this stage: the places that have turned, those that a press left as they were, and all presses that did something else.
    turned: set[Box] = field(default_factory=set)
    silent: set[Box] = field(default_factory=set)
    otherwise: int = 0
    #: What a press on did something and turned no place: a button for something else.
    does_else: list[Box] = field(default_factory=list)
    #: The looks that something has followed on in this stage. A round may have grown since the last.
    seen_here: set[int] = field(default_factory=set)

    def begin(self) -> None:
        self.turned.clear()
        self.silent.clear()
        self.does_else.clear()
        self.seen_here.clear()
        self.otherwise = 0

    def pressed(self, at: Place, before: np.ndarray, after: np.ndarray, counts: np.ndarray, ground: int) -> None:
        """Keep what a press did, if it is this that it did."""
        if before.shape != after.shape:
            return
        differ = (before != after) & ~counts
        box = self._place(at, before, after, differ, ground)
        if box is None:
            self.otherwise += bool(differ.any())
            return
        if not differ.any():
            if box not in self.turned:
                self.silent.add(box)
            elif (look := self.look_at(before, box)) is not None:
                self.lasts.add(look)
            return
        inside = np.zeros(differ.shape, bool)
        inside[box[0]:box[2], box[1]:box[3]] = True
        others = differ & ~inside
        if not (differ & inside).any() or (others.any() and not self._goes_against(others, before, after, box, ground)):
            self.otherwise += 1
            if not (differ & inside).any() and box not in self.does_else:
                self.does_else.append(box)
            return
        was = self._known(self._shows(before, box), None)
        now = self._known(self._shows(after, box), was)
        if box not in self.turned and box not in self.silent:
            self.begins.add(was)
        self.wavers = self.wavers or (was in self.seen_here and self.onward[was] != now)
        self.onward[was] = now
        self.lasts.discard(was)
        self.seen_here.add(was)
        self.turned.add(box)
        self.silent.discard(box)
        if self.against:
            board = self.board(after, ground)
            if (seen := (tuple((*where, look) for where, look, _box in board), frozenset(where for where, _look, one in board if self.is_against(after, one)))) not in self.stood:
                self.stood.append(seen)
                del self.stood[:-KEPT]

    def _place(self, at: Place, before: np.ndarray, after: np.ndarray, differ: np.ndarray, ground: int) -> Box | None:
        """The place a press was on: the whole thing there, or else the piece that changed about it."""
        from scipy import ndimage

        for picture in (before, after):
            for squares in whole_things(picture, ground):
                box = box_of(squares)
                if at in squares and (box[2] - box[0]) * (box[3] - box[1]) <= ONE_PLACE * before.size:
                    return box
        numbered, _many = ndimage.label(differ)
        if not (number := int(numbered[at])):
            return None
        rows, columns = np.nonzero(numbered == number)
        box = int(rows.min()), int(columns.min()), int(rows.max()) + 1, int(columns.max()) + 1
        return box if (box[2] - box[0]) * (box[3] - box[1]) <= ONE_PLACE * before.size else None

    def _goes_against(self, others: np.ndarray, before: np.ndarray, after: np.ndarray, box: Box, ground: int) -> bool:
        """Whether what changed elsewhere is that some of the other places now show, or no longer show, that they do not go together."""
        size = box[2] - box[0], box[3] - box[1]
        lies = np.zeros(others.shape, bool)
        for one in map(box_of, whole_things(after, ground)):
            if (one[2] - one[0], one[3] - one[1]) == size:
                lies[one[0]:one[2], one[1]:one[3]] = True
        if (others & ~lies).any():
            return False
        came, went = set(np.unique(after[others]).tolist()), set(np.unique(before[others]).tolist())
        of_its_own = {int(colour) for look in self.looks for colour in np.unique(look)}
        self.against |= came - of_its_own - went - {ground}
        shows = np.isin(before, list(self.against)) | np.isin(after, list(self.against))
        return bool(shows[others].all())

    def _shows(self, picture: np.ndarray, box: Box) -> np.ndarray:
        there = picture[box[0]:box[2], box[1]:box[3]].astype(np.int32)
        there[np.isin(there, list(self.against))] = HIDDEN
        return there

    def is_against(self, picture: np.ndarray, box: Box) -> bool:
        return bool(np.isin(picture[box[0]:box[2], box[1]:box[3]], list(self.against)).any())

    def _alike(self, there: np.ndarray) -> list[int]:
        return [number for number, look in enumerate(self.looks) if look.shape == there.shape and ((look == there) | (look == HIDDEN) | (there == HIDDEN)).all()]

    def _known(self, there: np.ndarray, was: int | None) -> int:
        """Which of the looks it is. One that is new is kept. ``was`` is what it went on from."""
        alike = self._alike(there)
        if (there == HIDDEN).any():
            # A bare place goes with everything: what shows that it does not has something in it.
            alike = [one for one in alike if one != was and one not in self.begins] or [one for one in alike if one != was]
            if was is not None and self.onward.get(was) in alike:
                return self.onward[was]
        if alike:
            if not (there == HIDDEN).any():
                self.looks[alike[0]] = there
            return alike[0]
        self.looks.append(there)
        return len(self.looks) - 1

    def look_at(self, picture: np.ndarray, box: Box) -> int | None:
        """Which of the looks a place has now, if it is one of them."""
        there = self._shows(picture, box)
        alike = self._alike(there)
        if (there == HIDDEN).any():
            alike = [one for one in alike if one not in self.begins] or alike
        return alike[0] if alike else None

    def round_from(self, look: int) -> list[int] | None:
        """The looks that follow on one, until one comes again or the last stays. None where that is not known."""
        found = [look]
        while (then := self.onward.get(found[-1])) is not None:
            if then in found:
                return found
            found.append(then)
        return found if found[-1] in self.lasts else None

    def how_often(self, look: int, wanted: int) -> int | None:
        """How many presses take the one look to the other."""
        often = 0
        while look != wanted:
            if (then := self.onward.get(look)) is None or often > len(self.looks):
                return None
            look, often = then, often + 1
        return often

    def sets(self, picture: np.ndarray, ground: int) -> Iterator[list[Box]]:
        """What may be all of the places that turn: those that have, with others of their size that look as one has looked and are in line with
        them, down and across, only across, or only down."""
        sizes = {(box[2] - box[0], box[3] - box[1]) for box in self.turned} or {look.shape for look in self.looks}
        known = {box: look for squares in whole_things(picture, ground) if ((box := box_of(squares))[2] - box[0], box[3] - box[1]) in sizes and box not in self.silent
                 and (look := self.look_at(picture, box)) is not None}
        known |= {box: look for box in self.turned if (look := self.look_at(picture, box)) is not None}
        first = [box for box in known if box in self.turned] or [box for box, look in known.items() if look in self.begins]
        given: set[frozenset[Box]] = set()
        for ways in ((0, 1), (0,), (1,)):
            found, new = set(first), list(first)
            while new:
                one = new.pop()
                for box in known:
                    if box not in found and any(box[way] == one[way] and box[way + 2] == one[way + 2] for way in ways):
                        found.add(box)
                        new.append(box)
            if len(found) > 1 and frozenset(found) not in given:
                given.add(frozenset(found))
                yield sorted(found)

    def board(self, picture: np.ndarray, ground: int) -> list[tuple[tuple[int, int], int, Box]]:
        """Every place of the board that has turned ones in it, those that never change too: the row and column of it, its look, and its box."""
        if not self.turned:
            return []
        some = next(iter(self.turned))
        tall, wide = some[2] - some[0], some[3] - some[1]
        there = {box for squares in whole_things(picture, ground) if ((box := box_of(squares))[2] - box[0], box[3] - box[1]) == (tall, wide)} | {
            box for box in self.turned if (box[2] - box[0], box[3] - box[1]) == (tall, wide)}
        found, new = {some}, [some]
        while new:
            one = new.pop()
            for box in there - found:
                if max(box[0] - one[2], one[0] - box[2]) < tall and max(box[1] - one[3], one[1] - box[3]) < wide:
                    found.add(box)
                    new.append(box)
        rows, columns = _steps({box[0] for box in found}, tall), _steps({box[1] for box in found}, wide)
        return [((rows[box[0]], columns[box[1]]), self._known(self._shows(picture, box), None), box) for box in sorted(found)]


def _steps(at: set[int], size: int) -> dict[int, int]:
    """Which row or column each lies in, the first being 0, by the smallest step from one to the next."""
    lie = sorted(at)
    step = min((two - one for one, two in zip(lie, lie[1:], strict=False) if two - one >= size), default=size)
    return {one: round((one - lie[0]) / step) for one in lie}
