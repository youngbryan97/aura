"""What a press has taken hold of, what a press on something else then does to it, and where it is put.

A press on a thing may only set a sign on it: it is in her hand now, and what is pressed next says what becomes of it. It may go
there, it may come to look otherwise, or nothing may come of it. Each of the three is kept, by how the thing in hand looked and what
was pressed. A thing that would go somewhere if it looked otherwise is brought first to what makes it look so, by the fewest
presses, and where nothing known makes it look so, what has not been tried with it is tried.

Nothing here knows a game.
"""
from __future__ import annotations

from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np

from core.agency.the_rules_of_a_waiting_world import Place
from core.perception.a_picture_that_waits import Patch, patches

__all__ = ["InHand"]

Cut = tuple[int, int, bytes]
HALF = 0.5
#: What is pressed with one in hand is about as large as that, and not the ground of the place.
AS_LARGE = 4


class Look(NamedTuple):
    """How a piece looks: its colour, its cut, and the one colour round it."""

    colour: int
    cut: Cut
    round_it: int | None


def _round(picture: np.ndarray, piece: Patch) -> int | None:
    """The one colour that shows beside it on every side, if it is one."""
    from scipy import ndimage

    wide = np.pad(piece.mask, 1)
    ring = ndimage.binary_dilation(wide, np.ones((3, 3), bool)) & ~wide
    down, across = np.nonzero(ring)
    down, across = down + piece.top - 1, across + piece.left - 1
    within = (down >= 0) & (across >= 0) & (down < picture.shape[0]) & (across < picture.shape[1])
    colours = np.unique(picture[down[within], across[within]])
    return int(colours[0]) if len(colours) == 1 else None


def _look(picture: np.ndarray, piece: Patch) -> Look:
    return Look(piece.colour, piece.shape, _round(picture, piece))


@dataclass
class InHand:
    """What she has in hand, and what she knows of what comes of having it."""

    held: Patch | None = None
    #: The squares of the sign on it: how they were and how they are.
    sign: dict[Place, tuple[int, int]] = field(default_factory=dict)
    #: Whether a sign has gone from one thing to another, or off the thing it was on: then it says what is in hand.
    known: bool = False
    #: The cut and the surroundings of what has been taken hold of, and what a press on, with nothing in hand, came to nothing.
    takes: set[tuple[Cut, int | None]] = field(default_factory=set)
    dull: set[Look] = field(default_factory=set)
    #: By the colour of the one in hand and the look of what was pressed: the colour it came to have, that it stayed, or that it went there.
    became: dict[tuple[int, Look], int] = field(default_factory=dict)
    stayed: set[tuple[int, Look]] = field(default_factory=set)
    went: set[tuple[int, Look]] = field(default_factory=set)
    #: What was only let go of by such a press in this stage: it stayed where it lay, and as it was.
    let_go: set[tuple[int, Look]] = field(default_factory=set)

    def begin(self) -> None:
        self.held, self.sign = None, {}

    def _shows(self, picture: np.ndarray, now: bool) -> bool:
        return all(int(picture[place]) == (after if now else before) for place, (before, after) in self.sign.items())

    @staticmethod
    def _at(picture: np.ndarray, at: Place) -> Patch:
        return next(one for one in patches(picture, [int(picture[at])]) if at in set(zip(*map(np.ndarray.tolist, one.places), strict=True)))

    def ended(self, at: Place | None, before: np.ndarray) -> None:
        """A stage has ended by this press. With one in hand that is where it goes."""
        if at is not None and self.held is not None and self.known and not self._is_on_it(at):
            self.went.add((self.held.colour, _look(before, self._at(before, at))))
        self.let_go.clear()
        self.begin()

    def _is_on_it(self, at: Place) -> bool:
        if self.held is None:
            return False
        top, left, low, right = self.held.box
        return top <= at[0] < low and left <= at[1] < right

    def _sign_on(self, piece: Patch, before: np.ndarray, after: np.ndarray, changed: np.ndarray) -> dict[Place, tuple[int, int]]:
        """What the press drew on the piece, where that is less than half of it."""
        top, left, low, right = piece.box
        box = np.zeros(changed.shape, bool)
        box[top:low, left:right] = True
        drawn = np.argwhere(changed & box)
        if not 0 < len(drawn) < HALF * piece.size:
            return {}
        return {(down, across): (int(before[down, across]), int(after[down, across])) for down, across in drawn.tolist()}

    def pressed(self, at: Place, before: np.ndarray, after: np.ndarray, counts: np.ndarray, ground: int) -> None:
        """What came of a press."""
        if before.shape != after.shape or counts.shape != before.shape:
            self.begin()
            return
        changed = (before != after) & ~counts
        piece = self._at(before, at)
        if self.held is not None and self._is_on_it(at):
            if self._shows(after, now=False):
                self.known = True
                self.begin()
            return
        drawn = {} if piece.colour == ground else self._sign_on(piece, before, after, changed)
        if self.held is None:
            alone = int(changed.sum()) == len(drawn)
            if drawn and alone:
                self._take(piece, drawn, before)
            elif not changed.any():
                self.dull.add(_look(before, piece))
            return
        off = self._shows(after, now=False)
        if drawn and off:
            self.known = True
            self._take(piece, drawn, before)
            return
        self._came_of_it(piece, before, after, ground, off)

    def _take(self, piece: Patch, drawn: dict[Place, tuple[int, int]], before: np.ndarray) -> None:
        self.held, self.sign = piece, drawn
        self.takes.add((piece.shape, _round(before, piece)))

    def _came_of_it(self, piece: Patch, before: np.ndarray, after: np.ndarray, ground: int, off: bool) -> None:
        held = self.held
        if held is None:
            return
        plain = [int(after[place]) for place in zip(*map(np.ndarray.tolist, held.places), strict=True) if place not in self.sign]
        colours, many = np.unique(plain, return_counts=True)
        now, look = int(colours[many.argmax()]), _look(before, piece)
        if now == held.colour:
            (self.let_go if off else self.stayed).add((held.colour, look))
        elif now == ground:
            self.went.add((held.colour, look))
        else:
            self.became[held.colour, look] = now
        if now != held.colour or off or not self._shows(after, now=True):
            self.begin()

    # What is to be pressed.

    def _wants(self, look: Look) -> set[int] | None:
        """The colours that go to what looks so, if any do: its own, or that round it, where that holds of all that went."""
        if (look.cut, look.round_it is None) not in {(onto.cut, onto.round_it is None) for _colour, onto in self.went}:
            return None
        for of in ("colour", "round_it"):
            if all(getattr(onto, of) == colour for colour, onto in self.went):
                its: int | None = getattr(look, of)
                return {its} if its is not None and (its, look) not in self.stayed else None
        return {colour for colour, onto in self.went if onto == look} or None

    def _comes_to(self, colour: int, look: Look) -> tuple[int, bool] | None:
        """The colour that one of this colour comes to have by it, and whether that has been seen."""
        if (colour, look) in self.became:
            return self.became[colour, look], True
        if (colour, look) in self.stayed:
            return colour, True
        if self.became and all(now == onto.colour for (_was, onto), now in self.became.items()):
            return look.colour, False
        came = {now for (_was, onto), now in self.became.items() if onto == look}
        return (came.pop(), False) if len(came) == 1 else None

    def _ways(self, colour: int, changers: list[tuple[Patch, Look]], only_seen: bool) -> Iterator[tuple[int, list[Patch]]]:
        """Every colour it can come to have, the nearest first, and what is to be pressed for it."""
        ahead: deque[tuple[int, list[Patch]]] = deque([(colour, [])])
        met = {colour}
        while ahead:
            now, way = ahead.popleft()
            yield now, way
            for piece, look in changers:
                if (to := self._comes_to(now, look)) is not None and to[0] not in met and (to[1] or not only_seen):
                    met.add(to[0])
                    ahead.append((to[0], [*way, piece]))

    def next(self, picture: np.ndarray, ground: int, counts: np.ndarray) -> tuple[list[Place], str] | None:
        """What to press now, one after another, and why."""
        if not self.known or not (self.went or self.became):
            return None
        there = [(one, _look(picture, one)) for one in patches(picture) if not counts[one.middle] and one.size < HALF * picture.size]
        own = None if self.held is None else self.held.box
        there = [(one, look) for one, look in there if own is None or not (own[0] <= one.middle[0] < own[2] and own[1] <= one.middle[1] < own[3])]
        # What is in hand looks for the while as it does with the sign on it.
        pieces = [(one, one.colour) for one, look in there if (look.cut, look.round_it) in self.takes and look not in self.dull and one.colour != ground]
        pieces = pieces if self.held is None else [(self.held, self.held.colour), *pieces]
        made = {(onto.cut, onto.round_it) for _colour, onto in self.became}
        changers = [(one, look) for one, look in there if (look.cut, look.round_it) in made]
        places = [(one, look, want) for one, look in there if (want := self._wants(look))]
        # One that looks as it is to look, and lies there, is home.
        found = [(len(way) + 1, one is not self.held, one, [*way, place], "one in hand, and where it goes") for one, colour in pieces for now, way in self._ways(colour, changers, False)
                 for place, look, want in places if now in want and (now, look) not in self.let_go]
        if not found:
            found = [(len(way) + 1, one is not self.held, one, [*way, piece], "one in hand, and what has not been tried with it") for one, colour in pieces
                     for now, way in self._ways(colour, changers, True) for piece, look in changers if (now, look) not in self.became and (now, look) not in self.stayed]
        if not found:
            return None
        _far, other, one, way, why = min(found, key=lambda each: each[:2])
        # After each change the sign may be gone: what comes next is looked at again then.
        return [*([one.middle] if other else []), way[0].middle], why
