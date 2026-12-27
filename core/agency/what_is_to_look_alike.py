"""One part of a picture that is to look like another, where a press changes a figure of several colours, or puts one down.

What a press made of what was there is kept as it looks, whole: the small piece of the picture that changed, before and after. Where
those looks lie in the part that shows how it is to be, and where they lie in the part that answers, tells which places are to be
pressed, and how often. A figure is drawn the same way round though the part is shown turned over, and need not lie quite as far
from the side, so places are matched by where their middles come to and not square by square.

Nothing here knows a game.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from core.agency.the_rules_of_a_waiting_world import Place
from core.perception.a_picture_that_waits import ground_colour

__all__ = ["ByTheirLooks"]

#: The largest share of a picture that one press changes where it is one piece that it changes.
ONE_PIECE = 1 / 16
#: How much of what a part shows has to be of looks that presses bring.
KNOWN = 0.9

Box = tuple[int, int, int, int]
Look = tuple[int, int, bytes]
#: Where the middle of a piece comes to when its part, so tall and so wide, is turned.
Turned = Callable[[float, float, int, int], tuple[float, float]]
#: In the order of ``TURNS`` in core/agency/what_is_to_be_copied.py.
MIDDLES: tuple[Turned, ...] = (
    lambda down, across, _tall, _wide: (down, across), lambda down, across, _tall, wide: (down, wide - 1 - across),
    lambda down, across, tall, _wide: (tall - 1 - down, across), lambda down, across, tall, wide: (tall - 1 - down, wide - 1 - across),
    lambda down, across, _tall, wide: (wide - 1 - across, down), lambda down, across, tall, _wide: (across, tall - 1 - down),
    lambda down, across, _tall, _wide: (across, down), lambda down, across, tall, wide: (wide - 1 - across, tall - 1 - down))
#: So many of them leave a part as high and as wide as it was, whatever that is.
AS_WIDE = 4


def _look(picture: np.ndarray) -> Look:
    return picture.shape[0], picture.shape[1], picture.astype(np.int32).tobytes()


def _drawn(look: Look) -> np.ndarray:
    drawn: np.ndarray = np.frombuffer(look[2], np.int32).reshape(look[:2])
    return drawn


@dataclass
class ByTheirLooks:
    """What presses have made of what in one world, look by look."""

    onward: dict[Look, Look] = field(default_factory=dict)
    #: What a press brought and another left as it was: that goes on to nothing.
    stays: set[Look] = field(default_factory=set)
    #: How many presses changed one piece where they were, the same way each time, and how many did anything else.
    one_piece: int = 0
    otherwise: int = 0
    #: Where presses have answered in this stage.
    answered: list[Place] = field(default_factory=list)

    def begin(self) -> None:
        self.answered.clear()

    def pressed(self, at: Place, before: np.ndarray, after: np.ndarray, differ: np.ndarray) -> None:
        rows, columns = np.nonzero(differ)
        top, left, low, right = int(rows.min()), int(columns.min()), int(rows.max()) + 1, int(columns.max()) + 1
        was, now = _look(before[top:low, left:right]), _look(after[top:low, left:right])
        there = top <= at[0] < low and left <= at[1] < right
        if not there or (low - top) * (right - left) > ONE_PIECE * before.size or self.onward.get(was, now) != now:
            self.otherwise += 1
            return
        self.one_piece += 1
        self.onward[was] = now
        self.answered.append(at)

    def stayed(self, at: Place, picture: np.ndarray) -> None:
        """A press there has changed nothing."""
        for look in {*self.onward.values()} - self.onward.keys() - self.stays:
            tall, wide = look[:2]
            if any((picture[down:down + tall, across:across + wide].shape == look[:2] and (picture[down:down + tall, across:across + wide] == _drawn(look)).all())
                   for down in range(max(at[0] - tall + 1, 0), at[0] + 1) for across in range(max(at[1] - wide + 1, 0), at[1] + 1)):
                self.stays.add(look)

    @property
    def holds(self) -> bool:
        return self.one_piece > self.otherwise

    def presses(self, picture: np.ndarray, shown: Box, own: Box, turn: int) -> list[Place] | None:
        """Where to press for the one part to look as the other does, each place as often as it takes. None where that is not known."""
        theirs, mine = (picture[box[0]:box[2], box[1]:box[3]] for box in (shown, own))
        if turn >= AS_WIDE and theirs.shape[::-1] != mine.shape:
            return None
        ground = ground_colour(mine)
        looks: set[Look | None] = {*self.onward, *self.onward.values()}
        bare = next((look for look in looks if look is not None and (_drawn(look) == ground).all()), None)
        there, covered = self._lie(theirs, looks - {bare})
        if ((theirs != ground) & ~covered).sum() > (1 - KNOWN) * max((theirs != ground).sum(), 1):
            return None
        here, _covered = self._lie(mine, looks - {bare})
        left = dict(here)
        wanted: list[tuple[tuple[float, float], Look | None, Look | None]] = []
        for (down, across), look in there.items():
            to = MIDDLES[turn](down, across, *theirs.shape)
            near = [at for at in left if abs(at[0] - to[0]) < look[0] / 2 and abs(at[1] - to[1]) < look[1] / 2]
            at = min(near, key=lambda one: abs(one[0] - to[0]) + abs(one[1] - to[1])) if near else to
            wanted.append((at, left.pop(at, bare), look))
        wanted += [(at, look, bare) for at, look in left.items()]
        presses: list[Place] = []
        for at, is_now, to_be in wanted:
            if (often := self._how_often(is_now, to_be)) is None:
                return None
            presses += [(own[0] + round(at[0]), own[1] + round(at[1]))] * often
        return presses

    def _how_often(self, look: Look | None, wanted: Look | None) -> int | None:
        """How many presses take the one look to the other. What the last known goes on to is taken for the first of the round."""
        first = next((one for one in self.onward if one not in self.onward.values()), None)
        often = 0
        while look != wanted:
            look = None if look is None else self.onward.get(look, None if look in self.stays else first)
            often += 1
            if look is None or often > len(self.onward) + 1:
                return None
        return often

    @staticmethod
    def _lie(part: np.ndarray, looks: set[Look | None]) -> tuple[dict[tuple[float, float], Look], np.ndarray]:
        """Where each of the looks lies in a part, by the middles, and the squares they cover. The larger of two goes first."""
        found: dict[tuple[float, float], Look] = {}
        covered: np.ndarray = np.zeros(part.shape, bool)
        for look in sorted((look for look in looks if look is not None), key=lambda look: (-look[0] * look[1], look[2])):
            tall, wide = look[:2]
            if tall > part.shape[0] or wide > part.shape[1]:
                continue
            windows = np.lib.stride_tricks.sliding_window_view(part, (tall, wide))
            for down, across in np.argwhere((windows == _drawn(look)).all(axis=(2, 3))).tolist():
                here = np.s_[down:down + tall, across:across + wide]
                if not covered[here].any():
                    covered[here] = True
                    found[down + (tall - 1) / 2, across + (wide - 1) / 2] = look
        return found, covered
