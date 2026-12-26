"""Where several presses are to come one after another, which one is likely to come next.

Of all that could be pressed, the next is likelier to lie near the last one that led on than far from it. And what is drawn on the
last one may say where the next lies: an arrow does, and so does a tile with a gap at one side. Nobody tells her which marks mean
that. Wherever one press led on after another she keeps how the first looked and which way the second lay from it, and a mark that
is turned points as far round as it is turned.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Hashable
from dataclasses import dataclass, field

import numpy as np

from core.agency.places_a_press_turns import box_of
from core.perception.a_picture_that_waits import whole_things

__all__ = ["ComesNext"]

Place = tuple[int, int]
Look = frozenset[tuple[int, int, int]]
QUARTERS = 4
#: A place is where a mark points if it is no further from there than this part of the way.
NEARLY = 4


def _turned(look: Look, tall: int) -> Look:
    """The same a quarter round."""
    return frozenset((across, tall - 1 - down, colour) for down, across, colour in look)


@dataclass
class ComesNext:
    """What has followed on what, and what led to where she is."""

    #: By how one looked before it was pressed, which way from its middle the next lay that led on.
    follows: dict[Look, Counter[Place]] = field(default_factory=lambda: defaultdict(Counter))
    #: How often what one pointed at has led on (True), and how often to nothing new (False).
    held: dict[Look, Counter[bool]] = field(default_factory=lambda: defaultdict(Counter))
    #: The same of presses that nothing pointed at. Where most of those lead on as well, that a mark did says nothing.
    others: Counter[bool] = field(default_factory=Counter)
    #: Where that has been seen in this stage.
    asked: set[Hashable] = field(default_factory=set)
    #: By how things stand: the middle of what was pressed last on the way there, its box and how it looked.
    led_here: dict[Hashable, tuple[Place, tuple[int, int, int, int], Look]] = field(default_factory=dict)

    def begin(self) -> None:
        self.led_here.clear()
        self.asked.clear()

    def pressed(self, was: Hashable, now: Hashable, at: Place, before: np.ndarray, ground: int, new: bool, first: bool) -> None:
        """Told of a press, whether it has led to where she had not been in this stage, and whether it is the first of its kind from there."""
        if first and self._points_there(was, at):
            self.held[self.led_here[was][2]][new] += was not in self.asked
            self.asked.add(was)
        elif first:
            self.others[new] += 1
        if new:
            self._led_on(was, now, at, before, ground)

    def _led_on(self, was: Hashable, now: Hashable, at: Place, before: np.ndarray, ground: int) -> None:
        thing = next((squares for squares in whole_things(before, ground) if at in squares), None)
        if thing is None:
            return
        box = box_of(thing)
        middle = (box[0] + box[2]) // 2, (box[1] + box[3]) // 2
        if was in self.led_here:
            last, there, look = self.led_here[was]
            (down, across), tall, wide = (middle[0] - last[0], middle[1] - last[1]), there[2] - there[0], there[3] - there[1]
            for _quarter in range(QUARTERS if box != there else 0):
                self.follows[look][down, across] += 1
                look, down, across, tall, wide = _turned(look, tall), across, -down, wide, tall
        self.led_here[now] = middle, box, frozenset((down - box[0], across - box[1], colour) for (down, across), colour in thing.items())

    def how_far_off(self, state: Hashable, at: Place | None) -> float:
        """How far a place is from where the next is likely to be: 0 where nothing speaks for one place before another."""
        if at is None or state not in self.led_here:
            return 0.0
        middle, box, look = self.led_here[state]
        if box[0] <= at[0] < box[2] and box[1] <= at[1] < box[3]:
            return float("inf")
        by = self._points(look) or (0, 0)
        return abs(at[0] - middle[0] - by[0]) + abs(at[1] - middle[1] - by[1])

    def _points(self, look: Look) -> Place | None:
        """Which way from the middle of what looks so the next lies, where that is always one way."""
        ways = self.follows.get(look, Counter()).most_common(2)
        if not ways or (len(ways) > 1 and ways[0][1] == ways[1][1]) or (look in self.held and self.held[look][False] > self.held[look][True]):
            return None
        return ways[0][0]

    @property
    def marks_point(self) -> bool:
        """Whether marks have been seen here to point at what led on, oftener than at what did not."""
        return self.others[False] > self.others[True] and sum(one[True] - one[False] for one in self.held.values()) > 0

    def is_pointed_at(self, state: Hashable, at: Place) -> bool:
        """Whether what was pressed last on the way there points at the place, where most of what is pressed leads nowhere."""
        return self.others[False] > self.others[True] and self._points_there(state, at)

    def _points_there(self, state: Hashable, at: Place) -> bool:
        if state not in self.led_here or (by := self._points(self.led_here[state][2])) is None:
            return False
        middle = self.led_here[state][0]
        return NEARLY * max(abs(at[0] - middle[0] - by[0]), abs(at[1] - middle[1] - by[1])) <= max(map(abs, by))
