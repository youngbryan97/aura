"""A row of marks of which one goes at every step of hers, whatever she steps onto: fuel, breath, the time that is left.

One mark after another going out may also be what she has got done so far, or a row of doors. What tells them apart is a step onto bare ground, off bare
ground: such a step does nothing in the place, so what goes at one step after another of that kind goes by her steps alone. Known once, it stays known
when the row is filled again.

Nothing here knows a game.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

__all__ = ["Strip", "WhatCountsHerSteps"]

#: First and last row, first and last column.
Strip = tuple[int, int, int, int]
#: At how many bare steps a mark has to go, each in its turn along the one line.
STEPS = 3


@dataclass
class WhatCountsHerSteps:
    """By what colour goes to what: the marks that went at bare steps of hers, in order, and those ways known to count."""

    went: dict[tuple[int, int], list[Strip]] = field(default_factory=lambda: defaultdict(list))
    ways: set[tuple[int, int]] = field(default_factory=set)

    def begin(self) -> None:
        self.went.clear()

    def at_a_bare_step(self, strips: dict[tuple[int, int], Strip], after: np.ndarray) -> np.ndarray:
        """The squares that turn out only to count, by the marks that went at one more step."""
        counts = np.zeros(after.shape, bool)
        for way, strip in strips.items():
            marks = self.went[way]
            marks.append(strip)
            del marks[:-STEPS]
            for across in (0, 1):
                if len(marks) == STEPS and (room := _one_after_another(marks, across)):
                    self.ways.add(way)
                    _the_whole_row(counts if across == 0 else counts.T, after if across == 0 else after.T, way, strip if across == 0 else (*strip[2:], *strip[:2]), room)
                    break
        return counts

    def is_the_row(self, was: int, now: int) -> bool:
        """Whether what went from the one colour to the other is such a row, filled again or going on after it was."""
        return (now, was) in self.ways or (was, now) in self.ways


def _one_after_another(marks: list[Strip], across: int) -> int:
    """How far apart marks of one size lie that went one after the other, all the one way along the same rows (0) or columns (1). A mark may have
    gone in between, at a step that was not bare."""
    if len({one[2 * across:2 * across + 2] for one in marks}) > 1 or len({one[3 - 2 * across] - one[2 - 2 * across] for one in marks}) > 1:
        return 0
    along = np.diff([one[2 - 2 * across] for one in marks])
    if not (np.all(along > 0) or np.all(along < 0)):
        return 0
    return int(np.gcd.reduce(np.abs(along)))


def _the_whole_row(counts: np.ndarray, after: np.ndarray, way: tuple[int, int], strip: Strip, room: int) -> None:
    """Every mark of the row, gone or still there, on both sides of the last that went."""
    top, low, left, right = strip
    for step in (room, -room):
        at = left
        while at >= 0 and at + right - left < after.shape[1]:
            mark = after[top:low + 1, at:at + right - left + 1]
            if not (np.all(mark == way[0]) or np.all(mark == way[1])):
                break
            counts[top:low + 1, at:at + right - left + 1] = True
            at += step
