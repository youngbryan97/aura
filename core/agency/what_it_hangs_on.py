"""Which of several things carry a body, told from where they all stand.

A body borne by several feet lies in the middle of them, and goes at each step of a foot by its share: the half with two, a quarter with
four. Before anything has gone, the places alone may tell. If the feet can be parted among the bodies in a way that leaves none over
and has each body in the middle of its own, that is what carries what.

Nothing here knows a game.
"""
from __future__ import annotations

import numpy as np

__all__ = ["carried_by"]

Spot = tuple[float, float]

#: More feet than these are not gone through: the ways to part them double with each.
MOST_FEET = 14
#: How far a body may lie from the middle of its feet, down and across, since all is drawn on whole squares.
OFF = 1.0


def carried_by(bodies: list[Spot], feet: list[Spot]) -> list[frozenset[int]] | None:
    """For each body the feet that it lies in the middle of, every foot being one body's, or None where that cannot be. Of several
    such ways it is the one that has them in the middle most nearly."""
    if not bodies or not 2 * len(bodies) <= len(feet) <= MOST_FEET:
        return None
    sets = np.arange(1, 1 << len(feet))
    holds = (sets[:, None] >> np.arange(len(feet))) & 1
    many = holds.sum(axis=1)
    middles = holds @ np.array(feet, float) / many[:, None]
    fits: list[list[tuple[float, int]]] = []
    for body in bodies:
        off = np.abs(middles - np.array(body)).max(axis=1)
        fits.append([(float(off[one]), int(sets[one])) for one in np.nonzero((many > 1) & (off <= OFF))[0]])
    best: tuple[float, list[int]] | None = None

    def part(number: int, left: int, far: float, taken: list[int]) -> None:
        nonlocal best
        if best is not None and far >= best[0]:
            return
        if number == len(bodies):
            if not left:
                best = far, taken
            return
        for off, one in fits[number]:
            if one & left == one:
                part(number + 1, left & ~one, far + off, [*taken, one])

    part(0, (1 << len(feet)) - 1, 0.0, [])
    return None if best is None else [frozenset(foot for foot in range(len(feet)) if one >> foot & 1) for one in best[1]]
