"""What runs from one thing on over the floor until something stops it: a light, a stream, a line of fire.

A thing set down in it stops it there, and beyond that thing there is bare floor. Which part of it goes is told by what it runs from: the
part that no longer hangs together with that. One such cut that she has seen tells her what every other one would open to her.

Nothing here knows a game.
"""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

import numpy as np

from core.agency.the_rules_of_a_waiting_world import Place, Shape

__all__ = ["CutOff"]

Thing = tuple[Shape, Place]


def _beside(part: np.ndarray) -> np.ndarray:
    """The squares that lie right against a part, up, down and to the sides."""
    out: np.ndarray = np.zeros_like(part)
    out[1:] |= part[:-1]
    out[:-1] |= part[1:]
    out[:, 1:] |= part[:, :-1]
    out[:, :-1] |= part[:, 1:]
    out &= ~part
    return out


def _covered(picture: np.ndarray, squares: Iterable[Place]) -> np.ndarray:
    there: np.ndarray = np.zeros(picture.shape, bool)
    for down, across in squares:
        if 0 <= down < there.shape[0] and 0 <= across < there.shape[1]:
            there[down, across] = True
    return there


@dataclass
class CutOff:
    """What she knows of what runs over the floor in one world."""

    #: What each such colour runs from, as far as has been seen.
    runs_from: dict[int, frozenset[Shape]] = field(default_factory=dict)

    def saw(self, before: np.ndarray, after: np.ndarray, laid: Iterable[Thing], things: list[Thing]) -> None:
        """Something has come to lie where it did not. ``things`` is what stands there now. What it cut off hung together with the place
        where it lies: a gate that goes from somewhere else as a plate is laid on was swung, and runs from nothing."""
        from scipy import ndimage

        squares = {place for kind, at in laid for place in kind.squares(at)}
        over = _covered(before, squares)
        for colour in np.unique(before[over]).tolist():
            was, now = before == colour, after == colour
            gone = was & ~now & ~over
            if not gone.any() or not now.any() or (now & ~was).any():
                continue
            parts, _many = ndimage.label(was)
            if not np.isin(parts[gone], np.unique(parts[was & over])).all():
                continue
            from_there = frozenset(kind for kind, at in things if squares.isdisjoint(kind.squares(at)) and (_beside(now) & _covered(after, kind.squares(at))).any()
                                   and not (_beside(gone) & _covered(after, kind.squares(at))).any())
            if from_there:
                self.runs_from[colour] = self.runs_from.get(colour, from_there) & from_there or from_there

    def without(self, picture: np.ndarray, ground: int, colour: int, laid: Thing, things: list[Thing]) -> np.ndarray:
        """The floor as it would be with that thing laid there: what no longer hangs together with what it runs from is gone."""
        from scipy import ndimage

        then = picture.copy()
        parts, many = ndimage.label((picture == colour) & ~_covered(picture, laid[0].squares(laid[1])))
        sources = np.zeros(picture.shape, bool)
        for kind, at in things:
            if kind in self.runs_from.get(colour, ()):
                sources |= _covered(picture, kind.squares(at))
        fed = set(np.unique(parts[_beside(sources)]).tolist())
        for part in range(1, many + 1):
            if part not in fed:
                then[parts == part] = ground
        return then
