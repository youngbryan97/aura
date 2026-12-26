"""A key that changes what she is on, as a press there would.

Where a frame of hers goes from piece to piece and a key gives the piece within it another look, or where she stands on a piece and a
key gives what shows round her another, the key is a press on that piece. All she knows of presses is then hers to use: how they turn
pieces from one look to the next, and how one part of a picture is made like another. To see it so, the picture is taken without her:
where she covers it, it is as it is within her or round her.

Nothing here knows a game.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence

import numpy as np

from core.agency.the_rules_of_a_waiting_world import Place, Shape

__all__ = ["in_the_middle", "nearest_first", "what_she_is_on", "without_her"]


def what_she_is_on(hers: Shape, at: Place, picture: np.ndarray) -> list[Place]:
    """The squares by which it is seen what she is on: those her thing goes round, or, where it goes round none, those round it."""
    from scipy import ndimage

    own = {(down - at[0] + 1, across - at[1] + 1) for down, across in hers.squares(at)}
    mask: np.ndarray = np.zeros((hers.tall + 2, hers.wide + 2), bool)
    for place in own:
        mask[place] = True
    shown = ndimage.binary_fill_holes(mask) & ~mask
    if not shown.any():
        shown = ndimage.binary_dilation(mask, np.ones((3, 3), bool)) & ~mask
    places = [(int(down) + at[0] - 1, int(across) + at[1] - 1) for down, across in zip(*np.nonzero(shown), strict=True)]
    return [place for place in places if 0 <= place[0] < picture.shape[0] and 0 <= place[1] < picture.shape[1]]


def without_her(hers: Shape, at: Place, picture: np.ndarray) -> tuple[np.ndarray, int] | None:
    """The picture as it would be without her, and the colour of what she is on. None where that is of more than one."""
    colours = {int(picture[place]) for place in what_she_is_on(hers, at, picture)}
    if len(colours) != 1:
        return None
    under, seen = colours.pop(), picture.copy()
    for place in hers.squares(at):
        if 0 <= place[0] < seen.shape[0] and 0 <= place[1] < seen.shape[1]:
            seen[place] = under
    return seen, under


def in_the_middle(hers: Shape, at: Place) -> Place:
    """The square she is on, as a press would be put there."""
    return at[0] + hers.tall // 2, at[1] + hers.wide // 2


def nearest_first(places: Iterable[Place], start: Place, on: Callable[[Place], Place]) -> Sequence[tuple[Place, int]]:
    """Each piece to be pressed once, with how often, the nearest to where she is each time coming next. ``on`` tells the piece a
    square is of."""
    often: dict[Place, int] = {}
    for place in places:
        often[on(place)] = often.get(on(place), 0) + 1
    way: list[tuple[Place, int]] = []
    while often:
        piece = min(often, key=lambda one: abs(one[0] - start[0]) + abs(one[1] - start[1]))
        way.append((piece, often.pop(piece)))
        start = piece
    return way
