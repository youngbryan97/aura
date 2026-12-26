"""How a picture on squares is taken apart before anything in it is known: what lies within its frame, what its ground is, and how one thing
is laid out in many squares of its colours.

Nothing here knows a game.
"""
from __future__ import annotations

from collections import Counter

import numpy as np

from core.agency.the_rules_of_a_waiting_world import EDGE, Place, Shape
from core.perception.a_picture_that_waits import (
    ground_colour,
    ground_of_the_place,
)
from core.perception.what_has_been_seen import UNSEEN

__all__ = ["laid_out_in"]

#: So many places of a net the largest square is wide and high whose middle is pressed first.
NET = 8


def _how_fine(down: int, across: int) -> tuple[int, int, int]:
    """In which turn a place of a net is pressed: first the middles of large squares, then those of squares half as large, and so on. What
    is as large as a cell is then come upon long before all of its squares have been pressed."""
    large = NET
    while large > 1 and not down % large == across % large == large // 2:
        large //= 2
    return -large, down, across


def laid_out_in(squares: dict[Place, int], kind: Shape) -> list[dict[Place, int]]:
    """A thing that is nothing but several of a kind side by side, parted into them, or nothing."""
    left, found = dict(squares), []
    (down, across), _colour = min(kind.drawn)
    while left:
        first = min(left)
        own = kind.squares((first[0] - down, first[1] - across))
        if any(left.get(place) != colour for place, colour in own.items()):
            return []
        found.append(own)
        for place in own:
            del left[place]
    return found


def _inside_the_frame(picture: np.ndarray) -> int:
    """How many squares the place itself has, where a colour that is nowhere in it lies all round it."""
    from scipy import ndimage

    edge = np.concatenate([picture[0], picture[-1], picture[1:-1, 0], picture[1:-1, -1]])
    if (edge != edge[0]).any():
        return int(picture.size)
    numbered, many = ndimage.label(picture != edge[0])
    if not many:
        return int(picture.size)
    rows, columns = ndimage.find_objects(numbered)[int(np.argmax(np.bincount(numbered.ravel())[1:]))]
    place = picture[rows, columns]
    return int(picture.size if (place == edge[0]).any() else place.size)


def _ground_of(picture: np.ndarray) -> int:
    seen = picture != UNSEEN
    return ground_of_the_place(np.where(seen, picture, ground_colour(picture[seen])))


def _of_other_colours(squares: dict[Place, int], shape: tuple[int, ...]) -> np.ndarray:
    """What is not of the colour that most of it is."""
    most, rest = Counter(squares.values()).most_common(1)[0][0], np.full(shape, EDGE)
    for place, colour in squares.items():
        if colour != most:
            rest[place] = colour
    return rest


def _but_for_the_wall(squares: dict[Place, int], shape: tuple[int, ...]) -> np.ndarray:
    """What stands against a wall, without the wall: the colour that most of it all is, but for what of that lies shut in by the
    rest, which is a part of what shuts it in."""
    from scipy import ndimage

    most = Counter(squares.values()).most_common(1)[0][0]
    rest = np.full(shape, EDGE)
    wall: np.ndarray = np.zeros(shape, bool)
    for place, colour in squares.items():
        if colour == most:
            wall[place] = True
        else:
            rest[place] = colour
    numbered, many = ndimage.label(wall)
    for piece, where in enumerate(ndimage.find_objects(numbered, many), 1):
        round_it = tuple(slice(max(side.start - 1, 0), side.stop + 1) for side in where)
        own = numbered[round_it] == piece
        beside = ndimage.binary_dilation(own) & ~own
        if all(side.start > 0 and side.stop < size for side, size in zip(where, shape, strict=True)) and (rest[round_it][beside] != EDGE).all():
            rest[round_it][own] = most
    return rest
