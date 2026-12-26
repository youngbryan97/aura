"""Places a thing fits: a hollow cut like it, or an outline drawn as large as it in its own colour.

A piece and the hole it leaves, a key and its keyhole, a cup and the ring it leaves on a table: what a thing is meant to stand in
is often drawn as the thing itself with its inside taken out. Each way the thing can be turned is tried in each hollow.

Nothing here knows a game.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Iterable

from core.agency.like_parts_that_meet import Meeting
from core.agency.the_rules_of_a_waiting_world import Place, Shape

__all__ = ["ways_to_fit"]

#: The least of a thing's box that is empty for it to be an outline.
OPEN = 0.2
#: The most of an outline's height and width that what belongs in it may be short of: a figure seldom fills the place drawn for it.
SHORT = 0.25
#: How much less an outline in the colour of a part of a thing says than one in the colour of most of it.
OF_A_PART = 0.9


def _hollows(thing: Shape, where: Place) -> list[frozenset[Place]]:
    """The empty parts of a thing's box, each whole."""
    own = {place for place, _colour in thing.drawn}
    left = {(down, across) for down in range(thing.tall) for across in range(thing.wide)} - own
    found = []
    while left:
        part, edge = set(), [left.pop()]
        while edge:
            down, across = edge.pop()
            part.add((down + where[0], across + where[1]))
            beside = {(down - 1, across), (down + 1, across), (down, across - 1), (down, across + 1)} & left
            left -= beside
            edge += beside
        found.append(frozenset(part))
    return found


def _in_the_midst(shape: Shape, thing: Shape, where: Place, reach: tuple[Place, Place] | None) -> Place | None:
    """Where in an outline the thing can stand, the nearest to its middle, if it is about as large."""
    down, across = thing.tall - shape.tall, thing.wide - shape.wide
    if not (0 <= down <= SHORT * thing.tall and 0 <= across <= SHORT * thing.wide):
        return None
    there = sorted(((where[0] + one, where[1] + two) for one in range(down + 1) for two in range(across + 1)),
                   key=lambda at: abs(at[0] - where[0] - down / 2) + abs(at[1] - where[1] - across / 2))
    return next((at for at in there if reach is None or not _between_steps(at, reach)), None)


def _between_steps(at: Place, reach: tuple[Place, Place]) -> bool:
    """Whether a place lies where steps from another do not lead."""
    return any(step and (at[side] - reach[0][side]) % step for side, step in enumerate(reach[1]))


def _main(one: Shape) -> int:
    return Counter(colour for _place, colour in one.drawn).most_common(1)[0][0]


def ways_to_fit(one: Shape, things: Iterable[tuple[Shape, Place]], reach: tuple[Place, Place] | None = None) -> list[Meeting]:
    """Every way ``one`` can stand in a hollow of a thing or in an outline of its colour. ``reach`` is a place it can stand at and
    the steps it goes by: what it cannot come to by them is left out."""
    ways = []
    turned = one.turned()[:4]
    for thing, where in things:
        for hollow in _hollows(thing, where):
            top, left = min(down for down, _ in hollow), min(across for _, across in hollow)
            for shape in turned:
                if len(hollow) == len(shape.drawn) and hollow == shape.squares((top, left)).keys():
                    ways.append(Meeting(shape, (top, left), 1.0, 0))
        full = len(thing.drawn) / (thing.tall * thing.wide)
        if full <= 1 - OPEN and one.colours & thing.colours:
            says = full if _main(one) in thing.colours else full * OF_A_PART
            ways += [Meeting(shape, at, says, 0) for shape in turned[:1] if (at := _in_the_midst(shape, thing, where, reach)) is not None]
        elif full < 1 and _main(one) not in thing.colours and len(thing.drawn) == len(one.drawn):
            # Laid out on the floor in another colour, of a form that a full square has not.
            there = thing.squares(where).keys()
            ways += [Meeting(shape, where, 1.0, 0) for shape in turned if shape.squares(where).keys() == there][:1]
    if reach is not None:
        ways = [way for way in ways if not _between_steps(way.at, reach)]
    return sorted(ways, key=lambda way: -way.met)
