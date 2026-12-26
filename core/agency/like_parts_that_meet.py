"""Ways one thing can be laid against another so that the parts they have in common meet.

A piece of a puzzle, a plug and its socket, a key and its lock: two things that carry parts drawn alike are likely to belong
together there. Each way the one can be turned and each place that brings its like parts onto the other's is a way they may be
meant to go together. The best has the most of them met, and the rest of the one lying over the least of the other.

Nothing here knows a game.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from core.agency.the_rules_of_a_waiting_world import Place, Shape

__all__ = ["Meeting", "ways_to_meet"]


@dataclass(frozen=True)
class Meeting:
    """One thing turned a way and standing at a place, with the share of the like parts that meet there."""

    shape: Shape
    at: Place
    met: float
    over: int


def _parts(one: Shape, colours: frozenset[int]) -> set[tuple[Place, int]]:
    return {(place, colour) for place, colour in one.drawn if colour in colours}


def _main(one: Shape) -> int:
    return Counter(colour for _, colour in one.drawn).most_common(1)[0][0]


def ways_to_meet(one: Shape, things: list[tuple[Shape, Place]], reach: tuple[Place, Place] | None = None) -> list[Meeting]:
    """Every way ``one`` can stand so that like parts of it and of one of the things meet, the best first. ``reach`` is a place it
    can stand at and the steps it goes by, down and across: a place it cannot come to by them is left out."""
    ways: dict[tuple[Shape, Place], Meeting] = {}
    for thing, where in things:
        shared = (one.colours & thing.colours) - {_main(one), _main(thing)}
        if not shared:
            continue
        theirs = {((where[0] + down, where[1] + across), colour) for (down, across), colour in _parts(thing, shared)}
        rest = {place for place in thing.squares(where)} - {place for place, _ in theirs}
        for turned in one.turned()[:4]:
            own = _parts(turned, shared)
            tried = set()
            first, colour = min(own)
            for place, other in theirs:
                at = place[0] - first[0], place[1] - first[1]
                if other != colour or at in tried:
                    continue
                tried.add(at)
                if reach is not None and any(step and (at[side] - reach[0][side]) % step for side, step in enumerate(reach[1])):
                    continue
                laid = {((at[0] + down, at[1] + across), colour) for (down, across), colour in own}
                met = 2 * len(laid & theirs) / (len(laid) + len(theirs))
                over = len(rest & turned.squares(at).keys())
                ways[turned, at] = Meeting(turned, at, met, over)
    return sorted(ways.values(), key=lambda way: (-way.met, way.over))
