"""The order in which places drawn on a picture are gone through: along each row, and where a row leads into another frame, through that.

A frame drawn round some places keeps them together. Where a part of one frame stands among the places of another, joined to it by a
line or drawn in its colour, what the one holds comes there, as a word that stands for a passage is read as the passage. A frame that
is led into twice is gone through twice. What leads into a frame may be one of the things that are put: a small frame of its colour.

Nothing here knows a game.
"""
from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from itertools import chain, islice, permutations

from core.agency.the_rules_of_a_waiting_world import Place
from core.perception.a_picture_that_waits import Patch

__all__ = ["Following", "in_line"]

#: The most ways of putting what leads into frames that are looked at.
MOST_WAYS = 5000
#: How many frames deep a way is followed. One that goes deeper goes round.
DEEPEST = 12


def _round(patch: Patch, place: Place) -> bool:
    """Whether a patch is drawn round a place."""
    down, across = place
    return patch.top < down < patch.top + patch.mask.shape[0] - 1 and patch.left < across < patch.left + patch.mask.shape[1] - 1 and not patch.mask[
        down - patch.top, across - patch.left]


def in_line(place: Place, places: list[Place], drawn: list[Patch], ground: int) -> bool:
    """Whether a place stands in one row with some of the others in the frame that is drawn round them."""
    return any(patch.colour != ground and _round(patch, place) and any(other[0] == place[0] and _round(patch, other) for other in places) for patch in drawn)


@dataclass
class Following:
    """The places of one stage by the frame each is in, and where each frame leads into another."""

    drawn: list[Patch]
    held: dict[int | None, list[Place]]
    leads: dict[int | None, list[tuple[Place, int]]]

    @classmethod
    def of(cls, places: list[Place], drawn: list[Patch], ground: int) -> Following:
        held: dict[int | None, list[Place]] = {}
        marks = {patch.kind for patch in drawn if patch.middle in places}
        for place in places:
            about = [number for number, patch in enumerate(drawn) if patch.colour != ground and patch.kind not in marks and _round(patch, place)]
            held.setdefault(min(about, key=lambda number: drawn[number].mask.size, default=None), []).append(place)
        return cls(drawn, held, {frame: _led_into(frame, held, drawn) for frame in held})

    def order(self, put: dict[Place, int] | None = None, most: int = 0) -> list[Place]:
        """The places in the order they are come to; one that is come to twice is there twice. ``put`` says at which places something
        stands that leads into a frame. Where the way leads back into where it came from it goes round, and ``most`` are told of it.
        Nothing where some place is never come to."""
        put = put or {}
        there = {place for places in self.held.values() for place in places}
        leads = {frame: self.leads[frame] + [(place, put[place]) for place in places if place in put] for frame, places in self.held.items()}
        led = {into for ways in leads.values() for _at, into in ways}
        deepest = max(DEEPEST, most)

        def through(frame: int | None, deep: int = 0) -> Iterator[Place | None]:
            here: list[tuple[Place, Place | int]] = [(place, place) for place in self.held[frame] if place not in put]
            for _at, what in sorted([*here, *leads[frame]], key=lambda one: one[0]):
                if isinstance(what, tuple):
                    yield what
                elif deep < deepest:
                    yield from through(what, deep + 1)
                else:
                    # It goes round, and never comes back to what is after this.
                    yield None

        by_place = sorted(self.held, key=lambda frame: min(self.held[frame]))
        first = [frame for frame in by_place if frame not in led] or by_place[:1]
        order: list[Place] = []
        for place in islice(chain.from_iterable(map(through, first)), deepest * len(there)):
            if place is None:
                order = order[:most]
                break
            order.append(place)
        return order if {*order, *put} == there else []

    def ways_to_put(self, leading: list[int]) -> Iterator[dict[Place, int]]:
        """Every way of putting things that lead into frames, one place each and none into the frame it leads into. ``leading`` is
        the colour of each."""
        places = [(place, frame) for frame, held in self.held.items() for place in sorted(held)]
        for chosen in islice(permutations(places, len(leading)), MOST_WAYS):
            into = [next((frame for frame in self.held if frame is not None and self.drawn[frame].colour == colour), None) for colour in leading]
            put = {place: to for (place, frame), to in zip(chosen, into, strict=True) if to is not None and frame != to}
            if len(put) == len(chosen):
                yield put


def _led_into(frame: int | None, held: dict[int | None, list[Place]], drawn: list[Patch]) -> list[tuple[Place, int]]:
    """Where, among the places of a frame, a part of another stands, and which other."""
    if frame is None:
        return []
    one, rows = drawn[frame], sorted({place[0] for place in held[frame]})
    ways = []
    for other in held:
        if other is None or other == frame:
            continue
        for number, patch in enumerate(drawn):
            if patch.colour != drawn[other].colour or number != other and number in held:
                continue
            inside = [(patch.top + int(down), patch.left + int(across)) for down, across in zip(*patch.mask.nonzero(), strict=True)
                      if _round(one, (patch.top + int(down), patch.left + int(across)))]
            for row in rows:
                there = [across for down, across in inside if down == row]
                if there:
                    ways.append(((row, min(there)), other))
    return ways
