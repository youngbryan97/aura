"""What she leaves on the floor she walks on, by how she looks as she leaves it, and the walk that paints what is shown.

A brush of hers may be up or down, or have one colour or another on it, and how she looks tells which. What shows where she was
after she has gone is what that look paints, or that it paints nothing. A key that moves nothing and changes her look changes the
brush. Where a part of the picture is cut like the floor she is on and shows a drawing in what she can paint, that drawing is
painted: the places it covers and no others, in as few keys as may be.

Nothing here knows a game.
"""
from __future__ import annotations

from collections.abc import Hashable, Mapping
from dataclasses import dataclass, field
from heapq import heappop, heappush

__all__ = ["Painting"]

#: How many standings are looked at for one walk.
MOST_STANDINGS = 60_000

Place = tuple[int, int]


@dataclass
class Painting:
    """What she knows of what her walking paints in one world."""

    #: The colour each look of hers leaves behind, or None for one that leaves the floor as it was.
    leaves: dict[Hashable, int | None] = field(default_factory=dict)
    #: What each key that moves nothing makes of a look.
    turned: dict[tuple[Hashable, str], Hashable] = field(default_factory=dict)
    #: What has been painted where she is, and how she looked as the stage began.
    under: int | None = None
    first: Hashable | None = None
    #: What has been painted as it was shown, and nothing came of it.
    made: set[Hashable] = field(default_factory=set)

    def begin(self, look: Hashable | None) -> None:
        self.under, self.first = None, look

    def ended(self) -> None:
        self.made.clear()

    @property
    def colours(self) -> set[int]:
        return {colour for colour in self.leaves.values() if colour is not None}

    def went(self, look: Hashable, lay: int, lies: int, now: Hashable) -> None:
        """She has gone from a place. ``lay`` is what was there before she came and ``lies`` what is there now. She looked like
        ``look`` as she went and looks like ``now``."""
        if lies != lay:
            if lies != self.under:
                self.leaves[look] = lies
        elif lay not in self.colours:
            self.leaves[look] = None
        self.under = self.leaves.get(now)

    def changed(self, look: Hashable, key: str, now: Hashable) -> None:
        """A key that moved nothing has changed how she looks."""
        self.turned[look, key] = now
        self.under = self.leaves.get(now) or self.under

    def way(self, start: Place, look: Hashable, beside: Mapping[Place, Mapping[str, Place]], wanted: Mapping[Place, int]) -> list[tuple[str, Place]] | None:
        """The fewest keys after which every place of ``wanted`` is painted in its colour and no other place is painted, each with
        where she is after it. ``beside`` gives where each key takes her from each place, and ``wanted`` what is still to paint."""
        if look not in self.leaves or not wanted:
            return None
        begun = start, look, frozenset(wanted)
        came: dict[tuple[Place, Hashable, frozenset[Place]], tuple[tuple[Place, Hashable, frozenset[Place]], str] | None] = {begun: None}
        gone, ahead, turn = {begun: 0}, [(len(wanted), 0, begun)], 0
        while ahead and len(came) < MOST_STANDINGS:
            _far, _turn, now = heappop(ahead)
            at, looks, left = now
            if not left:
                way: list[tuple[str, Place]] = []
                while (before := came[now]) is not None:
                    way.append((before[1], now[0]))
                    now = before[0]
                return way[::-1]
            on = [(key, to, looks) for key, to in beside.get(at, {}).items()]
            on += [(key, at, then) for (one, key), then in self.turned.items() if one == looks]
            for key, to, then in on:
                colour = self.leaves.get(then)
                if then not in self.leaves or (colour is not None and wanted.get(to) != colour and to in beside and to not in self._done):
                    continue
                after = to, then, left - {to} if colour is not None else left
                far = gone[now] + 1
                if far < gone.get(after, far + 1):
                    gone[after], came[after], turn = far, (now, key), turn + 1
                    heappush(ahead, (far + len(after[2]), turn, after))
        return None

    #: The places that have been painted as they should be already: to go over them once more changes nothing.
    _done: frozenset[Place] = frozenset()

    def next(self, start: Place, look: Hashable, beside: Mapping[Place, Mapping[str, Place]], shown: Mapping[Place, int],
             lies: Mapping[Place, int]) -> list[tuple[str, Place]] | None:
        """The walk that makes the floor what is shown, or None where there is none, or it is so already. ``shown`` and ``lies`` give the
        colour that is wanted at each place and the one that is there."""
        paints = self.colours
        asked = set(shown.values()) - set(lies.values())
        if len(paints) == len(asked) == 1 and paints.isdisjoint(shown.values()):
            # The drawing may be in another colour than she paints in, where there is only one of each.
            shown = {place: next(iter(paints)) if colour in asked else colour for place, colour in shown.items()}
        wanted = {place: colour for place, colour in shown.items() if colour != lies.get(place)}
        if not wanted or any(colour not in paints for colour in wanted.values()):
            return None
        self._done = frozenset(place for place, colour in shown.items() if colour in paints and place not in wanted)
        return self.way(start, look, beside, wanted)
