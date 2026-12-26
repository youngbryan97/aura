"""Things that go with her from the moment she is on them: what is picked up, passed over a counter, brought home one by one.

No key takes them up and none lays them down. One lies on her as long as it goes with her, and somewhere it goes no further: that
is where it belongs. What of a kind went at one place goes at every place that looks so, and where nothing is known yet a place of
its own colour is the likeliest.

Nothing here knows a game.
"""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

from core.agency.the_rules_of_a_waiting_world import Shape

__all__ = ["ComesWithHer"]


@dataclass
class ComesWithHer:
    """What has gone with her in one world."""

    kinds: set[Shape] = field(default_factory=set)
    #: What of a kind stayed at which kind of place.
    places: dict[Shape, set[Shape]] = field(default_factory=dict)
    #: What is with her now, and what she has been on with it that it went on from.
    now: Shape | None = None
    in_vain: set[tuple[Shape, Shape]] = field(default_factory=set)

    def begin(self) -> None:
        self.now = None
        self.in_vain.clear()

    def went(self, kind: Shape, over: Iterable[Shape]) -> None:
        """It lay on her and is a step on with her. ``over`` is what she stands on there."""
        self.kinds.add(kind)
        self.now = kind
        self.in_vain |= {(kind, place) for place in over if place not in self.kinds}

    def stayed(self, over: Iterable[Shape], fell: bool) -> None:
        """She went a step and nothing came with her. Where it did not only fall behind, it is at what she stands on."""
        kind, self.now = self.now, None
        there = {place for place in over if place not in self.kinds}
        if kind is not None and not fell and there:
            self.places.setdefault(kind, set()).update(there)

    def belongs(self, kind: Shape, there: Iterable[Shape]) -> list[set[Shape]]:
        """The kinds of place it may belong at, the likeliest first."""
        others = {place for place in there if place not in self.kinds and (kind, place) not in self.in_vain}
        known = self.places.get(kind, set())
        return [known, {place for place in others if place.colours & kind.colours}, others]
