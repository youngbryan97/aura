"""What a thing becomes by being pushed onto another: a box that takes the colour of the pot it goes over, dough that comes out of an oven.

What came of one is kept by how both looked. Where what came out had the colour of what it went over, it is expected of others that are
drawn like that one and have another colour too. What is only lit for as long as it lies there has become nothing else.

Nothing here knows a game.
"""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

from core.agency.the_rules_of_a_waiting_world import Shape

__all__ = ["ComesOutAs"]


@dataclass
class ComesOutAs:
    """What has become of things of each look on things of each look."""

    became: dict[tuple[Shape, Shape], Shape] = field(default_factory=dict)
    #: What a thing goes back from as soon as it lies there no longer.
    only_there: set[tuple[Shape, Shape]] = field(default_factory=set)

    def saw(self, kind: Shape, over: Shape | None, now: Shape) -> None:
        """A thing of one look came to lie on another, or on nothing, and looks so now."""
        if over is not None:
            if (kind, over) not in self.only_there:
                self.became[kind, over] = now
            return
        for (was, there), one in list(self.became.items()):
            if (one, was) == (kind, now):
                del self.became[was, there]
                self.only_there.add((was, there))

    def would_be(self, kind: Shape, over: Shape) -> Shape | None:
        """How a thing would look once it has lain on another."""
        if (known := self.became.get((kind, over))) is not None:
            return known
        if len(over.colours) != 1 or (kind, over) in self.only_there:
            return None
        (colour,) = over.colours
        for (was, there), now in self.became.items():
            if now.colours == there.colours and there.outline == over.outline and was.outline == kind.outline:
                return Shape(tuple((place, colour) for place, _colour in now.drawn))
        return None

    def how_to_have(self, wanted: Shape, kinds: Iterable[Shape]) -> list[tuple[Shape, Shape]]:
        """What is to be brought onto what, of those there are, for a thing of such a look."""
        kinds = list(kinds)
        return [(one, over) for one in kinds for over in kinds if one != over and self.would_be(one, over) == wanted]
