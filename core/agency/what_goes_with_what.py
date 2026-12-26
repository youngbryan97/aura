"""Which thing goes with which, where one is taken hold of by a press and a press on another says where to.

Every pair she has tried is kept with what came of it. Once one has gone, what those that went had in common, their colour or
their cut, is what the next pair is looked for by, in this stage and in the ones after it: a red one that went to the red ring
sends the blue one to the blue. Where they had nothing in common, only the very pairs that went are known.

Nothing here knows a game.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from core.agency.the_rules_of_a_waiting_world import Place
from core.perception.a_picture_that_waits import Patch, patches

__all__ = ["GoesWith"]

Kind = tuple[int, tuple[int, int, bytes]]


@dataclass
class GoesWith:
    """What has gone with what, and what has not."""

    went: set[tuple[Kind, Kind]] = field(default_factory=set)
    stayed: set[tuple[Kind, Kind]] = field(default_factory=set)

    def tried(self, taken: Patch, onto: Patch, before: np.ndarray, after: np.ndarray) -> None:
        """What came of pressing the one with the other taken hold of: it is gone from the picture, or it is still there."""
        there = sum(one.kind == taken.kind for one in patches(before, [taken.colour]))
        left = sum(one.kind == taken.kind for one in patches(after, [taken.colour]))
        (self.went if left < there else self.stayed).add((taken.kind, onto.kind))

    def _go_together(self, one: Patch, two: Patch) -> bool:
        if (one.kind, two.kind) in self.went:
            return True
        if (one.kind, two.kind) in self.stayed or one.shape not in {first[1] for first, _second in self.went}:
            return False
        # Of colour and cut, what every pair that went had alike.
        alike = [part for part in (0, 1) if all(first[part] == second[part] for first, second in self.went)]
        return bool(alike) and all(one.kind[part] == two.kind[part] for part in alike)

    def next(self, picture: np.ndarray, taken: Patch | None, ground: int, counts: np.ndarray, pressed: set[Place]) -> Place | None:
        """Where to press: the one that goes with what she has taken hold of, or one to take hold of that another goes with."""
        if not self.went:
            return None
        there = [one for one in patches(picture) if one.colour != ground and not counts[one.middle] and one.middle not in pressed]
        for one in there if taken is None else [taken]:
            for two in there:
                if two.middle != one.middle and self._go_together(one, two):
                    return one.middle if taken is None else two.middle
        return None
