"""Where what she has taken up shows, when it does not show on her: a row at the edge of the picture, a hand, a bag.

She comes onto a thing, it goes from under her, and squares away from her change with it. If a key that takes her nowhere changes the same squares back,
they show what she has about her. From then on what stands there is a part of how she looks.

Nothing here knows a game.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from core.agency.the_rules_of_a_waiting_world import Place

__all__ = ["ShownElsewhere"]


@dataclass
class ShownElsewhere:
    """The squares that show what she has, and how each looks when she has nothing."""

    empty: dict[Place, int] = field(default_factory=dict)
    #: What changed away from her as she came onto something, not known yet to show what she has.
    may_be: dict[Place, tuple[int, int]] = field(default_factory=dict)

    def begin(self) -> None:
        self.may_be.clear()

    def came_onto(self, changed: set[Place], before: np.ndarray, after: np.ndarray) -> bool:
        """She has come onto something, and these squares away from her changed. Whether it shows there that she has it now."""
        if self.empty and changed:
            # Beside what she has already.
            self.empty.update({place: int(before[place]) for place in changed if place not in self.empty})
            return True
        self.may_be.update({place: (int(before[place]), int(after[place])) for place in changed})
        return False

    def used(self, changed: set[Place], before: np.ndarray, after: np.ndarray) -> bool:
        """A key that takes her nowhere changed these squares away from her. Whether that has shown for the first time where what she has is seen."""
        if self.empty or not changed or not all(self.may_be.get(place) == (int(after[place]), int(before[place])) for place in changed):
            return False
        self.empty = {place: int(after[place]) for place in changed}
        return True

    def has(self, picture: np.ndarray) -> bytes:
        """What she has, as it shows there."""
        rows, columns = picture.shape
        return repr(sorted((place, int(picture[place])) for place, bare in self.empty.items()
                           if place[0] < rows and place[1] < columns and int(picture[place]) != bare)).encode() if self.empty else b""
