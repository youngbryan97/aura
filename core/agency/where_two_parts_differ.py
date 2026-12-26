"""Two parts of a picture that are alike but for a few places: it is those places that a press is for.

Which of the two parts answers is found by pressing, and kept for the stages after. A place that has answered is not pressed again,
unless a later press has undone it.

Nothing here knows a game.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field

import numpy as np

from core.agency.the_rules_of_a_waiting_world import Place
from core.agency.what_is_to_be_copied import Box, parts_cut_alike
from core.perception.a_picture_that_waits import ground_colour, patches

__all__ = ["Differing"]

#: So large a share of two parts differs at the most, where they are alike but for a few places. Most of what is drawn in them has to be alike
#: as well, or the one still lacks what the other has and has nothing of its own: two halves of bare ground are nearly all alike, whatever stands there.
A_FEW = 0.25


@dataclass
class Differing:
    """What she knows of presses on places where two parts of one world differ."""

    #: How often the first of two such parts has answered, and how often the other.
    answered: Counter[int] = field(default_factory=Counter)
    done: dict[Place, np.ndarray] = field(default_factory=dict)
    silent: set[Place] = field(default_factory=set)

    def begin(self) -> None:
        self.done.clear()
        self.silent.clear()

    def pressed(self, at: Place, before: np.ndarray, after: np.ndarray, counts: np.ndarray) -> None:
        """What has come of a press: something there, or nothing, or what earlier presses had brought is gone."""
        if before.shape != after.shape:
            return
        changed = (before != after) & ~counts
        for one in [one for one, there in self.done.items() if (changed & there).any()]:
            del self.done[one]
        down, across = slice(max(at[0] - 1, 0), at[0] + 2), slice(max(at[1] - 1, 0), at[1] + 2)
        if not changed[down, across].any():
            self.silent.add(at)
            return
        self.done[at] = changed
        for first, second, _cell in self._that_differ(before):
            for which, box in enumerate((first, second)):
                if box[0] <= at[0] < box[2] and box[1] <= at[1] < box[3]:
                    self.answered[which] += 1
                    return

    @staticmethod
    def _that_differ(picture: np.ndarray) -> Iterator[tuple[Box, Box, list[Place]]]:
        """Two parts that are alike but for a few places, and the middles of those, from the first squares of the parts."""
        for boxes in parts_cut_alike(picture):
            for number, one in enumerate(boxes):
                for other in boxes[number + 1:]:
                    these = picture[one[0]:one[2], one[1]:one[3]], picture[other[0]:other[2], other[1]:other[3]]
                    differ, drawn = these[0] != these[1], [part != ground_colour(part) for part in these]
                    if not 0 < differ.mean() <= A_FEW or 2 * differ.sum() >= (drawn[0] | drawn[1]).sum() and all((differ & part).any() for part in drawn):
                        continue
                    found = [patch for patch in patches(np.where(differ, 1, 0)) if patch.colour == 1]
                    # Several places side by side are as many as go into them of the smallest there is.
                    tall, wide = min(patch.mask.shape[0] for patch in found), min(patch.mask.shape[1] for patch in found)
                    yield one, other, [(patch.top + down + tall // 2, patch.left + across + wide // 2) for patch in found
                                       for down in range(0, patch.mask.shape[0] - tall + 1, tall) for across in range(0, patch.mask.shape[1] - wide + 1, wide)
                                       if patch.mask[down + tall // 2, across + wide // 2]]

    def next(self, picture: np.ndarray) -> tuple[list[Place], str] | None:
        """The presses on the places that differ, in the part that answers; one alone while it is not known which that is."""
        for one, other, places in self._that_differ(picture):
            for which in sorted((1, 0), key=lambda which: -self.answered[which]):
                box = (one, other)[which]
                there = [(box[0] + down, box[1] + across) for down, across in places]
                left = [at for at in there if at not in self.silent and not any(changed[at] for changed in self.done.values())]
                if self.answered[which]:
                    if left:
                        return left, f"{len(left)} places where two parts differ"
                    break
                if left and len(left) == len(there):
                    return left[:1], "a place where two parts differ"
        return None
