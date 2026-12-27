"""What a press has done before, and whether that says what it will do now.

A button that lets a bridge down and up again does so wherever she stands. Once that has been seen, there is nothing to find out by pressing
it again from every place she comes to. What a press has changed so far is its own part of the picture: where that part looks now as it did
before a press that was made there, and all such presses came to the same, it will come to that again. Where something new lies in it, she
herself or a thing that has come there, it says nothing, and the press is worth making.

Nothing here knows a game.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

__all__ = ["KnownPresses"]

Place = tuple[int, int]

#: How many presses at one place are kept.
KEPT = 12


@dataclass
class KnownPresses:
    """For each place that was pressed, the pictures before and after."""

    seen: dict[Place, list[tuple[np.ndarray, np.ndarray]]] = field(default_factory=lambda: defaultdict(list))
    #: The part of the picture that presses at a place have changed.
    part: dict[Place, np.ndarray] = field(default_factory=dict)

    def begin(self) -> None:
        self.seen.clear()
        self.part.clear()

    def pressed(self, at: Place, before: np.ndarray, after: np.ndarray, counts: np.ndarray) -> None:
        if before.shape != after.shape or before.shape != counts.shape:
            return
        changed = (before != after) & ~counts
        if at in self.part and self.part[at].shape != changed.shape:
            self.seen.pop(at), self.part.pop(at)
        self.part[at] = self.part[at] | changed if at in self.part else changed
        self.seen[at].append((before, after))
        del self.seen[at][:-KEPT]

    def is_foretold(self, at: Place, picture: np.ndarray) -> bool:
        """Whether what a press there would do has been seen: the part it changes looks as it did before another, and that says one thing."""
        if at not in self.part or self.part[at].shape != picture.shape or not self.part[at].any():
            return False
        part = self.part[at]
        now = picture[part]
        came = [after[part] for before, after in self.seen[at] if (before[part] == now).all()]
        return bool(came) and all((one == came[0]).all() for one in came)
