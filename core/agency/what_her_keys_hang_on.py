"""What shows elsewhere in the picture, where that is what her keys go by.

An act of hers may change nothing about her and something away from her: dots that say how far she has wound herself up, a sign that says
which way things fall. If the same key then takes her otherwise, by what that place showed as she pressed it and each time the same for
the same sign, her ways hang on it. From then on that sign counts as a part of how she looks.

Nothing here knows a game.
"""
from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

__all__ = ["Box", "HangsOnWhatShows"]

logger = logging.getLogger(__name__)

Place = tuple[int, int]
Box = tuple[int, int, int, int]

#: So large a part of the picture a sign takes up at the most.
LARGEST = 0.15
#: So many of her steps have to be told by it.
TOLD = 4


@dataclass
class HangsOnWhatShows:
    """Every step she has taken, held against what showed where acts of hers have changed something away from her."""

    #: Where the sign is, once her ways are known to hang on it.
    at: Box | None = None
    #: The squares away from her that changed at acts that left her where she was.
    elsewhere: set[Place] = field(default_factory=set)
    #: Each step she took: the key, by how much, and the picture before it.
    steps: list[tuple[str, Place, np.ndarray]] = field(default_factory=list)
    #: The places that have been taken for the sign and were not.
    not_so: set[Box] = field(default_factory=set)

    def begin(self) -> None:
        """A stage begins. The sign may stand elsewhere in it, unless it is known already."""
        if self.at is None:
            self.elsewhere.clear()
            self.steps.clear()

    def saw(self, key: str, stood: Place, stands: Place, own: set[Place], before: np.ndarray, after: np.ndarray, counts: np.ndarray) -> bool:
        """Takes in what one key did. Whether what her ways hang on is another now than it was taken to be. ``own`` are the squares she was
        on and is on."""
        if before.shape != after.shape or counts.shape != before.shape:
            return False
        if stood == stands:
            changed = {(int(down), int(across)) for down, across in np.argwhere((before != after) & ~counts)}
            if changed and changed.isdisjoint(own):
                self.elsewhere |= changed
        else:
            self.steps.append((key, (stands[0] - stood[0], stands[1] - stood[1]), before))
        if self.at is not None and self._tells(self.at) is False:
            logger.info("her keys do not hang on what shows at %s after all", self.at)
            self.not_so.add(self.at)
            self.at = None
            return True
        at = self._box(before.size)
        # A sign may be larger than what has been seen of it.
        if at is None or at == self.at or at in self.not_so or (self._tells(at) is False if self.at is not None else not self._tells(at)):
            return False
        self.at = at
        logger.info("what her keys do hangs on what shows at %s", at)
        return True

    def _box(self, size: int) -> Box | None:
        if not self.elsewhere:
            return None
        rows, columns = zip(*self.elsewhere, strict=True)
        at = min(rows), min(columns), max(rows) + 1, max(columns) + 1
        return at if (at[2] - at[0]) * (at[3] - at[1]) <= LARGEST * size else None

    def _tells(self, at: Box) -> bool | None:
        """Whether what showed there tells how each key took her, where the key alone does not: no where one sign has gone with two steps,
        and nothing where the key alone tells it too."""
        top, left, low, past = at
        by_sign: dict[tuple[str, bytes], set[Place]] = defaultdict(set)
        by_key: dict[str, set[Place]] = defaultdict(set)
        for key, step, before in self.steps:
            by_sign[key, before[top:low, left:past].tobytes()].add(step)
            by_key[key].add(step)
        if any(len(steps) > 1 for steps in by_sign.values()):
            return False
        return True if len(self.steps) >= TOLD and len(by_sign) < len(self.steps) and any(len(steps) > 1 for steps in by_key.values()) else None
