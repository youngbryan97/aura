"""A row of marks that runs down as she acts: how many acts are left in it, and what fills it again.

That the row counts her acts is found out elsewhere (``what_counts_her_steps``). Here it is read: how many squares of it are still there, and how many go with
an act. What she came onto as there were more of them again is what fills it.

Nothing here knows a game.
"""
from __future__ import annotations

from collections.abc import Hashable, Iterable
from dataclasses import dataclass, field

import numpy as np

__all__ = ["RowThatRunsDown"]


@dataclass
class RowThatRunsDown:
    """What she knows of it, over all the stages of a world."""

    #: The colour of what is still there, and what it goes to.
    way: tuple[int, int] | None = None
    #: How many squares have gone, and in how many acts.
    gone: int = 0
    acts: int = 0
    #: In how many of them some went.
    drops: int = 0
    #: The most that has been there on this stage, and whether the last act has filled it.
    most: int = 0
    filled: bool = False
    #: Whether it stayed as it was at the last act, after less was there at every act before.
    kept: bool = False
    #: What fills it.
    fills: set[Hashable] = field(default_factory=set)
    #: Whether it has once run out and nothing came of it.
    harmless: bool = False

    def begin(self) -> None:
        """Another stage, or the same again."""
        self.most, self.filled = 0, False

    def there(self, picture: np.ndarray, counts: np.ndarray) -> int:
        """How many squares of it are still there."""
        return 0 if self.way is None or counts.shape != picture.shape else int(np.count_nonzero(picture[counts] == self.way[0]))

    def saw(self, before: np.ndarray, after: np.ndarray, counts: np.ndarray) -> None:
        """One act that did not lose the stage."""
        self.filled = self.kept = False
        if counts.shape != before.shape or not counts.any():
            return
        if self.way is None:
            changed = counts & (before != after)
            ways = set(zip(before[changed].tolist(), after[changed].tolist(), strict=True))
            if len(ways) != 1:
                return
            self.way = ways.pop()
        was, now = self.there(before, counts), self.there(after, counts)
        self.most = max(self.most, was, now)
        self.filled = now > was
        if not self.filled and was:
            self.kept = now == was and self.drops == self.acts > 0
            self.gone, self.acts, self.drops = self.gone + was - now, self.acts + 1, self.drops + (now < was)
            self.harmless = self.harmless or not now

    def left(self, picture: np.ndarray, counts: np.ndarray) -> int | None:
        """The act at which nothing of it will be left, counted from now; nothing where there is no such row or it does not matter."""
        there = self.there(picture, counts)
        return there * self.acts // self.gone if there and self.gone and not self.harmless else None

    def would_be(self, picture: np.ndarray, counts: np.ndarray) -> int | None:
        """The same if it were full."""
        return None if self.left(picture, counts) is None else max(self.most, self.there(picture, counts)) * self.acts // self.gone

    def ran_out(self, before: np.ndarray, counts: np.ndarray) -> bool:
        """Whether the act after this picture was the last there was."""
        left = self.left(before, counts)
        return left is not None and left <= 1

    def was_filled_by(self, what: Iterable[Hashable]) -> None:
        self.fills |= set(what)

    def was_kept_up_by(self, taken: Iterable[Hashable]) -> None:
        """What she took as it stayed as it was, which it had never done: that filled it, and it had been all but full."""
        if self.kept and (these := set(taken)):
            self.fills |= these
            self.acts -= 1
