"""What comes of bringing two alike together.

In some worlds two like things that meet become one of another kind, and two of those one of the next. She sees two of a kind gone
and one of another come at one act, and from then on she knows of a way to make that other one. What comes of two of a kind that was
made itself she does not know yet, and that is worth finding out.

Nothing here knows a game.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from core.agency.the_rules_of_a_waiting_world import Place, Shape
from core.perception.a_picture_that_waits import patches

__all__ = ["Becoming"]


def _kinds(picture: np.ndarray, ground: int) -> dict[Shape, list[Place]]:
    """The whole things of one colour in the picture, by how they are drawn, with where each one's top left is."""
    found: dict[Shape, list[Place]] = {}
    for patch in patches(picture):
        if patch.colour != ground:
            shape, at = Shape.of({(int(down), int(across)): patch.colour for down, across in zip(*patch.places, strict=True)})
            found.setdefault(shape, []).append(at)
    return found


def _squares(kind: Shape, at: Place) -> set[Place]:
    return {(at[0] + down, at[1] + across) for (down, across), _colour in kind.drawn}


@dataclass
class Becoming:
    """What two of each kind have become, as far as she has seen."""

    into: dict[Shape, Shape] = field(default_factory=dict)
    #: Those that were together, or as good as, and became nothing else.
    nothing: set[Shape] = field(default_factory=set)
    #: Where those lay that have been lost since the stage began, and where those did that were lost the last time it was tried.
    lost: list[Place] = field(default_factory=list)
    to_save: list[Place] = field(default_factory=list)

    def begin(self, ended: bool) -> None:
        """A new stage, or the same begun again: what was lost the last time comes first in the next."""
        self.to_save = [] if ended else [*self.lost, *(at for at in self.to_save if at not in self.lost)]
        self.lost = []

    def worth(self, kind: Shape) -> int:
        """How many of the least of them a thing is made of: twice as many as either of the two it came of."""
        many, of = 1, {made: one for one, made in self.into.items()}
        while kind in of and many <= 2 ** len(of):
            kind, many = of[kind], 2 * many
        return many

    def _what_was_lost(self, gone: list[tuple[Shape, Place]], come: list[tuple[Shape, Place]]) -> None:
        """What two become is worth the two. Where all of them are worth less than before, one is lost, or is less than it was: the
        one that lay farthest from anything made."""
        known = {*self.into, *self.into.values()}
        less = sum(self.worth(kind) for kind, _at in gone if kind in known) - sum(self.worth(kind) for kind, _at in come if kind in known)
        made = [new[1] for new in come if self._was_made(new, gone)]
        could = [at for kind, at in gone if kind in known]
        if less > 0 and could:
            self.lost.append(max(could, key=lambda at: min((abs(at[0] - new[0]) + abs(at[1] - new[1]) for new in made), default=0)))

    def saw(self, before: np.ndarray, after: np.ndarray, ground: int) -> list[tuple[Shape, Place]]:
        """One act, by the pictures before and after it. What was made in it, and where that is."""
        was, now = _kinds(before, ground), _kinds(after, ground)
        gone = [(kind, at) for kind, places in was.items() for at in places if at not in now.get(kind, ())]
        come = [(kind, at) for kind, places in now.items() for at in places if at not in was.get(kind, ())]
        # One that is longer or shorter where it lay, as a bar that counts the acts, is the same one still, and so is one that is of
        # another colour there.
        for old in list(gone):
            same = next((new for new in come if (new[0].colours == old[0].colours and _squares(*new) & _squares(*old))
                         or (new[1] == old[1] and new[0].outline == old[0].outline)), None)
            if same is not None:
                gone.remove(old)
                come.remove(same)
        less, more = Counter(kind for kind, _at in gone), Counter(kind for kind, _at in come)
        spent, made = +(less - more), +(more - less)
        if len(made) == len(spent) == 1:
            (kind, many), (other, new) = *spent.items(), *made.items()
            if many == 2 * new:
                self.into[kind] = other
                return [(one, at) for one, at in come if one == other]
        self._what_was_lost(gone, come)
        return [one for one in come if self._was_made(one, gone)]

    def _was_made(self, new: tuple[Shape, Place], gone: list[tuple[Shape, Place]]) -> bool:
        """Whether it is what two of a kind became just now: the two went from nearer to it than any that is drawn like it."""
        def off(at: Place) -> int:
            return abs(at[0] - new[1][0]) + abs(at[1] - new[1][1])

        like_it = min((off(at) for kind, at in gone if kind == new[0]), default=None)
        of_it = sorted(off(at) for kind, at in gone if self.into.get(kind) == new[0])
        return len(of_it) > 1 and (like_it is None or of_it[1] < like_it)

    def to_bring_together(self, picture: np.ndarray, ground: int) -> list[tuple[Shape, Place, Place]]:
        """Two of a kind each, those first of which one was lost the last time, and those that lie nearest to each other: of kinds
        that are known to become another, or that were made so themselves."""
        if not self.into:
            return []
        made = {*self.into, *self.into.values()} - self.nothing
        pairs = [(kind, one, two) for kind, places in _kinds(picture, ground).items() if kind in made
                 for number, one in enumerate(places) for two in places[number + 1:]]
        return sorted(pairs, key=lambda pair: (not {pair[1], pair[2]} & set(self.to_save), (pair[1][0] - pair[2][0]) ** 2 + (pair[1][1] - pair[2][1]) ** 2))
