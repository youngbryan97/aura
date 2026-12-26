"""What an act of hers swings somewhere else, and from where: a key pressed at a lever puts a bridge out, a plate that is stood on
opens a wall and shuts another, and a box left on the plate keeps it open.

One act shows it: what was done and at what, which squares changed, how they looked before and how after. From then on it is part of
the world in her head, so a way may go by the lever first and over the bridge after (an operator with what has to hold and what
comes of it, as in STRIPS: Fikes and Nilsson, 1971). In a stage she has not been in, a thing that swung something in another is worth
going to, though what it swings there is not known. What something she brought does by lying there is taken to be what she does by
standing there, until it has been laid there and done otherwise.

Nothing here knows a game.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Hashable, Iterable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

__all__ = ["AS_SHE_DOES", "INTO", "LAID", "LIFTED", "OFF", "ONTO", "Done", "Swings"]

Place = tuple[int, int]
#: What was done, and at which place: a key and what it was pressed at, or coming onto it, leaving it or running against it, or
#: something she brings coming onto it or leaving it.
Done = tuple[str, Place]
ONTO, OFF, INTO, LAID, LIFTED = "onto", "off", "into", "laid", "lifted"
#: What something that is brought does is what she does herself, as long as nothing else is known.
AS_SHE_DOES = {LAID: ONTO, LIFTED: OFF}


@dataclass
class Swings:
    """The pieces of one stage that acts of hers have changed from elsewhere, how each has looked, and what brings that about."""

    pieces: list[tuple[Place, ...]] = field(default_factory=list)
    looks: list[list[tuple[int, ...]]] = field(default_factory=list)
    brings: dict[Done, dict[int, dict[int, int]]] = field(default_factory=dict)
    #: What she has done in this stage, whatever came of it.
    done: set[Done] = field(default_factory=set)
    #: The places that change when she has done nothing to anything.
    restless: set[Place] = field(default_factory=set)
    #: How something was done to a kind of thing in any stage, and how often that swung something and how often nothing.
    swung: Counter[Any] = field(default_factory=Counter)
    idle: Counter[Any] = field(default_factory=Counter)

    def begin(self) -> None:
        """Another stage: other places."""
        self.pieces.clear()
        self.looks.clear()
        self.brings.clear()
        self.done.clear()
        self.restless.clear()

    def saw(self, changed: Iterable[Iterable[Place]], before: np.ndarray, after: np.ndarray, done: Done | None, to: Iterable[Hashable]) -> None:
        """One act of hers, and each piece that it changed away from her."""
        if done is None:
            self.restless.update(place for piece in changed for place in piece)
            for number, piece in enumerate(self.pieces):
                if not self.restless.isdisjoint(piece):
                    for brought in self.brings.values():
                        brought.pop(number, None)
            return
        again = done in self.done
        self.done.add(done)
        pieces = [piece for squares in changed if self.restless.isdisjoint(piece := tuple(sorted(squares)))]
        if pieces or not again:
            (self.swung if pieces else self.idle).update((done[0], what) for what in to)
        for piece in pieces:
            if piece not in self.pieces:
                self.pieces.append(piece)
                self.looks.append([])
            number = self.pieces.index(piece)
            was, now = (self._look(number, tuple(int(picture[place]) for place in piece)) for picture in (before, after))
            self.brings.setdefault(done, {}).setdefault(number, {})[was] = now

    @property
    def kinds(self) -> set[tuple[str, Hashable]]:
        """What swings something more often than not: how it is done, and to what kind of thing."""
        return {one for one, often in self.swung.items() if often > self.idle[one]}

    def _look(self, number: int, look: tuple[int, ...]) -> int:
        if look not in self.looks[number]:
            self.looks[number].append(look)
        return self.looks[number].index(look)

    def now(self, picture: np.ndarray) -> tuple[int, ...]:
        """How each piece looks. Less than nothing for one that looks as it never has: she may stand in it."""
        found = []
        for piece, looks in zip(self.pieces, self.looks, strict=True):
            look = tuple(int(picture[place]) for place in piece)
            found.append(looks.index(look) if look in looks else -1)
        return tuple(found)

    def after(self, shows: tuple[int, ...], done: Done) -> tuple[int, ...]:
        """How each piece looks once that is done. A key that swung a piece one way is taken to swing it back."""
        if done[0] in AS_SHE_DOES and done not in self.done:
            done = AS_SHE_DOES[done[0]], done[1]
        brought = self.brings.get(done)
        if not brought:
            return shows
        out = list(shows)
        for number, goes in brought.items():
            if number >= len(out) or out[number] < 0:
                continue
            if out[number] in goes:
                out[number] = goes[out[number]]
            elif done[0] not in (ONTO, OFF, INTO, LAID, LIFTED):
                out[number] = next((was for was, now in goes.items() if now == out[number]), out[number])
        return tuple(out)

    def drawn(self, picture: np.ndarray, shows: tuple[int, ...], now: tuple[int, ...]) -> np.ndarray:
        """The picture with every piece that looks otherwise than it does now as it would."""
        out = picture.copy()
        for piece, looks, then, is_now in zip(self.pieces, self.looks, shows, now, strict=True):
            if then != is_now and then >= 0:
                for place, colour in zip(piece, looks[then], strict=True):
                    out[place] = colour
        return out
