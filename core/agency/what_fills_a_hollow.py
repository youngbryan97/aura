"""Pieces that together fill a hollow.

A piece is taken hold of by a press and put by another, and the game has a hollow that no one piece fills. Where each is to go is
worked out for all of them before the first is put: the first square of the hollow that is still empty has to be covered by some
piece, so each piece that is left is tried there, and what cannot be finished is taken back (the search of Golomb and Baumert, 1965).

Which square of a piece comes to lie on the one she presses differs from game to game. It may be the piece's first, the one she took
hold of it by, its corner or its middle. Every piece she puts rules out those that would have laid it somewhere else.

Nothing here knows a game.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from math import gcd

import numpy as np

from core.agency.the_rules_of_a_waiting_world import Place
from core.perception.a_picture_that_waits import Patch, patches

__all__ = ["Filling", "how_they_fill"]

#: The most pieces looked at for a place, the most pieces there may be, and how often she sets out on one filling.
MOST_TRIED, MOST_PIECES, OFTEN = 20000, 24, 2

#: A piece by its cells, and the cell of it that she took hold of.
Cells = np.ndarray
#: Which cell of a piece comes to lie on the one that is pressed.
WAYS: dict[str, Callable[[Cells, Place], Place]] = {
    "its first square": lambda piece, _held: (0, int(np.nonzero(piece[0])[0][0])),
    "the square she held it by": lambda _piece, held: held,
    "its corner": lambda _piece, _held: (0, 0),
    "its middle": lambda piece, _held: (piece.shape[0] // 2, piece.shape[1] // 2),
}


def _cell_of(masks: Iterable[np.ndarray]) -> int:
    """How many squares wide the cells are that all of these are made of."""
    size = 0
    for mask in masks:
        size = gcd(size, *mask.shape)
        for changes in (mask[1:] != mask[:-1], (mask[:, 1:] != mask[:, :-1]).T):
            for edge in np.nonzero(changes.any(axis=1))[0].tolist():
                size = gcd(size, edge + 1)
    return size


def how_they_fill(hollow: Cells, pieces: list[Cells]) -> dict[int, Place] | None:
    """Where the corner of each piece goes for them to fill the hollow, none over another; None if they cannot. Some may be left over."""
    left, laid, tried = hollow.copy(), {}, 0
    order = sorted(range(len(pieces)), key=lambda number: -int(pieces[number].sum()))
    sizes = [int(pieces[number].sum()) for number in order]

    def fill(over: int) -> bool:
        nonlocal tried
        if not over:
            return True
        down, across = (int(one[0]) for one in np.nonzero(left))
        seen = set()
        for number, size in zip(order, sizes, strict=True):
            piece = pieces[number]
            look = piece.shape, piece.tobytes()
            if number in laid or size > over or look in seen:
                continue
            seen.add(look)
            tried += 1
            if tried > MOST_TRIED:
                return False
            corner = down, across - int(np.nonzero(piece[0])[0][0])
            past = corner[0] + piece.shape[0], corner[1] + piece.shape[1]
            if corner[1] < 0 or past[0] > left.shape[0] or past[1] > left.shape[1] or (piece & ~left[corner[0]:past[0], corner[1]:past[1]]).any():
                continue
            left[corner[0]:past[0], corner[1]:past[1]] ^= piece
            laid[number] = corner
            if fill(over - size):
                return True
            left[corner[0]:past[0], corner[1]:past[1]] ^= piece
            del laid[number]
        return False

    return laid if hollow.any() and sum(sizes) >= hollow.sum() and fill(int(hollow.sum())) else None


@dataclass
class Filling:
    """What is known of putting pieces into a hollow, in one world."""

    ways: list[str] = field(default_factory=lambda: list(WAYS))
    #: The colours pieces have been put on, and where the last one was taken hold of.
    onto: set[int] = field(default_factory=set)
    held: Place | None = None
    #: How the stage began, the squares that were hollow then, and how often each filling has been set out on.
    first: np.ndarray | None = None
    tries: dict[bytes, int] = field(default_factory=dict)
    #: How often she has set out on what only looked like a hollow. This is for the whole game: nothing has been put yet.
    guessed: int = 0
    #: Where a piece she holds is about to be put, by the first of the ways.
    puts: set[Place] = field(default_factory=set)
    #: What was found for a picture. Looking again would find the same.
    looked: dict[tuple[bytes, frozenset[int], Place | None], tuple[list[tuple[Patch, Place]], int] | None] = field(default_factory=dict)

    def begin(self) -> None:
        self.first, self.held = None, None
        self.tries.clear()
        self.puts.clear()
        self.looked.clear()

    def pressed(self, at: Place, taken: Patch | None, before: np.ndarray, after: np.ndarray) -> None:
        """What a press did, with that piece taken hold of: it lies there now, or it was not put."""
        if self.first is None:
            self.first = before.copy()
        if taken is None or _on(taken, at):
            self.held = at
            return
        put = next((one for one in patches(after) if one.shape == taken.shape and (one.top, one.left) != (taken.top, taken.left)
                    and len(set(before[one.places].tolist())) == 1 and (before[one.places] != after[one.places]).all()), None)
        if put is None or (after[taken.places] == taken.colour).all():
            self.held = at
            if at in self.puts:
                # By this way it cannot be put where it should fit, so another is likelier.
                self.ways = self.ways[1:] + self.ways[:1]
                self.puts.clear()
            return
        self.onto.add(int(before[put.places][0]))
        cell = _cell_of([taken.mask])
        lies = (at[0] - put.top) // cell, (at[1] - put.left) // cell
        small, held = taken.mask[::cell, ::cell], self._held_by(taken, cell)
        self.ways = [way for way in self.ways if WAYS[way](small, held) == lies]

    def _held_by(self, piece: Patch, cell: int) -> Place:
        at = self.held if self.held is not None and _on(piece, self.held) else piece.middle
        return (at[0] - piece.top) // cell, (at[1] - piece.left) // cell

    def next(self, picture: np.ndarray, ground: int, taken: Patch | None) -> tuple[list[Place], str] | None:
        """The presses that put a piece where it belongs in the hollow, one piece after another."""
        if not self.ways or not self.onto and taken is None or self.tries.get(picture.tobytes(), 0) >= OFTEN:
            return None
        found = self._filled(picture, ground, taken) if self.onto else self._likely(picture, ground, taken)
        if found is None:
            return None
        self.guessed += not self.onto
        self.tries[picture.tobytes()] = self.tries.get(picture.tobytes(), 0) + 1
        presses, cell = [], found[1]
        self.puts.clear()
        for piece, (top, left) in found[0]:
            held = self._held_by(piece, cell) if piece is taken else ((piece.middle[0] - piece.top) // cell, (piece.middle[1] - piece.left) // cell)
            down, across = WAYS[self.ways[0]](piece.mask[::cell, ::cell], held)
            to = top + down * cell + cell // 2, left + across * cell + cell // 2
            presses += [to] if piece is taken else [piece.middle, to]
            self.puts.add(to)
        return presses, f"{len(found[0])} pieces that fill what is left of the hollow"

    def _likely(self, picture: np.ndarray, ground: int, taken: Patch | None) -> tuple[list[tuple[Patch, Place]], int] | None:
        """Before any has been put: what the one she holds and others would fill together, to the last square, is likely their hollow."""
        colours, often = np.unique(picture[picture != ground], return_counts=True)
        for colour in colours[np.argsort(-often)].tolist() if self.guessed < len(WAYS) else ():
            found = None if taken is None or colour == taken.colour else self._filled(picture, ground, taken, frozenset([colour]))
            if found is not None and len(found[0]) > len(patches(picture, [colour])) and any(piece is taken for piece, _at in found[0]):
                return found
        return None

    def could_from_the_first(self, picture: np.ndarray, ground: int, taken: Patch | None) -> bool:
        """Whether the hollow cannot be filled from here, and could be from how the stage began."""
        return (bool(self.onto and self.ways) and self.first is not None and self._filled(picture, ground, taken) is None
                and self._filled(self.first, ground, None) is not None)

    def _filled(self, picture: np.ndarray, ground: int, taken: Patch | None, onto: frozenset[int] | None = None) -> tuple[list[tuple[Patch, Place]], int] | None:
        """Every piece with where its corner goes in the picture, the one taken hold of first, and how large a cell is."""
        onto = frozenset(self.onto) if onto is None else onto
        what = picture.tobytes(), onto, None if taken is None else (taken.top, taken.left)
        if what not in self.looked:
            self.looked[what] = self._worked_out(picture, ground, taken, onto)
        return self.looked[what]

    def _worked_out(self, picture: np.ndarray, ground: int, taken: Patch | None, onto: frozenset[int]) -> tuple[list[tuple[Patch, Place]], int] | None:
        hollow, was = np.isin(picture, list(onto)), np.isin(picture if self.first is None else self.first, list(onto))
        if ground in onto or not hollow.any():
            return None
        pieces = [] if taken is None else [taken]
        for one in patches(picture):
            # What lies where the hollow was has been put already, and of the one taken hold of a mark may cover a part.
            if one.colour == ground or one.colour in onto or was[one.places].any() or one.size > hollow.sum():
                continue
            if taken is None or not all(_on(taken, at) for at in zip(*map(np.ndarray.tolist, one.places), strict=True)):
                pieces.append(one)
        if not 0 < len(pieces) <= MOST_PIECES:
            return None
        rows, columns = np.nonzero(hollow.any(axis=1))[0], np.nonzero(hollow.any(axis=0))[0]
        top, left = int(rows[0]), int(columns[0])
        part = hollow[top:int(rows[-1]) + 1, left:int(columns[-1]) + 1]
        cell = _cell_of([part, *(one.mask for one in pieces)])
        laid = how_they_fill(part[::cell, ::cell], [one.mask[::cell, ::cell] for one in pieces])
        # Where each place is filled by one piece alone, the question is which goes where, and that is another's to answer.
        if laid is None or len(laid) <= len(patches(hollow.astype(np.int16), [1])) and self.first is not None and len(patches(was.astype(np.int16), [1])) > 1:
            return None
        return [(pieces[number], (top + down * cell, left + across * cell)) for number, (down, across) in sorted(laid.items())], cell


def _on(piece: Patch, at: Place) -> bool:
    down, across = at[0] - piece.top, at[1] - piece.left
    return 0 <= down < piece.mask.shape[0] and 0 <= across < piece.mask.shape[1] and bool(piece.mask[down, across])
