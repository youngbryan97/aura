"""Pieces that a press turns from one colour to the next, and the presses that bring them all to colours she wants.

A press changes the piece it is on, or those that lie about it in some fixed way, or ones wired to it in no way that can be seen.
Each turned piece goes on to the next colour of a round. She learns which pieces a press turns from the presses she has made,
takes it to be the same about every piece as long as nothing speaks against it, and then has no need to try: how often each has to
be pressed is a sum over the round's length, and is worked out (after the lamp puzzles of Anderson and Feil, 1998).

What they are wanted to be nobody says. It is taken to be, in this order, what it was when an earlier stage ended, the colours of
a group laid out the same that does not answer, or one colour throughout.

Nothing here knows a game.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field
from itertools import product
from typing import Any

import numpy as np

from core.agency.the_rules_of_a_waiting_world import Place
from core.perception.a_picture_that_waits import Patch, patches

__all__ = ["Turning"]

#: The most ways of doing it that are compared for the one with the fewest presses.
MOST_COMPARED = 4096
#: How often she sets out to bring the pieces to the same colours in one stage.
OFTEN = 3
#: The most pieces she works it out for.
MOST_PIECES = 144


def _full(outline: tuple[int, int, bytes]) -> bool:
    """Whether a piece is cut square, with nothing out of it."""
    tall, wide, cut = outline
    return bool(np.unpackbits(np.frombuffer(cut, np.uint8), count=tall * wide).all())


@dataclass
class Turning:
    """What presses turn, in one world."""

    #: The outline of the pieces, which pieces each pressed one turned, and the colour each colour goes on to.
    outline: tuple[Any, ...] | None = None
    turned: dict[Place, frozenset[Place]] = field(default_factory=dict)
    onward: dict[int, int] = field(default_factory=dict)
    still: set[Place] = field(default_factory=set)
    #: False once a press did what no such rule tells.
    holds: bool = True
    #: Whether every press so far has only put a mark from one piece on another.
    only_a_mark: bool = True
    #: What the pieces were wanted to be when a stage ended, and what has been tried in this one.
    was_for: str = ""
    going_for: str = ""
    tried: Counter[Any] = field(default_factory=Counter)

    def begin(self) -> None:
        """Another stage: the round and the outline are what they were, and the pieces may lie otherwise."""
        about = self.about()
        self.turned = {} if about is None else {(-1, -1): frozenset((down - 1, across - 1) for down, across in about)}
        self.still.clear()
        self.tried.clear()
        self.going_for = ""

    def ended(self) -> None:
        self.was_for = self.going_for or self.was_for

    def pressed(self, at: Place, before: np.ndarray, after: np.ndarray, counts: np.ndarray, ground: int) -> None:
        """What a press did to the pieces: read square by square, since pieces of one colour that touch look like one."""
        differ = (before != after) & ~counts
        if not differ.any():
            if (on := self._cell_at(before, ground, at)) is not None:
                self.still.add(on)
            return
        changed = []
        for was in np.unique(before[differ]).tolist():
            for now in np.unique(after[differ & (before == was)]).tolist():
                changed += [(was, now, patch) for patch in patches(np.where(differ & (before == was), after, -1), [now])]
        if any(ground in (was, now) for was, now, _patch in changed):
            self.holds = self.holds and self.outline is None
            return
        if self.outline is None:
            self.outline = min((patch.shape for _was, _now, patch in changed), key=lambda shape: (shape[0] * shape[1], shape))
        parted = [(was, now, self._cells_of(patch)) for was, now, patch in changed]
        cells = [(was, now, cell) for was, now, into in parted for cell in into]
        if any(not into for _was, _now, into in parted):
            self.holds = False
            return
        for was, now, _cell in cells:
            if self.onward.setdefault(was, now) != now:
                self.holds = False
        # Where one is marked and the mark goes from piece to piece, as many are of each colour after as before.
        self.only_a_mark = self.only_a_mark and sorted(was for was, _now, _cell in cells) == sorted(now for _was, now, _cell in cells)
        on = self._cell_at(before, ground, at)
        self.turned[on if on is not None else at] = frozenset(cell for _was, _now, cell in cells)

    def _cells_of(self, patch: Patch) -> list[Place]:
        """The pieces a patch is made up of: itself, or, of pieces cut square, as many as fill it."""
        if self.outline is None or patch.shape == self.outline:
            return [(patch.top, patch.left)]
        tall, wide, _cut = self.outline
        rows, columns = patch.mask.shape
        if rows % tall or columns % wide or not _full(self.outline):
            return []
        filled = patch.mask.reshape(rows // tall, tall, columns // wide, wide).sum(axis=(1, 3))
        if not np.isin(filled, (0, tall * wide)).all():
            return []
        return [(patch.top + int(down) * tall, patch.left + int(across) * wide) for down, across in zip(*np.nonzero(filled), strict=True)]

    def _cells(self, picture: np.ndarray, ground: int) -> dict[Place, int]:
        return {} if self.outline is None else {cell: patch.colour for patch in patches(picture) if patch.colour != ground for cell in self._cells_of(patch)}

    def _cell_at(self, picture: np.ndarray, ground: int, at: Place) -> Place | None:
        if self.outline is None:
            return None
        tall, wide, _cut = self.outline
        return next((cell for cell in self._cells(picture, ground) if cell[0] <= at[0] < cell[0] + tall and cell[1] <= at[1] < cell[1] + wide), None)

    def about(self) -> frozenset[Place] | None:
        """How the pieces a press turns lie about the pressed one."""
        if not self.turned:
            return None
        return frozenset((down - at[0], across - at[1]) for at, went in self.turned.items() for down, across in went)

    def _groups(self, picture: np.ndarray, ground: int) -> list[dict[Place, int]]:
        """The pieces cut like those that turn, in groups of neighbours."""
        left = self._cells(picture, ground)
        if not 1 < len(left) <= MOST_PIECES:
            return []
        places = np.array(list(left))
        apart = np.abs(places[:, None] - places[None]).sum(axis=2)
        near = int(apart[apart > 0].min())
        groups = []
        while left:
            group, edge = {}, [next(iter(left))]
            while edge:
                at = edge.pop()
                if at in left:
                    group[at] = left.pop(at)
                    edge += [other for other in left if abs(other[0] - at[0]) + abs(other[1] - at[1]) <= near]
            groups.append(group)
        return groups

    def _round(self) -> list[int] | None:
        """The colours in the order they come, where the whole round has been seen."""
        first = next(iter(self.onward))
        order, colour = [first], self.onward.get(first)
        while colour is not None and colour != first:
            if colour in order:
                return None
            order.append(colour)
            colour = self.onward.get(colour)
        return order if colour == first else None

    def next(self, picture: np.ndarray, ground: int) -> tuple[list[Place], str] | None:
        """Where to press, one after another, and why; None where nothing of the kind is known to serve."""
        if not self.holds or self.only_a_mark or self.outline is None or not self.onward:
            return None
        groups = self._groups(picture, ground)
        mine = {at: colour for group in groups if any(at in self.turned for at in group) or (-1, -1) in self.turned and not self.still & group.keys()
                for at, colour in group.items()}
        if not mine:
            return None
        order = self._round()
        if order is None:
            # The rest of the round is seen by pressing what is of a colour not turned yet.
            new = next((at for at, colour in mine.items() if colour not in self.onward and at not in self.still), None)
            inside = self._inside()
            return None if new is None else ([(new[0] + inside[0], new[1] + inside[1])], "what this colour turns to is not known")
        if not set(mine.values()) <= set(order):
            return None
        turns = self._what_each_turns(mine)
        best = None
        for what, wanted in self._wanted(mine, [group for group in groups if not group.keys() & mine.keys()], order):
            if wanted == mine or self.tried[tuple(sorted(wanted.items()))] >= OFTEN:
                continue
            presses = self.fewest(mine, wanted, turns, order)
            if presses is None:
                continue
            rank = (what != self.was_for, what == "one colour", len(presses))
            if best is None or rank < best[0]:
                best = rank, what, wanted, presses
        if best is None:
            return None
        _rank, self.going_for, wanted, presses = best
        self.tried[tuple(sorted(wanted.items()))] += 1
        inside = self._inside()
        return [(at[0] + inside[0], at[1] + inside[1]) for at in presses], f"{len(mine)} pieces to be {self.going_for}"

    def _inside(self) -> Place:
        """A square of a piece near its middle, from its top left."""
        if self.outline is None:
            return 0, 0
        tall, wide, cut = self.outline
        mask: np.ndarray = np.unpackbits(np.frombuffer(cut, np.uint8), count=tall * wide).reshape(tall, wide).astype(bool)
        return Patch(0, 0, 0, mask).middle

    def _what_each_turns(self, mine: dict[Place, int]) -> dict[Place, frozenset[Place]]:
        """What a press on each piece turns: as seen, and for those not pressed yet as it is about the others, where they agree."""
        about = self.about() or frozenset()
        alike = all(at == (-1, -1) or went == {there for down, across in about if (there := (at[0] + down, at[1] + across)) in mine}
                    for at, went in self.turned.items() if at in mine)
        return {at: self.turned[at] if at in self.turned else frozenset(
            there for down, across in about if (there := (at[0] + down, at[1] + across)) in mine)
                for at in mine if at not in self.still and (alike or at in self.turned)}

    @staticmethod
    def _wanted(mine: dict[Place, int], others: list[dict[Place, int]], order: list[int]) -> Iterator[tuple[str, dict[Place, int]]]:
        """What the pieces may be wanted to be."""
        laid = sorted(mine)
        for other in others:
            theirs = sorted(other)
            if len(theirs) == len(laid) and all((one[0] - laid[0][0], one[1] - laid[0][1]) == (two[0] - theirs[0][0], two[1] - theirs[0][1])
                                                for one, two in zip(laid, theirs, strict=True)):
                yield "as others lie", {one: other[two] for one, two in zip(laid, theirs, strict=True)}
        for colour in order:
            yield "one colour", dict.fromkeys(mine, colour)

    @staticmethod
    def fewest(mine: dict[Place, int], wanted: dict[Place, int], turns: dict[Place, frozenset[Place]], order: list[int]) -> list[Place] | None:
        """The fewest presses that bring every piece to its colour, or None. The order of presses does not matter, so each piece
        gives one sum over the round's length, and all of them are solved at once by elimination."""
        many = len(order)
        if any(many % other == 0 for other in range(2, many)) or not set(wanted.values()) <= set(order):
            return None
        pieces, pressed = sorted(mine), sorted(turns)
        rows = np.array([[int(piece in turns[press]) for press in pressed] + [(order.index(wanted[piece]) - order.index(mine[piece])) % many]
                         for piece in pieces], dtype=np.int64)
        leading: list[int] = []
        for column in range(len(pressed)):
            row = next((row for row in range(len(leading), len(rows)) if rows[row, column]), None)
            if row is None:
                continue
            here = len(leading)
            rows[[here, row]] = rows[[row, here]]
            rows[here] = rows[here] * pow(int(rows[here, column]), -1, many) % many
            others = np.arange(len(rows)) != here
            rows[others] = (rows[others] - rows[others, column][:, None] * rows[here]) % many
            leading.append(column)
        if rows[len(leading):, -1].any():
            return None
        free = [column for column in range(len(pressed)) if column not in leading]
        best = None
        for number, chosen in enumerate(product(range(many), repeat=len(free))):
            if number >= MOST_COMPARED:
                break
            times: np.ndarray = np.zeros(len(pressed), np.int64)
            times[free] = chosen
            times[leading] = (rows[:len(leading), -1] - rows[:len(leading)][:, free] @ np.array(chosen, np.int64)) % many
            if best is None or times.sum() < best.sum():
                best = times
        return [] if best is None else [press for press, how_often in zip(pressed, best.tolist(), strict=True) for _ in range(how_often)]
