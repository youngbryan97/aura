"""Things drawn alike, joined by what presses lay between them.

A press on bare ground lays a piece there: a plank, a pipe, a stretch of wire. Where two or more things drawn alike stand apart on
the squares such pieces are laid on, the pieces may be meant to lead from one to the other. The way with the fewest pieces is
taken, counting what lies there already for nothing. Where there are no more pieces to be had, those that lie off the way are
taken up again first, if a press takes one up.

Nothing here knows a game.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from heapq import heappop, heappush

import numpy as np

from core.agency.the_rules_of_a_waiting_world import Place, Shape

__all__ = ["Joining"]

#: How often she sets out to join the same things in one stage.
OFTEN = 3


@dataclass
class Joining:
    """What she knows of pieces that presses lay, in one world."""

    #: The colour of the pieces and of the floor they are laid on, how large one is, and where the squares they are laid on begin.
    lays: int | None = None
    floor: int | None = None
    size: Place = (0, 0)
    offset: Place = (0, 0)
    #: How many presses have laid one or taken one up, and whether every press so far goes with that.
    pieces: int = 0
    holds: bool = True
    #: Whether a press on a piece takes it up, and whether a press on ground has laid nothing of late: there are no more to be had.
    takes_up: bool = False
    none_left: bool = False
    #: What has been joined, and nothing came of it.
    made: set[frozenset[Place]] = field(default_factory=set)
    #: How often she has set out to join each.
    tries: Counter[frozenset[Place]] = field(default_factory=Counter)

    #: Whether a stage has begun in which it is still to be seen where the squares lie.
    begun: bool = False

    def begin(self) -> None:
        self.none_left, self.begun = False, True

    def ended(self) -> None:
        self.made.clear()
        self.tries.clear()

    def pressed(self, at: Place, before: np.ndarray, after: np.ndarray) -> None:
        """What a press did at its own place. Of the two colours one goes to the other there, the floor is the one there is more of.
        That pieces are laid is believed until a press does otherwise, and from the second piece on a press that lays nothing says
        only that there are no more."""
        was, now = int(before[at]), int(after[at])
        if not self.holds:
            return
        if was == now:
            if was == self.floor:
                self.holds, self.none_left = self.pieces > 1, True
            return
        from scipy import ndimage

        numbered, _many = ndimage.label((before == was) & (after == now))
        rows, columns = np.nonzero(numbered == numbered[at])
        size = int(rows.max() - rows.min()) + 1, int(columns.max() - columns.min()) + 1
        offset = int(rows.min()) % size[0], int(columns.min()) % size[1]
        known = {was, now} == {self.lays, self.floor}
        if len(rows) != size[0] * size[1] or ((before == now) & (after != now)).sum() * 2 > len(rows) or (known and (size, offset) != (self.size, self.offset)):
            # Nothing that is cut square was laid there, or it has come from somewhere else.
            self.holds = self.lays is None or self.pieces > 1
            return
        if not known:
            self.floor, self.lays = (was, now) if (before == was).sum() >= (before == now).sum() else (now, was)
            self.size, self.offset, self.pieces, self.takes_up = size, offset, 0, False
        self.none_left = self.begun = False
        self.takes_up |= now == self.floor
        self.pieces += 1

    def next(self, picture: np.ndarray, things: Iterable[tuple[Shape, Place]]) -> tuple[list[Place], str] | None:
        """The presses that join what is drawn alike, or None where nothing is to be joined."""
        if self.lays is None or not self.holds:
            return None
        if self.begun:
            self.offset, self.begun = self._where_they_begin(picture), False
        cells, laid = self._cells(picture)
        alike: dict[Shape, set[Place]] = {}
        for kind, at in things:
            if self.lays not in kind.colours and kind.tall <= self.size[0] and kind.wide <= self.size[1]:
                alike.setdefault(kind, set()).add(self._cell(at))
        for posts in sorted((posts for posts in alike.values() if len(posts) > 1), key=len):
            if frozenset(posts) in self.made or self.tries[frozenset(posts)] >= OFTEN or (way := self._joined(posts, cells, laid)) is None:
                continue
            to_lay = [cell for cell in way if cell not in laid]
            if not to_lay:
                self.made.add(frozenset(posts))
                continue
            off_the_way = sorted(laid - set(way))
            up = off_the_way[:len(to_lay)] if self.none_left and self.takes_up else []
            if self.none_left and not up:
                continue
            self.tries[frozenset(posts)] += 1
            return [self._middle(cell) for cell in (*up, *to_lay)], f"{len(to_lay)} pieces that join {len(posts)} things drawn alike"
        return None

    def _where_they_begin(self, picture: np.ndarray) -> Place:
        """A new stage may lie elsewhere in the picture: the squares lie so that the most of them are of the floor and nothing else."""
        tall, wide = self.size
        bare = np.pad((picture == self.floor).astype(np.int64).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
        whole = bare[tall:, wide:] - bare[:-tall, wide:] - bare[tall:, :-wide] + bare[:-tall, :-wide] == tall * wide
        ways = [self.offset, *((down, across) for down in range(tall) for across in range(wide))]
        return max(ways, key=lambda way: int(whole[way[0]::tall, way[1]::wide].sum()))

    def _cell(self, at: Place) -> Place:
        return (at[0] - self.offset[0]) // self.size[0], (at[1] - self.offset[1]) // self.size[1]

    def _middle(self, cell: Place) -> Place:
        return cell[0] * self.size[0] + self.offset[0] + self.size[0] // 2, cell[1] * self.size[1] + self.offset[1] + self.size[1] // 2

    def _cells(self, picture: np.ndarray) -> tuple[set[Place], set[Place]]:
        """The squares of bare ground a piece could be laid on, and those where one lies."""
        (tall, wide), (down, across) = self.size, self.offset
        bare, laid = set(), set()
        for row in range((picture.shape[0] - down) // tall):
            for column in range((picture.shape[1] - across) // wide):
                there = Counter(picture[down + row * tall:down + (row + 1) * tall, across + column * wide:across + (column + 1) * wide].ravel().tolist())
                if there.keys() == {self.floor}:
                    bare.add((row, column))
                elif there.keys() == {self.lays}:
                    laid.add((row, column))
        return bare, laid

    def _joined(self, posts: set[Place], bare: set[Place], laid: set[Place]) -> list[Place] | None:
        """The squares that lead from each to the others, each post in turn joined to what is joined already by the cheapest way."""
        first, *_others = sorted(posts)
        joined, way = {first}, []
        while posts - joined:
            came: dict[Place, Place | None] = {one: None for one in joined}
            ahead, cost, reached = [(0, one) for one in sorted(joined)], dict.fromkeys(joined, 0), None
            while ahead:
                far, at = heappop(ahead)
                if at in posts and at not in joined:
                    reached = at
                    break
                for to in ((at[0] - 1, at[1]), (at[0] + 1, at[1]), (at[0], at[1] - 1), (at[0], at[1] + 1)):
                    if to in posts or to in bare or to in laid:
                        then = far + (to in bare)
                        if then < cost.get(to, then + 1):
                            cost[to], came[to] = then, at
                            heappush(ahead, (then, to))
            if reached is None:
                return None
            back: Place | None = reached
            while back is not None:
                if back not in joined and back not in posts:
                    way.append(back)
                joined.add(back)
                back = came[back]
        return way
