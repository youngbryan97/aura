"""A board of tiles that a press clears away: what goes with the pressed one, which way the rest come down, and how to clear it all.

The board is read as tiles at even steps. Each way a press might clear it is a small rule: the tile alone, those of its kind that
touch it, all of its kind, its row or its column; the others falling one way or staying; bare rows or columns closing up or not. The
rules are held against every press she has made, and the simplest that foretells them all is what she plans with, looking first where
the fewest separate groups are left. A kind of which too few are left to go any more ends a line of looking.

Nothing here knows a game.
"""
from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from heapq import heappop, heappush
from itertools import product
from typing import NamedTuple

import numpy as np

from core.perception.what_is_drawn_together import LaidAllOver

__all__ = ["Clearing", "Rule"]

Place = tuple[int, int]
#: The sizes a tile may have with the gap after it, and the widest gap.
SIZES, GAPS = range(16, 1, -1), range(3)
#: The most tiles on a board she works out, the most boards looked at, and the presses that have to have been foretold.
MOST_TILES, MOST_LOOKED_AT, FORETOLD = 256, 6000, 2
WAYS = {"": (0, 0), "down": (1, 0), "up": (-1, 0), "left": (0, -1), "right": (0, 1)}


class Rule(NamedTuple):
    """What goes with the pressed tile, which way the rest fall, and whether lines that are bare after it close up."""

    goes: str
    falls: str = ""
    closes: bool = False


#: The simplest first.
RULES = [Rule(*one) for one in sorted(product(("group", "kind", "tile", "row", "column"), WAYS, (False, True)), key=lambda one: (one[2], one[1] != ""))
         if one[1] or not one[2]]


def _with_it(board: np.ndarray, at: Place, goes: str) -> np.ndarray:
    """The tiles that go with one."""
    alike: np.ndarray = board == board[at]
    if goes == "kind":
        return alike
    gone: np.ndarray = np.zeros(board.shape, bool)
    if goes == "row":
        gone[at[0]] = board[at[0]] > 0
    elif goes == "column":
        gone[:, at[1]] = board[:, at[1]] > 0
    else:
        gone[at] = True
    edge = [at] if goes == "group" else []
    while edge:
        here = edge.pop()
        for down, across in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            to = here[0] + down, here[1] + across
            if 0 <= to[0] < board.shape[0] and 0 <= to[1] < board.shape[1] and alike[to] and not gone[to]:
                gone[to] = True
                edge.append(to)
    return gone


def _settled(board: np.ndarray, rule: Rule) -> np.ndarray:
    """The board once what is left has fallen, and what is bare has closed up."""
    if not rule.falls:
        return board
    down, across = WAYS[rule.falls]
    # Turned so that they fall to the end of each row.
    lines = board.T if down else board
    lines = lines if down + across > 0 else lines[:, ::-1]
    fallen = np.zeros_like(lines)
    for number, line in enumerate(lines):
        left = line[line > 0]
        if len(left):
            fallen[number, -len(left):] = left
    if rule.closes:
        full = fallen[(fallen > 0).any(axis=1)]
        fallen = np.vstack([full, np.zeros((len(fallen) - len(full), fallen.shape[1]), fallen.dtype)])
    fallen = fallen if down + across > 0 else fallen[:, ::-1]
    settled: np.ndarray = np.array(fallen.T if down else fallen)
    return settled


def after(board: np.ndarray, at: Place, rule: Rule, least: int) -> np.ndarray:
    """The board after a press."""
    if not board[at]:
        return board
    gone = _with_it(board, at, rule.goes)
    return board if gone.sum() < least else _settled(np.where(gone, 0, board), rule)


def _wider(area: np.ndarray) -> np.ndarray:
    """An area and every square beside it."""
    grown = area.copy()
    grown[1:] |= area[:-1]
    grown[:-1] |= area[1:]
    grown[:, 1:] |= area[:, :-1]
    grown[:, :-1] |= area[:, 1:]
    return grown


def _name(look: np.ndarray) -> bytes:
    """How a tile looks, whatever size it is drawn at: cut down to the smallest square that shows as much."""
    side = int(round(len(look) ** 0.5))
    square = look.reshape(side, side)
    for times in range(side, 1, -1):
        if side % times == 0:
            small = square[::times, ::times]
            if (np.kron(small, np.ones((times, times), square.dtype)) == square).all():
                square = small
                break
    return square.astype(np.int32).tobytes()


@dataclass
class _Tiles:
    """How a board lies in the picture."""

    top: int
    left: int
    step: int
    size: int
    rows: int
    columns: int

    def looks(self, picture: np.ndarray) -> np.ndarray:
        """Each tile's squares in one row: rows by columns by squares."""
        part = picture[self.top:self.top + self.rows * self.step, self.left:self.left + self.columns * self.step]
        part = np.pad(part, ((0, self.rows * self.step - part.shape[0]), (0, self.columns * self.step - part.shape[1])), mode="edge")
        cut = part.reshape(self.rows, self.step, self.columns, self.step)[:, :self.size, :, :self.size]
        looks: np.ndarray = cut.transpose(0, 2, 1, 3).reshape(self.rows, self.columns, -1)
        return looks

    def tile(self, at: Place) -> Place | None:
        down, across = at[0] - self.top, at[1] - self.left
        there = down // self.step, across // self.step
        return there if 0 <= there[0] < self.rows and 0 <= there[1] < self.columns else None

    def middle(self, tile: Place) -> Place:
        return self.top + tile[0] * self.step + self.size // 2, self.left + tile[1] * self.step + self.size // 2


@dataclass
class Clearing:
    """What presses clear away, in one world."""

    tiles: _Tiles | None = None
    #: What the floor under them is laid with.
    floor: LaidAllOver | None = None
    #: What each number on the board looks like; none is 0.
    kinds: dict[bytes, int] = field(default_factory=dict)
    #: The board before a press, where, and after it; and the smallest group that may go.
    presses: list[tuple[np.ndarray, Place, np.ndarray]] = field(default_factory=list)
    first: np.ndarray | None = None
    rule: Rule | None = None
    least: int = 1
    holds: bool = True
    #: What has been worked out, by board, under the rule believed now.
    ways: dict[bytes, list[Place] | None] = field(default_factory=dict)

    def begin(self) -> None:
        self.tiles, self.first, self.floor = None, None, None

    def _on_a_plain_floor(self, picture: np.ndarray, ground: int) -> np.ndarray:
        if self.floor is None:
            self.floor = LaidAllOver()
            self.floor.begins(picture)
            self.floor.tiles = [tile for tile in self.floor.tiles if tile.most == ground]
        return self.floor.as_one(picture)

    def _region(self, picture: np.ndarray, at: Place, ground: int) -> np.ndarray:
        """What hangs together round a square, with gaps no wider than those between tiles."""
        there: np.ndarray = picture != ground
        # A square on from each side of a gap, the two meet.
        near = _wider(there)
        region = np.zeros(picture.shape, bool)
        region[at] = near[at]
        while True:
            grown = _wider(region) & near
            if (grown == region).all():
                there &= region
                return there
            region = grown

    def _laid(self, picture: np.ndarray, at: Place, ground: int) -> _Tiles | None:
        """The largest tiles that what lies round the press is made up of, few enough kinds of them to be kinds."""
        region = self._region(picture, at, ground)
        if not region.any():
            return None
        rows, columns = np.nonzero(region.any(axis=1))[0], np.nonzero(region.any(axis=0))[0]
        top, left, tall, wide = int(rows[0]), int(columns[0]), int(rows[-1] - rows[0]) + 1, int(columns[-1] - columns[0]) + 1
        for step, gap in product(SIZES, GAPS):
            if gap >= step or (tall + gap) % step or (wide + gap) % step or not 4 <= (tall + gap) // step * ((wide + gap) // step) <= MOST_TILES:
                continue
            tiles = _Tiles(top, left, step, step - gap, (tall + gap) // step, (wide + gap) // step)
            covered: np.ndarray = np.zeros((tall + gap, wide + gap), bool)
            for down, across in np.ndindex(tiles.rows, tiles.columns):
                covered[down * step:down * step + tiles.size, across * step:across * step + tiles.size] = True
            if (picture[top:top + tall, left:left + wide] != ground)[~covered[:tall, :wide]].any():
                continue
            looks = tiles.looks(picture).reshape(tiles.rows * tiles.columns, -1)
            full = looks[(looks != ground).any(axis=1)]
            if 2 * len(np.unique(full, axis=0)) <= len(full):
                return tiles
        return None

    def _board(self, picture: np.ndarray, ground: int, learn: bool) -> np.ndarray | None:
        """The board as numbers, or None where a tile looks like none she knows."""
        if self.tiles is None:
            return None
        looks = self.tiles.looks(picture)
        board: np.ndarray = np.zeros(looks.shape[:2], np.int16)
        for at in np.ndindex(board.shape):
            if (looks[at] == ground).all():
                continue
            look = _name(looks[at])
            if look not in self.kinds:
                if not learn:
                    return None
                self.kinds[look] = len(self.kinds) + 1
            board[at] = self.kinds[look]
        return board

    def _is_known(self, tiles: _Tiles, picture: np.ndarray, ground: int) -> bool:
        """Whether half the tiles or more are of kinds she knows, as far as she knows any."""
        looks = [look for look in tiles.looks(picture).reshape(tiles.rows * tiles.columns, -1) if (look != ground).any()]
        return not self.kinds or 2 * sum(_name(look) in self.kinds for look in looks) >= len(looks)

    def pressed(self, at: Place, before: np.ndarray, now: np.ndarray, counts: np.ndarray, ground: int) -> bool:
        """One press. Whether it came otherwise than the rule she believed foretold."""
        if not self.holds:
            return False
        before, now = self._on_a_plain_floor(before, ground), self._on_a_plain_floor(now, ground)
        if self.tiles is None and ((before != now) & ~counts).any():
            tiles = self._laid(before, at, ground)
            self.tiles = tiles if tiles is not None and self._is_known(tiles, before, ground) else None
        tile = None if self.tiles is None else self.tiles.tile(at)
        if tile is None:
            return False
        was = self._board(before, ground, learn=True)
        then = self._board(now, ground, learn=False)
        if self.first is None:
            self.first = was
        if was is None or then is None:
            # Something shows that was no tile before the press: that is no clearing away.
            believed, self.holds, self.rule = self.rule is not None, False, None
            return believed
        self.presses.append((was, tile, then))
        if self.rule is not None and (after(was, tile, self.rule, self.least) == then).all():
            return False
        believed = self.rule is not None
        self._fit()
        return believed

    def _fit(self) -> None:
        self.rule = None
        self.ways.clear()
        did = [(was, tile, then) for was, tile, then in self.presses if (was != then).any()]
        if len(did) < FORETOLD:
            return
        for rule in RULES:
            if not all((after(was, tile, rule, 1) == then).all() for was, tile, then in did):
                continue
            idle = [int(_with_it(was, tile, rule.goes).sum()) for was, tile, then in self.presses if was[tile] and (was == then).all()]
            least = max(idle, default=0) + 1
            if all(_with_it(was, tile, rule.goes).sum() >= least for was, tile, _then in did):
                self.rule, self.least = rule, least
                return

    def next(self, picture: np.ndarray, ground: int) -> list[Place] | None:
        """Where to press, one after another, to clear the board; None where she knows of no way."""
        if self.rule is None or not self.holds:
            return None
        picture = self._on_a_plain_floor(picture, ground)
        if self.tiles is None:
            self.tiles = self._anywhere(picture, ground)
            if self.tiles is None:
                return None
        board = self._board(picture, ground, learn=True)
        if board is None:
            return None
        self.first = board if self.first is None else self.first
        presses = self._cleared(board)
        return None if presses is None else [self.tiles.middle(at) for at in presses]

    def could_from_the_first(self) -> bool:
        """Whether the board could be cleared from how the stage began."""
        return self.rule is not None and self.holds and self.first is not None and bool(self._cleared(self.first))

    def _anywhere(self, picture: np.ndarray, ground: int) -> _Tiles | None:
        """The largest board there is in the picture of which half the tiles or more are of kinds she knows."""
        left, best = picture != ground, None
        while left.any():
            at = int(np.nonzero(left)[0][0]), int(np.nonzero(left)[1][0])
            region = self._region(picture, at, ground)
            left &= ~region
            left[at] = False
            tiles = self._laid(picture, at, ground)
            if tiles is not None and (best is None or tiles.rows * tiles.columns > best.rows * best.columns) and self._is_known(tiles, picture, ground):
                best = tiles
        return best

    @staticmethod
    def _groups(board: np.ndarray, rule: Rule) -> Iterator[tuple[Place, int]]:
        """One tile of each lot that goes together, and how many go."""
        seen = np.zeros(board.shape, bool)
        for at in zip(*(one.tolist() for one in np.nonzero(board)), strict=True):
            if not seen[at]:
                gone = _with_it(board, at, rule.goes)
                seen |= gone if rule.goes in ("group", "kind") else False
                yield at, int(gone.sum())

    def _cleared(self, board: np.ndarray) -> list[Place] | None:
        """The presses that leave nothing."""
        key = board.tobytes()
        if key not in self.ways:
            self.ways[key] = self._looked_for(board) if board.any() else None
        return self.ways[key]

    def _looked_for(self, board: np.ndarray) -> list[Place] | None:
        """The same looked for, the likeliest boards first."""
        if (rule := self.rule) is None:
            return None
        came: dict[bytes, tuple[bytes | None, Place]] = {board.tobytes(): (None, (0, 0))}
        ahead, looked = [(0, 0, board)], 0
        while ahead and looked < MOST_LOOKED_AT:
            _rank, _turn, here = heappop(ahead)
            for at, many in self._groups(here, rule):
                if many < self.least:
                    continue
                then = after(here, at, rule, self.least)
                key = then.tobytes()
                if key in came:
                    continue
                came[key] = here.tobytes(), at
                if not then.any():
                    way = []
                    before, at = came[key]
                    while before is not None:
                        way.append(at)
                        before, at = came[before]
                    return way[::-1]
                counts = np.bincount(then[then > 0])
                if rule.goes in ("group", "kind") and ((counts > 0) & (counts < self.least)).any():
                    continue
                looked += 1
                groups = [many for _at, many in self._groups(then, rule)]
                heappush(ahead, (len(groups) + sum(many < self.least for many in groups), looked, then))
        return None
