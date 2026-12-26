"""A board that is laid in cells, each with one of a few looks: which cells there are, and which look each has.

Where a floor has a dot in every cell, a wall is laid in bricks and a piece has a face, the squares of a picture say the same few things
many times over. Whoever plays on such a board sees cells: a floor here, a wall there, a piece on that one. How wide the cells are is
told by the shortest way to say what is there (Rissanen): a few looks, and which of them lies where. A board of plain cells is left as
it is, since its colours say as much.

Nothing here knows a game.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from math import gcd

import numpy as np

from core.perception.a_picture_that_waits import Patch, patches

__all__ = ["LaidInCells", "without_gaps"]

#: What the first look is numbered that no colour of its own can stand for.
FIRST = 300
#: How many cells of several colours there have to be to a look, and how large a share of the board they have to be.
TO_A_LOOK, OF_THE_BOARD = 3, 0.5
#: The most a rim round the board is wide, and the least number of cells.
RIM, CELLS = 2, 9
#: How many things of one size there have to be for the gaps between them to tell of cells, and the most such a thing is wide.
OF_A_SIZE, A_THING = 4, 16


@dataclass(frozen=True)
class Board:
    """Where the first cell begins, how wide the cells are, and how many there are down and across."""

    top: int
    left: int
    side: int
    down: int
    across: int

    def cells(self, picture: np.ndarray) -> np.ndarray:
        inside = picture[self.top:self.top + self.down * self.side, self.left:self.left + self.across * self.side]
        return inside.reshape(self.down, self.side, self.across, self.side).swapaxes(1, 2)


def _place(picture: np.ndarray) -> tuple[slice, slice]:
    """The largest thing there is within what goes round the whole picture, or the whole picture where nothing does."""
    from scipy import ndimage

    tall, wide = picture.shape
    for patch in patches(picture, set(picture[0].tolist()) & set(picture[-1].tolist())):
        if patch.box == (0, 0, tall, wide):
            numbered, many = ndimage.label(~patch.mask)
            if many:
                where = ndimage.find_objects(numbered)[int(np.bincount(numbered.ravel())[1:].argmax())]
                return where[0], where[1]
    return np.s_[0:tall], np.s_[0:wide]


def _board(picture: np.ndarray) -> Board | None:
    """The cells that say in the fewest words what is there, if that is fewer than square by square."""
    rows, columns = _place(picture)
    shows = picture[rows, columns]
    best, least = None, float(shows.size)
    for rim in range(RIM + 1):
        inside = shows[rim:shows.shape[0] - rim, rim:shows.shape[1] - rim]
        for side in range(3, min(inside.shape, default=0) // 2 + 1):
            if inside.shape[0] % side or inside.shape[1] % side or inside.size < CELLS * side * side:
                continue
            board = Board(rows.start + rim, columns.start + rim, side, inside.shape[0] // side, inside.shape[1] // side)
            looks = len(np.unique(board.cells(picture).reshape(-1, side * side), axis=0))
            takes = shows.size - inside.size + looks * side * side + board.down * board.across * np.log2(max(looks, 2))
            if takes < least:
                best, least = board, takes
    return best


def without_gaps(picture: np.ndarray, ground: int) -> np.ndarray:
    """The picture with every thing that has a cell of a board to itself as large as the cell. Things of one size that lie all the same
    way apart, a little further than they are wide, lie in cells: what is between them is only how the board is drawn."""
    things = [one for one in patches(picture) if one.colour != ground and one.mask.all() and 1 < min(one.mask.shape) and max(one.mask.shape) <= A_THING]
    sizes = Counter(one.mask.shape for one in things)
    size, often = max(sizes.items(), key=lambda one: (one[1], one[0]), default=((0, 0), 0))
    if often < OF_A_SIZE:
        return picture
    alike = [one for one in things if one.mask.shape == size]
    side = gcd(*(one.top - alike[0].top for one in alike), *(one.left - alike[0].left for one in alike))
    if not max(size) < side <= 2 * max(size):
        return picture
    # Where in its cell a thing lies does not tell more than that: so that nothing else comes into the cells, or in the middle.
    down, across = min(((alike[0].top - above, alike[0].left - beside) for above in range(side - size[0] + 1) for beside in range(side - size[1] + 1)),
                       key=lambda at: (_come_into(picture, ground, alike, at, side), abs(2 * (alike[0].top - at[0]) + size[0] - side) + abs(2 * (alike[0].left - at[1]) + size[1] - side)))
    out = picture.copy()
    for one in things:
        top, left = one.top - (one.top - down) % side, one.left - (one.left - across) % side
        low, right = top + side, left + side
        if one.top + one.mask.shape[0] <= low and one.left + one.mask.shape[1] <= right and top >= 0 and left >= 0:
            cell = out[top:low, left:right]
            cell[cell == ground] = one.colour
    return out


def _come_into(picture: np.ndarray, ground: int, things: list[Patch], at: tuple[int, int], side: int) -> int:
    """How many squares that are neither ground nor of the thing lie in the cells of these, where one of the cells begins there."""
    found = 0
    for one in things:
        top, left = one.top - (one.top - at[0]) % side, one.left - (one.left - at[1]) % side
        cell = picture[max(top, 0):top + side, max(left, 0):left + side]
        found += side * side - cell.size + int(np.count_nonzero(cell != ground)) - one.size
    return found


def _most(look: np.ndarray) -> int:
    """The colour the most of it is."""
    colours, often = np.unique(look, return_counts=True)
    return int(colours[often.argmax()])


@dataclass
class LaidInCells:
    """The boards of one world, stage by stage, and what each look is known as."""

    boards: dict[int, Board | None] = field(default_factory=dict)
    #: The looks that cells have, each with the colour it goes by, and the squares of it that are shown as they are drawn.
    looks: list[tuple[np.ndarray, int, np.ndarray]] = field(default_factory=list)
    #: The looks a floor or a wall has, or pieces there are many of: what is on one of these is not part of it.
    many: set[int] = field(default_factory=set)
    #: The colours that whole cells have been of, with nothing else on them.
    plain: set[int] = field(default_factory=set)
    #: How a cell of each look is shown, and which look it is, or -1 where it is shown as it is drawn.
    shown: dict[bytes, tuple[np.ndarray, int]] = field(default_factory=dict)
    #: Whether a look has been seen otherwise since it was last asked.
    otherwise: bool = False
    #: Whether what came later did not lie in the cells.
    apart: bool = False

    def begins(self, picture: np.ndarray, stage: int) -> None:
        board = None if self.apart else _board(picture)
        if board is not None:
            cells = board.cells(picture).reshape(-1, board.side, board.side)
            several = [look for look in cells if look.min() != look.max()]
            plain = {int(look.min()) for look in cells if look.min() == look.max()}
            many = Counter(look.astype(np.int16).tobytes() for look in several)
            # A mark on a floor of one colour, bare in other places, is a thing on a floor. The floor has no pattern.
            laid = sum(_most(look) not in plain for look in several)
            if laid < OF_THE_BOARD * len(cells) or len(several) < TO_A_LOOK * len(many):
                board = None
        self.boards[stage] = board
        if board is not None:
            looks = {look.astype(np.int16).tobytes(): look for look in several}
            self.plain |= plain
            for said, often in many.most_common():
                number = self._as_known(looks[said])[1]
                if often >= TO_A_LOOK and number >= 0:
                    self.many.add(number)
            self.shown.clear()

    def holds(self, picture: np.ndarray, stage: int) -> bool:
        """Whether what is there still lies in the cells, and is as she knew it: there are cells enough to a look, and nothing there is one
        of has been seen turned, or marked otherwise."""
        board = self.boards.get(stage)
        if board is None:
            return True
        self.otherwise = False
        cells = board.cells(picture).reshape(-1, board.side, board.side)
        self.plain |= {int(look.min()) for look in cells if look.min() == look.max()}
        which = [number for look in cells if look.min() != look.max() and (number := self._as_known(look)[1]) >= 0]
        if len(which) < TO_A_LOOK * len(set(which)):
            self.apart, self.boards = True, dict.fromkeys(self.boards)
            return False
        return not self.otherwise

    def as_cells(self, picture: np.ndarray, stage: int) -> np.ndarray:
        """The picture with every cell in the one colour its look goes by. What is on a cell shows on it as it is drawn."""
        board = self.boards.get(stage)
        if board is None:
            return picture
        out: np.ndarray = picture.astype(np.int16)
        cells = board.cells(picture)
        for row in range(board.down):
            for column in range(board.across):
                look = cells[row, column]
                if look.min() != look.max():
                    top, left = board.top + row * board.side, board.left + column * board.side
                    out[top:top + board.side, left:left + board.side] = self._as_known(look)[0]
        return out

    def _as_known(self, look: np.ndarray) -> tuple[np.ndarray, int]:
        """How a cell is shown, and which look it has. A look is one she knows with something on it where most of it is as that one is.
        It goes by the colour most of it is, where that says which look it is, and otherwise by a number of its own. Of a thing there are
        not many of, what has been seen otherwise is shown as it is drawn: a mark on it may say which way it looks. So is what lies on a
        cell that is all of one colour in other places."""
        look = look.astype(np.int16)
        said = look.tobytes()
        if said not in self.shown:
            alike = [int((known == look).sum()) if known.shape == look.shape else 0 for known, _code, _open in self.looks]
            number = int(np.argmax(alike)) if alike else 0
            if not alike or 2 * alike[number] <= look.size:
                colour, number = _most(look), len(self.looks)
                if colour in self.plain and 2 * int((look == colour).sum()) >= look.size:
                    self.shown[said] = look, -1
                    return self.shown[said]
                code = FIRST + number if colour in self.plain or any(colour == one for _look, one, _open in self.looks) else colour
                self.looks.append((look, code, np.zeros(look.shape, bool)))
            known, code, drawn = self.looks[number]
            if number not in self.many and ((known != look) & ~drawn).any():
                drawn |= known != look
                self.otherwise = True
                self.shown = {one: how for one, how in self.shown.items() if how[1] != number}
            out = np.where((known == look) & ~drawn, np.int16(code), look)
            if number not in self.many:
                self._show_through(look, out)
            self.shown[said] = out, number
        return self.shown[said]

    def _show_through(self, look: np.ndarray, out: np.ndarray) -> None:
        """What a thing with a hole in it lies on is seen in the hole. A thing that leaves the corners of its cell bare is still the thing
        of that cell, so only what is within it is looked at."""
        within = np.s_[1:-1, 1:-1]
        under, code = max(((look[within] == self.looks[number][0][within], self.looks[number][1]) for number in sorted(self.many)
                           if self.looks[number][0].shape == look.shape), key=lambda one: int(one[0].sum()), default=(np.zeros(0, bool), 0))
        if int(under.sum()) > 1 or under.size and under.all():
            out[within][under] = code
