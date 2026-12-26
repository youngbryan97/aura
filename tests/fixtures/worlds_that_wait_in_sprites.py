"""The small worlds that wait, drawn with figures: a person, a crate, a gem, a flag, each of several colours and with the floor showing
round it, in cells of five to eight squares; walls of stones that are not all alike, and here and there a tuft on the floor. A bar
above grows shorter with every act. What there is to work out is the same as in the plain drawing.
"""
from __future__ import annotations

import numpy as np

from tests.fixtures.worlds_that_wait import Waits

SIDE = 64
#: Figures of six by six: "." is the floor, "o" the colour of the thing itself, "x" and "z" two others it has.
FIGURES = {
    "person": (".oooo.", ".xoxo.", ".oooo.", "ozzzzo", ".zzzz.", ".o..o."),
    "crate": ("oooooo", "oxoxxo", "ooxxoo", "oxxoxo", "oxoxoo", "oooooo"),
    "gem": ("..xx..", ".xoox.", "xoozox", "xoooox", ".xoox.", "..xx.."),
    "flag": (".xoo..", ".xooo.", ".xoo..", ".x....", ".x....", "xxx..."),
    "pot": (".xxxx.", "..oo..", ".oooo.", "oozooo", "oooooo", ".oooo."),
    "star": ("..oo..", "oooooo", ".oxxo.", ".oxxo.", "oooooo", "oo..oo"),
    "block": ("oooooo", "ozooxo", "oooooo", "oooooo", "oxoozo", "oooooo"),
}
RING = ("oooooo", "o....o", "o....o", "o....o", "o....o", "oooooo")
SMALL = ("......", "..oo..", ".oooo.", ".oxoo.", "..oo..", "......")
#: Which figure a colour is drawn as, and its two other colours.
AS = {9: ("person", 15, 10), 14: ("gem", 11, 7), 12: ("crate", 4, 13), 8: ("star", 7, 2), 11: ("pot", 10, 12), 6: ("flag", 13, 2)}
STONES = ("oooooo", "oxoooo", "oooooo"), ("oooxoo", "oooooo", "xooooo"), ("oooooo", "oooooo", "oooooo")


def _of_size(rows: tuple[str, ...], size: int) -> tuple[str, ...]:
    """The figure for a cell of another size: one row and column less, or the floor round it."""
    if size < 6:
        rows = tuple(row[:2] + row[3:] for at, row in enumerate(rows) if at != 2)
    for turn in range(size - 6):
        rows = (*rows, "." * len(rows[0])) if turn % 2 else ("." * len(rows[0]), *rows)
        rows = tuple(row + "." if turn % 2 else "." + row for row in rows)
    return rows


class InSprites:
    """One of the small worlds with figures for its colours."""

    def __init__(self, world: Waits, acts: int = 200, tufts: bool = True) -> None:
        self.world, self.most, self.tufts = world, acts, tufts
        self.keys, self.presses, self.maps = world.keys, world.presses, world.maps
        used, sizes = {0, 2, 3, 5, 9, 15, 10}, []
        for stage in range(len(world.maps)):
            world.stage = stage
            world.begin()
            tall, wide = (side // world.wide for side in world.draw().shape)
            sizes.append(min(8, (SIDE - 5) // tall, SIDE // wide))
            used |= set(np.unique(world.draw()).tolist())
        # The figures are as large in one stage as in another.
        self.size = min(sizes)
        if self.size < 5:
            raise ValueError("too large to be drawn so")
        world.stage = 0
        world.begin()
        #: The rings there have been, by stage and cell: one shows between the parts of what stands on it.
        self.rings: dict[tuple[int, int, int], int] = {}
        used |= {other for colour, (_figure, *others) in AS.items() if colour in used for other in others}
        free = [colour for colour in (4, 1, 7, 13, 8, 6, 14, 11, 12) if colour not in used]
        self.frame, self.left, self.spent = (free + [4, 1, 7])[:3]

    stage = property(lambda self: self.world.stage)
    acts = property(lambda self: self.world.acts)
    over = property(lambda self: self.world.over)
    won = property(lambda self: self.world.won)

    def _lies(self) -> tuple[int, int, int]:
        """Where the place begins, and how large its cells are."""
        tall, wide = (side // self.world.wide for side in self.world.draw().shape)
        return 5 + (SIDE - 5 - self.size * tall) // 2, (SIDE - self.size * wide) // 2, self.size

    def act(self, key: str, at: tuple[int, int] | None = None) -> None:
        if at is not None:
            (top, left, size), of, shape = self._lies(), self.world.wide, self.world.draw().shape
            down, across = at[0] - top, at[1] - left
            if down < 0 or across < 0 or down // size * of >= shape[0] or across // size * of >= shape[1]:
                self.world.acts += 1
                return
            at = down // size * of + down % size * of // size, across // size * of + across % size * of // size
        self.world.act(key, at)

    def _cell(self, block: np.ndarray, cell: tuple[int, int], size: int) -> np.ndarray:
        there = np.zeros((size, size), int)
        if self.tufts and (cell[0] * 7 + cell[1] * 11 + cell[0] * cell[1]) % 6 == 0:
            there[size - 2, 1] = there[size - 3, 2] = 3
        ring, inside = block.copy(), block[1:-1, 1:-1]
        ring[1:-1, 1:-1] = block[0, 0]
        if (ring != block[0, 0]).any() or (inside != inside[0, 0]).any() or block.shape[0] < 3:
            at = [square * block.shape[0] // size for square in range(size)]
            return block[np.ix_(at, at)]

        def lay(rows: tuple[str, ...], colours: dict[str, int]) -> None:
            for down, row in enumerate(_of_size(rows, size)):
                for across, letter in enumerate(row):
                    if letter != ".":
                        there[down, across] = colours[letter]

        outer, inner = int(block[0, 0]), int(inside[0, 0])
        figure, one, two = AS.get(outer, ("block", outer, outer))
        if outer == 5:
            rows = STONES[(cell[0] * 5 + cell[1] * 3) % 3]
            there[:] = [[2 if rows[down * 3 // size][across * 6 // size] == "x" else 5 for across in range(size)] for down in range(size)]
        elif outer != 0:
            lies = self.stage, *cell
            if inner != outer:
                self.rings[lies] = outer
            elif lies in self.rings:
                lay(RING, {"o": self.rings[lies]})
            lay(FIGURES[figure] if inner == outer else RING, {"o": outer, "x": one, "z": two})
        else:
            self.rings.pop((self.stage, *cell), None)
        if inner not in (outer, 0):
            lay(SMALL, {"o": inner, "x": AS.get(inner, ("", inner))[1]})
        return there

    def draw(self) -> np.ndarray:
        plain, of = self.world.draw().astype(int), self.world.wide
        top, left, size = self._lies()
        picture = np.full((SIDE, SIDE), self.frame, np.int16)
        for row in range(plain.shape[0] // of):
            for column in range(plain.shape[1] // of):
                block = plain[row * of:(row + 1) * of, column * of:(column + 1) * of]
                picture[top + row * size:top + (row + 1) * size, left + column * size:left + (column + 1) * size] = self._cell(block, (row, column), size)
        still = round((SIDE - 4) * max(0, self.most - self.acts % (self.most + 1)) / self.most)
        picture[1:3, 2:-2] = self.spent
        picture[1:3, 2:2 + still] = self.left
        return picture
