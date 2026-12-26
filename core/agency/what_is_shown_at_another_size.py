"""A board she can change, and a picture of it elsewhere that is smaller or larger: how the board is to look, seen from further off or nearer by.

The board is the pieces that answer to her presses, laid out evenly. What shows it has as many rows and as many columns of plain cells, all of one size,
in colours that presses bring, and shows more than one colour. Nothing else about it need be alike.

Nothing here knows a game.
"""
from __future__ import annotations

from collections.abc import Collection, Iterator
from dataclasses import dataclass

import numpy as np

from core.agency.the_rules_of_a_waiting_world import Place

__all__ = ["Board", "board_about", "shown_elsewhere"]

#: The fewest cells a board has, and the widest line between two of them.
FEWEST, LINE = 4, 2


@dataclass(frozen=True)
class Board:
    """Where its first cell lies, how large a cell is, how far on the next one is, and what colour each cell is."""

    top: int
    left: int
    cell: Place
    on: Place
    colours: np.ndarray

    def place(self, row: int, column: int) -> Place:
        return self.top + row * self.on[0] + self.cell[0] // 2, self.left + column * self.on[1] + self.cell[1] // 2

    @property
    def box(self) -> tuple[int, int, int, int]:
        rows, columns = self.colours.shape
        return self.top, self.left, self.top + (rows - 1) * self.on[0] + self.cell[0], self.left + (columns - 1) * self.on[1] + self.cell[1]


def board_about(picture: np.ndarray, at: Place, cell: Place, looks: Collection[int]) -> Board | None:
    """The largest board of cells of that size, each of one of those colours, with a cell round that place."""
    best: Board | None = None
    first = _the_cell_round(picture, at, cell)
    if first is None:
        return None
    for line in range(LINE + 1):
        on = cell[0] + line, cell[1] + line

        def is_one(row: int, column: int, on: Place = on) -> bool:
            top, left = first[0] + row * on[0], first[1] + column * on[1]
            if top < 0 or left < 0 or top + cell[0] > picture.shape[0] or left + cell[1] > picture.shape[1]:
                return False
            part = picture[top:top + cell[0], left:left + cell[1]]
            return int(part[0, 0]) in looks and bool((part == part[0, 0]).all())
        low, high, near, far = 0, 0, 0, 0
        grown = True
        while grown:
            grown = False
            if all(is_one(low - 1, column) for column in range(near, far + 1)):
                low, grown = low - 1, True
            if all(is_one(high + 1, column) for column in range(near, far + 1)):
                high, grown = high + 1, True
            if all(is_one(row, near - 1) for row in range(low, high + 1)):
                near, grown = near - 1, True
            if all(is_one(row, far + 1) for row in range(low, high + 1)):
                far, grown = far + 1, True
        top, left = first[0] + low * on[0], first[1] + near * on[1]
        colours = picture[top:top + (high - low) * on[0] + 1:on[0], left:left + (far - near) * on[1] + 1:on[1]].copy()
        if best is None or colours.size > best.colours.size:
            best = Board(top, left, cell, on, colours)
    return best if best is not None and best.colours.size >= FEWEST else None


def _the_cell_round(picture: np.ndarray, at: Place, cell: Place) -> Place | None:
    """The upper left of the plain cell of that size that has the place in it, with something else on the side it begins at where there is a choice."""
    colour, found = picture[at], None
    for top in range(max(at[0] - cell[0] + 1, 0), at[0] + 1):
        for left in range(max(at[1] - cell[1] + 1, 0), at[1] + 1):
            part = picture[top:top + cell[0], left:left + cell[1]]
            if part.shape == cell and (part == colour).all():
                edge = (top == 0 or (picture[top - 1, left:left + cell[1]] != colour).any()) + (left == 0 or (picture[top:top + cell[0], left - 1] != colour).any())
                if found is None or edge > found[0]:
                    found = edge, (top, left)
    return None if found is None else found[1]


def shown_elsewhere(picture: np.ndarray, board: Board, looks: Collection[int]) -> Iterator[np.ndarray]:
    """What the board is to look like, for each place that shows as many cells in one size."""
    from scipy import ndimage

    rows, columns = board.colours.shape
    rest = np.isin(picture, list(looks))
    top, left, low, right = board.box
    rest[top:low, left:right] = False
    numbered, _many = ndimage.label(rest, np.ones((3, 3), int))
    for where in ndimage.find_objects(numbered):
        tall, wide = where[0].stop - where[0].start, where[1].stop - where[1].start
        for line in range(LINE + 1):
            cell = (tall - line * (rows - 1)) / rows, (wide - line * (columns - 1)) / columns
            if cell[0] < 1 or cell[1] < 1 or cell[0] % 1 or cell[1] % 1:
                continue
            size = int(cell[0]), int(cell[1])
            part = picture[where]
            shown = part[::size[0] + line, ::size[1] + line]
            if shown.shape != (rows, columns) or len(np.unique(shown)) < 2:
                continue
            plain = all((part[down * (size[0] + line):down * (size[0] + line) + size[0], across * (size[1] + line):across * (size[1] + line) + size[1]] == shown[down, across]).all()
                        for down in range(rows) for across in range(columns))
            if plain and set(np.unique(shown).tolist()) <= set(looks):
                yield shown.copy()
                break
