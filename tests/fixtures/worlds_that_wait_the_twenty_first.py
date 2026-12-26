"""A twenty-first set: seven ways of going that none of the earlier sets has.

Written before her player had seen any of them, and counted at first sight.
"""
from __future__ import annotations

import numpy as np

from tests.fixtures.worlds_that_wait import (
    BAD,
    GOAL,
    GROUND,
    HER,
    MARK,
    OTHER,
    THING,
    WALL,
    Waits,
)

PALE, DARK = 10, 13
TILES = {"a": MARK, "b": OTHER, "c": THING}


class Rack(Waits):
    """A press on a colour below puts it in at the left of the row; the others go one on, and the last falls out. The row above shows how
    it is to be."""

    keys, presses = (), True
    maps = ("#aba# ##### #...# ##### #A.B#", "#cabb# ###### #a...# ###### #A.BC#", "#bccab# ####### #a.c..# ####### #.A.BC#")
    colours = {**Waits.colours, **TILES, "A": MARK, "B": OTHER, "C": THING}

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        if cell is None or cell[0] != 4 or self.at(cell) not in "ABC":
            return False
        self.cells[2, 1:-1] = [self.at(cell).lower(), *self.cells[2, 1:-2]]
        return bool((self.cells[2, 1:-1] == self.cells[0, 1:-1]).all())


class Fives(Waits):
    """A press on one tile and then on another takes both away, if their dots make five together. All of them gone ends the stage."""

    keys, presses = (), True
    wide = 6
    maps = ("1.3. .... 4.2.", "1.4.3 ..... 3.2.. ..... 2.1.4", "4.1.2 ..... 1.3.3 ..... 2.4.2 ..... 3.1.4")
    colours = {**Waits.colours, **dict.fromkeys("1234", OTHER)}

    def begun(self) -> None:
        self.taken: tuple[int, int] | None = None

    def over_it(self, picture: np.ndarray) -> None:
        for number in range(1, 5):
            for down, across in self.where(str(number)):
                for dot in range(number):
                    picture[down * 6 + 1 + 3 * (dot // 2), across * 6 + 1 + 3 * (dot % 2)] = HER
        if self.taken is not None:
            down, across = self.taken
            picture[down * 6 + 5, across * 6:across * 6 + 6] = GOAL

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        if cell is None or self.at(cell) not in "1234":
            self.taken = None
        elif self.taken is None or self.taken == cell:
            self.taken = cell if self.taken is None else None
        else:
            if int(self.at(cell)) + int(self.at(self.taken)) == 5:
                self.cells[cell] = self.cells[self.taken] = "."
            self.taken = None
        return not np.isin(self.cells, list("1234")).any()


class Holds(Waits):
    """A frame goes from tile to tile. A space takes up the tile under it and leaves the one it held. The board beside it shows how all are to lie."""

    keys = ("up", "down", "left", "right", "space")
    maps = ("###.### #a#.#b# #b#.#a# ###.###", "####.#### #ab#.#ba# #cb#.#cb# ####.####", "#####.##### #abc#.#bca# #bab#.#bab# #####.#####")
    colours = {**Waits.colours, **TILES}

    def begun(self) -> None:
        self.half = self.cells.shape[1] // 2 + 1
        self.at_tile, self.held = (1, 1), "."

    def over_it(self, picture: np.ndarray) -> None:
        down, across = self.at_tile[0] * 4, (self.half + self.at_tile[1]) * 4
        lies = picture[down + 1:down + 3, across + 1:across + 3].copy()
        picture[down:down + 4, across:across + 4] = HER
        picture[down + 1:down + 3, across + 1:across + 3] = lies
        if self.held != ".":
            picture[0:4, self.half * 4 - 4:self.half * 4] = TILES[self.held]

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        if key == "space":
            here = self.at_tile[0], self.half + self.at_tile[1]
            self.cells[here], self.held = self.held, str(self.cells[here])
        else:
            to = self.on(self.at_tile, key)
            if self.at((to[0], to[1])) != "#":
                self.at_tile = to
        return self.held == "." and bool((self.cells[:, :self.half - 1] == self.cells[:, self.half:]).all())


class Crowns(Waits):
    """A press sets a crown on a square or takes it up. Two that stand in one row or column are both red. As many as there are rows, and none
    of them red, ends the stage."""

    keys, presses = (), True
    maps = ("..# .#. ...", ".#.. ..## #... .##.", "#...# .##.. ...## .#..# ##.#.")
    colours = {**Waits.colours, ".": PALE, "k": PALE}

    def _red(self) -> set[tuple[int, int]]:
        stand = self.where("k")
        return {one for one in stand for two in stand if one != two and (one[0] == two[0] or one[1] == two[1])}

    def over_it(self, picture: np.ndarray) -> None:
        picture[::4, :] = picture[:, ::4] = WALL
        red = self._red()
        for cell in self.where("k"):
            self.put(picture, cell, BAD if cell in red else GOAL, 1)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        if cell is None or self.at(cell) not in ".k":
            return False
        self.cells[cell] = "k" if self.at(cell) == "." else "."
        return len(self.where("k")) == len(self.cells) and not self._red()


class Stripes(Waits):
    """A press at the head of a row or a column paints the whole of it in the colour of the head; what comes later covers what was there. The
    board beside it shows how it is to be."""

    keys, presses = (), True
    maps = (".CCC.... R....... R....... R.......", ".CCC.... R....... R....... R.......", ".CCCC..... R......... R......... R......... R.........")
    paints = ((("R", 1),), (("R", 0), ("C", 2)), (("C", 0), ("R", 2), ("C", 3)))
    colours = {**Waits.colours, "R": MARK, "C": OTHER, "r": MARK, "c": OTHER}

    def begun(self) -> None:
        self.many = int((self.cells[:, 0] == "R").sum())
        self.cells = np.full((self.many + 1, 2 * self.many + 2), ".")
        self.cells[1:, 0], self.cells[0, 1:self.many + 1] = "R", "C"
        own = self.cells[1:, 1:self.many + 1].copy()
        for which, number in self.paints[self.stage]:
            self._paint(own, which, number)
        self.cells[1:, self.many + 2:] = own

    @staticmethod
    def _paint(board: np.ndarray, which: str, number: int) -> None:
        if which == "R":
            board[number, :] = "r"
        else:
            board[:, number] = "c"

    def over_it(self, picture: np.ndarray) -> None:
        for left in (1, self.many + 2):
            picture[4:, left * 4 + 3:(left + self.many) * 4:4] = WALL
            picture[7::4, left * 4:(left + self.many) * 4] = WALL

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        if cell is not None and self.at(cell) in "RC":
            self._paint(self.cells[1:, 1:self.many + 1], self.at(cell), cell[0] - 1 if self.at(cell) == "R" else cell[1] - 1)
        return bool((self.cells[1:, 1:self.many + 1] == self.cells[1:, self.many + 2:]).all())


class Turntable(Waits):
    """A space while she stands on a hub turns the eight places about it a quarter round, with whatever stands on them. Every crate has to come
    to a mark."""

    keys = ("up", "down", "left", "right", "space")
    maps = ("####### #@.c..# #..h..# #..m..# #######", "######### #@......# #.ch.hm.# #.......# #########",
            "######### #@......# #.ch.hm.# #..m.c..# #########")
    colours = {**Waits.colours, "h": DARK}

    def begun(self) -> None:
        self.crates, self.marks = set(self.where("c")), set(self.where("m"))

    def over_it(self, picture: np.ndarray) -> None:
        for cell in self.marks:
            self.put(picture, cell, MARK)
            self.put(picture, cell, GROUND, 1)
        for cell in self.crates:
            self.put(picture, cell, THING)
        super().over_it(picture)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        if key != "space":
            to = self.on(self.her, key)
            if self.at(to) != "#" and to not in self.crates:
                self.her = to
        elif self.at(self.her) == "h":
            down, across = self.her
            about = {one for one in self.crates if max(abs(one[0] - down), abs(one[1] - across)) == 1}
            turned = {(down + (one[1] - across), across - (one[0] - down)) for one in about}
            if not any(self.at(one) == "#" for one in turned):
                self.crates = self.crates - about | turned
        return self.crates == self.marks


class Ferryman(Waits):
    """A press on one who stands on the boat's side puts it in the boat, and a press on the boat takes it over with whoever is in it: one at the
    most. Two that may not be left alone together are lost if they are. All of them over ends the stage."""

    keys, presses = (), True
    maps = ("a.~~~. ..B~~. b.~~~.", "a.~~~. b.B~~. c.~~~.", "a.~~~. b.B~~. c.~~~. d.~~~.")
    #: Who may not be left with whom.
    eats = ((), (("a", "b"), ("b", "c")), (("a", "b"), ("b", "c")))
    colours = {**Waits.colours, "~": PALE, "B": PALE}

    def begun(self) -> None:
        self.who = {str(self.cells[row, 0]): row for row in range(len(self.cells))}
        self.who.pop(".", None)
        self.over_there, self.aboard, self.far = set(), None, False

    def over_it(self, picture: np.ndarray) -> None:
        for one, row in self.who.items():
            if one != self.aboard:
                self.put(picture, (row, 5 if one in self.over_there else 0), {**TILES, "d": DARK}[one])
        row, across = 1, 4 if self.far else 2
        self.put(picture, (row, across), WALL)
        if self.aboard is not None:
            self.put(picture, (row, across), {**TILES, "d": DARK}[self.aboard], 1)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        if cell is None:
            return False
        if cell == (1, 4 if self.far else 2):
            self.far = not self.far
            if self.aboard is not None:
                (self.over_there.add if self.far else self.over_there.discard)(self.aboard)
                self.aboard = None
            left = {one for one in self.who if (one in self.over_there) != self.far}
            self.over = any(left >= set(two) for two in self.eats[self.stage])
        elif cell[1] == (5 if self.far else 0):
            one = next((one for one, row in self.who.items() if row == cell[0] and (one in self.over_there) == self.far), None)
            if one is not None:
                self.aboard = None if one == self.aboard else one
        return not self.over and self.over_there == set(self.who)


TWENTY_FIRST: dict[str, type[Waits]] = {"rack": Rack, "fives": Fives, "holds": Holds, "crowns": Crowns, "stripes": Stripes, "turntable": Turntable, "ferryman": Ferryman}
