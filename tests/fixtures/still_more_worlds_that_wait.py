"""A fourth set of small worlds that wait, of kinds none of the first three has: written before her player had seen any of them, to
count what it makes of what it was not built with.
"""
from __future__ import annotations

from collections.abc import Callable

import numpy as np

from tests.fixtures.worlds_that_wait import BAD, GOAL, GROUND, HER, MARK, OTHER, THING, WALL, Waits


class Mirrored(Waits):
    """Two that go at every key, the one as it says and the other the opposite way across; both have to stand in their places."""

    maps = ("########### #...@#t...# #....#....# #.G..#..T.# ###########", "########### #@...#...t# #..#.#....# #.G..#.T#.# ###########")
    colours = {**Waits.colours, "t": GROUND, "T": MARK}

    def begun(self) -> None:
        self.two = self.where("t")[0]

    def over_it(self, picture: np.ndarray) -> None:
        self.put(picture, self.two, OTHER)
        self.put(picture, self.her, HER)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        if self.at(to := self.on(self.her, key)) != "#":
            self.her = to
        other = {"left": "right", "right": "left"}.get(key, key)
        if self.at(to := self.on(self.two, other)) != "#":
            self.two = to
        return self.at(self.her) == "G" and self.at(self.two) == "T"


class Keys(Waits):
    """A door opens to her once she has the key of its colour."""

    maps = ("########## #@..#...G# #...r....# #.R.#....# ##########", "########### #@.b..#..G# #..#.R#...# #B.####r### #.........# ###########".replace("#@.b..#..G#", "#@.#..#..G#").replace("#..#.R#...#", "#..b.R#...#"))
    colours = {**Waits.colours, "r": BAD, "R": BAD, "b": OTHER, "B": OTHER}

    def begun(self) -> None:
        self.has: set[str] = set()

    def draw(self) -> np.ndarray:
        picture = super().draw()
        if not self.won:
            for cell in (*self.where("R"), *self.where("B")):
                self.put(picture, cell, GROUND)
                self.put(picture, cell, self.colours[self.at(cell)], 1)
            self.put(picture, self.her, HER)
        return picture

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        letter = self.at(to := self.on(self.her, key))
        if letter == "#" or letter in "rb" and letter.upper() not in self.has:
            return False
        self.her = to
        if letter in "RBrb":
            if letter in "RB":
                self.has.add(letter)
            self.cells[to] = "."
        return letter == "G"


class Plate(Waits):
    """The door stands open for as long as something lies on the plate."""

    maps = ("########## #@..b.p#.# #......d.# #......#G# ##########", "########### #..@..#...# #..b..d.G.# #.p...#...# #.....#...# ###########")
    colours = {**Waits.colours, "p": MARK, "b": GROUND, "d": BAD}

    def begun(self) -> None:
        self.boxes = self.where("b")

    def _open(self) -> bool:
        return any(self.at(cell) == "p" for cell in (*self.boxes, self.her))

    def over_it(self, picture: np.ndarray) -> None:
        if self._open():
            for cell in self.where("d"):
                self.put(picture, cell, GROUND)
        for cell in self.boxes:
            self.put(picture, cell, THING)
        self.put(picture, self.her, HER)

    def _shut(self, cell: tuple[int, int]) -> bool:
        return self.at(cell) == "#" or self.at(cell) == "d" and not self._open()

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        to = self.on(self.her, key)
        if self._shut(to):
            return False
        if to in self.boxes:
            past = self.on(to, key)
            if self._shut(past) or past in self.boxes:
                return False
            self.boxes[self.boxes.index(to)] = past
        self.her = to
        return self.at(to) == "G"


class Flips(Waits):
    """She walks on the floor or on the ceiling; a space lets her fall to the other."""

    keys = ("left", "right", "space")
    maps = ("########## #........# #....#...# #@...#..G# ##########", "############ #...#......# #...#......# #......#...# #@.....#..G# ############")

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        if key == "space":
            way = "up" if self.at(self.on(self.her, "down")) == "#" else "down"
            while self.at(to := self.on(self.her, way)) != "#":
                self.her = to
        elif self.at(to := self.on(self.her, key)) != "#":
            self.her = to
            under = "down" if self.at(self.on(self.her, "up")) != "#" else "up"
            while self.at(self.on(self.her, "up")) != "#" and self.at(to := self.on(self.her, under)) != "#":
                self.her = to
        return self.at(self.her) == "G"


class Dyed(Waits):
    """She takes the colour of the pot she steps in, and is let into the place of her colour only."""

    maps = ("########## #@..o...# #....#### #.p..O..# #....#### ##########".replace("#@..o...#", "#@..o....#").replace("#....####", "#....#####").replace("#.p..O..#", "#.p..O..G#"),
            "########### #@...p....# #...####### #.o..P..O.G #...####### ###########".replace("#.o..P..O.G", "#.o..P.oOG#"))
    colours = {**Waits.colours, "p": BAD, "o": OTHER, "P": BAD, "O": OTHER}

    def begun(self) -> None:
        self.colour = "."

    def over_it(self, picture: np.ndarray) -> None:
        for cell in (*self.where("P"), *self.where("O")):
            self.put(picture, cell, GROUND, 1)
        self.put(picture, self.her, HER if self.colour == "." else self.colours[self.colour])
        self.put(picture, self.her, HER, 1)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        letter = self.at(to := self.on(self.her, key))
        if letter == "#" or letter in "PO" and letter.lower() != self.colour:
            return False
        self.her = to
        if letter in "po":
            self.colour = letter
        return letter == "G"


class Heights(Waits):
    """Bars; a press on one changes it with the one on its right. They have to stand from the least to the greatest."""

    keys, presses = (), True
    maps = ("213", "1432", "3142")

    def begin(self) -> None:
        self.over = False
        if self.won:
            return
        self.bars = [int(one) for one in self.maps[self.stage]]
        self.cells, self.her = np.full((len(self.bars) + 2, 2 * len(self.bars) + 1), "."), None

    def over_it(self, picture: np.ndarray) -> None:
        rows = self.cells.shape[0]
        for number, tall in enumerate(self.bars):
            for up in range(tall):
                self.put(picture, (rows - 2 - up, 2 * number + 1), THING)
        picture[(rows - 1) * self.wide:, :] = WALL

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        if cell is not None and cell[1] % 2 and (number := cell[1] // 2) < len(self.bars) - 1:
            tall = self.bars[number]
            if cell[0] >= self.cells.shape[0] - 1 - tall and cell[0] < self.cells.shape[0] - 1:
                self.bars[number], self.bars[number + 1] = self.bars[number + 1], tall
        return self.bars == sorted(self.bars)


class Halves(Waits):
    """The one half shows how the other is to be, as in a glass. A press on a square of the other half fills it or empties it."""

    keys, presses = (), True
    maps = ("......... .x......_ .......__", "......... .xx....__ ..x...__.")

    def begin(self) -> None:
        self.over = False
        if self.won:
            return
        shown = ("x../.x./...", "xx./x../..x")[self.stage].split("/")
        self.cells, self.her = np.full((5, 9), "."), None
        self.shown = {(down + 1, across + 1) for down, row in enumerate(shown) for across, one in enumerate(row) if one == "x"}
        self.full: set[tuple[int, int]] = set()

    def over_it(self, picture: np.ndarray) -> None:
        picture[:, 4 * self.wide:5 * self.wide] = WALL
        for down in range(1, 4):
            for across in range(1, 4):
                self.put(picture, (down, across), MARK if (down, across) in self.shown else 2)
                self.put(picture, (down, 8 - across), MARK if (down, 8 - across) in self.full else 2)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        if cell is not None and 1 <= cell[0] < 4 and 5 <= cell[1] < 8:
            self.full ^= {cell}
        return self.full == {(down, 8 - across) for down, across in self.shown}


class Knobs(Waits):
    """Knobs on rails. A press on either end of a rail sends its knob a step that way; each has to stand at the mark over it."""

    keys, presses = (), True
    maps = ((((1, 5),)), ((1, 4), (6, 3)), ((2, 6), (5, 1), (3, 4)))
    long = 8

    def begin(self) -> None:
        self.over = False
        if self.won:
            return
        rails = self.maps[self.stage] if isinstance(self.maps[self.stage][0], tuple) else (self.maps[self.stage],)
        self.stands, self.wanted = [at for at, _to in rails], [to for _at, to in rails]
        self.cells, self.her = np.full((3 * len(rails) + 1, self.long + 2), "."), None

    def over_it(self, picture: np.ndarray) -> None:
        for number, (at, to) in enumerate(zip(self.stands, self.wanted, strict=True)):
            row = 3 * number + 2
            for across in range(1, self.long + 1):
                self.put(picture, (row, across), 3)
            self.put(picture, (row, 0), OTHER)
            self.put(picture, (row, self.long + 1), OTHER)
            self.put(picture, (row - 1, to), GOAL)
            self.put(picture, (row, at), HER)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        if cell is not None and cell[0] % 3 == 2 and cell[0] // 3 < len(self.stands):
            number = cell[0] // 3
            by = -1 if cell[1] == 0 else 1 if cell[1] == self.long + 1 else 0
            self.stands[number] = min(max(self.stands[number] + by, 1), self.long)
        return self.stands == self.wanted


class Catch(Waits):
    """A thing that goes a step away from her at every other act of hers; she has to come onto it."""

    maps = ("######### #@......# #.......# #...f...# #.......# #########", "########## #@...#...# #.....f..# #....#...# ##########")
    colours = {**Waits.colours, "f": GROUND}

    def begun(self) -> None:
        self.foe, self.beat = self.where("f")[0], 0

    def over_it(self, picture: np.ndarray) -> None:
        self.put(picture, self.foe, GOAL)
        self.put(picture, self.her, HER)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        if self.at(to := self.on(self.her, key)) != "#":
            self.her = to
        if self.her == self.foe:
            return True
        self.beat ^= 1
        if self.beat:
            far = lambda at: abs(at[0] - self.her[0]) + abs(at[1] - self.her[1])  # noqa: E731
            ways = [to for key in ("up", "down", "left", "right") if self.at(to := self.on(self.foe, key)) != "#"]
            best = max(ways, key=far, default=self.foe)
            if far(best) > far(self.foe):
                self.foe = best
        return False


class Told(Waits):
    """Dots at the top say how many of the squares below are to be filled; which of them is all one."""

    keys, presses = (), True
    maps = ("3", "5", "2")

    def begin(self) -> None:
        self.over = False
        if self.won:
            return
        self.many = int(self.maps[self.stage])
        self.cells, self.her, self.full = np.full((5, 13), "."), None, set()

    def over_it(self, picture: np.ndarray) -> None:
        for number in range(self.many):
            self.put(picture, (0, 2 * number + 1), HER, 1)
        for number in range(6):
            self.put(picture, (3, 2 * number + 1), MARK if number in self.full else 3)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        if cell is not None and cell[0] == 3 and cell[1] % 2:
            self.full ^= {cell[1] // 2}
        return len(self.full) == self.many


STILL_MORE: dict[str, Callable[[], Waits]] = {
    "mirrored": Mirrored, "keys": Keys, "plate": Plate, "flips": Flips, "dyed": Dyed, "heights": Heights, "halves": Halves, "knobs": Knobs,
    "catch": Catch, "told": Told}
