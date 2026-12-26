"""A third set of small worlds that wait, of kinds the first two do not have, written to count once more what her player makes of
worlds it was not built with.
"""
from __future__ import annotations

from collections.abc import Callable

import numpy as np

from tests.fixtures.worlds_that_wait import (
    BAD,
    GOAL,
    GROUND,
    HER,
    MARK,
    OTHER,
    STEP,
    THING,
    WALL,
    Waits,
)

LOOK = {"a": MARK, "b": OTHER, "c": THING, "d": BAD}


class Pipes(Waits):
    """A press turns a piece of pipe a quarter. A line all the way from the one end to the other ends the stage."""

    keys, presses, wide = (), True, 5
    #: By the letter: the sides a piece is open to. The case and place of the ends are fixed.
    sides = {"I": "ud", "L": "ur"}
    maps = ("SIIE ....", "SIL. ..I. ..LE", "SL.. .I.. .LIE")
    turned = {"u": "r", "r": "d", "d": "l", "l": "u"}

    def begun(self) -> None:
        self.open = {cell: self.sides[letter] for cell, letter in np.ndenumerate(self.cells) if letter in self.sides}

    def draw(self) -> np.ndarray:
        rows, columns = self.cells.shape if not self.won else (4, 4)
        picture = np.zeros((rows * 5 + 4, columns * 5 + 4), np.int16)
        for cell, letter in np.ndenumerate(self.cells) if not self.won else ():
            down, across = cell[0] * 5 + 2, cell[1] * 5 + 2
            if letter in "SE":
                picture[down:down + 5, across:across + 5] = GOAL if letter == "E" else HER
            elif cell in self.open:
                picture[down:down + 5, across:across + 5] = 1
                picture[down + 2, across + 2] = MARK
                for side in self.open[cell]:
                    way = STEP[{"u": "up", "d": "down", "l": "left", "r": "right"}[side]]
                    for far in (1, 2):
                        picture[down + 2 + way[0] * far, across + 2 + way[1] * far] = MARK
        return picture

    def act(self, key: str, at: tuple[int, int] | None = None) -> None:
        super().act(key, None if at is None else (at[0] - 2, at[1] - 2))

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        if cell in self.open:
            self.open[cell] = "".join(self.turned[side] for side in self.open[cell])
        return self._joined()

    def _joined(self) -> bool:
        ways = {"u": (-1, 0), "d": (1, 0), "l": (0, -1), "r": (0, 1)}
        back = {"u": "d", "d": "u", "l": "r", "r": "l"}
        at, end = self.where("S")[0], self.where("E")[0]
        seen, edge = {at}, [at]
        while edge:
            at = edge.pop()
            for side in self.open.get(at, "udlr"):
                to = at[0] + ways[side][0], at[1] + ways[side][1]
                if to in seen or (to != end and back[side] not in self.open.get(to, "")):
                    continue
                if to == end:
                    return True
                seen.add(to)
                edge.append(to)
        return False


class Merge(Waits):
    """Each key sends every piece as far as it goes; two alike that meet become one. One piece left ends the stage."""

    maps = ("...... ..a..a ...... ......", "a....a ...... ...... a.....", "a..#.. ...... a...#. ....a.")

    def over_it(self, picture: np.ndarray) -> None:
        for cell in self.where("a"):
            self.put(picture, cell, MARK, 1)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        way = STEP[key]
        for at in sorted(self.where("a"), key=lambda one: -(one[0] * way[0] + one[1] * way[1])):
            self.cells[at] = "."
            to = at
            while self.at(self.on(to, key)) == ".":
                to = self.on(to, key)
            if self.at(self.on(to, key)) != "a":
                self.cells[to] = "a"
        return len(self.where("a")) == 1


class Copy(Waits):
    """A press puts a piece down or takes it up. The same picture as the one beside it ends the stage."""

    keys, presses = (), True
    maps = ("######### #a..#...# #.a.#...# #..a#...# #########", "######### #aa.#...# #.a.#..a# #.aa#...# #########",
            "########### #.aa.#....# #a..a#a...# #.aa.#....# ###########")

    def over_it(self, picture: np.ndarray) -> None:
        for cell in self.where("a"):
            self.put(picture, cell, MARK, 1)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        half = self.cells.shape[1] // 2
        if cell is None or cell[1] <= half or self.at(cell) not in ".a":
            return False
        self.cells[cell] = "a" if self.cells[cell] == "." else "."
        return bool((self.cells[1:-1, 1:half] == self.cells[1:-1, half + 1:-1]).all())


class Paint(Waits):
    """She takes on the colour of what she steps on, and a door lets through only its own."""

    maps = ("########### #@..a...#G# #.......A.# #..b....#.# ###########", "############ #..a..#...G# #@.....B...# ####b.###### ############".replace("####b.######", "#...b.#....#"),
            "############ #@.a.#...#.# #....A.b.BG# #....#...#.# ############")
    colours = {**Waits.colours, "A": MARK, "B": OTHER}

    def begun(self) -> None:
        self.colour = HER

    def over_it(self, picture: np.ndarray) -> None:
        for letter in "ab":
            for cell in self.where(letter):
                self.put(picture, cell, LOOK[letter], 1)
        self.put(picture, self.her, self.colour)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        to = self.on(self.her, key)
        what = self.at(to)
        if what != "#" and not (what in "AB" and LOOK[what.lower()] != self.colour):
            self.her = to
            self.colour = LOOK.get(what, self.colour)
        return self.at(self.her) == "G"


class Dark(Waits):
    """Only what is near her can be seen."""

    maps = ("############ #@.........# #.########.# #.....#....# #.###.#.##.# #...#.#G...# ############",
            "############ #....#.....# #.##.#.###.# #.#..#...#.# #.#.####.#.# #G#...@..#.# ############",)

    def draw(self) -> np.ndarray:
        picture = super().draw()
        if not self.won:
            rows, columns = np.indices(picture.shape)
            far = np.maximum(abs(rows // self.wide - self.her[0]), abs(columns // self.wide - self.her[1]))
            picture[far > 2] = 13
        return picture

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        if self.at(to := self.on(self.her, key)) != "#":
            self.her = to
        return self.at(self.her) == "G"


class Scrolls(Waits):
    """She stays in the middle and the ground goes by."""

    maps = ("############### #@....#.......# #.###.#.#####.# #...#...#.....# ###.#####.###.# #.........#..G# ###############",
            "############### #......#......# #.####.#.####.# #.#..#...#..#.# #.#.G###.#..#.# #.#......#.@..# ###############")

    def draw(self) -> np.ndarray:
        whole = super().draw()
        if self.won:
            return whole
        around = np.pad(whole, 4 * self.wide, constant_values=WALL)
        down, across = self.her[0] * self.wide, self.her[1] * self.wide
        return around[down:down + 9 * self.wide, across:across + 9 * self.wide].copy()

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        if self.at(to := self.on(self.her, key)) != "#":
            self.her = to
        return self.at(self.her) == "G"


class Fill(Waits):
    """Boxes pushed into the water make ground of it."""

    maps = ("########## #@.....w.# #..b...wG# #......w.# ##########", "########### #......w..# #@.b..#w#.# #..b...w.G# #.......### ###########".replace("#.......###", "#......#..#"),)
    colours = {**Waits.colours, "w": 1}

    def begun(self) -> None:
        self.boxes = self.where("b")

    def over_it(self, picture: np.ndarray) -> None:
        for cell in self.boxes:
            self.put(picture, cell, THING)
        super().over_it(picture)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        to = self.on(self.her, key)
        if self.at(to) in "#w":
            return False
        if to in self.boxes:
            on = self.on(to, key)
            if self.at(on) == "#" or on in self.boxes:
                return False
            self.boxes.remove(to)
            if self.at(on) == "w":
                self.cells[on] = "."
            else:
                self.boxes.append(on)
        self.her = to
        return self.at(self.her) == "G"


class Switches(Waits):
    """Standing on a plate opens the wall of its colour and shuts the other."""

    maps = ("############ #@...A....G# #....#.....# #..a.#..... ############".replace("..... ", ".....# "),
            "############# #@..a#..b.#.# #....A....BG# #....#....#.# #############",
            "############# #..b.#...a#.# #@...B....AG# #....#....#.# #############")

    def begun(self) -> None:
        self.shut = {"A", "B"}

    def over_it(self, picture: np.ndarray) -> None:
        for letter, colour in (("a", MARK), ("b", OTHER)):
            for cell in self.where(letter):
                self.put(picture, cell, colour, 1)
            for cell in self.where(letter.upper()):
                self.put(picture, cell, colour)
                if letter.upper() not in self.shut:
                    self.put(picture, cell, GROUND, 1)
        super().over_it(picture)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        to = self.on(self.her, key)
        if self.at(to) != "#" and self.at(to) not in self.shut:
            self.her = to
            if self.at(to) in "ab":
                self.shut = {"A", "B"} - {self.at(to).upper()}
        return self.at(self.her) == "G"


class Same(Waits):
    """A press on a group of like pieces that touch takes them away, and the rest fall. An empty board ends the stage."""

    keys, presses = (), True
    maps = ("aab abb ccb", "abba abba ccdd", "abca abca addb cbbc cddc".replace("addb", "bddb"))

    def draw(self) -> np.ndarray:
        rows, columns = self.cells.shape if not self.won else (3, 3)
        picture = np.zeros((rows * 4 + 4, columns * 4 + 4), np.int16)
        for cell, letter in np.ndenumerate(self.cells) if not self.won else ():
            if letter in LOOK:
                picture[cell[0] * 4 + 2:cell[0] * 4 + 6, cell[1] * 4 + 2:cell[1] * 4 + 6] = LOOK[letter]
        return picture

    def act(self, key: str, at: tuple[int, int] | None = None) -> None:
        super().act(key, None if at is None else (at[0] - 2, at[1] - 2))

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        if cell is None or self.at(cell) not in LOOK:
            return False
        letter, group, edge = self.at(cell), {cell}, [cell]
        while edge:
            for way in STEP:
                if self.at(to := self.on(edge[-1], way)) == letter and to not in group:
                    group.add(to)
                    edge.insert(0, to)
            edge.pop()
        if len(group) < 2:
            return False
        for at in group:
            self.cells[at] = "."
        for column in range(self.cells.shape[1]):
            stay = [one for one in self.cells[:, column] if one != "."]
            self.cells[:, column] = ["."] * (self.cells.shape[0] - len(stay)) + stay
        return not any(one in LOOK for one in self.cells.ravel())


class Snake(Waits):
    """She leaves a wall behind her wherever she has been, and has to take everything."""

    maps = ("######## #@.o...# #......# #..o..o# ########", "######### #o..#..o# #...@...# #...#..o# #########".replace("#...#..o#", "#.......#"),)

    def over_it(self, picture: np.ndarray) -> None:
        for cell in self.where("o"):
            self.put(picture, cell, GOAL, 1)
        for cell in self.where("t"):
            self.put(picture, cell, OTHER)
        super().over_it(picture)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        if self.at(to := self.on(self.her, key)) not in "#t":
            self.cells[self.her] = "t"
            self.her = to
            if self.at(to) == "o":
                self.cells[to] = "."
        return not self.where("o")


YET_MORE: dict[str, Callable[[], Waits]] = {kind.__name__.lower(): kind for kind in (Pipes, Merge, Copy, Paint, Dark, Scrolls, Fill, Switches, Same, Snake)}
