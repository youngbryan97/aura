"""A fifth set of small worlds that wait, of kinds none of the first four has: written before her player had seen any of them, to
count what it makes of what it was not built with.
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
    Waits,
)


class Pulled(Waits):
    """A space takes hold of the box beside her or lets it go; held, it goes where she goes. It has to come to the mark."""

    keys = ("up", "down", "left", "right", "space")
    maps = ("########## #@.b...M.# #........# ##########", "########## #b...#..M# #....#...# #.@......# ##########")
    colours = {**Waits.colours, "b": GROUND, "M": MARK}

    def begun(self) -> None:
        self.box, self.held = self.where("b")[0], False

    def over_it(self, picture: np.ndarray) -> None:
        self.put(picture, self.box, OTHER if self.held else THING)
        self.put(picture, self.her, HER)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        if key == "space":
            beside = abs(self.box[0] - self.her[0]) + abs(self.box[1] - self.her[1]) == 1
            self.held = beside and not self.held
            return False
        to, box = self.on(self.her, key), self.on(self.box, key)
        if self.held and self.at(to) != "#" and self.at(box) != "#":
            self.her, self.box = to, box
        elif not self.held and self.at(to) != "#" and to != self.box:
            self.her = to
        return self.at(self.box) == "M" and not self.held


class Tumbled(Waits):
    """Each key turns the whole room a quarter, and what lies loose in it falls. It has to fall into the hollow."""

    keys = ("left", "right")
    maps = ("######## #o.....# #......# #...#..# #......# #.#....# #.....G# ########", "######## #...#G.# #......# #.#....# #o...#.# #......# #..#...# ########")
    colours = {**Waits.colours, "o": GROUND}

    def begun(self) -> None:
        self.loose = self.where("o")[0]
        self.cells[self.loose] = "."
        self._falls()

    def _falls(self) -> None:
        while self.at(to := (self.loose[0] + 1, self.loose[1])) != "#" and self.at(self.loose) != "G":
            self.loose = to

    def over_it(self, picture: np.ndarray) -> None:
        self.put(picture, self.loose, THING)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        side = self.cells.shape[0] - 1
        down, across = self.loose
        self.cells = np.rot90(self.cells, 1 if key == "left" else -1).copy()
        self.loose = (side - across, down) if key == "left" else (across, side - down)
        self._falls()
        return self.at(self.loose) == "G"


class Beams(Waits):
    """A light goes out from its lamp; a press tips a mirror the other way. The light has to come to the far lamp."""

    keys, presses = (), True
    maps = ("######### L.../...# #.......# #.......# #.../...T #########", "########## L.../....# #........# #...\\..\\.# #........# #....../.T ##########")
    colours = {**Waits.colours, "L": MARK, "T": GOAL, "/": GROUND, "\\": GROUND}

    def _light(self) -> list[tuple[int, int]]:
        at, way, been = self.where("L")[0], (0, 1), []
        while len(been) < 200:
            at = at[0] + way[0], at[1] + way[1]
            what = self.at(at)
            if what == "#":
                return been
            been.append(at)
            if what == "T":
                return been
            if what in "/\\":
                way = (-way[1], -way[0]) if what == "/" else (way[1], way[0])
        return been

    def over_it(self, picture: np.ndarray) -> None:
        for at in self._light():
            if self.at(at) == ".":
                self.put(picture, at, HER, 1)
        for letter in "/\\":
            for down, across in self.where(letter):
                for step in range(self.wide):
                    picture[down * self.wide + step, across * self.wide + (self.wide - 1 - step if letter == "/" else step)] = THING

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        if cell is not None and self.at(cell) in "/\\":
            self.cells[cell] = "\\" if self.cells[cell] == "/" else "/"
        light = self._light()
        return bool(light) and self.at(light[-1]) == "T"


class Rolls(Waits):
    """A block twice as long as it is wide rolls over its edge at each key; it has to stand upright on the place."""

    maps = ("########## #@.....### #......G## ##.....### ##########", "########### #@....#...# ##........# #.#......G# #.......#.# #...#.#...# ###########")

    def begun(self) -> None:
        self.lies = (self.her,)

    def over_it(self, picture: np.ndarray) -> None:
        for cell in self.lies:
            self.put(picture, cell, THING if len(self.lies) == 1 else HER)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        way = STEP[key]
        first, last = self.lies[0], self.lies[-1]
        along = len(self.lies) == 2 and (last[0] - first[0], last[1] - first[1]) in (way, (-way[0], -way[1]))
        ahead = max(self.lies, key=lambda one: one[0] * way[0] + one[1] * way[1])
        if len(self.lies) == 1:
            to = tuple(sorted((self.on(ahead, key), self.on(self.on(ahead, key), key))))
        elif along:
            to = (self.on(ahead, key),)
        else:
            to = tuple(self.on(one, key) for one in self.lies)
        if all(self.at(one) != "#" for one in to):
            self.lies = to
        return len(self.lies) == 1 and self.at(self.lies[0]) == "G"


class Blinks(Waits):
    """Some of the floor is there only at every other act. What stands on it as it goes has lost."""

    maps = ("######### #@.a.b.G# #########", "########## #@.ab.b..# ######.### #G.b.a...# ##########")
    colours = {**Waits.colours, "a": 3, "b": 3}

    def begun(self) -> None:
        self.beat = 0

    def _there(self, cell: tuple[int, int]) -> bool:
        return self.at(cell) not in "ab" or (self.at(cell) == "a") == (self.beat == 1)

    def over_it(self, picture: np.ndarray) -> None:
        for cell in (*self.where("a"), *self.where("b")):
            self.put(picture, cell, 3 if self._there(cell) else BAD)
        self.put(picture, self.her, HER)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        if self.at(to := self.on(self.her, key)) != "#":
            self.her = to
        self.beat ^= 1
        self.over = not self._there(self.her)
        return self.at(self.her) == "G"


class Rises(Waits):
    """Water comes on by a step at every other act. She has to be out before it reaches her."""

    maps = ("############ #w....@...G# #.######...# #..........# ############", "############ #w.##......# #...#.####.# #...@.#..#.# #.#.#...G..# ############")
    colours = {**Waits.colours, "w": MARK}

    def begun(self) -> None:
        self.beat = 0

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        if self.at(to := self.on(self.her, key)) != "#":
            self.her = to
        self.beat ^= 1
        if self.at(self.her) == "G":
            return True
        if not self.beat:
            for wet in self.where("w"):
                for way in STEP:
                    if self.at(to := self.on(wet, way)) in ".@":
                        self.cells[to] = "w"
        self.over = self.at(self.her) == "w"
        return False


class Floods(Waits):
    """A press on one of the pots gives its colour to the corner and to all of that colour it touches. One colour ends the stage."""

    keys, presses = (), True
    maps = ("aabb abbb aabc bbcc #### a.bc", "abcab aabbc ccabb bacca ##### a.b.c", "abcabc bbccaa cabbac aaccbb bcaabc ###### a..b.c")
    colours = {**Waits.colours, "a": HER, "b": THING, "c": GOAL}

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        rows = self.cells.shape[0]
        if cell is None or cell[0] != rows - 1 or self.at(cell) not in "abc":
            return False
        old, new = self.at((0, 0)), self.at(cell)
        edge = [(0, 0)] if new != old else []
        while edge:
            at = edge.pop()
            if at[0] < rows - 2 and self.at(at) == old:
                self.cells[at] = new
                edge += [self.on(at, way) for way in STEP]
        return len(set(self.cells[:-2].ravel().tolist())) == 1


class Towers(Waits):
    """A press on a peg lifts its top ring, a press on another sets it down there, never on a smaller one. All on the last peg ends it."""

    keys, presses = (), True
    maps = ("2", "3")

    def begin(self) -> None:
        self.over = False
        if self.won:
            return
        self.many, self.her, self.up = int(self.maps[self.stage]), None, None
        self.pegs: list[list[int]] = [list(range(self.many, 0, -1)), [], []]
        self.cells = np.full((7, 15), ".")
        self.cells[6] = "#"

    def over_it(self, picture: np.ndarray) -> None:
        for number, peg in enumerate(self.pegs):
            middle = (5 * number + 2) * self.wide + 2
            picture[2 * self.wide:6 * self.wide, middle - 1:middle + 1] = OTHER
            for height, ring in enumerate(peg):
                down = (5 - height) * self.wide
                picture[down:down + 3, middle - 2 * ring - 1:middle + 2 * ring + 1] = (THING, HER, MARK)[ring - 1]
        if self.up is not None:
            number, ring = self.up
            middle = (5 * number + 2) * self.wide + 2
            picture[2:5, middle - 2 * ring - 1:middle + 2 * ring + 1] = (THING, HER, MARK)[ring - 1]

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        if cell is None or not 0 <= cell[1] < 15:
            return False
        peg = self.pegs[cell[1] // 5]
        if self.up is None:
            if peg:
                self.up = cell[1] // 5, peg.pop()
        elif not peg or peg[-1] > self.up[1]:
            peg.append(self.up[1])
            self.up = None
        return len(self.pegs[2]) == self.many


class Shoots(Waits):
    """A space sends a shot the way she last went. Every target has to be hit; crates stop a shot and are broken by it."""

    keys = ("up", "down", "left", "right", "space")
    maps = ("########## #@.....t.# #........# ##########", "########## #....#..t# #@..c.#..# #....#.t.# #........# ##########")
    colours = {**Waits.colours, "t": BAD, "c": THING}

    def begun(self) -> None:
        self.way = "right"

    def over_it(self, picture: np.ndarray) -> None:
        self.put(picture, self.her, HER)
        (down, across), (step_down, step_across) = self.her, STEP[self.way]
        middle = down * self.wide + 1 + step_down, across * self.wide + 1 + step_across
        picture[middle[0]:middle[0] + 2, middle[1]:middle[1] + 2] = OTHER

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        if key != "space":
            self.way = key
            if self.at(to := self.on(self.her, key)) == ".":
                self.her = to
            elif self.at(to) == "@":
                self.her = to
            return False
        at = self.on(self.her, self.way)
        while self.at(at) in ".@":
            at = self.on(at, self.way)
        if self.at(at) in "tc":
            self.cells[at] = "."
        return not self.where("t")


class Rows(Waits):
    """A press on an arrow sends its whole row or column round by one. The order wanted is shown beside it."""

    keys, presses = (), True
    maps = ("abc/bca/cab:1r", "aab/bba/abb:0r2d", "abc/cab/bca:1r0d")

    def begin(self) -> None:
        self.over = False
        if self.won:
            return
        wanted, turns = self.maps[self.stage].split(":")
        self.her = None
        self.wanted = np.array([list(row) for row in wanted.split("/")])
        self.board = self.wanted.copy()
        for number, way in zip(turns[::2], turns[1::2], strict=True):
            self._turn(int(number), way == "r", -1)
        self.cells = np.full((4, 9), ".")
        self.cells[:, 4] = "#"

    def _turn(self, number: int, row: bool, by: int) -> None:
        if row:
            self.board[number] = np.roll(self.board[number], by)
        else:
            self.board[:, number] = np.roll(self.board[:, number], by)

    def over_it(self, picture: np.ndarray) -> None:
        colours = {"a": HER, "b": THING, "c": GOAL}
        for down in range(3):
            self.put(picture, (down + 1, 0), OTHER, 1)
            self.put(picture, (0, down + 1), OTHER, 1)
            for across in range(3):
                self.put(picture, (down + 1, across + 1), colours[str(self.board[down, across])])
                self.put(picture, (down + 1, across + 6), colours[str(self.wanted[down, across])])

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        if cell is not None and cell[1] == 0 and 1 <= cell[0] <= 3:
            self._turn(cell[0] - 1, True, 1)
        elif cell is not None and cell[0] == 0 and 1 <= cell[1] <= 3:
            self._turn(cell[1] - 1, False, 1)
        return bool((self.board == self.wanted).all())


FIFTH: dict[str, Callable[[], Waits]] = {
    "pulled": Pulled, "tumbled": Tumbled, "beams": Beams, "rolls": Rolls, "blinks": Blinks, "rises": Rises, "floods": Floods, "towers": Towers,
    "shoots": Shoots, "rows": Rows}
