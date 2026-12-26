"""A second set of small worlds that wait, of other kinds than the first: written after her player and before it had seen any of
them, to count what it makes of what it was not built with.
"""
from __future__ import annotations

from collections.abc import Callable

import numpy as np

from tests.fixtures.worlds_that_wait import BAD, GROUND, HER, MARK, OTHER, STEP, THING, Waits


class Cover(Waits):
    """Every place she stands on is painted; all of the floor painted ends the stage."""

    maps = ("####### #@....# #.###.# #.....# #######", "####### #..@..# #.#.#.# #.....# #######", "######## #@.....# #.##.#.# #.##.#.# #......# ########")

    def begun(self) -> None:
        self.painted = {self.her}

    def over_it(self, picture: np.ndarray) -> None:
        for cell in self.painted:
            self.put(picture, cell, MARK)
        super().over_it(picture)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        if self.at(to := self.on(self.her, key)) != "#":
            self.her = to
        self.painted.add(self.her)
        return len(self.painted) == int((self.cells != "#").sum())


class Falls(Waits):
    """She falls until something is under her; up is a jump of two."""

    maps = ("########## #........# #........# #@..#..G.# ##########", "########## #......G.# #....###.# #@..#....# ##########",
            "########### #........G# #......#### #....##...# #@.##.....# ###########")

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        if key == "up" and self.at(self.on(self.her, "down")) == "#":
            for _ in range(2):
                if self.at(to := self.on(self.her, "up")) != "#":
                    self.her = to
            return self.at(self.her) == "G"
        if key in ("left", "right") and self.at(to := self.on(self.her, key)) != "#":
            self.her = to
        if self.at(self.her) != "G" and self.at(to := self.on(self.her, "down")) != "#":
            self.her = to
        return self.at(self.her) == "G"


class Pads(Waits):
    """Stepping on a pad sends her to the other pad."""

    maps = ("########## #@..p#...# #....#.p.# #....#..G# ##########", "########## #G..#p...# #.p.#....# #...#...@# ##########",
            "########### #@.p#.p#..# #...#..#.G# #...#..#..# ###########".replace(".p#..#", "..#.p#"))
    colours = {**Waits.colours, "p": OTHER}

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        if self.at(to := self.on(self.her, key)) != "#":
            self.her = to
            if self.at(to) == "p":
                self.her = next((other for other in self.where("p") if other != to), to)
        return self.at(self.her) == "G"


class Hunted(Waits):
    """Something goes a step to and fro at each act of hers and ends the stage where they meet."""

    maps = ("########## #@.......# #.######.# #e......G# ##########", "########## #........# #@##e###G# #........# ##########",
            "########## #@...e..G# #........# ##########")

    def begun(self) -> None:
        self.foe, self.way = self.where("e")[0], "right"

    def over_it(self, picture: np.ndarray) -> None:
        self.put(picture, self.foe, BAD)
        super().over_it(picture)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        before = self.her
        if self.at(to := self.on(self.her, key)) != "#":
            self.her = to
        was = self.foe
        if self.at(self.on(self.foe, self.way)) == "#":
            self.way = "left" if self.way == "right" else "right"
        if self.at(to := self.on(self.foe, self.way)) != "#":
            self.foe = to
        self.over = self.foe == self.her or (self.foe == before and self.her == was)
        return self.at(self.her) == "G" and not self.over


class Fuel(Waits):
    """A bar at the bottom runs down with every act; empty, the stage is lost. Something on the way fills it."""

    maps = ("########### #@...#...G# #.##.#.#### #....f....# ###########", "########### #G#f....#.# #.#.###.#.# #...#.....# #.#...#.@.# ###########",)
    most = 16

    def begun(self) -> None:
        self.left = self.most

    def over_it(self, picture: np.ndarray) -> None:
        for cell in self.where("f"):
            self.put(picture, cell, THING, 1)
        picture[-1, :] = 3
        picture[-1, : 2 * self.left] = 15
        super().over_it(picture)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        if self.at(to := self.on(self.her, key)) != "#":
            self.her = to
        self.left -= 1
        if self.at(self.her) == "f":
            self.left = self.most
            self.cells[self.her] = "."
        self.over = self.left <= 0
        return self.at(self.her) == "G"


class Swap(Waits):
    """Press one piece and then another: they change places. The order wanted is shown above."""

    keys, presses, wide = (), True, 6
    maps = (".abc. ..... .bac.", ".abcd. ...... .dbca.", ".abcde. ....... .cabed.")
    look = {"a": MARK, "b": OTHER, "c": THING, "d": BAD, "e": 3}

    def begun(self) -> None:
        self.held = None

    def draw(self) -> np.ndarray:
        picture = np.zeros((24, 48), np.int16)
        for cell, letter in np.ndenumerate(self.cells) if not self.won else ():
            if letter in self.look:
                self.put(picture, cell, self.look[letter], 2 if cell[0] == 0 else 1)
        if self.held is not None:
            inside = picture[self.held[0] * 6:self.held[0] * 6 + 6, self.held[1] * 6:self.held[1] * 6 + 6]
            inside[inside == GROUND] = 15
        return picture

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        if cell is None or cell[0] != 2 or self.at(cell) not in self.look:
            self.held = None
            return False
        if self.held is None:
            self.held = cell
            return False
        self.cells[cell], self.cells[self.held] = self.cells[self.held], self.cells[cell]
        self.held = None
        return list(self.cells[0]) == list(self.cells[2])


class Fifteen(Waits):
    """A piece beside the gap goes into it when pressed. The order wanted is shown beside it."""

    keys, presses, wide = (), True, 5
    maps = (".ab..ab. .c...*c.".replace("*", "."), ".ab..b.. .c...ac.", ".abc..ab.. .de...dec.")
    look = Swap.look

    def draw(self) -> np.ndarray:
        picture = np.zeros((20, 55), np.int16)
        half = self.cells.shape[1] // 2
        for cell, letter in np.ndenumerate(self.cells) if not self.won else ():
            if letter in self.look:
                down, across = cell[0] * 5 + 5, cell[1] * 5
                picture[down + 1:down + 4, across + 1:across + 4] = self.look[letter] if cell[1] < half else GROUND
                if cell[1] >= half:
                    picture[down:down + 5, across:across + 5] = self.look[letter]
        return picture

    def act(self, key: str, at: tuple[int, int] | None = None) -> None:
        super().act(key, None if at is None else (at[0] - 5, at[1]))

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        half = self.cells.shape[1] // 2
        rows, columns = self.cells.shape
        if cell is None or not (0 <= cell[0] < rows and half < cell[1] < columns) or self.cells[cell] == ".":
            return False
        for way in STEP:
            to = self.on(cell, way)
            if 0 <= to[0] < rows and half < to[1] < columns - 1 and self.cells[to] == ".":
                self.cells[to], self.cells[cell] = self.cells[cell], "."
                break
        return [list(row[1:half]) for row in self.cells] == [list(row[half + 1:2 * half]) for row in self.cells]


class Chosen(Waits):
    """Several things of hers: a press chooses which one the keys move. Each has its place."""

    presses = True
    maps = ("########## #a...#..A# #....#...# #b......B# ##########", "########## #a..B....# #........# #b..A....# ##########")
    look = {"a": THING, "b": OTHER}

    def begun(self) -> None:
        self.places = {one: self.where(one)[0] for one in "ab"}
        self.which = "a"

    def over_it(self, picture: np.ndarray) -> None:
        for one, colour in self.look.items():
            self.put(picture, self.where(one.upper())[0], colour)
            self.put(picture, self.where(one.upper())[0], GROUND, 1)
        for one, cell in self.places.items():
            self.put(picture, cell, self.look[one])
            if one == self.which:
                self.put(picture, cell, HER, 1)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        if cell is not None:
            self.which = next((one for one, at in self.places.items() if at == cell), self.which)
        elif self.at(to := self.on(self.places[self.which], key)) != "#" and to not in self.places.values():
            self.places[self.which] = to
        return all(self.where(one.upper())[0] == at for one, at in self.places.items())


class Turned(Waits):
    """Space turns her thing a quarter; it has to lie in the hollow cut for it."""

    keys = ("up", "down", "left", "right", "space")
    maps = ("............ .@.......... ............ ........HHHH ........H.HH ........H..H ........HHHH",
            "............ ......@..... ............ HHHH........ H..H........ HH.H........ HHHH........")
    wide = 3
    colours = {**Waits.colours, "H": OTHER}

    def begun(self) -> None:
        self.cut = [(0, 0), (1, 0), (1, 1)]
        if self.stage:
            self.cut = [(0, 0), (0, 1), (1, 0)]

    def _cells(self, at: tuple[int, int]) -> list[tuple[int, int]]:
        return [(at[0] + down, at[1] + across) for down, across in self.cut]

    def over_it(self, picture: np.ndarray) -> None:
        for cell in self._cells(self.her):
            self.put(picture, cell, HER)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        cut = self.cut
        if key == "space":
            self.cut = [(across, 1 - down) for down, across in self.cut]
            to = self.her
        else:
            to = self.on(self.her, key)
        if any(self.at(one) in "#" for one in self._cells(to)):
            self.cut = cut
            return False
        self.her = to
        hollow = {(down, across) for down, across in self.where(".") if any(self.at((down, beside)) == "H" for beside in range(across))
                  and any(self.at((down, beside)) == "H" for beside in range(across + 1, self.cells.shape[1]))}
        return set(self._cells(to)) == hollow


class Order(Waits):
    """Press the pieces in the order of the row above; a wrong one begins the row again."""

    keys, presses, wide = (), True, 6
    maps = (".abc. ..... .cab.", ".cadb. ...... .abcd.", ".debca. ....... .abcde.")
    look = Swap.look

    def begun(self) -> None:
        self.done = 0

    def draw(self) -> np.ndarray:
        picture = np.zeros((24, 48), np.int16)
        for cell, letter in np.ndenumerate(self.cells) if not self.won else ():
            if letter in self.look:
                self.put(picture, cell, self.look[letter], 2 if cell[0] == 0 else 1)
        if not self.won and self.done:
            picture[8, 6:6 + 6 * self.done] = 15
        return picture

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        if cell is None or cell[0] != 2 or self.at(cell) not in self.look:
            return False
        wanted = [letter for letter in self.cells[0] if letter in self.look]
        self.done = self.done + 1 if self.cells[cell] == wanted[self.done] else 0
        return self.done == len(wanted)


MORE: dict[str, Callable[[], Waits]] = {kind.__name__.lower(): kind for kind in (Cover, Falls, Pads, Hunted, Fuel, Swap, Fifteen, Chosen, Turned, Order)}
