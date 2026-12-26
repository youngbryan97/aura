"""A tenth set of small worlds that wait, written before her player had met any of them: a frame that chooses tiles, one who grows and
shrinks, a crew to choose from, a room that turns over, crates that crush, cars in a yard, colours that spread, pegs that jump, one
larger than the squares of her world, blocks that stick, pots that mix and copies left standing.

Nobody tells her what one is for. They copy no published game.
"""
from __future__ import annotations

import numpy as np

from tests.fixtures.worlds_that_wait import BAD, GROUND, HER, MARK, OTHER, STEP, THING, WALL, Waits

RED, BLUE, MIXED, PALE = 2, 1, 13, 3
#: What each letter of a tile or a thing is drawn in.
DRAWN = {"0": 12, "1": 11, "2": 6, "r": 12, "s": 11, "t": 6}


class Cursor(Waits):
    """A frame goes from tile to tile, and a space gives the one it is on the next of three colours. How they are to be is shown beside."""

    keys = ("up", "down", "left", "right", "space")
    maps = ("####### #00#sr# #10#rs# #######", "######### #010#tsr# #102#rrs# #########")
    colours = {**Waits.colours, **DRAWN}
    next = {"0": "1", "1": "2", "2": "0"}
    same = {"0": "r", "1": "s", "2": "t"}

    def begun(self) -> None:
        self.her = (1, 1)

    def over_it(self, picture: np.ndarray) -> None:
        self.put(picture, self.her, HER)
        self.put(picture, self.her, self.colours[self.at(self.her)], 1)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        if key == "space":
            self.cells[self.her] = self.next[self.at(self.her)]
        elif self.at(to := self.on(self.her, key)) in "012":
            self.her = to
        board, shown = ([[str(one) for one in row if str(one) in letters] for row in self.cells[1:-1]] for letters in ("012", "rst"))
        return [[self.same[one] for one in row] for row in board] == shown


class Grows(Waits):
    """The one thing makes her large and another small again. Large she goes through what is cracked, small through what is narrow."""

    maps = ("######### #@..#..G# #.o.b...# #########", "########### #@.o.b..#G# ######.m#.# ######..n.# ###########")
    colours = {**Waits.colours, "b": PALE, "n": WALL}

    def begun(self) -> None:
        self.large = False

    def over_it(self, picture: np.ndarray) -> None:
        for letter, colour in (("o", THING), ("m", OTHER)):
            for cell in self.where(letter):
                self.put(picture, cell, colour, 1)
        for cell in self.where("n"):
            picture[cell[0] * 4 + 1:cell[0] * 4 + 3, cell[1] * 4:cell[1] * 4 + 4] = GROUND
        self.put(picture, self.her, HER, 0 if self.large else 1)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        to = self.on(self.her, key)
        there = self.at(to)
        if there == "#" or (there == "b" and not self.large) or (there == "n" and self.large):
            return False
        self.her = to
        if there in "om":
            self.large = there == "o"
        if there in "omb":
            self.cells[to] = "."
        return there == "G"


class Crew(Waits):
    """A press on one of them makes the keys go for that one. Each has a place of its own colour to be at."""

    presses = True
    maps = ("######### #A..#..b# #...#...# #B.....a# #########", "########## #A.c.#..a# #..#.#.#b# #B.#...#.# #C...#...# ##########")
    colours = {**Waits.colours, "a": GROUND, "b": GROUND, "c": GROUND, "A": GROUND, "B": GROUND, "C": GROUND}
    looks = {"A": HER, "B": THING, "C": MARK}

    def begun(self) -> None:
        self.stand = {one: self.where(one)[0] for one in "ABC" if self.where(one)}
        self.chosen = "A"

    def over_it(self, picture: np.ndarray) -> None:
        for one in self.stand:
            self.put(picture, self.where(one.lower())[0], self.looks[one])
            self.put(picture, self.where(one.lower())[0], GROUND, 1)
        for one, cell in self.stand.items():
            self.put(picture, cell, self.looks[one])
        self.put(picture, self.stand[self.chosen], BAD, 1)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        if cell is not None:
            self.chosen = next((one for one, at in self.stand.items() if at == cell), self.chosen)
            return False
        if key in STEP and self.at(to := self.on(self.stand[self.chosen], key)) != "#" and to not in self.stand.values():
            self.stand[self.chosen] = to
        return all(at == self.where(one.lower())[0] for one, at in self.stand.items())


class Upside(Waits):
    """She falls until something is under her, and a space turns up and down about."""

    keys = ("left", "right", "space")
    maps = ("########## #...##...# #....#.#.# #@.#...#G# ##########", "########### #...#....G# #.#.#.#.### #.#...#...# #@######### ###########")

    def begun(self) -> None:
        self.falls = "down"

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        if key == "space":
            self.falls = "up" if self.falls == "down" else "down"
        elif key in STEP and self.at(to := self.on(self.her, key)) != "#":
            self.her = to
        while self.at(self.her) != "G" and self.at(to := self.on(self.her, self.falls)) != "#":
            self.her = to
        return self.at(self.her) == "G"


class Crush(Waits):
    """A crate pushed onto a guard is the end of him. The gate opens once there is none left. To walk into one is to begin again."""

    maps = ("########## #@.c.g.DG# #........# ##########", "########## #@...c.g.# #.##.#.### #.c..#.DG# #..g.....# ##########")
    colours = {**Waits.colours, "c": THING, "g": BAD, "D": WALL}

    def over_it(self, picture: np.ndarray) -> None:
        for cell in self.where("D"):
            self.put(picture, cell, MARK, 1)
        super().over_it(picture)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        to = self.on(self.her, key)
        if self.at(to) in "#D":
            return False
        if self.at(to) == "c":
            beyond = self.on(to, key)
            if self.at(beyond) not in ".g@":
                return False
            self.cells[beyond], self.cells[to] = "c", "."
        self.her = to
        self.over = self.at(to) == "g"
        if not self.where("g"):
            self.cells[self.cells == "D"] = "."
        return self.at(to) == "G"


class Yard(Waits):
    """Each long one goes only lengthwise, a step at a press on the end that is to go first. One of them has to come to the way out."""

    keys, presses = (), True
    maps = ("####### #..a..# #rra..G #..a..# #.....# #.....# #######", "####### #..a..# #rra..G #..a..# #..bb.# #.....# #######")
    colours = {**Waits.colours, "r": HER, "a": THING, "b": MARK}

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        if cell is None or self.at(cell) not in "rab":
            return False
        one = self.at(cell)
        long = self.where(one)
        lies = "across" if long[0][0] == long[-1][0] else "down"
        way = {("across", 0): "left", ("across", -1): "right", ("down", 0): "up", ("down", -1): "down"}.get(
            (lies, 0 if cell == long[0] else -1 if cell == long[-1] else 1))
        if way is None or self.at(to := self.on(cell, way)) not in ".G" or (self.at(to) == "G" and one != "r"):
            return False
        out = self.at(to) == "G"
        self.cells[to], self.cells[long[-1] if cell == long[0] else long[0]] = one, "."
        return out


class Spreads(Waits):
    """A press on a colour below gives it to the corner and to all that is one with it. The whole board has to come to be one."""

    keys, presses = (), True
    maps = ("###### #abba# #aabc# #ccba# ###### #abc.# ######", "####### #abcab# #bbaca# #cabbc# ####### #abc..# #######")
    colours = {**Waits.colours, "a": THING, "b": MARK, "c": OTHER}

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        if cell is None or cell[0] != 5 or self.at(cell) not in "abc":
            return False
        now, was, ahead = self.at(cell), self.at((1, 1)), [(1, 1)]
        while ahead and now != was:
            at = ahead.pop()
            if 1 <= at[0] <= 3 and self.at(at) == was:
                self.cells[at] = now
                ahead += [self.on(at, way) for way in STEP]
        return len({self.at((down, across)) for down in (1, 2, 3) for across in range(1, self.cells.shape[1] - 1)}) == 1


class Jumps(Waits):
    """A press picks a peg, another on a hole two further on has it jump there, and the one between is gone. One has to be left."""

    keys, presses = (), True
    maps = ("####### #.pp..# #######", "####### ##.p.## #.pp..# ##..p## #######")
    colours = {**Waits.colours, "p": GROUND}

    def begun(self) -> None:
        self.picked: tuple[int, int] | None = None

    def over_it(self, picture: np.ndarray) -> None:
        for cell in self.where("."):
            self.put(picture, cell, PALE, 1)
        for cell in self.where("p"):
            self.put(picture, cell, THING)
        if self.picked is not None:
            self.put(picture, self.picked, HER, 1)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        if cell is not None and self.at(cell) == "p":
            self.picked = cell
        elif cell is not None and self.at(cell) == "." and self.picked is not None:
            far = cell[0] - self.picked[0], cell[1] - self.picked[1]
            over = self.picked[0] + far[0] // 2, self.picked[1] + far[1] // 2
            if sorted(map(abs, far)) == [0, 2] and self.at(over) == "p":
                self.cells[cell], self.cells[over], self.cells[self.picked], self.picked = "p", ".", ".", None
        return len(self.where("p")) == 1


class Large(Waits):
    """She is two squares wide and high, looks the way she goes, and goes one square at a time. The gate opens for what lies about."""

    maps = ("########### #@....#...# #.....#...# #..#......# #..#.....k# #.....##### #......DGG# #......DGG# ###########",
            "############ #GGD......k# #GGD.......# ####..###### ###.....@..# ###........# ############")
    colours = {**Waits.colours, "D": THING}

    def begun(self) -> None:
        self.way = "right"

    def over_it(self, picture: np.ndarray) -> None:
        for cell in self.where("k"):
            self.put(picture, cell, THING, 1)
        down, across = self.her[0] * 4, self.her[1] * 4
        picture[down:down + 8, across:across + 8] = HER
        step = STEP[self.way]
        middle = down + 3 + 2 * step[0], across + 3 + 2 * step[1]
        picture[middle[0]:middle[0] + 2, middle[1]:middle[1] + 2] = OTHER

    def covers(self, at: tuple[int, int]) -> list[tuple[int, int]]:
        return [(at[0] + one, at[1] + two) for one in (0, 1) for two in (0, 1)]

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        self.way, to = key, self.on(self.her, key)
        if not any(self.at(one) in "#D" for one in self.covers(to)):
            self.her = to
        for one in self.covers(self.her):
            if self.at(one) == "k":
                self.cells[one] = "."
                self.cells[self.cells == "D"] = "."
        return all(self.at(one) == "G" for one in self.covers(self.her))


class Sticks(Waits):
    """What she comes beside sticks to her and goes with her from then on. Every place marked has to be under such a one."""

    maps = ("######### #@..s...# #.......# #....g..# #########", "########## #@..s....# #......#.# #.s....g.# #......g.# ##########")
    colours = {**Waits.colours, "s": GROUND, "g": GROUND}

    def begun(self) -> None:
        self.loose, self.stuck = set(self.where("s")), set()

    def over_it(self, picture: np.ndarray) -> None:
        for cell in self.where("g"):
            self.put(picture, cell, MARK)
            self.put(picture, cell, GROUND, 1)
        for cell in self.loose | {(self.her[0] + one, self.her[1] + two) for one, two in self.stuck}:
            self.put(picture, cell, THING)
        super().over_it(picture)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        to = self.on(self.her, key)
        with_her = {(to[0] + one, to[1] + two) for one, two in self.stuck} | {to}
        if any(self.at(one) == "#" or one in self.loose for one in with_her):
            return False
        self.her = to
        while near := {one for one in self.loose for way in STEP if self.on(one, way) in with_her}:
            self.loose -= near
            with_her |= near
        self.stuck = {(one[0] - to[0], one[1] - to[1]) for one in with_her - {to}}
        return set(self.where("g")) <= with_her - {to}


class Mixes(Waits):
    """She takes the colour of the pots she walks over, and two of them make a third. A door lets in only one of its own colour."""

    maps = ("########## #@.r..P.G# #..u..#..# ##########", "########### #@.r.R.P.G# #....#u#..# ###########")
    colours = {**Waits.colours, "R": RED, "P": MIXED}

    def begun(self) -> None:
        self.has: frozenset[str] = frozenset()

    def looks(self) -> int:
        return {"": HER, "r": RED, "u": BLUE}.get("".join(self.has), MIXED)

    def over_it(self, picture: np.ndarray) -> None:
        for letter, colour in (("r", RED), ("u", BLUE)):
            for cell in self.where(letter):
                self.put(picture, cell, colour, 1)
        self.put(picture, self.her, self.looks())

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        there = self.at(to := self.on(self.her, key))
        if there == "#" or (there in "RP" and self.colours[there] != self.looks()):
            return False
        self.her = to
        if there in "ru":
            self.has |= {there}
        return there == "G"


class Copies(Waits):
    """A space leaves one like her where she stands, twice at the most. The gate is open while every plate has somebody on it."""

    keys = ("up", "down", "left", "right", "space")
    maps = ("######### #@..p.DG# #.......# #########", "########## #@..p.#..# #.##..D.G# #...p.#..# ##########")
    colours = {**Waits.colours, "p": MARK, "D": THING}

    def begun(self) -> None:
        self.left: list[tuple[int, int]] = []

    def over_it(self, picture: np.ndarray) -> None:
        if self.open():
            for cell in self.where("D"):
                self.put(picture, cell, GROUND)
        for cell in self.left:
            self.put(picture, cell, HER)
            self.put(picture, cell, GROUND, 1)
        super().over_it(picture)

    def open(self) -> bool:
        return all(cell in (self.her, *self.left) for cell in self.where("p"))

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        if key == "space":
            if len(self.left) < 2 and self.her not in self.left:
                self.left.append(self.her)
        elif self.at(to := self.on(self.her, key)) != "#" and (self.at(to) != "D" or self.open()):
            self.her = to
        return self.at(self.her) == "G"


TENTH = {"cursor": Cursor, "grows": Grows, "crew": Crew, "upside": Upside, "crush": Crush, "yard": Yard, "spreads": Spreads, "jumps": Jumps,
         "large": Large, "sticks": Sticks, "mixes": Mixes, "copies": Copies}
