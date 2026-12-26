"""A twenty-second set: eleven ways of going that none of the earlier sets has.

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
    STEP,
    THING,
    WALL,
    Waits,
)

PALE, DARK = 10, 13
TILES = {"a": MARK, "b": OTHER, "c": THING}


class Magnified(Waits):
    """The small picture shows in single squares how the large board is to be. A press gives a cell the next colour."""

    keys, presses = (), True
    small = (("ab", "ba"), ("aba", "bba", "aab"), ("abca", "cabb", "bcaa"))
    maps = ("1", "2", "3")

    def begin(self) -> None:
        super().begin()
        if not self.won:
            self.wanted = np.array([list(row) for row in self.small[self.stage]])
            rows, columns = self.wanted.shape
            self.cells = np.full((rows + 1, columns + 3), "#")
            self.cells[:rows, 3:] = "a"
            self.of = "abc" if self.stage == 2 else "ab"

    colours = {**Waits.colours, **TILES}

    def over_it(self, picture: np.ndarray) -> None:
        rows, columns = self.wanted.shape
        picture[4:4 + rows, 4:4 + columns] = np.vectorize(TILES.get)(self.wanted)
        for row in range(rows):
            for column in range(columns):
                picture[row * 4, (3 + column) * 4:(4 + column) * 4] = WALL
                picture[row * 4:(row + 1) * 4, (3 + column) * 4] = WALL

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        if cell is None or self.at(cell) not in "abc":
            return False
        self.cells[cell] = self.of[(self.of.index(self.at(cell)) + 1) % len(self.of)]
        return bool((self.cells[:-1, 3:] == self.wanted).all())


class Cipher(Waits):
    """Each pair above says what stands for what. The row in the middle is to be put into the other signs in the row below it: a press there
    gives the next colour."""

    keys, presses = (), True
    maps = ("ac#b@ ##### .aba. ##### ._._.".replace("@", "m"), "am#bc#cx ######## .abcba.. ######## .______.")
    colours = {**Waits.colours, **TILES, "m": BAD, "x": PALE, "_": WALL}

    def begin(self) -> None:
        super().begin()
        if self.won:
            return
        row = [str(one) for one in self.cells[2]]
        self.columns = [number for number, one in enumerate(row) if one in "abc"]
        said = "".join(self.cells[0]).split("#")
        self.stands_for = {two[0]: two[1] for two in said}
        self.of = "".join(self.stands_for.values())
        self.cells[4] = "."
        for number in self.columns:
            self.cells[4, number] = "_"

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        if cell is None or cell[0] != 4 or cell[1] not in self.columns:
            return False
        now = self.at(cell)
        self.cells[cell] = self.of[(self.of.index(now) + 1) % len(self.of)] if now in self.of else self.of[0]
        return all(self.cells[4, number] == self.stands_for[str(self.cells[2, number])] for number in self.columns)


class Rings(Waits):
    """She leaves a line behind her. Where she closes it to a ring, everything inside is taken and the line is gone. All taken ends the stage."""

    maps = ("######### #.......# #..o....# #.......# #@......# #########", "########## #........# #..o..o..# #........# #...@....# ##########",
            "########### #.........# #..o...o..# #.........# #.........# #....o....# #@........# ###########")

    def begun(self) -> None:
        self.line = [self.her]

    def over_it(self, picture: np.ndarray) -> None:
        for cell in self.where("o"):
            self.put(picture, cell, MARK, 1)
        for cell in self.line:
            self.put(picture, cell, PALE, 1)
        super().over_it(picture)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        to = self.on(self.her, key)
        if self.at(to) in "#o":
            return False
        self.her = to
        if to in self.line:
            ring = self.line[self.line.index(to):]
            if len(ring) > 3:
                self._take(set(ring))
                self.line = [to]
            else:
                self.line = self.line[:self.line.index(to) + 1]
        else:
            self.line.append(to)
        return not self.where("o")

    def _take(self, ring: set[tuple[int, int]]) -> None:
        outside, new = set(), [(0, 0)]
        while new:
            cell = new.pop()
            if cell in outside or cell in ring or not (0 <= cell[0] < self.cells.shape[0] and 0 <= cell[1] < self.cells.shape[1]):
                continue
            outside.add(cell)
            new += [self.on(cell, way) for way in STEP]
        for cell in self.where("o"):
            if cell not in outside:
                self.cells[cell] = "."


class Stacked(Waits):
    """What she walks onto she takes along, one on another, as shown above. A space puts down the uppermost where she stands. Each belongs
    in the ring of its colour."""

    keys = ("up", "down", "left", "right", "space")
    maps = ("######### ######### #@.a..A.# #.......# #########", "######### ######### #@.a.b..# #.......# #..A..B.# #########",
            "########## ########## #@.a.b.c.# #........# #.B..A.C.# ##########")
    colours = {**Waits.colours}

    def begun(self) -> None:
        self.lies = {cell: letter for letter in "abc" for cell in self.where(letter)}
        self.has: list[str] = []

    def over_it(self, picture: np.ndarray) -> None:
        for letter in "ABC":
            for cell in self.where(letter):
                self.put(picture, cell, TILES[letter.lower()])
                self.put(picture, cell, GROUND, 1)
        for cell, letter in self.lies.items():
            self.put(picture, cell, TILES[letter], 1)
        for number, letter in enumerate(self.has):
            self.put(picture, (0, 1 + number), TILES[letter], 1)
        if self.her not in self.lies:
            super().over_it(picture)
        else:
            self.put(picture, self.her, HER)
            self.put(picture, self.her, TILES[self.lies[self.her]], 1)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        if key == "space":
            if self.has and self.her not in self.lies:
                self.lies[self.her] = self.has.pop()
        elif self.at(self.on(self.her, key)) != "#":
            self.her = self.on(self.her, key)
            if self.her in self.lies:
                self.has.append(self.lies.pop(self.her))
        return not self.has and all(self.at(cell) == letter.upper() for cell, letter in self.lies.items())


class Bursts(Waits):
    """A press on a ball bursts it, and its splinters fly the four ways until each meets a ball, which bursts too, or a wall. As many presses
    as there are dots above, and none left over."""

    keys, presses = (), True
    maps = ("####### #o..o.# #.....# #.#.o.# #o....# #######", "######## #....o.# #oo.o..# #....#.# ##.#...# ########")
    may = (1, 2)

    def begun(self) -> None:
        self.left = self.may[self.stage]

    def over_it(self, picture: np.ndarray) -> None:
        for number in range(self.left):
            self.put(picture, (0, 1 + number), MARK, 1)
        for cell in self.where("o"):
            self.put(picture, cell, THING)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        if cell is None or self.at(cell) != "o":
            return False
        self.left -= 1
        new = [cell]
        while new:
            ball = new.pop()
            if self.at(ball) != "o":
                continue
            self.cells[ball] = "."
            for way in STEP:
                to = self.on(ball, way)
                while self.at(to) == ".":
                    to = self.on(to, way)
                if self.at(to) == "o":
                    new.append(to)
        done = not self.where("o")
        self.over = not done and self.left == 0
        return done


class Sluices(Waits):
    """Water falls from the spring, goes to both sides over what it lies on, and falls on. A press shuts or opens a gate. The plant wants
    water, and the fire must not have any."""

    keys, presses = (), True
    maps = ("###s### #.....# #g###g# #.#.#.# #.#.#.# #P#.#F#", "####s#### #.......# #g##g##g# #.#...#.# #.#g#g#.# #.#.#.#.# #F#P#F#F#")
    colours = {**Waits.colours, "s": 1, "g": GROUND, "P": GOAL, "F": BAD}

    def begun(self) -> None:
        self.shut = set(self.where("g"))
        self._flows()

    def _flows(self) -> None:
        self.wet, new = set(), [(1, self.where("s")[0][1])]
        rows = len(self.cells)
        while new:
            cell = new.pop()
            if cell in self.wet or not cell[0] < rows or self.at(cell) == "#" or cell in self.shut:
                continue
            self.wet.add(cell)
            under = (cell[0] + 1, cell[1])
            if under[0] < rows and self.at(under) != "#" and under not in self.shut:
                new.append(under)
            else:
                new += [(cell[0], cell[1] - 1), (cell[0], cell[1] + 1)]

    def over_it(self, picture: np.ndarray) -> None:
        for cell in self.wet:
            if self.at(cell) not in "PF":
                self.put(picture, cell, 1)
        for cell in self.shut:
            self.put(picture, cell, THING)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        if cell is None or self.at(cell) != "g":
            return False
        self.shut ^= {cell}
        self._flows()
        self.over = any(self.at(one) == "F" for one in self.wet)
        return not self.over and all(one in self.wet for one in self.where("P"))


class Draws(Waits):
    """From a dot she draws a line of its colour as she goes, until she is on the other dot of that colour. No line may be crossed."""

    maps = ("####### #@.a..# #.....# #..a..# #######", "######## #a...b.# #@.....# #..a..b# ########", "######### #a..b...# #...@...# #.b.....# #.....a.# #########")
    colours = {**Waits.colours}

    def begun(self) -> None:
        self.dots = {cell: letter for letter in "abc" for cell in self.where(letter)}
        self.lines: dict[tuple[int, int], str] = {}
        self.pen, self.joined, self.drawn = None, set(), []

    def over_it(self, picture: np.ndarray) -> None:
        for cell, letter in self.lines.items():
            self.put(picture, cell, TILES[letter], 1)
        for cell, letter in self.dots.items():
            self.put(picture, cell, TILES[letter])
        self.put(picture, self.her, HER, 1 if self.her in self.dots else 0)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        to = self.on(self.her, key)
        other = self.dots.get(to)
        if self.at(to) == "#" or to in self.lines or (other and (other in self.joined or (self.pen and other != self.pen))):
            return False
        if self.pen and self.her not in self.dots:
            self.lines[self.her] = self.pen
        self.her = to
        if other and self.pen == other and to != self.drawn[0]:
            self.joined.add(other)
            self.pen = None
        elif other and not self.pen:
            self.pen, self.drawn = other, [to]
        return self.joined == set(self.dots.values())


class Lighthouse(Waits):
    """The light goes round, a quarter at every act, and shines as far as a wall. Who stands in it is lost."""

    maps = ("######### #...#...# #@..L..G# #...#...# #########".replace("#...#...#", "#.......#"),
            "########### #....#....# #.........# #@...L...G# #.........# #....#....# ###########")
    colours = {**Waits.colours, "L": DARK}

    def begun(self) -> None:
        self.turn = 0

    def lit(self) -> set[tuple[int, int]]:
        lamp, way = self.where("L")[0], ("up", "right", "down", "left")[self.turn % 4]
        found, to = set(), self.on(lamp, way)
        while self.at(to) != "#":
            found.add(to)
            to = self.on(to, way)
        return found

    def over_it(self, picture: np.ndarray) -> None:
        for cell in self.lit():
            self.put(picture, cell, PALE)
            if self.at(cell) == "G":
                self.put(picture, cell, GOAL, 1)
        super().over_it(picture)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        to = self.on(self.her, key)
        if self.at(to) not in "#L":
            self.her = to
        self.turn += 1
        self.over = self.her in self.lit()
        return not self.over and self.at(self.her) == "G"


class Springs(Waits):
    """From the pale floor she leaps two squares, over whatever lies between; from the rest she goes one."""

    maps = ("########## #@..p#..G# #...p#...# #........# ##########".replace("#........#", "#....#...#"),
            "########### #@.p#.p#G.# #..p#..#..# #.pp#.p#..# ###########")
    colours = {**Waits.colours, "p": PALE}

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        to = self.on(self.her, key)
        if self.at(self.her) == "p":
            to = self.on(to, key)
        if self.at(to) != "#":
            self.her = to
        return self.at(self.her) == "G"


class Evens(Waits):
    """A press on a pile hands one piece on to the pile on its right, and the last hands on to the first. All the piles alike end the stage."""

    keys, presses = (), True
    maps = ("6 3".replace(" ", ","), "4,1,1", "1,5,0,2")

    def begin(self) -> None:
        self.over = False
        if self.won:
            return
        self.piles = [int(many) for many in self.maps[self.stage].split(",")]
        if sum(self.piles) % len(self.piles):
            self.piles[0] += len(self.piles) - sum(self.piles) % len(self.piles)
        self.cells = np.full((7, 2 * len(self.piles) + 1), ".")
        self.cells[-1] = "#"
        self.her = None

    def over_it(self, picture: np.ndarray) -> None:
        for number, many in enumerate(self.piles):
            for up in range(many):
                self.put(picture, (5 - up, 1 + 2 * number), THING)
                picture[(5 - up) * 4, (1 + 2 * number) * 4:(2 + 2 * number) * 4] = WALL

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        if cell is None or not cell[1] % 2 or not self.piles[cell[1] // 2]:
            return False
        self.piles[cell[1] // 2] -= 1
        self.piles[(cell[1] // 2 + 1) % len(self.piles)] += 1
        return len(set(self.piles)) == 1


class Framed(Waits):
    """The keys move one corner of a frame, and a space has them move the other. It has to go just round all the dots."""

    keys = ("up", "down", "left", "right", "space")
    maps = ("......... ..o...... ....o.... ......... .........", "......... .o..x.... ....o.... ..o...... ......x..")
    begins = (((0, 0), (4, 4)), ((0, 2), (3, 8)))

    def begun(self) -> None:
        self.corners, self.one = [list(corner) for corner in self.begins[self.stage]], 0

    def over_it(self, picture: np.ndarray) -> None:
        for letter, colour in (("o", MARK), ("x", BAD)):
            picture[np.kron(self.cells == letter, np.ones((4, 4), int)).astype(bool)] = GROUND
            for cell in self.where(letter):
                self.put(picture, cell, colour, 1)
        (top, left), (low, right) = self.corners
        up, down, near, far = top * 4, low * 4 + 3, left * 4, right * 4 + 3
        picture[[up, down], near:far + 1] = OTHER
        picture[up:down + 1, [near, far]] = OTHER
        at = (up, near) if self.one == 0 else (down, far)
        picture[at] = HER

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        if key == "space":
            self.one = 1 - self.one
        else:
            to = self.on(tuple(self.corners[self.one]), key)
            (top, left), (low, right) = [to if number == self.one else tuple(corner) for number, corner in enumerate(self.corners)]
            if 0 <= top <= low < self.cells.shape[0] and 0 <= left <= right < self.cells.shape[1]:
                self.corners[self.one] = list(to)
        dots = self.where("o")
        round_them = [[min(one[0] for one in dots), min(one[1] for one in dots)], [max(one[0] for one in dots), max(one[1] for one in dots)]]
        return self.corners == round_them


TWENTY_SECOND: dict[str, type[Waits]] = {
    "magnified": Magnified, "cipher": Cipher, "rings": Rings, "stacked": Stacked, "bursts": Bursts, "sluices": Sluices, "draws": Draws,
    "lighthouse": Lighthouse, "springs": Springs, "evens": Evens, "framed": Framed}
