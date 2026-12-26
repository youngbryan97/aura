"""A twelfth set of small worlds that wait, written before her player had met any of them: steps of two, a floor that can be walked
once, a body that grows longer, the one that is unlike the others, dots to be made as many, a hook, painting while walking, a lift,
a dial, a row of things pulled along by a rope, a board to be made as in a glass, and squares to be joined into one way.

Nobody tells her what one is for. They copy no published game.
"""
from __future__ import annotations

import numpy as np

from tests.fixtures.worlds_that_wait import GROUND, HER, MARK, OTHER, STEP, THING, WALL, Waits

RED, BLUE, PALE, DARK = 2, 1, 3, 4


class Leaps(Waits):
    """Each key takes her two squares, over whatever lies between, where there is floor to come down on."""

    maps = ("########### #@..#...### #.#.#.#.### #...#.....# ###.#.#.#.# #......#.G# ###########",
            "############# #@.#.....#..# #.#.#.#.#.#.# #.#.....#..## #.#.###.#.#.# #...#......G# #############")
    colours = {**Waits.colours, "#": WALL}

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        to = self.on(self.on(self.her, key), key)
        if self.at(to) != "#":
            self.her = to
        return self.at(self.her) == "G"


class Once(Waits):
    """The floor she has walked over is gone behind her. All of it has to be walked."""

    maps = ("####### #@....# #.....# #.....# #######", "######## #@.#...# ##.....# ##.....# #..#...# ########")

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        to = self.on(self.her, key)
        if self.at(to) in "#o":
            return False
        self.cells[self.her] = "o"
        self.her = to
        return self.where(".") == [self.her]

    colours = {**Waits.colours, "o": DARK}


class Longer(Waits):
    """She is as long as what she has eaten, and cannot walk over herself. All of it has to be eaten."""

    maps = ("######### #@..a...# #.......# #..a..a.# #########", "######### #@.a#...# #...#.a.# #.a...### #...#a..# #########")
    colours = {**Waits.colours, "a": THING}

    def begun(self) -> None:
        self.body = [self.her]

    def over_it(self, picture: np.ndarray) -> None:
        for cell in self.body[1:]:
            self.put(picture, cell, MARK)
        super().over_it(picture)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        to = self.on(self.her, key)
        if self.at(to) == "#" or to in self.body[:-1]:
            return False
        eats = self.at(to) == "a"
        if eats:
            self.cells[to] = "."
        self.her, self.body = to, [to, *(self.body if eats else self.body[:-1])]
        return not self.where("a")


class Odd(Waits):
    """All the figures but one are alike, some of them turned. A press on the one that is not ends the stage; one on another costs a try."""

    keys, presses, wide = (), True, 3
    figures = (("ab/bb", 5), ("ab/bc", 2), ("aab/bbb", 7))
    maps = ("......", "......", "......")
    colours = {"a": THING, "b": MARK, "c": THING}

    def begun(self) -> None:
        self.tries, self.her = 3, None
        what, self.odd = self.figures[self.stage]
        same = np.array([list(row) for row in what.split("/")])
        other = same.copy()
        other[-1, -1] = "a" if same[-1, -1] != "a" else "b"
        self.shown = [np.rot90(other if number == self.odd else same, number % 2 * 2) for number in range(9)]

    def draw(self) -> np.ndarray:
        picture = np.full((45, 45), GROUND, np.int16)
        if self.won:
            return picture
        for number, figure in enumerate(self.shown):
            drawn = np.kron(np.vectorize(self.colours.get)(figure), np.ones((3, 3), int))
            down, across = number // 3 * 14 + 3, number % 3 * 15 + 3
            picture[down:down + drawn.shape[0], across:across + drawn.shape[1]] = drawn
        picture[44, :self.tries * 15] = RED
        return picture

    def act(self, key: str, at: tuple[int, int] | None = None) -> None:
        self.acts += 1
        if key == "restart":
            self.begin()
        elif not self.over and not self.won and at is not None:
            down, across = at[0] - 3, at[1] - 3
            number = down // 14 * 3 + across // 15
            if 0 <= down < 42 and 0 <= across < 45 and down % 14 < 6 and across % 15 < 9:
                if number == self.odd:
                    self.stage += 1
                    self.begin()
                else:
                    self.tries -= 1
                    self.over = self.tries == 0


class Tally(Waits):
    """The two buttons put a dot into the box above them and take one out. Each box is to hold as many as stand over it."""

    keys, presses = (), True
    maps = ("########### #.........# #.........# #.........# #.+-...+-.# ###########",) * 2
    wants = ((3, 1), (2, 5))

    def begun(self) -> None:
        self.has, self.her = [1, 2], None

    def over_it(self, picture: np.ndarray) -> None:
        for number, across in enumerate((2, 7)):
            for row, many, colour in ((1, self.wants[self.stage][number], MARK), (2, self.has[number], THING)):
                for dot in range(many):
                    down, left = row * 4 + 1, across * 4 + 3 * dot - 4
                    picture[down:down + 2, left:left + 2] = colour
            picture[16 + 1:16 + 3, across * 4:across * 4 + 4] = OTHER
            picture[16:16 + 4, across * 4 + 1:across * 4 + 3] = OTHER
            picture[16 + 1:16 + 3, across * 4 + 5:across * 4 + 9] = OTHER

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        if cell is not None and cell[0] == 4 and cell[1] in (2, 3, 7, 8):
            number, more = int(cell[1] >= 7), cell[1] in (2, 7)
            self.has[number] = min(6, max(0, self.has[number] + (1 if more else -1)))
        return tuple(self.has) == self.wants[self.stage]


class Hooks(Waits):
    """A space throws a hook the way she looks. It pulls her to the first ring in line; over the pit she cannot walk."""

    keys = ("up", "down", "left", "right", "space")
    maps = ("########### #@..~~~..r# #...~~~...# #...~~~.G.# ###########", "########### #@.~~~~~.r# #..~~~~~..# #..~~~~~..# #~~~~~~~..# #rG.~~~~..# ###########")
    colours = {**Waits.colours, "~": DARK, "r": OTHER}

    def begun(self) -> None:
        self.faces = "right"

    def over_it(self, picture: np.ndarray) -> None:
        super().over_it(picture)
        step = STEP[self.faces]
        down, across = self.her[0] * 4 + 1 + step[0], self.her[1] * 4 + 1 + step[1]
        picture[down:down + 2, across:across + 2] = MARK

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        if key == "space":
            at, before = self.on(self.her, self.faces), self.her
            while self.at(at) not in "#r":
                before, at = at, self.on(at, self.faces)
            if self.at(at) == "r" and self.at(before) != "~":
                self.her = before
        else:
            self.faces, to = key, self.on(self.her, key)
            if self.at(to) not in "#~r":
                self.her = to
        return self.at(self.her) == "G"


class Paints(Waits):
    """She paints what she walks on while the brush is down; a space lifts it and lets it down. The picture beside is to be painted, no more."""

    keys = ("up", "down", "left", "right", "space")
    maps = ("############ #@...#....## #....#.oo.## #....#.oo.## #....#....## ############",
            "############ #@...#....## #....#.o.o## #....#.o.o## #....#....## ############")
    colours = {**Waits.colours, "o": THING, "f": THING}

    def begun(self) -> None:
        self.down = False

    def over_it(self, picture: np.ndarray) -> None:
        super().over_it(picture)
        self.put(picture, self.her, THING if self.down else GROUND, 1)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        if key == "space":
            self.down = not self.down
        elif self.at(self.on(self.her, key)) != "#":
            self.her = self.on(self.her, key)
        if self.down:
            self.cells[self.her] = "f"
        return bool(((self.cells[1:5, 1:5] == "f") == (self.cells[1:5, 6:10] == "o")).all())


class Lift(Waits):
    """The plank goes up a step at every act while she stands on it, and down again while she does not. Between the floors there is no way."""

    maps = ("########## #.....G..# #.....#### #.....#### #.....#### #@....#### ##########",
            "########### #G........# ####....### ####....### ####....### ####...@..# ###########")

    def begun(self) -> None:
        self.low, self.high = (5, 1) if self.stage == 0 else (5, 1)
        self.column = 5 if self.stage == 0 else 4
        self.plank = self.low
        self.solid = {(row, across) for row in range(2, 5) for across in range(1, 9)}

    def over_it(self, picture: np.ndarray) -> None:
        for row in range(2, 5):
            for across in range(1, self.cells.shape[1] - 1):
                if across != self.column and self.at((row, across)) == ".":
                    self.put(picture, (row, across), WALL)
        self.put(picture, (self.plank, self.column), OTHER)
        self.put(picture, self.her, HER, 1 if self.her == (self.plank, self.column) else 0)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        to, on = self.on(self.her, key), self.her == (self.plank, self.column)
        shut = self.at(to) == "#" or 2 <= to[0] <= 4 or to[1] == self.column and to[0] != self.plank
        if not shut:
            self.her = to
        if self.her == (self.plank, self.column):
            if on:
                self.plank = max(self.high, self.plank - 1)
                self.her = (self.plank, self.column)
        else:
            self.plank = min(self.low, self.plank + 1)
        return self.at(self.her) == "G"


class Dial(Waits):
    """Up and down turn the wheel she is at to the next of four figures, left and right go to the next wheel. The word to be set hangs above."""

    maps = ("############ ############",) * 2
    words = ((2, 0, 3), (1, 3, 0, 2))
    figures = ("x.x/.x./x.x", ".x./xxx/.x.", "xxx/x.x/xxx", "x../xx./xxx")

    def begun(self) -> None:
        self.has, self.wheel, self.her = [0, 1, 1, 0][:len(self.words[self.stage])], 0, None

    def draw(self) -> np.ndarray:
        picture = np.full((32, 40), GROUND, np.int16)
        if self.won:
            return picture
        for number, (wanted, has) in enumerate(zip(self.words[self.stage], self.has, strict=True)):
            for top, figure, colour in ((3, wanted, MARK), (18, has, THING)):
                shown = np.array([list(row) for row in self.figures[figure].split("/")]) == "x"
                part = picture[top:top + 6, 3 + number * 9:9 + number * 9]
                part[np.kron(shown, np.ones((2, 2), int)).astype(bool)] = colour
        picture[27:29, 3 + self.wheel * 9:9 + self.wheel * 9] = HER
        return picture

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        if key in ("left", "right"):
            self.wheel = min(len(self.has) - 1, max(0, self.wheel + (1 if key == "right" else -1)))
        else:
            self.has[self.wheel] = (self.has[self.wheel] + (1 if key == "up" else -1)) % 4
        return tuple(self.has) == self.words[self.stage]


class Mirror(Waits):
    """A press fills a square on the right or empties it. The right side has to be as the left one is seen in a glass between them."""

    keys, presses = (), True
    maps = ("########## #o..|...## #oo.|...## #..o|...## ##########", "############ #o..o|....## #.oo.|....## #...o|....## #o...|....## ############")
    colours = {**Waits.colours, "|": OTHER, "o": THING, "f": THING}

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        middle = 4 + self.stage
        if cell is not None and middle < cell[1] < 2 * middle and self.at(cell) != "#":
            self.cells[cell] = "." if self.at(cell) == "f" else "f"
        rows = slice(1, self.cells.shape[0] - 1)
        return bool(((self.cells[rows, 1:middle] == "o") == (self.cells[rows, middle + 1:2 * middle] == "f")[:, ::-1]).all())


class Joined(Waits):
    """A press lays a plank on a square or takes it up. The planks have to join the two posts, and there are only so many."""

    keys, presses = (), True
    maps = ("######### #P.....## #..#..### #..#...P# #########", "########### #P..#....## #...#..#.## #......#P## #..#...#### ###########")
    planks = (8, 13)
    colours = {**Waits.colours, "P": MARK, "f": THING}

    def begun(self) -> None:
        self.left, self.her = self.planks[self.stage], None

    def over_it(self, picture: np.ndarray) -> None:
        picture[-3:-1, 1:1 + 3 * self.left] = THING

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        if cell is not None and self.at(cell) == "." and self.left:
            self.cells[cell], self.left = "f", self.left - 1
        elif cell is not None and self.at(cell) == "f":
            self.cells[cell], self.left = ".", self.left + 1
        first, last = self.where("P")
        been, edge = {first}, [first]
        while edge:
            at = edge.pop()
            for way in STEP:
                to = self.on(at, way)
                if to not in been and self.at(to) in "fP":
                    been.add(to)
                    edge.append(to)
        return last in been


class Rope(Waits):
    """She and the crate are tied by a rope three squares long: where it is taut the crate comes along. It has to stand on the mark."""

    maps = ("############ #@.c...G...# #.........## ############", "############ #@..#......# #c..#......# #.......#..# #..#..G....# ############")

    def begun(self) -> None:
        self.crate = self.where("c")[0]

    def over_it(self, picture: np.ndarray) -> None:
        self.put(picture, self.crate, THING)
        super().over_it(picture)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        to = self.on(self.her, key)
        if self.at(to) == "#" or to == self.crate:
            return False
        self.her = to
        apart = to[0] - self.crate[0], to[1] - self.crate[1]
        if abs(apart[0]) + abs(apart[1]) > 3:
            ways = [(int(np.sign(apart[0])), 0), (0, int(np.sign(apart[1])))]
            if abs(apart[1]) >= abs(apart[0]):
                ways.reverse()
            for step in ways:
                then = self.crate[0] + step[0], self.crate[1] + step[1]
                if step != (0, 0) and self.at(then) != "#" and then != self.her:
                    self.crate = then
                    break
        return self.at(self.crate) == "G"


TWELFTH = {"leaps": Leaps, "once": Once, "longer": Longer, "odd": Odd, "tally": Tally, "hooks": Hooks, "paints": Paints, "lift": Lift,
           "dial": Dial, "mirror": Mirror, "joined": Joined, "rope": Rope}
