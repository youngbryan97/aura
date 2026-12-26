"""An eleventh set of small worlds that wait, written before her player had met any of them: stamps, a trail that follows, a chain of
trades, tiles to be stood on as often as they say, things to be taken in turn, squares that twist, a ball to kick, places traded,
a fuse, pieces that fill a hollow, a chart of walls that cannot be seen, and steps shown by arrows.

Nobody tells her what one is for. They copy no published game.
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

RED, BLUE, PALE, DARK = 2, 1, 3, 4


class Stamps(Waits):
    """A press fills a cross of five squares, and fills or empties each. The board beside shows which are to be full."""

    keys, presses = (), True
    maps = ("############# #.....#.o...# #.....#ooo..# #.....#.o.o.# #.....#..ooo# #.....#...o.# #############",
            "############# #.....#.o...# #.....#o.o..# #.....#o.oo.# #.....#.oooo# #.....#...o.# #############")
    colours = {**Waits.colours, "o": THING, "f": THING}

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        if cell is None or not (1 <= cell[0] <= 5 and 1 <= cell[1] <= 5):
            return False
        for at in (cell, *(self.on(cell, way) for way in STEP)):
            if 1 <= at[0] <= 5 and 1 <= at[1] <= 5:
                self.cells[at] = "." if self.at(at) == "f" else "f"
        return bool(((self.cells[1:6, 1:6] == "f") == (self.cells[1:6, 7:12] == "o")).all())


class Trail(Waits):
    """What she touches follows behind her, one after the other, as wagons do. All of them have to be in the shed at once."""

    maps = ("########## #@..w....# #......SS# #...w..SS# ##########", "########### #@.w..#...# #.....#.SS# #..w....SS# #....w#...# ###########")
    colours = {**Waits.colours, "w": GROUND, "S": PALE}

    def begun(self) -> None:
        self.loose, self.behind, self.been = set(self.where("w")), 0, [self.her]

    def tail(self) -> list[tuple[int, int]]:
        return self.been[-1 - self.behind:-1] if self.behind else []

    def over_it(self, picture: np.ndarray) -> None:
        for cell in self.loose | set(self.tail()):
            self.put(picture, cell, THING, 1)
        super().over_it(picture)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        to = self.on(self.her, key)
        if self.at(to) == "#" or to in self.tail():
            return False
        self.her = to
        self.been.append(to)
        if to in self.loose:
            self.loose.discard(to)
            self.behind += 1
        self.been = self.been[-1 - self.behind:]
        return not self.loose and len(self.tail()) == self.behind and all(self.at(one) == "S" for one in self.tail())


class Barter(Waits):
    """Each of those standing about wants one thing and gives another for it. The door wants the last."""

    maps = ("########## #@..a..b.# #........# #..c...DG# ##########", "########### #@.b....d.# #....#....# #.a..#.c..# #....#..DG# ###########")
    colours = {**Waits.colours, "D": WALL, **dict.fromkeys("abcd", WALL)}
    #: What each wants, and what it gives.
    deals = {"a": (None, THING), "b": (THING, MARK), "c": (MARK, OTHER), "d": (OTHER, RED)}

    def begun(self) -> None:
        self.has: int | None = None
        self.wants = RED if self.where("d") else OTHER

    def over_it(self, picture: np.ndarray) -> None:
        for letter, (wants, gives) in self.deals.items():
            for cell in self.where(letter):
                down, across = cell[0] * 4, cell[1] * 4
                picture[down:down + 4, across:across + 2] = PALE if wants is None else wants
                picture[down:down + 4, across + 2:across + 4] = gives
        for cell in self.where("D"):
            self.put(picture, cell, self.wants, 1)
        super().over_it(picture)
        if self.has is not None:
            self.put(picture, self.her, self.has, 1)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        there = self.at(to := self.on(self.her, key))
        if there in self.deals:
            wants, gives = self.deals[there]
            if self.has == wants:
                self.has = gives
            return False
        if there == "D" and self.has == self.wants:
            self.cells[to], self.has = ".", None
        elif there not in "#D":
            self.her = to
        return self.at(self.her) == "G"


class Counts(Waits):
    """Each tile with dots has to be stood on as often as it has dots; one that is spent is gone. The way out opens when all are."""

    maps = ("######### #@..1..## #..2..DG# #.....### #########", "########## #@.2..1.## #...#..DG# #.1..2..## ##########")
    colours = {**Waits.colours, "D": WALL, "1": PALE, "2": PALE, "3": PALE}

    def over_it(self, picture: np.ndarray) -> None:
        for many in "123":
            for down, across in self.where(many):
                for dot in range(int(many)):
                    picture[down * 4 + 1 + dot // 2 * 2, across * 4 + 1 + dot % 2 * 2 - dot // 2] = BAD
        super().over_it(picture)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        there = self.at(to := self.on(self.her, key))
        if there in "#D":
            return False
        self.her = to
        if there in "123":
            self.cells[to] = {"1": ".", "2": "1", "3": "2"}[there]
        if not np.isin(self.cells, list("123")).any():
            self.cells[self.cells == "D"] = "."
        return there == "G"


class InTurn(Waits):
    """The row above shows in which turn the things are to be taken. One out of turn, and all lie where they lay."""

    maps = ("######### #a.b.c..# ######### #...b...# #@..c..a# #.......# #########", "########## #c.a.d.b.# ########## #@.a...b.# #...##...# #.d....c.# ##########")
    colours = {**Waits.colours, "a": GROUND, "b": GROUND, "c": GROUND, "d": GROUND}
    looks = {"a": THING, "b": MARK, "c": OTHER, "d": RED}

    def begun(self) -> None:
        self.order = [str(one) for one in self.cells[1] if str(one) in self.looks]
        self.taken = 0

    def over_it(self, picture: np.ndarray) -> None:
        gone = self.order[:self.taken]
        for letter, colour in self.looks.items():
            for cell in self.where(letter):
                if cell[0] == 1 or letter not in gone:
                    self.put(picture, cell, colour, 1)
        super().over_it(picture)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        there = self.at(to := self.on(self.her, key))
        if there == "#":
            return False
        self.her = to
        if there in self.looks and there not in self.order[:self.taken]:
            self.taken = self.taken + 1 if there == self.order[self.taken] else 0
        return self.taken == len(self.order)


class Twists(Waits):
    """A press between four squares turns them a quarter round. The board beside shows how all of them are to lie."""

    keys, presses = (), True
    maps = ("########### #aab#baa### #bcc#acc### #cba#cbb### ###########", "########### #abc#cab### #bca#bca### #cab#abc### ###########")
    colours = {**Waits.colours, "a": THING, "b": MARK, "c": OTHER}

    def begun(self) -> None:
        # What is shown is what two presses, or three, make of what lies there.
        shown = self.cells[1:4, 1:4].copy()
        for down, across in ((0, 0), (1, 1), (0, 1))[:2 + self.stage]:
            shown[down:down + 2, across:across + 2] = np.rot90(shown[down:down + 2, across:across + 2], -1)
        self.cells[1:4, 5:8] = shown

    def over_it(self, picture: np.ndarray) -> None:
        for down in (2, 3):
            for across in (2, 3):
                picture[down * 4 - 1:down * 4 + 1, across * 4 - 1:across * 4 + 1] = DARK

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        return False

    def act(self, key: str, at: tuple[int, int] | None = None) -> None:
        if at is not None and not self.won:
            for down in (2, 3):
                for across in (2, 3):
                    if down * 4 - 1 <= at[0] < down * 4 + 1 and across * 4 - 1 <= at[1] < across * 4 + 1:
                        block = np.s_[down - 1:down + 1, across - 1:across + 1]
                        self.cells[block] = np.rot90(self.cells[block], -1)
        super().act(key, at)
        if not self.won and (self.cells[1:4, 1:4] == self.cells[1:4, 5:8]).all():
            self.stage += 1
            self.begin()


class Kicks(Waits):
    """The ball she runs against rolls on until something stops it. It has to come to rest in the ring."""

    maps = ("########## #@..o...R# #........# #........# ##########", "########## #@.....#.# #..o.....# #.#......# #.......R# ##########")
    colours = {**Waits.colours, "o": GROUND, "R": GROUND}

    def begun(self) -> None:
        self.ball = self.where("o")[0]

    def over_it(self, picture: np.ndarray) -> None:
        for cell in self.where("R"):
            self.put(picture, cell, MARK)
            self.put(picture, cell, GROUND, 1)
        self.put(picture, self.ball, THING, 1)
        super().over_it(picture)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        to = self.on(self.her, key)
        if self.at(to) == "#":
            return False
        if to != self.ball:
            self.her = to
            return False
        while self.at(onto := self.on(self.ball, key)) != "#":
            self.ball = onto
        return self.at(self.ball) == "R"


class Trades(Waits):
    """A space has her and the first block in line before her change places. She can't walk over the water."""

    keys = ("up", "down", "left", "right", "space")
    maps = ("########## #@..~..b.# #...~....# #...~..G.# ##########", "########### #@..~..b..# #...~.....# #~~~~..~~~# #b..~.....# #..G~.....# ###########")
    colours = {**Waits.colours, "~": BLUE, "b": GROUND}

    def begun(self) -> None:
        self.blocks, self.faces = set(self.where("b")), "right"

    def over_it(self, picture: np.ndarray) -> None:
        for cell in self.blocks:
            self.put(picture, cell, THING)
        super().over_it(picture)
        step = STEP[self.faces]
        down, across = self.her[0] * 4 + 1 + step[0], self.her[1] * 4 + 1 + step[1]
        picture[down:down + 2, across:across + 2] = OTHER

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        if key == "space":
            at = self.on(self.her, self.faces)
            while self.at(at) != "#" and at not in self.blocks:
                at = self.on(at, self.faces)
            if at in self.blocks:
                self.blocks = self.blocks - {at} | {self.her}
                self.her = at
            return False
        self.faces, to = key, self.on(self.her, key)
        if self.at(to) not in "#~" and to not in self.blocks:
            self.her = to
        return self.at(self.her) == "G"


class Fuse(Waits):
    """The lamp lights the end of the fuse beside it, which burns away a square at every act. When it is gone the gate is open for eight."""

    maps = ("########### #@..L~~~~## #......#.## #......DG## ###########", "############ #L~~~~~~~### #...#...#.## #.@.#...DG## #.......#### ############")
    colours = {**Waits.colours, "L": BAD, "~": THING, "D": WALL}

    def begun(self) -> None:
        self.fuse, self.lit, self.open = sorted(self.where("~")), False, 0

    def over_it(self, picture: np.ndarray) -> None:
        for cell in self.where("D"):
            self.put(picture, cell, GROUND if self.open else MARK, 0 if self.open else 1)
        if self.lit and self.fuse:
            self.put(picture, self.fuse[0], BAD, 1)
        super().over_it(picture)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        if self.lit and self.fuse:
            self.cells[self.fuse.pop(0)] = "."
            if not self.fuse:
                self.open = 9
        self.open = max(self.open - 1, 0)
        there = self.at(to := self.on(self.her, key))
        if there == "L":
            self.lit = True
        elif there not in "#~" and (there != "D" or self.open):
            self.her = to
        return self.at(self.her) == "G"


class Hollow(Waits):
    """A press picks a piece, and a press in the hollow puts it there with its first square on the one pressed. The hollow has to be full."""

    keys, presses = (), True
    maps = ("########## #aa..b...# #a..bb...# #........# #..hhh...# #..hhh...# #........# ##########",
            "########### #aa..b..c.# #a..bb..c.# #.........# #..hhhh...# #..hhhh...# #.........# ###########")
    colours = {**Waits.colours, "h": DARK, "a": THING, "b": MARK, "c": OTHER, "A": THING, "B": MARK, "C": OTHER}

    def begun(self) -> None:
        self.picked = ""

    def over_it(self, picture: np.ndarray) -> None:
        for cell in self.where(self.picked) if self.picked else ():
            self.put(picture, cell, GROUND, 1)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        if cell is None:
            return False
        there = self.at(cell)
        if there in "abc":
            self.picked = there
        elif there == "h" and self.picked:
            piece = self.where(self.picked)
            to = [(one[0] - piece[0][0] + cell[0], one[1] - piece[0][1] + cell[1]) for one in piece]
            if all(self.at(one) == "h" for one in to):
                for one in piece:
                    self.cells[one] = "."
                for one in to:
                    self.cells[one] = self.picked.upper()
                self.picked = ""
        return not self.where("h")


class Chart(Waits):
    """The walls of the place aren't seen where they stand. The small chart beside it shows them, and where she is."""

    maps = ("######## #@.#...# #..#.#.# #..#.#.# #....#G# ########", "######## #@..#..# ###.#.## #...#..# #.###..# #.....G# ########")

    def draw(self) -> np.ndarray:
        rows, columns = self.maps[min(self.stage, 1)].split(), 8
        picture = np.full((len(rows) * 4, columns * 4 + 12), GROUND, np.int16)
        picture[:4], picture[-4:], picture[:, :4], picture[:, 28:32] = WALL, WALL, WALL, WALL
        if self.won:
            return picture
        for down, across in np.ndindex(self.cells.shape):
            if self.cells[down, across] == "#":
                picture[down + 6, across + 34] = PALE
        picture[self.her[0] + 6, self.her[1] + 34] = HER
        goal = self.where("G")[0]
        picture[goal[0] + 6, goal[1] + 34] = GOAL
        self.put(picture, goal, GOAL)
        self.put(picture, self.her, HER)
        return picture

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        if self.at(to := self.on(self.her, key)) != "#":
            self.her = to
        return self.at(self.her) == "G"


class Steps(Waits):
    """The arrows above say which keys are to be pressed, one after the other. Each that is right goes out, and a wrong one lights them all."""

    maps = ("############### #.............# #.............# #.............# ###############",
            "################### #.................# #.................# #.................# ###################")
    said = (("right", "up", "right"), ("down", "left", "up", "left"))

    def begun(self) -> None:
        self.done = 0

    def over_it(self, picture: np.ndarray) -> None:
        arrow = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]])
        for number, way in enumerate(self.said[self.stage]):
            cut = arrow.copy()
            back = STEP[way]
            cut[1 - back[0], 1 - back[1]] = 0
            down, across = 7, 6 + number * 16
            large = np.kron(cut, np.ones((2, 2), int))
            picture[down:down + 6, across:across + 6][large == 1] = PALE if number < self.done else THING

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        said = self.said[self.stage]
        self.done = self.done + 1 if key == said[self.done] else 0
        return self.done == len(said)


ELEVENTH = {"stamps": Stamps, "trail": Trail, "barter": Barter, "counts": Counts, "inturn": InTurn, "twists": Twists, "kicks": Kicks,
            "trades": Trades, "fuse": Fuse, "hollow": Hollow, "chart": Chart, "steps": Steps}
