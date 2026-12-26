"""Small worlds that stand still until she acts, one for each common kind of puzzle, for measuring what she makes of them.

Each is drawn on squares and has a few stages. Nobody tells her what it is for. They were written for this measurement and copy
no published game.
"""
from __future__ import annotations

from collections.abc import Callable

import numpy as np

STEP = {"up": (-1, 0), "down": (1, 0), "left": (0, -1), "right": (0, 1)}
GROUND, WALL, HER, GOAL, THING, MARK, BAD, OTHER = 0, 5, 9, 14, 12, 11, 8, 6


class Waits:
    """One world: maps of letters, one a stage, each letter a cell of ``wide`` squares."""

    keys: tuple[str, ...] = ("up", "down", "left", "right")
    presses = False
    maps: tuple[str, ...] = ()
    wide = 4
    colours = {".": GROUND, "#": WALL, "@": GROUND, "G": GOAL, "x": BAD}

    def __init__(self) -> None:
        self.stage, self.acts, self.over = 0, 0, False
        self.begin()

    @property
    def won(self) -> bool:
        return self.stage >= len(self.maps)

    def begin(self) -> None:
        self.over = False
        if self.won:
            return
        self.cells = np.array([list(row) for row in self.maps[self.stage].split()])
        self.her = self.where("@")[0] if self.where("@") else None
        self.begun()

    def begun(self) -> None:
        """What a world of its own kind sets up as a stage begins."""

    def where(self, letter: str) -> list[tuple[int, int]]:
        return [(int(down), int(across)) for down, across in zip(*np.nonzero(self.cells == letter), strict=True)]

    def act(self, key: str, at: tuple[int, int] | None = None) -> None:
        self.acts += 1
        if key == "restart":
            self.begin()
            return
        if self.over or self.won:
            return
        ended = self.does(key, None if at is None else (at[0] // self.wide, at[1] // self.wide))
        if ended:
            self.stage += 1
            self.begin()

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        raise NotImplementedError

    def on(self, at: tuple[int, int], key: str) -> tuple[int, int]:
        return at[0] + STEP[key][0], at[1] + STEP[key][1]

    def at(self, cell: tuple[int, int]) -> str:
        rows, columns = self.cells.shape
        return str(self.cells[cell]) if 0 <= cell[0] < rows and 0 <= cell[1] < columns else "#"

    def draw(self) -> np.ndarray:
        shown = self.cells if not self.won else np.full((8, 8), ".")
        picture = np.kron(np.vectorize(lambda letter: self.colours.get(letter, GROUND))(shown), np.ones((self.wide, self.wide), int)).astype(np.int16)
        if not self.won:
            self.over_it(picture)
        return picture

    def over_it(self, picture: np.ndarray) -> None:
        if self.her is not None:
            self.put(picture, self.her, HER)

    def put(self, picture: np.ndarray, cell: tuple[int, int], colour: int, inside: int = 0) -> None:
        down, across = cell[0] * self.wide, cell[1] * self.wide
        picture[down + inside:down + self.wide - inside, across + inside:across + self.wide - inside] = colour


class Maze(Waits):
    """Walk to the one thing that stands there."""

    maps = ("############ #@...#....# #.##.#.##.# #..#...#..# ##.#####.## #........G# ############".replace("############", "###########"),
            "########### #G#...#...# #.#.#.#.#.# #...#...#.# #.#####.#.# #@......#.# ###########",
            "########### #....#...G# #.##.#.#### #.#..#....# #.#.#####.# #.#......@# ###########")

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        to = self.on(self.her, key)
        if self.at(to) != "#":
            self.her = to
        return self.at(self.her) == "G"


class Gather(Waits):
    """Every small thing has to be taken; the last ends the stage."""

    maps = ("######### #@..o...# #.##.##.# #o..#..o# #########", "######### #o..#..o# #.#.@.#.# #o..#..o# #########",
            "########## #o.#...o.# #..#.#.#.# #.o..#.@o# ##########")

    def over_it(self, picture: np.ndarray) -> None:
        for cell in self.where("o"):
            self.put(picture, cell, MARK, 1)
        super().over_it(picture)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        to = self.on(self.her, key)
        if self.at(to) != "#":
            self.her = to
        if self.at(to) == "o":
            self.cells[to] = "."
        return not self.where("o")


class Door(Waits):
    """The way out is shut until something lying about has been taken."""

    maps = ("########## #@...D..G# #.##.##### #.k#.....# ##########", "########## #G.D....k# ####.##.## #@......## ##########",
            "########### #k...#...G# ##.#.#.#### #..#.D....# #@.#.###### ###########")
    colours = {**Waits.colours, "D": THING}

    def over_it(self, picture: np.ndarray) -> None:
        for cell in self.where("k"):
            self.put(picture, cell, THING, 1)
        super().over_it(picture)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        to = self.on(self.her, key)
        if self.at(to) not in "#D":
            self.her = to
        if self.at(self.her) == "k":
            self.cells[self.cells == "k"] = "."
            self.cells[self.cells == "D"] = "."
        return self.at(self.her) == "G"


class Push(Waits):
    """Boxes pushed onto marks."""

    maps = ("######### #@......# #..b.m..# #.......# #########", "######### #...m...# #..b....# #.@..b.m# #.......# #########",
            "########## #m...#...# #..b.#.b.# #....@..m# #........# ##########")

    def begun(self) -> None:
        self.boxes = self.where("b")

    def over_it(self, picture: np.ndarray) -> None:
        for cell in self.where("m"):
            self.put(picture, cell, MARK)
            self.put(picture, cell, GROUND, 1)
        for cell in self.boxes:
            self.put(picture, cell, THING)
        super().over_it(picture)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        to = self.on(self.her, key)
        if to in self.boxes:
            past = self.on(to, key)
            if self.at(past) == "#" or past in self.boxes:
                return False
            self.boxes[self.boxes.index(to)] = past
        elif self.at(to) == "#":
            return False
        self.her = to
        return sorted(self.boxes) == sorted(self.where("m"))


class Slide(Waits):
    """She slides until something stops her."""

    maps = ("########## #@.....#.# #........# #..#...G.# #.......## ##########", "########## #....#..G# #.#......# #......#.# #@..#....# ##########",
            "########## #.#....@.# #......#.# #G...#...# #...#....# ##########")

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        while self.at(to := self.on(self.her, key)) != "#":
            self.her = to
            if self.at(to) == "G":
                return True
        return False


class Harm(Waits):
    """Some places lose the stage."""

    maps = ("########## #@..x...G# #.x.x.x..# #.x...x..# ##########", "########## #G.x.....# #..x.xx..# #....x..@# ##########",
            "########### #@.x...x..# ##.x.x.x.x# #....x...G# ###########")

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        to = self.on(self.her, key)
        if self.at(to) != "#":
            self.her = to
        self.over = self.at(self.her) == "x"
        return self.at(self.her) == "G"


class Bridge(Waits):
    """Standing on one place for a moment opens another for good."""

    maps = ("########## #@..s#...# #.##.#.#G# #....w...# ##########", "########## #s...w..G# #.##.##### #...@....# ##########",
            "########### #G.w.....s# #######.### #@........# ###########")
    colours = {**Waits.colours, "s": OTHER, "w": 7}

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        to = self.on(self.her, key)
        if self.at(to) not in "#w":
            self.her = to
        if self.at(self.her) == "s":
            self.cells[self.cells == "w"] = "."
        return self.at(self.her) == "G"


class Lights(Waits):
    """A press changes a tile and those beside it; all of one colour ends the stage."""

    keys, presses, wide = (), True, 6
    maps = ("..... .aba. .bbb. .aba. .....", "..... .bba. .baa. .aaa. .....", "..... .bba. .bab. .abb. .....")

    def draw(self) -> np.ndarray:
        picture = np.zeros((30, 30), np.int16)
        for cell, letter in np.ndenumerate(self.cells) if not self.won else ():
            if letter in "ab":
                self.put(picture, cell, MARK if letter == "a" else OTHER, 1)
        return picture

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        if cell is None or self.at(cell) not in "ab":
            return False
        for beside in (cell, *(self.on(cell, way) for way in STEP)):
            if self.at(beside) in "ab":
                self.cells[beside] = "a" if self.cells[beside] == "b" else "b"
        return not self.where("b")


class Match(Waits):
    """Each press changes a tile to the next colour; the pattern beside it shows how they should be."""

    keys, presses, wide = (), True, 4
    maps = ("......... .ab...aa. .ba...aa. .........", "......... .ca...aa. .bb...ab. .........", ".......... .abc...aaa .cab...aba ..........")
    colours = {**Waits.colours, "a": MARK, "b": OTHER, "c": THING}

    def begun(self) -> None:
        self.half = 5

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        if cell is not None and cell[1] >= self.half and self.at(cell) in "abc":
            self.cells[cell] = "abc"["abc".index(self.at(cell)) - 2]
        shown = [str(letter) for letter in self.cells[:, :self.half].ravel() if letter in "abc"]
        return shown == [str(letter) for letter in self.cells[:, self.half:].ravel() if letter in "abc"]


class Buttons(Waits):
    """The keys are drawn: pressing one sends her thing a step its way."""

    keys, presses = (), True
    maps = ("########## #@.......# #......G.# #........# ########## ....U..... ...L.R.... ....V.....", "########## #........# #.##..##.# #G......@# ########## ....U..... ...L.R.... ....V.....",
            "########## #...#...G# #.@.#.#..# #.....#..# ########## ....U..... ...L.R.... ....V.....")
    colours = {**Waits.colours, "U": 2, "V": 3, "L": 4, "R": 1}
    ways = {"U": "up", "V": "down", "L": "left", "R": "right"}

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        way = self.ways.get(self.at(cell)) if cell is not None else None
        if way is None:
            return False
        to = self.on(self.her, way)
        if self.at(to) not in "#":
            self.her = to
        return self.at(self.her) == "G"


class Carry(Waits):
    """Press a thing to take it up, a place to put it down: like belongs with like."""

    keys, presses, wide = (), True, 5
    maps = ("......... .p...P... ......... .q...Q... .........", "......... .q..p.r.. ......... .P..R.Q.. .........", "......... .p.q.r... ......... .R.P.Q.S. .s....... .........")
    look = {"p": THING, "q": OTHER, "r": BAD, "s": 3}

    def begun(self) -> None:
        self.held = None

    def draw(self) -> np.ndarray:
        shape = (30, 45)
        picture = np.zeros(shape, np.int16)
        for cell, letter in np.ndenumerate(self.cells) if not self.won else ():
            if letter in "PQRS":
                self.put(picture, cell, self.look[letter.lower()])
                self.put(picture, cell, GROUND, 1)
        for cell, letter in np.ndenumerate(self.cells) if not self.won else ():
            if letter in "pqrs":
                self.put(picture, cell, self.look[letter], 1)
        if self.held is not None:
            self.put(picture, self.held, 15)
            self.put(picture, self.held, self.look[str(self.cells[self.held])], 1)
        return picture

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        letter = self.at(cell) if cell is not None else "#"
        if letter in "pqrs":
            self.held = cell
        elif letter in "PQRS" and self.held is not None:
            if letter.lower() == self.cells[self.held]:
                self.cells[cell], self.cells[self.held] = self.cells[self.held].upper() + "", "."
                self.done = True
                self.cells[cell] = "*"
            self.held = None
        return not any(self.where(one) for one in "pqrs")


class Twins(Waits):
    """Two that go together; both have to stand in their places."""

    maps = ("########### #@...#..@.# #....#....# #..G.#...G# ###########".replace("@.#", "2.#"), "########### #.@..#.2..# #.#..#.#..# #G...#G...# ###########",)
    colours = {**Waits.colours, "2": GROUND}

    def begun(self) -> None:
        self.two = self.where("2")[0]

    def over_it(self, picture: np.ndarray) -> None:
        super().over_it(picture)
        self.put(picture, self.two, HER)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        if self.at(to := self.on(self.her, key)) != "#":
            self.her = to
        if self.at(to := self.on(self.two, key)) != "#":
            self.two = to
        return self.at(self.her) == "G" and self.at(self.two) == "G"


WORLDS: dict[str, Callable[[], Waits]] = {kind.__name__.lower(): kind for kind in (
    Maze, Gather, Door, Push, Slide, Harm, Bridge, Lights, Match, Buttons, Carry, Twins)}
