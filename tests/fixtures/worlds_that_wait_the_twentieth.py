"""A twentieth set: ways of going that were met one by one in the earlier ones, put together otherwise, and three that are new.

Written to be drawn with figures from the start, and before her player had seen any of them.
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
    Waits,
)

PALE, DARK, SAND = 10, 13, 1


class Sprouts(Waits):
    """A space gives water to every plant beside her, and fills the can at the well. Seed, sprout, flower: once more, and it has drowned."""

    keys = ("up", "down", "left", "right", "space")
    maps = ("2...... ####### #@....# #...0.# #.....# #######", "0....... ######## #@..0..# #......# #W...0.# ########",
            "0........ ######### #@..1...# #.#...#.# #W..0..0# #########", "0........ ######### #W..0..## #.#.@..1# #...10..# #########")

    def begun(self) -> None:
        self.can = int(self.cells[0, 0])
        self.cells[0, 0] = "."
        self.grown = {cell: number for number in (0, 1) for cell in self.where(str(number))}

    def over_it(self, picture: np.ndarray) -> None:
        for number in range(self.can):
            self.put(picture, (0, number), PALE, 1)
        for cell, number in self.grown.items():
            self.put(picture, cell, (MARK, THING, GOAL)[number], 1 if number == 0 else 0)
        for cell in self.where("W"):
            self.put(picture, cell, PALE)
        super().over_it(picture)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        if key != "space":
            to = self.on(self.her, key)
            if self.at(to) in ".@" and to[0] > 0:
                self.her = to
            return False
        for way in ("up", "down", "left", "right"):
            beside = self.on(self.her, way)
            if self.at(beside) == "W":
                self.can = 3
            elif beside in self.grown and self.can:
                self.can -= 1
                self.over = self.over or self.grown[beside] == 2
                self.grown[beside] = min(self.grown[beside] + 1, 2)
        return not self.over and all(number == 2 for number in self.grown.values())


class Lockers(Waits):
    """Each chest has a lock of some colour and a key in it of some colour. The keys she has are shown above; to try a lock with no key for
    it costs one of three tries. The last chest ends the stage."""

    keys, presses = (), True
    #: A chest is its lock and what is in it: "-" no lock, "e" nothing.
    maps = ("....... ####### #.....# #.0.1.# #...2.# #.....# #######", "....... ####### #0.1..# #...2.# #3....# #...4.# #######",
            "....... ####### #0.1.2# #.....# #3.4.5# #.6...# #######")
    holds = ("-a ab bG", "-b ba be ac cG", "-c ce cb be bd da aG")
    inside = {"a": THING, "b": MARK, "c": BAD, "d": OTHER, "G": GOAL}

    def begun(self) -> None:
        self.has: list[str] = []
        self.open: set[tuple[int, int]] = set()
        self.tries = 3
        self.chests = {self.where(str(number))[0]: what for number, what in enumerate(self.holds[self.stage].split())}

    def over_it(self, picture: np.ndarray) -> None:
        for number, key in enumerate(self.has):
            self.put(picture, (0, number), self.inside[key], 1)
        for number in range(self.tries):
            self.put(picture, (0, self.cells.shape[1] - 1 - number), HER, 1)
        for cell, (lock, what) in self.chests.items():
            if cell not in self.open:
                self.put(picture, cell, self.inside.get(lock, SAND))
            elif what != "e":
                self.put(picture, cell, self.inside[what], 1)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        if cell not in self.chests or cell in self.open:
            return False
        lock, what = self.chests[cell]
        if lock != "-" and lock not in self.has:
            self.tries -= 1
            self.over = self.tries == 0
            return False
        self.open.add(cell)
        if what not in "e" and what not in self.has:
            self.has.append(what)
        return what == "G"


class TwoDoors(Waits):
    """Two that go at every key, the other the opposite way across. A door stands open while either is on the plate of its colour. Both have to
    be at their places."""

    maps = ("########### #@...#...&# #.##.#.#..# #G...#..H.# ###########", "########### #G@.p#.P.&# ######.#### ######H#### ###########",
            "########### #@...#.q.&# #.##.#.##.# #.p#.#...## ##Q#.#P#..# #G...#...H# ###########")
    colours = {**Waits.colours, "H": THING, "p": GROUND, "q": GROUND, "P": GROUND, "Q": GROUND, "&": GROUND}

    def begun(self) -> None:
        self.other = self.where("&")[0]

    def shut(self, cell: tuple[int, int]) -> bool:
        letter = self.at(cell)
        return letter in "PQ" and not any(self.at(one) == letter.lower() for one in (self.her, self.other))

    def over_it(self, picture: np.ndarray) -> None:
        for plate, colour in (("p", MARK), ("q", OTHER)):
            for cell in self.where(plate):
                self.put(picture, cell, colour, 1)
            for cell in self.where(plate.upper()):
                if self.shut(cell):
                    self.put(picture, cell, colour)
        self.put(picture, self.other, PALE)
        super().over_it(picture)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        turned = {"left": "right", "right": "left"}.get(key, key)
        hers, others = self.on(self.her, key), self.on(self.other, turned)
        if self.at(hers) != "#" and not self.shut(hers):
            new = hers
        else:
            new = self.her
        if self.at(others) != "#" and not self.shut(others):
            self.other = others
        self.her = new
        return self.at(self.her) == "G" and self.at(self.other) == "H"


class Wire(Waits):
    """A wire runs over the floor from the post to the gate, with gaps in it. A box in a gap closes it, and a wire without a gap opens the gate."""

    maps = ("########## #@.......# #...b....# #........# #PwwgwwwDG ##########", "########## #@.......# #..b...b.# #........# #PwgwwgwDG ##########",
            "########### #P.......## #w.b..b..## #g......@## #w......### #wwwgwwwwDG ###########")
    colours = {**Waits.colours, "w": GROUND, "g": GROUND, "b": GROUND, "P": THING, "D": GROUND}

    def begun(self) -> None:
        self.boxes = set(self.where("b"))

    @property
    def whole(self) -> bool:
        return set(self.where("g")) <= self.boxes

    def over_it(self, picture: np.ndarray) -> None:
        for cell in self.where("w"):
            self.put(picture, cell, MARK, 1)
        for cell in self.where("D"):
            if not self.whole:
                self.put(picture, cell, MARK)
        for cell in self.boxes:
            self.put(picture, cell, OTHER)
        super().over_it(picture)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        def shut(at: tuple[int, int]) -> bool:
            return self.at(at) in "#P" or self.at(at) == "D" and not self.whole
        to = self.on(self.her, key)
        if to in self.boxes:
            on = self.on(to, key)
            if shut(on) or on in self.boxes:
                return False
            self.boxes = self.boxes - {to} | {on}
            self.her = to
        elif not shut(to):
            self.her = to
        return self.at(self.her) == "G"


class Dipped(Waits):
    """A box takes the colour of the pot it is pushed over. It has to come onto the ring of its colour."""

    maps = ("######## #@.....# #.b.y.Y# #......# ########", "######### #@......# #.b.r...# #.....y.# #...Y...# #.......# #########",
            "######### #@......# #.b.y.R.# #..r....# #.b...Y.# #.......# #########")
    colours = {**Waits.colours, "b": GROUND, "y": GROUND, "r": GROUND, "Y": GROUND, "R": GROUND}

    def begun(self) -> None:
        self.boxes = {cell: "b" for cell in self.where("b")}

    def over_it(self, picture: np.ndarray) -> None:
        for letter, colour in (("Y", MARK), ("R", BAD)):
            for cell in self.where(letter):
                self.put(picture, cell, colour)
                self.put(picture, cell, GROUND, 1)
        for letter, colour in (("y", MARK), ("r", BAD)):
            for cell in self.where(letter):
                # A pot is open at the top.
                self.put(picture, cell, colour)
                self.put(picture, cell, GROUND, 1)
                down, across = cell
                picture[down * self.wide, across * self.wide + 1:(across + 1) * self.wide - 1] = GROUND
        for cell, letter in self.boxes.items():
            self.put(picture, cell, {"b": THING, "y": MARK, "r": BAD}[letter], 1 if self.at(cell) in "YR" else 0)
        super().over_it(picture)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        to = self.on(self.her, key)
        if to in self.boxes:
            on = self.on(to, key)
            if self.at(on) == "#" or on in self.boxes:
                return False
            letter = self.boxes.pop(to)
            self.boxes[on] = self.at(on) if self.at(on) in "yr" else letter
        elif self.at(to) == "#":
            return False
        self.her = to
        return all(self.boxes.get(cell) == letter.lower() for letter in "YR" for cell in self.where(letter))


class NightKeys(Waits):
    """Only what is within two of her shows. A key somewhere opens the door of its colour, and behind it is the way out."""

    maps = ("########### #@..#....k# #.#.#.###.# #.#...#...# #.#####.### #....D...G# ###########",
            "########### #k..#...#.# #.#.#.#.#.# #.#.@.#...# #.###.###.# #..D..#..j# ###E####### #......G.## ###########")
    colours = {**Waits.colours, "D": THING, "E": MARK}

    def begun(self) -> None:
        self.has: set[str] = set()

    def over_it(self, picture: np.ndarray) -> None:
        for letter, colour in (("k", THING), ("j", MARK)):
            for cell in self.where(letter):
                self.put(picture, cell, colour, 1)
        super().over_it(picture)

    def draw(self) -> np.ndarray:
        picture = super().draw()
        if not self.won:
            rows, columns = np.indices(picture.shape)
            far = np.maximum(abs(rows // self.wide - self.her[0]), abs(columns // self.wide - self.her[1]))
            picture[far > 2] = DARK
        return picture

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        to = self.on(self.her, key)
        needs = {"D": "k", "E": "j"}.get(self.at(to))
        if self.at(to) == "#" or needs is not None and needs not in self.has:
            return False
        self.her = to
        if self.at(to) in "kj":
            self.has.add(self.at(to))
            self.cells[to] = "."
        return self.at(to) == "G"


TWENTIETH = {"sprouts": Sprouts, "lockers": Lockers, "twodoors": TwoDoors, "wire": Wire, "dipped": Dipped, "nightkeys": NightKeys}
