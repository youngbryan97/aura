"""A fifteenth set of small worlds that wait, written before her player had met any of them: games that go on. Each has four stages, and
each stage brings in one thing more and keeps those before it. A bar along the top runs down by one with every act, and where it is
out the stage begins again.

Nobody tells her what one is for. The parts are old ones; what is new is that they come together. No published game is copied.
"""
from __future__ import annotations

import numpy as np

from tests.fixtures.worlds_that_wait import (
    BAD,
    GROUND,
    HER,
    MARK,
    OTHER,
    STEP,
    THING,
    WALL,
    Waits,
)

RED, BLUE, PALE, SAND = 2, 1, 3, 7


class GoesOn(Waits):
    """What the letters stand for is the same in every one of these: keys k and q for doors K and Q, a box b for a plate m that holds
    the gates W open, a guard e that goes to and fro, ice ~, pads r and u that colour her for gates R and U, a pair of holes t, stars s
    that are all to be had before the way out counts, things c and d to be carried to C and P, and another body & that can be hers."""

    keys = ("up", "down", "left", "right")
    colours = {**Waits.colours, "K": THING, "Q": BLUE, "x": BAD, "~": SAND, "R": RED, "U": OTHER}
    #: How many acts a stage may take.
    most: tuple[int, ...] = (60, 80, 100, 120)
    boxes_slide = False

    def begun(self) -> None:
        self.left = self.most[self.stage]
        self.boxes, self.guards = set(self.where("b")), {cell: 1 for cell in self.where("e")}
        self.robe, self.bodies = HER, [self.her, *self.where("&")]
        self.now, self.held = 0, None
        self.lying = {cell: letter for letter in "cd" for cell in self.where(letter)}

    def _open(self) -> bool:
        plates = self.where("m")
        return bool(plates) and all(cell in self.boxes or cell in self.bodies for cell in plates)

    def over_it(self, picture: np.ndarray) -> None:
        long = picture.shape[1] * self.left // self.most[self.stage]
        picture[0, :] = WALL
        picture[0, :long] = MARK
        for letter, colour in (("k", THING), ("q", BLUE), ("s", MARK), ("r", RED), ("u", OTHER)):
            for cell in self.where(letter):
                self.put(picture, cell, colour, 1)
        for cell in self.where("m"):
            self.put(picture, cell, PALE)
            self.put(picture, cell, GROUND, 1)
        for cell in self.where("t"):
            self.put(picture, cell, BLUE)
            self.put(picture, cell, RED, 1)
        for cell in self.where("W"):
            self.put(picture, cell, PALE)
            if self._open():
                self.put(picture, cell, GROUND, 1)
        for letter, colour in (("C", OTHER), ("P", RED)):
            for cell in self.where(letter):
                self.put(picture, cell, colour)
                self.put(picture, cell, GROUND, 1)
        for cell, letter in self.lying.items():
            self.put(picture, cell, OTHER if letter == "c" else RED, 1)
        for cell in self.boxes:
            self.put(picture, cell, THING)
            self.put(picture, cell, WALL, 1)
        for cell in self.guards:
            self.put(picture, cell, BAD)
        for number, cell in enumerate(self.bodies):
            self.put(picture, cell, self.robe if number == self.now else PALE)
        if self.held is not None:
            self.put(picture, self.held, OTHER if self.lying.get(self.held) == "c" else RED, 1)

    def _shut(self, cell: tuple[int, int]) -> bool:
        letter = self.at(cell)
        return letter in "#KQ" or (letter == "W" and not self._open()) or (letter == "R" and self.robe != RED) or (letter == "U" and self.robe != OTHER)

    def _box_goes(self, box: tuple[int, int], key: str) -> bool:
        to = self.on(box, key)
        if self._shut(to) or to in self.boxes or to in self.guards or to in self.bodies or self.at(to) in "kqG":
            return False
        while self.at(to) == "~" and self.boxes_slide and not (self._shut(beyond := self.on(to, key)) or beyond in self.boxes):
            to = beyond
        self.boxes = self.boxes - {box} | {to}
        return True

    def _step(self, key: str) -> bool:
        """One step of hers. Whether she has gone."""
        here = self.bodies[self.now]
        to = self.on(here, key)
        if self.at(to) == "k":
            self.cells[self.cells == "K"] = "."
        if self.at(to) == "q":
            self.cells[self.cells == "Q"] = "."
        if self._shut(to) or to in self.bodies or (to in self.boxes and not self._box_goes(to, key)):
            return False
        if self.held is not None:
            goes = self.held[0] + STEP[key][0], self.held[1] + STEP[key][1]
            if goes != here and (self._shut(goes) or goes in self.boxes or goes in self.lying):
                return False
            letter = self.lying.pop(self.held)
            self.lying[goes], self.held = letter, goes
        elif to in self.lying:
            return False
        if self.at(to) in "kqs":
            self.cells[to] = "."
        if self.at(to) == "t":
            to = next(cell for cell in self.where("t") if cell != to)
        self.robe = {"r": RED, "u": OTHER}.get(self.at(to), self.robe)
        self.bodies[self.now] = to
        self.facing = key
        return True

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        self.left -= 1
        if key in STEP:
            self.facing = key
            while self._step(key) and self.at(self.bodies[self.now]) == "~":
                pass
        elif key == "space":
            ahead = self.on(self.bodies[self.now], getattr(self, "facing", "right"))
            self.held = None if self.held is not None else ahead if ahead in self.lying else None
        elif key == "press" and cell in self.bodies:
            self.now = self.bodies.index(cell)
        self._guards_go()
        self.her = self.bodies[self.now]
        self.over = self.left <= 0 or any(body in self.guards or self.at(body) == "x" for body in self.bodies)
        return not self.over and self.done()

    def _guards_go(self) -> None:
        went = {}
        for at, way in self.guards.items():
            to = at[0], at[1] + way
            if at in self.bodies:
                to = at
            elif self._shut(to) or to in self.boxes or self.at(to) in "kqG":
                way = -way
                to = at[0], at[1] + way
                if self._shut(to) or to in self.boxes or self.at(to) in "kqG":
                    to = at
            went[to] = way
        self.guards = went

    def done(self) -> bool:
        homes = [(cell, letter.lower() if letter == "C" else "d") for letter in "CP" for cell in self.where(letter)]
        if homes:
            return self.held is None and all(self.lying.get(cell) == letter for cell, letter in homes)
        if self.where("s"):
            return False
        ways = self.where("G")
        return all(cell in self.bodies for cell in ways)


class Keep(GoesOn):
    """A key for the door; then two of each; then a guard; then a gate that a box holds open."""

    maps = (
        ".......... ########## #@...K..G# #.##.##### #....k...# ##########",
        "........... ########### #@..#....G# #...####Q## #k.K....q.# #...#.....# ###########",
        "........... ########### #@...#...G# #.k..#.#### #....K..q.# ##.####Q### #..e......# ###########",
        "............ ############ #@...#...m.# #.k..K..b..# #....#.....# ##.#####W### #..e.....G.# ############")


class Frost(GoesOn):
    """Ice takes her on until something stops her; then there is a key; then a box; then a star or two before the way out."""

    maps = (
        ".......... ########## #@~~~##~~# ##~~~#~~~# #~~~~~~~## #~~~~#~~G# ##########",
        "........... ########### #@#~~~#~~~# #~~~~~~~#~# #~~~~~~~~## ##~#k~~~~~# #####K##### #........G# ###########",
        "............ ############ #@.~~~~~~..# #..b~~~~m#.# #..~~~~~...# ########W### #........G.# ############",
        "............ ############ #@.~~~#~~.s# #..b~~~~m..# #..#~~~#~..# ######W##### #s.~~~~~~.G# ############")


class Robes(GoesOn):
    """A gate lets in who has its colour; then there are two; then a pair of holes; then a guard."""

    maps = (
        ".......... ########## #@...#..G# #.r..R...# #....#...# ##########",
        "........... ########### #@..#..#.G# #.r.R..U..# #...#u.#..# ###########",
        "........... ########### #@..#..#.G# #.r.R..#..# #t..#u.U..# ########### #t..s.....# ###########",
        "............ ############ #@..#...#.G# #.r.R...U..# #...#.u.#..# #.t.######## #..........# #t..e...s..# ############")


class Porter(GoesOn):
    """A thing to be carried to its place; then two sorts; then a door; then a guard."""

    keys = ("up", "down", "left", "right", "space")
    maps = (
        ".......... ########## #@.......# #..c...C.# #........# ##########",
        "........... ########### #@........# #..c...P..# #.........# #..d...C..# #.........# ###########",
        "........... ########### #@...#....# #..c.K..C.# #....#....# #k...#..P.# #..d.#....# ###########",
        "............ ############ #@...#.....# #..c.K...C.# #....#.....# #k...#...P.# #..d.#.e...# ############")


class Pair(GoesOn):
    """She is the one she presses; one of them holds a gate for the other; then there is a key; then each has a place of its own."""

    keys, presses = ("up", "down", "left", "right"), True
    maps = (
        ".......... ########## #@..##&..# #...##...# #...##..G# ##########",
        "........... ########### #@...#&...# #....#....# #..m.#....# #########W# #........G# ###########".replace("#########W#", "########W##"),
        "........... ########### #@...#&...# #....#....# #..m.#..k.# ########W## #...K....G# ###########".replace("#...K....G#", "#G..K.....#"),
        "............ ############ #@...#&....# #..k.#.....# #....#..m..# ##K####.#### #...W....G.# #G..#......# ############")


FIFTEENTH = {"keep": Keep, "frost": Frost, "robes": Robes, "porter": Porter, "pair": Pair}
