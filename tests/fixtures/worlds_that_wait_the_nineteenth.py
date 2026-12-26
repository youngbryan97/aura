"""A nineteenth set: larger places in which several things go on at once, a new one with nearly every stage, and a bar that runs out.

The sets before this one ask for one thing each. What a player can do one at a time it may still not do together, so these are written
to count that: before her player had seen any of them.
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
    WALL,
    Waits,
)

#: Colours that only these worlds use.
PALE, DEEP, SAND = 10, 13, 7


class Larger(Waits):
    """A place with a bar under it that gets shorter with every act; once it is gone the stage is lost."""

    lasts: tuple[int, ...] = ()

    def begin(self) -> None:
        self.used = 0
        super().begin()

    def act(self, key: str, at: tuple[int, int] | None = None) -> None:
        stage = self.stage
        super().act(key, at)
        if key != "restart" and self.stage == stage and not self.won:
            self.used += 1
            self.over = self.over or self.used >= self.lasts[stage]

    def draw(self) -> np.ndarray:
        picture = super().draw()
        if self.won:
            return picture
        under = np.full((3, picture.shape[1]), GROUND, np.int16)
        long = round(picture.shape[1] * (1 - self.used / self.lasts[self.stage]))
        under[1:, :long] = PALE
        return np.vstack([picture, under])


class Castle(Larger):
    """Two kinds of key and door, guards that go to and fro, a box to be left on a plate, and a way out."""

    lasts = (60, 90, 90, 120)
    maps = ("############## #@...#.......# #.##.#.#####.# #.#..#.#...#.# #.#.##.#.#.#.# #.#....#.#..G# #.######.##### #........#...# ##############",
            "############## #@......#..a.# #..#.##.#.#### #..A..#.#....# ####.##.####.# #b.#.#.......# #..#.#.###.#.# #.....##G.B..# ##############",
            "############## #@...#...h.a.# ####.#.#####.# #............# #.####.#.##### #.A..h.#.....# #.######.###.# #..A...G#....# ##############",
            "############## #@......#..a.# #...o...D..h.# #.......#....# #...P...###### #.......A..b.# ###B########## #...........G# ##############")
    colours = {**Waits.colours, "A": THING, "B": MARK, "P": OTHER, "D": DEEP}

    def begun(self) -> None:
        self.boxes = set(self.where("o"))
        self.guards = {cell: 1 for cell in self.where("h")}
        self.has: set[str] = set()

    def over_it(self, picture: np.ndarray) -> None:
        for letter, colour in (("a", THING), ("b", MARK)):
            for cell in self.where(letter):
                self.put(picture, cell, colour, 1)
        if self.boxes & set(self.where("P")):
            for cell in self.where("D"):
                self.put(picture, cell, GROUND)
        for cell in self.boxes:
            self.put(picture, cell, SAND)
        for cell in self.guards:
            self.put(picture, cell, BAD)
        self.put(picture, self.her, HER)

    def _shut(self, cell: tuple[int, int]) -> bool:
        letter = self.at(cell)
        return letter in "#AB" or (letter == "D" and not self.boxes & set(self.where("P")))

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        to = self.on(self.her, key)
        if to in self.boxes and not self._shut(far := self.on(to, key)) and far not in self.boxes and self.at(far) in ".P@":
            self.boxes = self.boxes - {to} | {far}
        if not self._shut(to) and to not in self.boxes:
            self.her = to
        if self.at(self.her) in "ab":
            door = self.at(self.her).upper()
            self.cells[self.her] = "."
            self.cells[self.cells == door] = "."
        guards = {}
        for (down, across), way in self.guards.items():
            if self.her == (down, across):
                self.over = True
            if self.at((down, across + way)) in "#ABDab" or (down, across + way) in self.boxes:
                way = -way
            if self.at((down, across + way)) not in "#ABDab" and (down, across + way) not in self.boxes:
                across += way
            guards[down, across] = way
        self.guards = guards
        self.over = self.over or self.her in self.guards
        return self.at(self.her) == "G" and not self.over


class Dyeworks(Larger):
    """A press takes a piece, the next puts it down: in a vat, which dyes it, or in the ring of its colour. Two dyes make a third."""

    keys = ()
    presses = True
    lasts = (30, 40, 50, 70)
    maps = ("......... .1...2... ......... ......... .r...s... .........", "........... .1.......x. ........... ........... .....r..... ...........",
            "............. .1...2.....x. ............. ...........y. .r...q....... .............",
            "............. .1...2...3.x. ............. ...........y. .t...r...q... .............")
    colours = {letter: GROUND for letter in ".123rqstxy"}
    begins = {"1": THING, "2": MARK, "3": THING}
    asks = {"r": OTHER, "s": MARK, "q": DEEP, "t": HER}

    def begun(self) -> None:
        self.asks = {**type(self).asks, **({"r": THING} if self.stage == 0 else {})}
        self.lies = {letter: self.where(letter)[0] for letter in "123" if self.where(letter)}
        self.dyed = {letter: (THING if self.stage == 0 and letter == "1" else MARK if self.stage == 0 else WALL) for letter in self.lies}
        self.taken: str | None = None

    def over_it(self, picture: np.ndarray) -> None:
        for letter, colour in (("x", OTHER), ("y", DEEP)):
            for down, across in self.where(letter):
                picture[down * 4 - 1:down * 4 + 5, across * 4 - 1:across * 4 + 5] = PALE
                self.put(picture, (down, across), colour)
        for letter, colour in self.asks.items():
            for down, across in self.where(letter):
                picture[down * 4 - 1:down * 4 + 5, across * 4 - 1:across * 4 + 5] = colour
                self.put(picture, (down, across), GROUND)
        for letter, cell in self.lies.items():
            self.put(picture, cell, self.dyed[letter])
            if letter == self.taken:
                self.put(picture, cell, GROUND, 1)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        if cell is None:
            return False
        on = next((letter for letter, lies in self.lies.items() if lies == cell), None)
        if on is not None:
            self.taken = None if on == self.taken else on
        elif self.taken is not None and self.at(cell) in "xy":
            dye, was = OTHER if self.at(cell) == "x" else DEEP, self.dyed[self.taken]
            self.dyed[self.taken] = dye if was == WALL or was == dye or was == HER else HER
            self.taken = None
        elif self.taken is not None and self.at(cell) in self.asks and self.dyed[self.taken] == self.asks[self.at(cell)]:
            self.lies[self.taken] = cell
            self.taken = None
        filled = set(self.lies.values())
        return all(cell in filled for letter in self.asks for cell in self.where(letter))


class Garden(Larger):
    """She takes one thing along at a time. A seed set down on soil sprouts, water makes the sprout flower, and every bed has to flower."""

    keys = ("up", "down", "left", "right", "space")
    lasts = (50, 80, 110, 200)
    maps = ("############ #@........w# #..........# #...f......# #..........# ############", "############ #@...#....w# #....#.....# #.s.....f..# #....#.....# ############",
            "############# #@..s#.....w# #....#......# #.........f.# ####.#...#### #..f.#s....w# #############",
            "############## #@...#......w# #.##.#.##.##.# #.s#...#f..#.# #.######.#.#.# #.f..#s.#.f..# #s##...##...w# ##############")
    colours = {**Waits.colours, "f": SAND}

    def begun(self) -> None:
        self.lies = {cell: letter for letter in "sw" for cell in self.where(letter)}
        self.beds = dict.fromkeys(self.where("f"), "sprout" if self.stage == 0 else "bare")
        self.held: str | None = None

    def over_it(self, picture: np.ndarray) -> None:
        for (down, across), state in self.beds.items():
            top, left = down * 4, across * 4
            if state != "bare":
                picture[top + 1:top + 4, left + 1:left + 3] = MARK
            if state == "flower":
                picture[top, left:left + 4] = GOAL
        for cell, letter in self.lies.items():
            self.put(picture, cell, THING if letter == "s" else OTHER, 1)
        self.put(picture, self.her, HER)
        if self.held is not None:
            self.put(picture, self.her, THING if self.held == "s" else OTHER, 1)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        if key != "space":
            if self.at(to := self.on(self.her, key)) != "#":
                self.her = to
            return False
        if self.held is None:
            self.held = self.lies.pop(self.her, None)
        elif self.her in self.beds:
            state = self.beds[self.her]
            if (state, self.held) in (("bare", "s"), ("sprout", "w")):
                self.beds[self.her] = "sprout" if state == "bare" else "flower"
                if self.held == "w":
                    self.lies[self.where("w")[0]] = "w"
                self.held = None
        elif self.her not in self.lies:
            self.lies[self.her] = self.held
            self.held = None
        return all(state == "flower" for state in self.beds.values())


class Works(Larger):
    """Rings that lead to one another, belts that carry her on while she stands on them, a switch that turns the belts about, and pits."""

    lasts = (60, 60, 80, 90)
    maps = ("############## #@..#.....1..# #...#........# #.1.######.### #...#......#G# #...#.######.# #####........# ##############",
            "############## #@....#......# #....>>>>>...# ######.####### #G...<<<<....# ##############",
            "############## #@..#....#..G# #...#.2..#...# #.1.#....###.# #...#.1..#...# #...#xxxx#.2.# ##############",
            "############## #@...#......S# #....>>>>>...# #xxx##.####1## #G...>>>>>>>x# #....####..1.# ##############")
    colours = {**Waits.colours}

    def begun(self) -> None:
        self.about = False

    def over_it(self, picture: np.ndarray) -> None:
        for down, across in [*self.where(">"), *self.where("<")]:
            right = (self.at((down, across)) == ">") != self.about
            self.put(picture, (down, across), PALE)
            top, left = down * 4, across * 4
            picture[top + 1:top + 3, left + (2 if right else 0):left + (4 if right else 2)] = DEEP
        for letter, colour in (("1", MARK), ("2", THING)):
            for cell in self.where(letter):
                self.put(picture, cell, colour)
                self.put(picture, cell, GROUND, 1)
        for cell in self.where("S"):
            self.put(picture, cell, OTHER)
        self.put(picture, self.her, HER)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        was = self.her
        if self.at(to := self.on(self.her, key)) != "#":
            self.her = to
        if self.her != was and self.at(self.her) == "S":
            self.about = not self.about
        if self.her != was and self.at(self.her) in "12":
            self.her = next(cell for cell in self.where(self.at(self.her)) if cell != self.her)
        elif self.at(self.her) in "<>":
            way = 1 if (self.at(self.her) == ">") != self.about else -1
            if self.at((self.her[0], self.her[1] + way)) != "#":
                self.her = self.her[0], self.her[1] + way
        self.over = self.at(self.her) == "x"
        return self.at(self.her) == "G"


class TwoOfThem(Larger):
    """A space has the other of the two go. The large one pushes crates and cannot pass a narrow gap, the small one can; each has a home."""

    keys = ("up", "down", "left", "right", "space")
    lasts = (50, 60, 80, 100)
    maps = ("############ #L...#....h# #....#.....# #S...n.....# #..H.#.....# ############", "############ #L..o....H.# ############ #S.......h.# ############",
            "############# #L...o..n..h# #....#..#...# #S...#..#...# #....###....# #.H..n......# #############",
            "############## #L...#.....h.# #..o.n.......# #....#..o....# #S...####n#### #....#.......# #.........o.H# ##############")
    colours = {**Waits.colours, "n": SAND}

    def begun(self) -> None:
        self.who, self.large, self.small = "large", self.where("L")[0], self.where("S")[0]
        self.crates = set(self.where("o"))

    def over_it(self, picture: np.ndarray) -> None:
        for cell in self.where("n"):
            self.put(picture, cell, GROUND, 1)
        for letter, colour, inside in (("H", GOAL, 0), ("h", GOAL, 1)):
            for cell in self.where(letter):
                self.put(picture, cell, colour, inside)
        for cell in self.crates:
            self.put(picture, cell, OTHER)
        self.put(picture, self.large, HER if self.who == "large" else MARK)
        self.put(picture, self.small, HER if self.who == "small" else MARK, 1)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        if key == "space":
            self.who = "small" if self.who == "large" else "large"
            return False
        here, other = (self.large, self.small) if self.who == "large" else (self.small, self.large)
        to = self.on(here, key)
        if to in self.crates and self.who == "large" and self.at(far := self.on(to, key)) not in "#n" and far not in self.crates and far != other:
            self.crates = self.crates - {to} | {far}
        if self.at(to) != "#" and to not in self.crates and to != other and not (self.who == "large" and self.at(to) == "n"):
            if self.who == "large":
                self.large = to
            else:
                self.small = to
        return self.large in self.where("H") and self.small in self.where("h")


NINETEENTH = {"castle": Castle, "dyeworks": Dyeworks, "garden": Garden, "works": Works, "twoofthem": TwoOfThem}
