"""A seventh set of small worlds that stand still until she acts: falling all the way, wind, floating up, a vault, locks that use up
their keys, a pull she can turn round, boots, ladders and boxes that fall. Written on 24 December 2026 before her player was tried on
any of them. They copy no published game.
"""
from __future__ import annotations

import numpy as np

from tests.fixtures.worlds_that_wait import (
    GROUND,
    HER,
    MARK,
    OTHER,
    THING,
    Waits,
)

WATER, COIN = 1, 3


class Drops(Waits):
    """She falls all the way at once. Up is a hop of one from a footing, and the thorns are the end of her."""

    maps = ("########## #@.......# ####.....# #.....####  #.......G# ##########".replace("  ", " "),
            "########### #@........# ####..###.# #....x....# #..########  #........G# ###########".replace("  ", " "))

    def falls(self) -> None:
        while self.at(self.on(self.her, "down")) != "#" and self.at(self.her) not in "Gx":
            self.her = self.on(self.her, "down")

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        to = self.on(self.her, key)
        if key == "up":
            if self.at(self.on(self.her, "down")) == "#" and self.at(to) != "#":
                self.her = to
                return self.at(self.her) == "G"
        elif key != "down" and self.at(to) != "#":
            self.her = to
        self.falls()
        self.over = self.at(self.her) == "x"
        return self.at(self.her) == "G"


class Wind(Waits):
    """The wind blows her a step to the left after every act, where nothing is in the way."""

    maps = ("######### #...#...# #.#...#.# #G..#..@# #########", "########## #..#..#..# #.#..#..@# #...#..#.# #G#....#.# ##########")

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        if self.at(to := self.on(self.her, key)) != "#":
            self.her = to
            if self.at(to) == "G":
                return True
        if self.at(to := self.on(self.her, "left")) != "#":
            self.her = to
        return self.at(self.her) == "G"


class Floats(Waits):
    """She rises a step at every act; down is a dive of two."""

    maps = ("######### #...#...# #.......# #@..#..G# #########", "########## #....#...# #.##...#.# #.@#.#...# #....#..G# ##########")

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        if key == "down":
            for _ in range(2):
                if self.at(to := self.on(self.her, "down")) != "#":
                    self.her = to
            return self.at(self.her) == "G"
        if key != "up" and self.at(to := self.on(self.her, key)) != "#":
            self.her = to
        if self.at(self.her) != "G" and self.at(to := self.on(self.her, "up")) != "#":
            self.her = to
        return self.at(self.her) == "G"


class Vault(Waits):
    """The way out lets her in once nothing is left to take."""

    maps = ("######### #@..c..G# #..#..#.# #.c#....# #########", "########## #c..#...c# #.@.#.#..# #...G.#..# #.#...c..# ##########")
    colours = {**Waits.colours, "c": GROUND}

    def over_it(self, picture: np.ndarray) -> None:
        for cell in self.where("c"):
            self.put(picture, cell, COIN, 1)
        self.put(picture, self.her, HER)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        letter = self.at(to := self.on(self.her, key))
        if letter == "#" or (letter == "G" and self.where("c")):
            return False
        self.her = to
        if letter == "c":
            self.cells[to] = "."
        return letter == "G"


class Locks(Waits):
    """Each lock uses up a key."""

    maps = ("######### #@..k#..# #....l.G# #....#..# #########", "########### #@.k#.k#..# #...l..l.G# #...#..#..# ###########",
            "########### #k..#..l.G# #.@.l..#### #k..#...k.# ###########")
    colours = {**Waits.colours, "k": GROUND, "l": OTHER}

    def begun(self) -> None:
        self.has = 0

    def over_it(self, picture: np.ndarray) -> None:
        for cell in self.where("k"):
            self.put(picture, cell, THING, 1)
        self.put(picture, self.her, HER)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        letter = self.at(to := self.on(self.her, key))
        if letter == "#" or (letter == "l" and not self.has):
            return False
        self.her = to
        if letter in "kl":
            self.has += 1 if letter == "k" else -1
            self.cells[to] = "."
        return letter == "G"


class Turned(Waits):
    """She falls all the way, down or up: space turns the pull round."""

    keys = ("left", "right", "space")
    maps = ("######### #.....G.# #..###..# #@......# #########", "########## #...#....# #......#.# #.#..##..# #@#....#G# ##########")

    def begun(self) -> None:
        self.pull = "down"

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        if key == "space":
            self.pull = "up" if self.pull == "down" else "down"
        elif self.at(to := self.on(self.her, key)) != "#":
            self.her = to
        while self.at(self.her) != "G" and self.at(to := self.on(self.her, self.pull)) != "#":
            self.her = to
        return self.at(self.her) == "G"


class Boots(Waits):
    """The water keeps her out until she has the boots."""

    maps = ("######### #@..ww.G# #...ww..# #b..ww..# #########", "########## #..w...w.# #@.w.b.wG# #..#...w.# #......w.# ##########")
    colours = {**Waits.colours, "w": WATER, "b": GROUND}

    def begun(self) -> None:
        self.shod = False

    def over_it(self, picture: np.ndarray) -> None:
        for cell in self.where("b"):
            self.put(picture, cell, MARK, 1)
        self.put(picture, self.her, HER)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        letter = self.at(to := self.on(self.her, key))
        if letter == "#" or (letter == "w" and not self.shod):
            return False
        self.her = to
        if letter == "b":
            self.shod = True
            self.cells[to] = "."
        return letter == "G"


class Ladders(Waits):
    """She falls a step at every act but on a ladder, and only a ladder takes her up."""

    maps = ("######### #......G# #.h###### #.h.....# #@h.....# #########", "########## #G.......# #####h#### #..h.h...# ##.h####.# #..h....@# ##########")
    colours = {**Waits.colours, "h": THING}

    def over_it(self, picture: np.ndarray) -> None:
        self.put(picture, self.her, HER, 1 if self.at(self.her) == "h" else 0)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        to = self.on(self.her, key)
        if self.at(to) != "#" and not (key == "up" and self.at(self.her) != "h"):
            self.her = to
        elif self.at(self.her) == "h":
            return False
        if self.at(self.her) not in "hG" and self.at(below := self.on(self.her, "down")) not in "#h":
            self.her = below
        return self.at(self.her) == "G"


class Boxfall(Waits):
    """She walks on the ground and so does a box: pushed over an edge it falls, and she can walk over it."""

    maps = ("########## #........# #@.b....G# ####.##### ##########", "############# #...........# #@.b...b...G# #####.###.### #############")
    keys = ("left", "right")

    def draw(self) -> np.ndarray:
        picture = super().draw()
        if not self.won:
            for cell in self.boxes:
                self.put(picture, cell, THING)
            self.put(picture, self.her, HER)
        return picture

    def begun(self) -> None:
        self.boxes = self.where("b")

    def fallen(self, cell: tuple[int, int]) -> tuple[int, int]:
        while self.at(to := self.on(cell, "down")) != "#" and to not in self.boxes:
            cell = to
        return cell

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        to = self.on(self.her, key)
        if to in self.boxes:
            beyond = self.on(to, key)
            if self.at(beyond) == "#" or beyond in self.boxes:
                return False
            self.boxes.remove(to)
            self.boxes.append(self.fallen(beyond))
        if self.at(to) != "#":
            self.her = self.fallen(to)
        return self.at(self.her) == "G"


SEVENTH = {"drops": Drops, "wind": Wind, "floats": Floats, "vault": Vault, "locks": Locks, "turned": Turned, "boots": Boots, "ladders": Ladders,
           "boxfall": Boxfall}
