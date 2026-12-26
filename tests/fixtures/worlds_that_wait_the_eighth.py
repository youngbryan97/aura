"""An eighth set of small worlds that stand still until she acts. Each begins with one thing to find out and has another at every
stage, on top of those before: keys, boxes, plates, levers, ice, thorns, pads, hunters. Every stage has a number of acts it has to be
done in, after which it begins again. Written on 24 December 2026 before her player was tried on any of them. They copy no
published game.

Letters: ``#`` wall, ``@`` her, ``G`` the way out, ``c`` to be taken before it opens, ``x`` thorns, ``k`` and ``K`` keys to the doors
``d`` and ``D``, ``b`` box, ``h`` hole a box fills, ``p`` plate that holds the gate ``g`` open while something lies on it, ``v`` lever
that turns the gate ``t`` when she comes onto it, ``o`` pads that send her to each other, ``i`` ice, ``<>^`` one way only, ``m`` a hunter.
"""
from __future__ import annotations

import numpy as np

from tests.fixtures.worlds_that_wait import GROUND, WALL, Waits

HERS, OUT, COIN, THORN, KEY, OTHER_KEY, BOX, HOLE, PLATE, LEVER, PAD, ICE, HUNTER = 9, 14, 11, 8, 6, 12, 15, 1, 3, 10, 13, 7, 4


class Mixed(Waits):
    """One world of these: what stands where is all there is to it."""

    colours = {"#": WALL, "x": THORN, "d": KEY, "D": OTHER_KEY, "h": HOLE, "p": PLATE, "g": PLATE, "t": LEVER, "o": PAD, "i": ICE, "G": OUT}
    most = 90

    def begun(self) -> None:
        self.boxes, self.hunters = set(self.where("b")), self.where("m")
        for cell in (*self.boxes, *self.hunters, self.her):
            self.cells[cell] = "."
        self.has: frozenset[str] = frozenset()
        self.turned, self.used = False, 0

    def draw(self) -> np.ndarray:
        rows, columns = self.cells.shape
        picture = np.full((rows * 4, columns * 4), GROUND, np.int16)
        if self.won:
            return picture
        for cell in np.ndindex(rows, columns):
            letter = self.at(cell)
            if letter in "#xhiG":
                self.put(picture, cell, self.colours[letter])
            elif letter in "dD" or (letter == "g" and not self.held_open()) or (letter == "t" and not self.turned):
                self.put(picture, cell, self.colours[letter])
                self.put(picture, cell, GROUND, 1)
            elif letter in "kKcpvo":
                self.put(picture, cell, {"k": KEY, "K": OTHER_KEY, "c": COIN, "p": PLATE, "v": LEVER, "o": PAD}[letter], 1)
            elif letter in "<>^":
                down, across = cell[0] * 4, cell[1] * 4
                head = {"<": [(1, 1), (2, 1), (0, 2), (3, 2)], ">": [(1, 2), (2, 2), (0, 1), (3, 1)], "^": [(1, 1), (1, 2), (2, 0), (2, 3)]}[letter]
                for one, two in head:
                    picture[down + one, across + two] = 2
        for cell in self.boxes:
            self.put(picture, cell, BOX)
        for cell in self.hunters:
            self.put(picture, cell, HUNTER)
        self.put(picture, self.her, HERS)
        return picture

    def held_open(self) -> bool:
        return any(cell == self.her or cell in self.boxes for cell in self.where("p"))

    def shut(self, cell: tuple[int, int], key: str) -> bool:
        letter = self.at(cell)
        return (letter == "#" or (letter == "G" and bool(self.where("c"))) or (letter in "dD" and {"d": "k", "D": "K"}[letter] not in self.has)
                or (letter == "g" and not self.held_open()) or (letter == "t" and not self.turned)
                or (letter in "<>^" and key == {"<": "right", ">": "left", "^": "down"}[letter]))

    def goes(self, key: str) -> bool:
        """One step of hers, with the box before her."""
        to = self.on(self.her, key)
        if self.shut(to, key):
            return False
        if to in self.boxes:
            beyond = self.on(to, key)
            if self.shut(beyond, key) or beyond in self.boxes or self.at(beyond) in "Gokcv":
                return False
            self.boxes.remove(to)
            if self.at(beyond) == "h":
                self.cells[beyond] = "."
            else:
                self.boxes.add(beyond)
        elif self.at(to) == "h":
            return False
        self.her = to
        return True

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        self.used += 1
        went = self.goes(key)
        while went and self.at(self.her) == "i" and self.goes(key):
            pass
        letter = self.at(self.her)
        if went and letter in "kKc":
            self.has |= {letter}
            self.cells[self.her] = "."
        elif went and letter == "v":
            self.turned = not self.turned
        elif went and letter == "o":
            self.her = next((other for other in self.where("o") if other != self.her), self.her)
        if letter == "G":
            return True
        # A hunter takes a step at every other act.
        for number, at in enumerate(self.hunters if self.used % 2 == 0 else ()):
            self.hunters[number] = self.nearer(at, key)
        self.over = letter == "x" or self.her in self.hunters or self.used >= self.most
        return False

    def nearer(self, at: tuple[int, int], key: str) -> tuple[int, int]:
        down, across = self.her[0] - at[0], self.her[1] - at[1]
        ways = [(int(np.sign(down)), 0), (0, int(np.sign(across)))]
        for way in ways if abs(down) >= abs(across) else ways[::-1]:
            to = at[0] + way[0], at[1] + way[1]
            if way != (0, 0) and self.at(to) in ".cx" and to not in self.boxes and to not in self.hunters:
                return to
        return at

    def state(self) -> tuple:
        return self.her, self.cells.tobytes(), frozenset(self.boxes), tuple(self.hunters), self.has, self.turned, self.used % 2


class House(Mixed):
    """Keys, then thorns, then a second key, then a box in the way."""

    maps = ("######### #@..#..G# #.k.d...# #...#...# #########",
            "########## #@..x..k.# #.x.x.##.# #......x.# #.#.d....# #...#.xG.# ##########",
            "########## #@.K#..k.# #...D....# #.x.###### #...d...G# ##########",
            "########### #@..#..K..# #.b.b..#..# #.#.#..#..# #k..#..#DG# ###d#..#### #......#..# ###########")


class Works(Mixed):
    """A box and a hole, then a plate and its gate, then a lever, then all of them."""

    maps = ("######### #@b.h..G# ##..##### #########",
            "########## #@...#...# #.b..g.G.# #..p.#...# #....#...# ##########",
            "########## #@...t..G# #.##.##### #v#......# #........# ##########",
            "########### #@..b.h..v# #....###### #.b..g.t.G# #..p.###### #....###### ###########")


class Cellar(Mixed):
    """Ice, then things to take on the way, then pads, then a hunter."""

    maps = ("######### #@iiii..# #.iiii#.# #.iiii.G# #########",
            "########## #@iiiic..# #.iii#i..# #c.iiii.G# ##########",
            "########## #@..#..c.# #...#....# #..o#.o..# #.c.#...G# ##########",
            "########## #@......c# #.##.##..# #....#.m.# #c.##..#G# ##########")


class Woods(Mixed):
    """One-way paths, then thorns and something to take, then a hunter that can be shut out, then a key as well."""

    maps = ("######### #@.>..<.# #.#####.# #...>...# #.###.#G# #########",
            "########## #@.>..x.c# #.####.#.# #...>....# #.#####.## #.......G# ##########",
            "############ #@...#....m# #.##.>.##..# #....#.##..# #.##.#....G# ############",
            "############ #@..k#...m.# #.##.d.##..# #....#.##.x# #..c.#....G# ############")


EIGHTH = {"house": House, "works": Works, "cellar": Cellar, "woods": Woods}
