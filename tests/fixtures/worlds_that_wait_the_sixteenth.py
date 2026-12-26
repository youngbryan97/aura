"""A sixteenth set of small worlds that wait, each with a way of going none of the others has: written before her player had seen
any of them, to count what it makes of what it was not built with.
"""
from __future__ import annotations

from collections import deque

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

ROUND = ("up", "right", "down", "left")


class Steers(Waits):
    """Left and right turn her about where she stands, and up takes her on the way she looks."""

    keys = ("up", "left", "right")
    maps = ("######### #@......# #.####..# #......G# #########", "########## #....#..G# #.##.#.#.# #.#@.#.#.# #.####.#.# #........# ##########")

    def begun(self) -> None:
        self.looks = 0

    def over_it(self, picture: np.ndarray) -> None:
        self.put(picture, self.her, HER)
        down, across = self.her[0] * self.wide, self.her[1] * self.wide
        front = {"up": (0, slice(1, 3)), "down": (3, slice(1, 3)), "left": (slice(1, 3), 0), "right": (slice(1, 3), 3)}[ROUND[self.looks]]
        picture[down:down + self.wide, across:across + self.wide][front] = OTHER

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        if key != "up":
            self.looks = (self.looks + (1 if key == "right" else -1)) % 4
        elif self.at(to := self.on(self.her, ROUND[self.looks])) != "#":
            self.her = to
        return self.at(self.her) == "G"


class Beams(Waits):
    """A light runs from its lamp to the right until something stops it. To come into it is the end of her, and a crate stops it."""

    maps = ("########## #@.......# #...b....# L........# #.......G# ##########", "########### #@........# #.....b...# L.........# #...##.b..# L.........# #........G# ###########")
    colours = {**Waits.colours, "b": GROUND, "L": OTHER}

    def begun(self) -> None:
        self.boxes = set(self.where("b"))

    def lit(self) -> set[tuple[int, int]]:
        lit = set()
        for down, across in self.where("L"):
            while self.at((down, across := across + 1)) != "#" and (down, across) not in self.boxes:
                lit.add((down, across))
        return lit

    def over_it(self, picture: np.ndarray) -> None:
        for down, across in self.lit():
            picture[down * self.wide + 1:down * self.wide + 3, across * self.wide:(across + 1) * self.wide] = BAD
        for cell in self.boxes:
            self.put(picture, cell, THING)
        self.put(picture, self.her, HER)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        to, beyond = self.on(self.her, key), self.on(self.on(self.her, key), key)
        if self.at(to) in "#L" or (to in self.boxes and (self.at(beyond) in "#LG" or beyond in self.boxes)):
            return False
        if to in self.boxes:
            self.boxes = self.boxes - {to} | {beyond}
        self.her = to
        self.over = self.her in self.lit()
        return not self.over and self.at(self.her) == "G"


class Drops(Waits):
    """The piece comes down a step at every act, and left and right take it a step aside as well. It has to come down into the gap."""

    keys = ("left", "right", "down")
    maps = ("######### #aa.....# #.......# #.......# #.......# #####..## #########", "########### #...aa....# #...a.....# #.........# #.........# #.........# #.........# #..######.# #.#######.# ###########")
    colours = {**Waits.colours, "a": GROUND}

    def begun(self) -> None:
        self.piece = set(self.where("a"))
        rows, _columns = self.cells.shape
        self.gap = {cell for cell in self.where(".") if cell[0] == rows - 2 or (self.stage == 1 and cell[0] == rows - 3)}

    def over_it(self, picture: np.ndarray) -> None:
        for cell in self.gap:
            self.put(picture, cell, MARK)
        for cell in self.piece:
            self.put(picture, cell, HER)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        if key != "down" and all(self.at(self.on(one, key)) != "#" for one in self.piece):
            self.piece = {self.on(one, key) for one in self.piece}
        if all(self.at(self.on(one, "down")) != "#" for one in self.piece):
            self.piece = {self.on(one, "down") for one in self.piece}
            return False
        self.over = not self.piece <= self.gap
        return not self.over


class Gears(Waits):
    """A press turns a wheel a quarter round, and those beside it a quarter the other way. All their marks have to be uppermost."""

    keys = ()
    presses = True
    wide = 6
    maps = ("##### #130# #####", "####### #33311# #######")

    def begun(self) -> None:
        self.wheels = {cell: int(self.at(cell)) for letter in "0123" for cell in self.where(letter)}

    def over_it(self, picture: np.ndarray) -> None:
        for (down, across), turned in self.wheels.items():
            self.put(picture, (down, across), THING, 1)
            row, column = down * self.wide, across * self.wide
            at = [(1, slice(2, 4)), (slice(2, 4), 4), (4, slice(2, 4)), (slice(2, 4), 1)][turned]
            picture[row:row + self.wide, column:column + self.wide][at] = OTHER

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        if cell in self.wheels:
            for one, by in ((cell, 1), (self.on(cell, "left"), -1), (self.on(cell, "right"), -1)):
                if one in self.wheels:
                    self.wheels[one] = (self.wheels[one] + by) % 4
        return not any(self.wheels.values())


class Overlay(Waits):
    """The keys move three squares about together. Each of them has to lie in a ring."""

    maps = ("############ #a..a......# #..........# #.a....r..r# #..........# #.......r..# ############", "############# #...r.......# #...........# #r....#.....# #.....r..a..# #..#........# #.....a.....# #..........a# #############")
    colours = {**Waits.colours, "a": GROUND, "r": GROUND}

    def begun(self) -> None:
        self.squares = set(self.where("a"))

    def over_it(self, picture: np.ndarray) -> None:
        for cell in self.where("r"):
            self.put(picture, cell, MARK)
            self.put(picture, cell, GROUND, 1)
        for cell in self.squares:
            self.put(picture, cell, HER, 1)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        to = {self.on(one, key) for one in self.squares}
        if all(self.at(one) != "#" for one in to):
            self.squares = to
        return self.squares == set(self.where("r"))


class Stretch(Waits):
    """Each key puts her head out a square that way, four squares long at the most, and a space draws the rest of her after it. She may
    lie over the pit, and not stand in it."""

    keys = ("up", "down", "left", "right", "space")
    maps = ("########## #@.x..x..# #..x..x.G# ##########", "########### #@.x......# #..x.####.# #xxx.#..xx# #....#.xx.# ####...x.G# ###########")

    def begun(self) -> None:
        self.lies = [self.her]

    def over_it(self, picture: np.ndarray) -> None:
        for cell in self.lies:
            self.put(picture, cell, HER)
        self.put(picture, self.lies[-1], OTHER, 1)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        if key == "space":
            if self.at(self.lies[-1]) != "x":
                self.lies = [self.lies[-1]]
        else:
            to, tail = self.on(self.lies[-1], key), self.lies[0]
            if to in self.lies:
                self.lies.pop()
            elif self.at(to) != "#" and len(self.lies) < 4 and (to[0] == tail[0] or to[1] == tail[1]):
                self.lies.append(to)
        self.her = self.lies[-1]
        return len(self.lies) == 1 and self.at(self.her) == "G"


class Lamps(Waits):
    """Each tile she steps onto is lit, or put out if it was lit. All of them have to be lit at once."""

    maps = ("###### #@ttt# #tttt# ######", "####### ##@tl## #ttttt# #tlttt# #######")
    colours = {**Waits.colours, "t": THING, "l": MARK, "@": MARK}

    def over_it(self, picture: np.ndarray) -> None:
        self.put(picture, self.her, HER, 1)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        if self.at(to := self.on(self.her, key)) != "#":
            self.her = to
            self.cells[to] = "t" if self.at(to) in "l@" else "l"
        return not self.where("t")


class Eater(Waits):
    """She can eat what is no larger than she is. Once nothing of her own size is left she grows, and what is larger is the end of her."""

    wide = 6
    maps = ("######## #@....1# #..#2..# #1.2.3.# ########", "######### #1.3..2.# #..#.#..# #@.1.2.3# #.#2.#.## #..3...1# #########")
    colours = {**Waits.colours, "1": GROUND, "2": GROUND, "3": GROUND}

    def begun(self) -> None:
        self.size = 1

    def over_it(self, picture: np.ndarray) -> None:
        for letter in "123":
            for cell in self.where(letter):
                self.put(picture, cell, THING, 3 - int(letter))
        self.put(picture, self.her, HER, 3 - min(self.size, 3))

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        if self.at(to := self.on(self.her, key)) == "#":
            return False
        self.her, there = to, self.at(to)
        if there in "123":
            self.over = int(there) > self.size
            self.cells[to] = there if self.over else "."
        while not self.over and self.size < 3 and not self.where(str(self.size)):
            self.size += 1
        return not self.over and not any(map(self.where, "123"))


class Trap(Waits):
    """A press puts a stone on a free place, and then the beetle goes a step the shortest way to the edge. It has to be shut in."""

    keys = ()
    presses = True
    maps = ("....... .#...#. ....#.. .#.c... ....... .#...#. ...#...", ".#...#. ..#.... ....#.. .#..c.. ....... .#.#.#. ...#...")

    def begun(self) -> None:
        self.beetle = self.where("c")[0]

    def over_it(self, picture: np.ndarray) -> None:
        self.put(picture, self.beetle, BAD, 0)

    def _way(self) -> list[tuple[int, int]] | None:
        rows, columns = self.cells.shape
        came, ahead = {self.beetle: self.beetle}, deque([self.beetle])
        while ahead:
            here = ahead.popleft()
            if here[0] in (0, rows - 1) or here[1] in (0, columns - 1):
                way = [here]
                while way[-1] != self.beetle:
                    way.append(came[way[-1]])
                return way[::-1]
            for key in STEP:
                if self.at(to := self.on(here, key)) != "#" and to not in came:
                    came[to] = here
                    ahead.append(to)
        return None

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        if cell is None or self.at(cell) == "#" or cell == self.beetle:
            return False
        self.cells[cell] = "#"
        if (way := self._way()) is None:
            return True
        self.beetle = way[1]
        rows, columns = self.cells.shape
        self.over = self.beetle[0] in (0, rows - 1) or self.beetle[1] in (0, columns - 1)
        return False


class Hops(Waits):
    """She goes to where a press is, if that is two squares one way and one the other from her."""

    keys = ()
    presses = True
    maps = ("####### #@....# #.....# #....G# #######", "######## #@..#..# #..#...# #....#.# #....#G# ########")

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        if cell is not None and self.at(cell) != "#" and sorted((abs(cell[0] - self.her[0]), abs(cell[1] - self.her[1]))) == [1, 2]:
            self.her = cell
        return self.at(self.her) == "G"


assert WALL and GOAL
SIXTEENTH = {"steers": Steers, "rays": Beams, "sinks": Drops, "gears": Gears, "overlay": Overlay, "stretch": Stretch, "lamps": Lamps, "eater": Eater,
             "trap": Trap, "hops": Hops}
