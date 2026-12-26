"""An eighteenth set of small worlds that wait, each with a way of going none of the others has: written before her player had seen
any of them, to count what it makes of what it was not built with.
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


class Stack(Waits):
    """The piece above goes from side to side by the keys, and down lets it fall as far as it can. Every hollow below has to be filled."""

    keys = ("left", "right", "down")
    maps = ("....... ....... ....... ##.#.## #######", "......... ......... ......... #.###.#.# #.###.#.# #########")

    def begun(self) -> None:
        self.over = False
        self.at_top = 0

    def over_it(self, picture: np.ndarray) -> None:
        for cell in self.where("f"):
            self.put(picture, cell, THING)
        self.put(picture, (0, self.at_top), HER)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        if key != "down":
            self.at_top = min(max(self.at_top + (1 if key == "right" else -1), 0), self.cells.shape[1] - 1)
            return False
        down = 0
        while self.at((down + 1, self.at_top)) == ".":
            down += 1
        self.over = down < 3
        self.cells[down, self.at_top] = "f"
        return not self.over and all(self.at((row, column)) != "." for row in range(3, self.cells.shape[0]) for column in range(self.cells.shape[1]))


class Sorter(Waits):
    """Things come along the belt, one step an act. A press on a flap opens or shuts it, and what comes over an open one falls into the bin below."""

    keys = ("space",)
    presses = True
    maps = ("a...b...... =====1===2= .....A...B. ...........", "b..a..b....... ====1====2==== ....A....B.... ..............")
    colours = {**Waits.colours, "=": WALL, "A": THING, "B": MARK, "a": GROUND, "b": GROUND, "1": OTHER, "2": OTHER}

    def begun(self) -> None:
        self.open: set[tuple[int, int]] = set()
        self.come = {cell: self.at(cell) for letter in "ab" for cell in self.where(letter)}

    def over_it(self, picture: np.ndarray) -> None:
        for cell in self.open:
            self.put(picture, cell, GROUND)
        for cell, letter in self.come.items():
            self.put(picture, cell, THING if letter == "a" else MARK, 1)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        if cell is not None and self.at(cell) in "12":
            self.open ^= {cell}
        come = {}
        for (down, across), letter in self.come.items():
            to = down, across + 1
            if (down + 1, across) in self.open:
                if self.at((down + 2, across)) != letter.upper():
                    self.over = True
                continue
            if to[1] >= self.cells.shape[1]:
                self.over = True
                continue
            come[to] = letter
        self.come = come
        return not come and not self.over


class ClockHand(Waits):
    """The hand goes a step round at every act. A space while it is at a lit mark puts that out, and at any other lights them all again."""

    keys = ("space", "up")
    maps = ("..... .ooo. .o.o. .oOo. .....", "....... .OoooO. .o...o. .o...o. .o...o. .ooOoo. .......")
    colours = {**Waits.colours, "o": WALL, "O": WALL}

    def begun(self) -> None:
        rows, columns = self.cells.shape
        top, low, west, east = 1, rows - 2, 1, columns - 2
        self.round = [*((top, across) for across in range(west, east)), *((down, east) for down in range(top, low)),
                      *((low, across) for across in range(east, west, -1)), *((down, west) for down in range(low, top, -1))]
        self.hand, self.lit = 1, set(self.where("O"))

    def over_it(self, picture: np.ndarray) -> None:
        for cell in self.lit:
            self.put(picture, cell, GOAL)
        self.put(picture, self.round[self.hand], HER, 1)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        if key == "space":
            here = self.round[self.hand]
            self.lit = self.lit - {here} if here in self.lit else set(self.where("O"))
        self.hand = (self.hand + 1) % len(self.round)
        return not self.lit


class Mines(Waits):
    """A press uncovers a tile. So many dots on it as there are bad ones beside it, a corner counting too. A bad one ends it; all of the others are to be uncovered."""

    keys = ()
    presses = True
    maps = ("tttt tttt tttm tttt", "ttttt tttmt ttttt mtttt ttttt")
    wide = 7
    colours = {**Waits.colours, "t": GROUND, "m": GROUND}

    def begun(self) -> None:
        self.seen: set[tuple[int, int]] = set()

    def over_it(self, picture: np.ndarray) -> None:
        for down, across in np.ndindex(*self.cells.shape):
            self.put(picture, (down, across), WALL if (down, across) in self.seen else OTHER, 1)
            if (down, across) in self.seen:
                many = sum(self.at((down + one, across + two)) == "m" for one in (-1, 0, 1) for two in (-1, 0, 1))
                for number in range(many):
                    picture[down * self.wide + 2 + 2 * (number // 2), across * self.wide + 2 + 2 * (number % 2)] = HER

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        if cell is None or self.at(cell) not in "tm":
            return False
        self.over = self.at(cell) == "m"
        self.seen.add(cell)
        return not self.over and len(self.seen) == len(self.where("t"))


class Bars(Waits):
    """Each button makes the bar longer or shorter by its own dots. It has to be as long as the one above it."""

    keys = ()
    presses = True
    wide = 6
    maps = ("......... ......... .3...1...", "............ ............ .4...3...2..")
    lengths = ((2, 7), (4, 11))
    colours = {**Waits.colours, "1": GROUND, "3": GROUND, "4": GROUND, "2": GROUND}

    def begun(self) -> None:
        self.long, self.wanted = self.lengths[self.stage]

    def over_it(self, picture: np.ndarray) -> None:
        for row, long, colour in ((0, self.wanted, GOAL), (1, self.long, HER)):
            picture[row * self.wide + 1:row * self.wide + 3, 0:long * 3] = colour
        for letter in "1342":
            for cell in self.where(letter):
                self.put(picture, cell, THING if letter in "34" else BAD)
                down, across = cell[0] * self.wide, cell[1] * self.wide
                for dot in range(int(letter)):
                    picture[down + 1 + dot % 2 * 2, across + 1 + dot // 2 * 2] = GROUND

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        if cell is not None and self.at(cell) in "1342":
            by = int(self.at(cell)) * (1 if self.at(cell) in "34" else -1)
            if self.at(cell) == "3" and self.stage == 1:
                by = -3
            if self.at(cell) == "2":
                by = 2
            if 0 < self.long + by <= self.cells.shape[1]:
                self.long += by
        return self.long == self.wanted


class Road(Waits):
    """Carts go along their lanes, a step an act, and come in again at the other side. To be run over is the end of her."""

    maps = ("####G#### #.......# r..r..r.. #.......# .l...l... #...@...#", "#####G##### r....r..... ..l....l..l #.........# r..r....... .l....l.... #....@....#")
    colours = {**Waits.colours, "r": GROUND, "l": GROUND}

    def begun(self) -> None:
        self.carts = {cell: 1 if self.at(cell) == "r" else -1 for letter in "rl" for cell in self.where(letter)}

    def over_it(self, picture: np.ndarray) -> None:
        for cell, way in self.carts.items():
            self.put(picture, cell, BAD if way > 0 else OTHER)
        self.put(picture, self.her, HER)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        was = self.her
        if self.at(to := self.on(self.her, key)) != "#":
            self.her = to
        columns = self.cells.shape[1]
        crossed = self.her in self.carts and (self.her[0], (self.her[1] + self.carts[self.her]) % columns) == was
        self.carts = {(down, (across + way) % columns): way for (down, across), way in self.carts.items()}
        self.over = self.her in self.carts or crossed
        return self.at(self.her) == "G" and not self.over


class Sizes(Waits):
    """Up and down make the square larger and smaller, left and right take it along. It has to lie just in the frame."""

    maps = ("05 14 05 11", "04 06 07 26")
    begins = ((3, 4), (5, 14))

    def begin(self) -> None:
        super().begin()
        if not self.won:
            self.cells = np.full((5, 9), ".")

    def begun(self) -> None:
        self.half, self.middle = self.begins[self.stage]
        _one, _two, self.wanted, self.there = (int(number) for number in self.maps[self.stage].split())

    def over_it(self, picture: np.ndarray) -> None:
        for half, middle, colour, hollow in ((self.wanted + 1, self.there, MARK, True), (self.half, self.middle, HER, False)):
            picture[max(10 - half, 0):10 + half, max(middle - half, 0):middle + half] = colour
            if hollow:
                picture[10 - half + 1:10 + half - 1, middle - half + 1:middle + half - 1] = GROUND

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        if key in ("up", "down"):
            self.half = min(max(self.half + (1 if key == "up" else -1), 2), 8)
        else:
            self.middle = min(max(self.middle + (2 if key == "right" else -2), 4), 32)
        return self.half == self.wanted and abs(self.middle - self.there) < 2


class Cuts(Waits):
    """A press cuts a rope, and what hung on it falls. It may break a crate, and nothing may fall on the bird. All the crates are to be broken."""

    keys = ()
    presses = True
    maps = ("####### .|.|.|. .w.|.w. ...w... .c.v.c. #######", "######### .|.|.|.|. .|.w.|.w. .w...|... .....w... .c.v.v.c. #########")
    colours = {**Waits.colours, "|": MARK, "w": GROUND, "c": GROUND, "v": GROUND}

    def begun(self) -> None:
        self.hangs = {across: down for down, across in self.where("w")}
        self.lies: set[int] = set()

    def over_it(self, picture: np.ndarray) -> None:
        last = self.cells.shape[0] - 2
        for down, across in self.where("|"):
            if across not in self.hangs:
                self.put(picture, (down, across), GROUND)
            else:
                picture[down * self.wide:(down + 1) * self.wide, across * self.wide:(across + 1) * self.wide] = GROUND
                picture[down * self.wide:(down + 1) * self.wide, across * self.wide + 1:across * self.wide + 3] = MARK
        for letter, colour in (("c", THING), ("v", HER)):
            for cell in self.where(letter):
                if cell[1] not in self.lies:
                    self.put(picture, cell, colour, 0 if letter == "c" else 1)
        for across, down in self.hangs.items():
            self.put(picture, (down, across), OTHER)
        for across in self.lies:
            self.put(picture, (last, across), OTHER)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        if cell is None or self.at(cell) != "|" or cell[1] not in self.hangs:
            return False
        del self.hangs[cell[1]]
        self.lies.add(cell[1])
        self.over = any(across in self.lies for _down, across in self.where("v"))
        return not self.over and all(across in self.lies for _down, across in self.where("c"))


class Folds(Waits):
    """A key folds the sheet over from that side by one: what lay there comes to lie on what is next to it. All the spots have to lie on one."""

    maps = ("..... .s... ....s ..... .....", "s...... ....... ....... .....s. ....... ...s...")
    colours = {**Waits.colours, "s": GROUND}

    def begun(self) -> None:
        self.sheet = self.cells == "s"
        self.top, self.left = 0, 0

    def over_it(self, picture: np.ndarray) -> None:
        for (down, across), spot in np.ndenumerate(self.sheet):
            self.put(picture, (self.top + down, self.left + across), HER)
            if spot:
                self.put(picture, (self.top + down, self.left + across), THING, 1)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        sheet = self.sheet if key in ("up", "down") else self.sheet.T
        if len(sheet) < 2:
            return False
        first, rest = (sheet[0], sheet[1:].copy()) if key in ("up", "left") else (sheet[-1], sheet[:-1].copy())
        rest[0 if key in ("up", "left") else -1] |= first
        self.sheet = rest if key in ("up", "down") else rest.T
        self.top += key == "up"
        self.left += key == "left"
        return int(self.sheet.sum()) == 1


class Charge(Waits):
    """Each space winds her up by one, as the dots above show; the next key takes her so many places further at one go, over whatever is there."""

    keys = ("up", "down", "left", "right", "space")
    maps = ("~~~~~~~~~ ######### #@.x..xG# #..x..x.# #########", "~~~~~~~~~~ ########## #@..xx..x# #...xx..x# #xxxxxxx.# #.xx..xx.# #G.x..xx.# ##########")

    def begun(self) -> None:
        self.wound = 0

    def over_it(self, picture: np.ndarray) -> None:
        for cell in self.where("~"):
            self.put(picture, cell, GROUND)
        for number in range(self.wound):
            self.put(picture, (0, 2 * number), OTHER, 1)
        self.put(picture, self.her, HER)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        if key == "space":
            self.wound = min(self.wound + 1, 4)
            return False
        to = self.her
        for _step in range(self.wound + 1):
            to = self.on(to, key)
        self.wound = 0
        if self.at(to) in ".@Gx":
            self.her = to
        self.over = self.at(self.her) == "x"
        return self.at(self.her) == "G"


EIGHTEENTH = {"stack": Stack, "sorter": Sorter, "clockhand": ClockHand, "mines": Mines, "bars": Bars, "road": Road, "sizes": Sizes,
              "cuts": Cuts, "folds": Folds, "charge": Charge}
