"""A seventeenth set of small worlds that wait, each with a way of going none of the others has: written before her player had seen
any of them, to count what it makes of what it was not built with.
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
    Waits,
)


class Wraps(Waits):
    """Who walks off one side comes in at the other."""

    maps = ("..#.... ..#.G.. @.#.... ..#....", "..#..#. ..#.... ######. ..#G.#. @.#..#.")

    def on(self, at: tuple[int, int], key: str) -> tuple[int, int]:
        rows, columns = self.cells.shape
        return (at[0] + STEP[key][0]) % rows, (at[1] + STEP[key][1]) % columns

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        if self.at(to := self.on(self.her, key)) != "#":
            self.her = to
        return self.at(self.her) == "G"


class Onward(Waits):
    """From each colour of floor she can go only onto the one that comes after it, round and round."""

    maps = ("####### #@caba# #abaca# #cacbG# #######", "######## #@aabcc# #cbcabc# #bbcaba# #aacccc# #ccbaaG# ########")
    colours = {**Waits.colours, "a": MARK, "b": OTHER, "c": THING}
    after = {"@": "a", "a": "b", "b": "c", "c": "a"}

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        to = self.on(self.her, key)
        if self.at(to) in ("G", self.after[self.at(self.her)]):
            self.her = to
        return self.at(self.her) == "G"


class Glue(Waits):
    """Boxes that touch stick together, and go as one from then on. All of them have to come to lie on the marks."""

    maps = ("######### #@......# #..b.b..# #.......# #..mm...# #########", "######### #@......# #.b..b..# #...b...# #....mm.# #....m..# #########")
    colours = {**Waits.colours, "b": GROUND, "m": MARK}

    def begun(self) -> None:
        self.boxes = set(self.where("b"))

    def over_it(self, picture: np.ndarray) -> None:
        for cell in self.boxes:
            self.put(picture, cell, THING)
        self.put(picture, self.her, HER)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        to = self.on(self.her, key)
        if self.at(to) == "#":
            return False
        if to in self.boxes:
            stuck, left = {to}, [to]
            while left:
                here = left.pop()
                for way in STEP:
                    if (beside := self.on(here, way)) in self.boxes and beside not in stuck:
                        stuck.add(beside)
                        left.append(beside)
            moved = {self.on(one, key) for one in stuck}
            if any(self.at(one) == "#" for one in moved) or moved & (self.boxes - stuck):
                return False
            self.boxes = self.boxes - stuck | moved
        self.her = to
        return self.boxes == set(self.where("m"))


class Cannon(Waits):
    """She goes to and fro below. A space sends a ball up and to the right, which comes back off the walls at the sides; what it hits is gone."""

    keys = ("left", "right", "space")
    maps = ("######### #..t....# #.......# #.......# #.......# #@......# #########", "########## #..t...t.# #........# #........# #..##....# #........# #........# #@.......# ##########")
    colours = {**Waits.colours, "t": THING}

    def begun(self) -> None:
        self.ball = None

    def over_it(self, picture: np.ndarray) -> None:
        self.put(picture, self.her, HER)
        if self.ball is not None:
            self.put(picture, self.ball, MARK, 1)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        self.ball = None
        if key != "space":
            if self.at(to := self.on(self.her, key)) != "#":
                self.her = to
            return False
        (down, across), by = self.her, 1
        while True:
            if self.at((down, across + by)) == "#":
                by = -by
            to = down - 1, across + by
            if self.at(to) == "#":
                break
            down, across = to
            if self.at(to) == "t":
                self.cells[to] = "."
                break
        self.ball = down, across
        return not self.where("t")


class HotCold(Waits):
    """Under one of the tiles lies what is looked for. A press on another shows by its colour how near that is."""

    keys = ()
    presses = True
    maps = ("ttttt ttttt tttht ttttt ttttt", "tttttttt tttttttt tttttttt tttttttt thtttttt tttttttt")
    colours = {**Waits.colours, "t": GROUND, "h": GROUND}

    def begun(self) -> None:
        self.pressed: set[tuple[int, int]] = set()

    def over_it(self, picture: np.ndarray) -> None:
        there = self.where("h")[0]
        for cell in (*self.where("t"), there):
            far = abs(cell[0] - there[0]) + abs(cell[1] - there[1])
            self.put(picture, cell, THING if cell not in self.pressed else BAD if far < 3 else MARK if far < 5 else OTHER)
            down, across = cell[0] * self.wide, cell[1] * self.wide
            picture[down + self.wide - 1, across:across + self.wide] = GROUND
            picture[down:down + self.wide, across + self.wide - 1] = GROUND

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        if cell is not None and self.at(cell) in "th":
            self.pressed.add(cell)
        return self.where("h")[0] in self.pressed


class Differs(Waits):
    """The board on the right is as the one on the left but for a few places. A press there marks one; a press anywhere else, and all are to be marked anew."""

    keys = ()
    presses = True
    maps = ("ff.f#ff.. .f..#.ff. f.ff#..ff ..f.#..f.", "f.ff.#f.fff ff..f#.f..f .fff.#.fff. f..ff#ff.ff ..f..#..f.f")
    colours = {**Waits.colours, "f": THING}

    def begun(self) -> None:
        self.marked: set[tuple[int, int]] = set()

    def over_it(self, picture: np.ndarray) -> None:
        for cell in self.marked:
            self.put(picture, cell, BAD, 1)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        half = self.cells.shape[1] // 2
        differ = {(int(down), int(across) + half + 1) for down, across in np.argwhere(self.cells[:, :half] != self.cells[:, half + 1:])}
        if cell is not None and cell[1] > half and self.at(cell) != "#":
            self.marked = self.marked | {cell} if cell in differ else set()
        return self.marked == differ


class Lines(Waits):
    """She goes from ring to ring along the lines, as far as the next ring at each key."""

    maps = ("@--o--o ...|... o--o--o |.....| o--o--G", "@--o....o--o |..|....|..| o..o--o-o..| |.....|....| o--o..o--o.| ...|.....|.| G--o..o--o-o")
    colours = {**Waits.colours, "@": GROUND, "G": GROUND}

    def over_it(self, picture: np.ndarray) -> None:
        for (down, across), letter in np.ndenumerate(self.cells):
            row, column = down * self.wide, across * self.wide
            if letter == "-":
                picture[row + 1:row + 3, column:column + self.wide] = OTHER
            elif letter == "|":
                picture[row:row + self.wide, column + 1:column + 3] = OTHER
            elif letter in "o@G":
                self.put(picture, (down, across), MARK if letter != "G" else THING)
        self.put(picture, self.her, HER, 1)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        along, to = "-" if key in ("left", "right") else "|", self.on(self.her, key)
        if self.at(to) == along:
            while self.at(to) == along:
                to = self.on(to, key)
            self.her = to
        return self.at(self.her) == "G"


class Threes(Waits):
    """A press on one and then on its neighbour has them change places, if three alike come to lie in a row by it, and those go."""

    keys = ()
    presses = True
    maps = ("bac bac acb", "bbba baab aaba")
    colours = {**Waits.colours, "a": GROUND, "b": GROUND, "c": GROUND}
    wide = 6

    def begun(self) -> None:
        self.first: tuple[int, int] | None = None

    def over_it(self, picture: np.ndarray) -> None:
        for letter, colour in (("a", THING), ("b", MARK), ("c", OTHER)):
            for cell in self.where(letter):
                if cell == self.first:
                    self.put(picture, cell, HER)
                self.put(picture, cell, colour, 1)

    def _in_a_row(self) -> set[tuple[int, int]]:
        gone = set()
        for (down, across), letter in np.ndenumerate(self.cells):
            for one, two in ((0, 1), (1, 0)):
                line = [(down + one * far, across + two * far) for far in range(3)]
                if letter != "." and all(self.at(cell) == letter for cell in line):
                    gone |= set(line)
        return gone

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        if cell is None or self.at(cell) in ".#":
            self.first = None
            return False
        if self.first is None or abs(cell[0] - self.first[0]) + abs(cell[1] - self.first[1]) != 1:
            self.first = None if cell == self.first else cell
            return False
        one, two, self.first = self.first, cell, None
        self.cells[one], self.cells[two] = self.cells[two], self.cells[one]
        if not (gone := self._in_a_row()):
            self.cells[one], self.cells[two] = self.cells[two], self.cells[one]
        for there in gone:
            self.cells[there] = "."
        return bool((self.cells == ".").all())


class Turnstile(Waits):
    """Two arms turn about a post. Run against, they go a quarter round and let her by."""

    maps = ("####### #@....# #.....# ###o### #.....# #....G# #######".replace("###o###", "##.o.##"), "######### #@..#...# #...#...# ##.o#.o.# #...#...# #...#...# #......G# #########")
    colours = {**Waits.colours, "o": OTHER}

    def begun(self) -> None:
        self.lies = dict.fromkeys(self.where("o"), 0)

    def _arms(self, post: tuple[int, int]) -> dict[tuple[int, int], tuple[int, int]]:
        return {(post[0] + down, post[1] + across): (down, across) for down, across in (((0, -1), (0, 1)), ((-1, 0), (1, 0)))[self.lies[post]]}

    def over_it(self, picture: np.ndarray) -> None:
        for post in self.lies:
            for arm in self._arms(post):
                self.put(picture, arm, THING, 1)
        self.put(picture, self.her, HER)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        to = self.on(self.her, key)
        if self.at(to) in "#o":
            return False
        for post in self.lies:
            if (arm := self._arms(post).get(to)) is not None:
                if (arm[0] == 0) == (STEP[key][0] == 0):
                    return False
                self.lies[post] = 1 - self.lies[post]
        self.her = to
        return self.at(self.her) == "G"


class Bait(Waits):
    """The dog comes a step nearer at every act, and is the end of her. A space lays down a bone where she stands, and the dog goes to that instead."""

    keys = ("up", "down", "left", "right", "space")
    maps = ("########## #@.......# #.####.##.# #......d.# #.##.###.# #.......G# ##########".replace("#.####.##.#", "#.###.##.#"),
            "########### #@..#.....# #.#.#.###.# #.#...#d..# #.###.#.#.# #.......#G# ###########")
    colours = {**Waits.colours, "d": GROUND}

    def begun(self) -> None:
        self.dog, self.bone, self.eats = self.where("d")[0], None, 0

    def over_it(self, picture: np.ndarray) -> None:
        if self.bone is not None:
            self.put(picture, self.bone, MARK, 1)
        self.put(picture, self.dog, BAD)
        self.put(picture, self.her, HER)

    def _nearer(self, to: tuple[int, int]) -> tuple[int, int]:
        far, ahead = {to: 0}, [to]
        for here in ahead:
            for key in STEP:
                if self.at(beside := self.on(here, key)) != "#" and beside not in far:
                    far[beside] = far[here] + 1
                    ahead.append(beside)
        return min((far.get(self.on(self.dog, key), 99), order, self.on(self.dog, key)) for order, key in enumerate(STEP))[2]

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        if key == "space":
            self.bone, self.eats = self.her, 0
        elif self.at(to := self.on(self.her, key)) != "#":
            self.her = to
        if self.at(self.her) == "G":
            return True
        if self.dog == self.bone:
            self.eats += 1
            if self.eats > 3:
                self.bone, self.eats = None, 0
        elif self.dog != self.her:
            self.dog = self._nearer(self.her if self.bone is None else self.bone)
        self.over = self.dog == self.her
        return False


SEVENTEENTH = {"wraps": Wraps, "onward": Onward, "glue": Glue, "cannon": Cannon, "hotcold": HotCold, "differs": Differs, "lines": Lines,
               "threes": Threes, "turnstile": Turnstile, "bait": Bait}
