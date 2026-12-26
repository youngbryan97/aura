"""A fourteenth set of small worlds that wait, written before her player had met any of them: a tank that runs dry, two floors in one
place, gates cut to the form of who goes through, things that have to come to a sum, squares to be filled by the numbers beside them, a
row to be set and then handed in, a cellar that shows only what is near, an arm that reaches and brings back, tiles with one gap, a
game against another, boxes pushed several at once, walls that change places, and a way shown once.

Nobody tells her what one is for. The kinds of puzzle are old ones; no published game's levels are copied.
"""
from __future__ import annotations

import numpy as np

from tests.fixtures.worlds_that_wait import GROUND, HER, MARK, OTHER, THING, WALL, Waits

RED, BLUE, PALE = 2, 1, 3


class Fuel(Waits):
    """Each step takes a drop from the tank, shown above. A pump fills it. With none left it is over."""

    maps = ("########## #@..#...G# #.#.#.#### #.#...p..# ##########", "########### #@....#...# #.###.#.#.# #...#p..#G# ###.#####.# #p........# ###########")
    colours = {**Waits.colours, "p": THING}
    full = 9

    def begun(self) -> None:
        self.has = self.full

    def over_it(self, picture: np.ndarray) -> None:
        for drop in range(self.has):
            self.put(picture, (0, drop), MARK, 1)
        super().over_it(picture)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        to = self.on(self.her, key)
        if self.at(to) == "#":
            return False
        self.her, self.has = to, self.has - 1
        if self.at(to) == "p":
            self.has = self.full
        self.over = self.has == 0 and self.at(to) != "G"
        return self.at(to) == "G"


class Flips(Waits):
    """Two floors lie in one place: a space goes from the one to the other. What is a wall on one is open on the other."""

    keys = ("up", "down", "left", "right", "space")
    maps = ("########## #@..a..bG# #...a..b.# #...a..b.# ##########", "########## #@.a.b...# #..a.##b## #bb#..a..# #..#..a.G# ##########")

    def begun(self) -> None:
        self.on_floor = "a"

    def over_it(self, picture: np.ndarray) -> None:
        for letter, colour in (("a", THING), ("b", OTHER)):
            for cell in self.where(letter):
                self.put(picture, cell, colour, 0 if letter == self.on_floor else 1)
                if letter != self.on_floor:
                    self.put(picture, cell, GROUND, 1)
                    picture[cell[0] * self.wide + 1, cell[1] * self.wide + 1] = colour
        super().over_it(picture)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        other = "b" if self.on_floor == "a" else "a"
        if key == "space":
            if self.at(self.her) != other:
                self.on_floor = other
            return False
        to = self.on(self.her, key)
        if self.at(to) not in ("#", self.on_floor):
            self.her = to
        return self.at(self.her) == "G"


class Forms(Waits):
    """She has a form, and the places with a form on them give it to her. A gate lets in who has the form it is cut to."""

    wide = 5
    maps = ("########## #@..c.C.G# ##########", "########## #@..x#...# #.##.#.b.# #.c..X...# ########B# #G.C..c..# ##########")
    cut = {"x": ("#...#", ".#.#.", "..#..", ".#.#.", "#...#"), "c": (".....", ".###.", ".###.", ".###.", "....."), "b": ("..#..", "..#..", "#####", "..#..", "..#..")}

    def begun(self) -> None:
        self.form = "x" if self.stage == 0 else "b"

    def lay(self, picture: np.ndarray, cell: tuple[int, int], form: str, colour: int) -> None:
        for down, row in enumerate(self.cut[form]):
            for across, square in enumerate(row):
                if square == "#":
                    picture[cell[0] * self.wide + down, cell[1] * self.wide + across] = colour

    def over_it(self, picture: np.ndarray) -> None:
        for form in "xcb":
            for cell in self.where(form):
                self.lay(picture, cell, form, MARK)
            for cell in self.where(form.upper()):
                self.put(picture, cell, THING)
                self.lay(picture, cell, form, GROUND)
        self.lay(picture, self.her, self.form, HER)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        to = self.on(self.her, key)
        there = self.at(to)
        if there == "#" or there in ("X", "C", "B") and there.lower() != self.form:
            return False
        self.her = to
        self.form = there if there in ("x", "c", "b") else self.form
        return there == "G"


class Sums(Waits):
    """What lies about has one, two or three dots. The door opens for just as many as it shows, and never for more."""

    wide = 5
    maps = ("######### #@..1..3# #.......# #.2...D.# #######G#", "########## #1..@...2# #.##.##..# #3..1...3# #####D#### #....G...#")
    needs = (3, 6)

    def begun(self) -> None:
        self.has = 0

    def dots(self, picture: np.ndarray, cell: tuple[int, int], many: int, colour: int) -> None:
        for dot in range(many):
            picture[cell[0] * self.wide + 1 + dot // 2 * 2, cell[1] * self.wide + 1 + dot % 2 * 2] = colour

    def over_it(self, picture: np.ndarray) -> None:
        for letter in "123":
            for cell in self.where(letter):
                self.put(picture, cell, MARK)
                self.dots(picture, cell, int(letter), BLUE)
        for cell in self.where("D"):
            self.put(picture, cell, THING)
            for dot in range(self.needs[self.stage]):
                picture[cell[0] * self.wide + 1 + dot // 3, cell[1] * self.wide + 1 + dot % 3] = BLUE if dot >= self.has else RED
        super().over_it(picture)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        to = self.on(self.her, key)
        if self.at(to) == "D" and self.has == self.needs[self.stage]:
            self.cells[to] = "."
        if self.at(to) in ("#", "D"):
            return False
        self.her = to
        if self.at(to) in ("1", "2", "3"):
            self.has += int(self.at(to))
            self.cells[to] = "."
        return self.at(to) == "G"


class PerLine(Waits):
    """A press fills a square or empties it. The dots at the head of each row and column tell how many of it are to be full."""

    keys, presses = (), True
    wide = 5
    maps = ("..... .sss. .sss. .sss.", "...... .ssss. .ssss. .ssss. .ssss.")
    wanted = (((1, 0, 1), (0, 0, 1), (0, 0, 1)), ((1, 1, 0, 0), (1, 0, 0, 0), (1, 1, 1, 0), (1, 0, 0, 0)))

    def begun(self) -> None:
        self.full: set[tuple[int, int]] = set()

    def counts(self) -> tuple[list[int], list[int]]:
        wanted = self.wanted[self.stage]
        return [sum(row) for row in wanted], [sum(row[at] for row in wanted) for at in range(len(wanted[0]))]

    def over_it(self, picture: np.ndarray) -> None:
        for cell in self.where("s"):
            self.put(picture, cell, WALL)
            self.put(picture, cell, MARK if cell in self.full else PALE, 1)
        rows, columns = self.counts()
        for at, many in enumerate(rows):
            for dot in range(many):
                picture[(at + 1) * self.wide + 1 + dot // 2 * 2, 1 + dot % 2 * 2] = MARK
        for at, many in enumerate(columns):
            for dot in range(many):
                picture[1 + dot // 2 * 2, (at + 1) * self.wide + 1 + dot % 2 * 2] = MARK

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        if cell is None or self.at(cell) != "s":
            return False
        self.full ^= {cell}
        rows, columns = self.counts()
        return all(sum(one[0] == at + 1 for one in self.full) == many for at, many in enumerate(rows)) and all(
            sum(one[1] == at + 1 for one in self.full) == many for at, many in enumerate(columns))


class HandsIn(Waits):
    """A press gives a place the next of three colours. The row above shows how they are to be; a press on the button hands it in, and the
    third time that is wrong ends it."""

    keys, presses = (), True
    maps = ("....... .w.w.w. ....... .p.p.p. ....... ...B...", "......... .w.w.w.w. ......... .p.p.p.p. ......... ....B....")
    asked = ("bca", "caab")
    turn = {"a": THING, "b": MARK, "c": OTHER}

    def begun(self) -> None:
        self.set, self.tries = ["a"] * len(self.asked[self.stage]), 3

    def over_it(self, picture: np.ndarray) -> None:
        for cell, letter in zip(self.where("w"), self.asked[self.stage], strict=True):
            self.put(picture, cell, self.turn[letter], 1)
        for cell, letter in zip(self.where("p"), self.set, strict=True):
            self.put(picture, cell, self.turn[letter])
        self.put(picture, self.where("B")[0], RED)
        for left in range(self.tries):
            self.put(picture, (5, left), HER, 1)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        if cell is None:
            return False
        if self.at(cell) == "p":
            at = self.where("p").index(cell)
            self.set[at] = "abc"[("abc".index(self.set[at]) + 1) % 3]
        if self.at(cell) == "B":
            if "".join(self.set) == self.asked[self.stage]:
                return True
            self.tries -= 1
            self.over = self.tries == 0
        return False


class Dark(Waits):
    """Only what is within two squares of her shows. The way out is somewhere."""

    maps = ("########## #@..#....# #.#.#.##.# #.#...#..# #.#####.## #.......G# ##########",
            "########### #....#....# #.##.#.##.# #.#@.#.#G.# #.####.#### #.........# ###########")

    def over_it(self, picture: np.ndarray) -> None:
        super().over_it(picture)
        for down in range(self.cells.shape[0]):
            for across in range(self.cells.shape[1]):
                if max(abs(down - self.her[0]), abs(across - self.her[1])) > 2:
                    self.put(picture, (down, across), 4)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        to = self.on(self.her, key)
        if self.at(to) != "#":
            self.her = to
        return self.at(self.her) == "G"


class Arm(Waits):
    """Up and down move the arm along its rail, right and left put it out and draw it in. What its hand comes onto it holds, and brings
    back. All of it has to be brought."""

    maps = ("######### #.......# #....o..# #..#....# #.....o.# #########", "########## #.....o..# #...#....# #..o.....# #.....o#.# #.o......# ##########")

    def begun(self) -> None:
        self.row, self.out, self.holds = 1, 0, False

    def over_it(self, picture: np.ndarray) -> None:
        for cell in self.where("o"):
            self.put(picture, cell, MARK, 1)
        for across in range(self.out + 1):
            self.put(picture, (self.row, 1 + across), OTHER)
        self.put(picture, (self.row, 1 + self.out), HER)
        if self.holds:
            self.put(picture, (self.row, 1 + self.out), MARK, 1)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        if key in ("up", "down"):
            to = self.row + (1 if key == "down" else -1)
            if self.out == 0 and self.at((to, 1)) != "#":
                self.row = to
        elif key == "left":
            self.out = max(0, self.out - 1)
        elif self.at((self.row, 2 + self.out)) != "#":
            self.out += 1
        hand = self.row, 1 + self.out
        if self.at(hand) == "o" and not self.holds:
            self.holds, self.cells[hand] = True, "."
        if self.out == 0:
            self.holds = False
        return not self.where("o") and not self.holds


class Gap(Waits):
    """A press on a tile beside the gap slides it there. They have to lie as those beside them do."""

    keys, presses = (), True
    maps = (".......... .sss..www. .sss..www. ..........", ".......... .sss..www. .sss..www. .sss..www. ..........")
    faces = {"a": THING, "b": MARK, "c": OTHER, "d": RED, "e": BLUE}
    lie = ("ab.cde", "abcd.eaeb")
    wanted = ("adbce.", "abcdeba.e")

    def begun(self) -> None:
        self.tiles = list(self.lie[self.stage])

    def over_it(self, picture: np.ndarray) -> None:
        for letter, faces in (("s", self.tiles), ("w", self.wanted[self.stage])):
            for cell, face in zip(self.where(letter), faces, strict=True):
                self.put(picture, cell, WALL)
                self.put(picture, cell, self.faces.get(face, GROUND), 0 if face == "." else 1)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        spots = self.where("s")
        if cell not in spots:
            return False
        gap = spots[self.tiles.index(".")]
        if abs(gap[0] - cell[0]) + abs(gap[1] - cell[1]) == 1:
            one, two = spots.index(cell), spots.index(gap)
            self.tiles[one], self.tiles[two] = self.tiles[two], self.tiles[one]
        return "".join(self.tiles) == self.wanted[self.stage]


class Against(Waits):
    """A press puts hers on a free square, and the other puts one of its own on the first that is free. Three of hers in line end the
    stage, three of the other's lose it."""

    keys, presses = (), True
    maps = ("..... .sss. .sss. .sss. .....", "...... .ssss. .ssss. .ssss. ......")
    order = ((4, 0, 8, 2, 6, 1, 3, 5, 7), (5, 6, 1, 2, 9, 10, 0, 3, 8, 11, 4, 7))

    def begun(self) -> None:
        self.hers, self.others = set(), set()

    def over_it(self, picture: np.ndarray) -> None:
        for cell in self.where("s"):
            self.put(picture, cell, WALL)
            self.put(picture, cell, HER if cell in self.hers else THING if cell in self.others else PALE, 1)

    @staticmethod
    def three(squares: set[tuple[int, int]]) -> bool:
        return any({(down + one * far, across + two * far) for far in range(3)} <= squares
                   for down, across in squares for one, two in ((0, 1), (1, 0), (1, 1), (1, -1)))

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        spots = self.where("s")
        if cell not in spots or cell in self.hers | self.others:
            return False
        self.hers.add(cell)
        if self.three(self.hers):
            return True
        free = [spots[at] for at in self.order[self.stage] if spots[at] not in self.hers | self.others]
        if free:
            self.others.add(free[0])
        self.over = not free or len(free) == 1 or self.three(self.others)
        return False


class Train(Waits):
    """She pushes as many boxes as stand in a row. Every mark has to have one on it."""

    maps = ("########### #@.bb..mm.# #.........# ###########", "########## #....m...# #.@.b....# #...bb.m.# #....m...# #........# ##########")

    def begun(self) -> None:
        self.boxes, self.marks = set(self.where("b")), self.where("m")

    def over_it(self, picture: np.ndarray) -> None:
        for cell in self.marks:
            self.put(picture, cell, OTHER)
            self.put(picture, cell, GROUND, 1)
        for cell in self.boxes:
            self.put(picture, cell, THING, 0 if cell not in self.marks else 1)
        super().over_it(picture)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        row, to = [], self.on(self.her, key)
        while to in self.boxes:
            row.append(to)
            to = self.on(to, key)
        if self.at(to) == "#":
            return False
        self.boxes = self.boxes - set(row) | {self.on(box, key) for box in row}
        self.her = self.on(self.her, key)
        return self.boxes >= set(self.marks)


class Toggles(Waits):
    """The walls of one colour stand while those of the other are down. Each time she comes onto a button they change places."""

    maps = ("########## #@..r..bG# #.##r###b# #.k.r.k..# ##########", "########### #@.b..k#.G# #..b...#..# #k#####.r.# #..r.k.b..# ###########")
    colours = {**Waits.colours, "k": MARK}

    def begun(self) -> None:
        self.stands = "r"

    def over_it(self, picture: np.ndarray) -> None:
        for letter, colour in (("r", RED), ("b", BLUE)):
            for cell in self.where(letter):
                self.put(picture, cell, colour)
                if letter != self.stands:
                    self.put(picture, cell, GROUND, 1)
        super().over_it(picture)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        to = self.on(self.her, key)
        if self.at(to) in ("#", self.stands):
            return False
        self.her = to
        if self.at(to) == "k":
            self.stands = "b" if self.stands == "r" else "r"
        return self.at(to) == "G"


class Recall(Waits):
    """The way shows until she sets out, and not after. A step beside it and she stands at its beginning again, and it shows once more."""

    maps = ("########## #@oo.....# #..ooo...# #....oooG# ##########", "########## #.ooooo..# #.o...o..# #@o...ooG# #........# ##########")

    def begun(self) -> None:
        self.shows = True

    def over_it(self, picture: np.ndarray) -> None:
        if self.shows:
            for cell in self.where("o"):
                self.put(picture, cell, PALE, 1)
        super().over_it(picture)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        to = self.on(self.her, key)
        if self.at(to) == "#":
            return False
        self.her, self.shows = to, False
        if self.at(to) == ".":
            self.her, self.shows = self.where("@")[0], True
        return self.at(to) == "G"


FOURTEENTH = {"fuel": Fuel, "flips": Flips, "forms": Forms, "sums": Sums, "perline": PerLine, "handsin": HandsIn, "dark": Dark, "arm": Arm,
              "gap": Gap, "against": Against, "train": Train, "toggles": Toggles, "recall": Recall}
