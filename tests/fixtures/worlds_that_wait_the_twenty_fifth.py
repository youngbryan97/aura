"""A twenty-fifth set: two that are alike and have a place each, an image that goes as she goes, and a light that is let down again and again.

Each was written for one thing that her player could not do: take up the second of two that look the same, lead what follows her onto a place
of its own, and leave alone a button of which it is known what it does.
"""
from __future__ import annotations

import numpy as np

from tests.fixtures.worlds_that_wait import GROUND, HER, MARK, OTHER, THING, WALL, Waits

FLOOR, IN_HAND, LEFT_LYING = 10, 1, 3


class _OnAFloor(Waits):
    colours = {**Waits.colours, ".": FLOOR, "@": FLOOR, "o": FLOOR, "f": FLOOR, "i": FLOOR, "b": FLOOR, "#": WALL}
    wide = 6

    def frame(self, picture: np.ndarray, cell: tuple[int, int]) -> None:
        """An outline that goes round what lies in the middle of a cell."""
        down, across = cell[0] * self.wide, cell[1] * self.wide
        picture[down:down + self.wide, across:across + self.wide] = MARK
        picture[down + 1:down + self.wide - 1, across + 1:across + self.wide - 1] = FLOOR

    def piece(self, picture: np.ndarray, cell: tuple[int, int], colour: int, inner: int) -> None:
        down, across = cell[0] * self.wide, cell[1] * self.wide
        picture[down + 1:down + 5, across + 1:across + 5] = colour
        picture[down + 2:down + 4, across + 2:across + 4] = inner


class EachToItsOwn(_OnAFloor):
    """Two pieces that look the same, in two rooms, and in each room an outline that one fits. A press takes one in hand, and the keys send
    that one. Once both lie in an outline the stage ends."""

    presses = True
    maps = ("######### #o..#..o# #...#...# #..f#f..# #########", "######### #o..#...# #...#.f.# #.f.#..o# #########", "########### #...#....o# #.f.#.....# #o..#..f..# ###########")

    def begun(self) -> None:
        self.pieces, self.held = self.where("o"), 0
        self.places = set(self.where("f"))

    def over_it(self, picture: np.ndarray) -> None:
        for cell in self.places:
            self.frame(picture, cell)
        for number, cell in enumerate(self.pieces):
            self.piece(picture, cell, THING, IN_HAND if number == self.held else LEFT_LYING)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        if cell is not None:
            self.held = self.pieces.index(cell) if cell in self.pieces else self.held
            return False
        to = self.on(self.pieces[self.held], key)
        if self.at(to) != "#" and to not in self.pieces:
            self.pieces[self.held] = to
        return set(self.pieces) == self.places


class Image(_OnAFloor):
    """An image goes as she goes, and the other way across. It has to come to lie in the outline."""

    maps = ("########### #@...#...i# #....#....# #....#.f..# ###########", "########### #....#....# #.@..#..i.# #....#....# #....#f...# ###########",
            "########### #...@#i...# #....#....# #....#..f.# #....#....# ###########")

    def begun(self) -> None:
        self.image = self.where("i")[0]

    def over_it(self, picture: np.ndarray) -> None:
        self.frame(picture, self.where("f")[0])
        self.piece(picture, self.image, OTHER, OTHER)
        self.piece(picture, self.her, HER, HER)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        to, too = self.on(self.her, key), self.on(self.image, {"left": "right", "right": "left"}.get(key, key))
        self.her = to if self.at(to) != "#" else self.her
        self.image = too if self.at(too) != "#" else self.image
        return self.image == self.where("f")[0]


class Shutter(_OnAFloor):
    """A button opens a door far off and shuts it. What it does is the same wherever she stands, and the way on is through the door."""

    presses = True
    maps = ("########### #@....#..G# #.....d...# #.....#...# #b########## ###########".replace("#b##########", "#b#########"),
            "########### #.....#...# #.@...d...# #.....#..G# #b######### ###########", "########### #G..#.....# #...d..@..# #...#.....# #b######### ###########")
    colours = {**_OnAFloor.colours, "G": FLOOR, "d": FLOOR}

    def begun(self) -> None:
        self.shut = True

    def over_it(self, picture: np.ndarray) -> None:
        for cell, colour in ((self.where("b")[0], OTHER), (self.where("G")[0], MARK)):
            self.put(picture, cell, colour, 1)
        self.put(picture, self.where("d")[0], THING if self.shut else GROUND)
        self.piece(picture, self.her, HER, HER)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        if cell is not None:
            self.shut = self.shut != (cell == self.where("b")[0] and self.her != self.where("d")[0])
            return False
        to = self.on(self.her, key)
        if self.at(to) not in "#b" and not (self.shut and self.at(to) == "d"):
            self.her = to
        return self.at(self.her) == "G"


class LeftBehind(_OnAFloor):
    """A plate far off holds a door open only while somebody is on it. One key puts her back to where the stage began and leaves one like her
    that goes the way she went and stays where she stood. ``every_act`` says whether it goes on with each act of hers, or only with her steps."""

    keys = ("up", "down", "left", "right", "act")
    every_act = False
    maps = ("########### #...@..#..# #.####.#..# #.#a...A.G# #...####..# ###########", "########### #a....#...# #.###.#.#.# #...@.A.#G# #.###.##### ###########",
            "########### #a...#...G# #.##.#.#### #..@.A..#.# #.##.##.B.# #.b..#..### ###########")
    colours = {**_OnAFloor.colours, "G": FLOOR, "a": FLOOR, "b": FLOOR, "A": FLOOR, "B": FLOOR}

    def begun(self) -> None:
        self.way, self.others = [self.her], []

    def standing(self) -> set[tuple[int, int]]:
        return {self.her, *(way[min(turn, len(way) - 1)] for way, turn in self.others)}

    def is_shut(self, cell: tuple[int, int]) -> bool:
        return self.at(cell) in "AB" and self.where(self.at(cell).lower())[0] not in self.standing()

    def over_it(self, picture: np.ndarray) -> None:
        for letter in "abAB":
            for cell in self.where(letter):
                if letter in "ab":
                    self.put(picture, cell, OTHER, 2)
                elif self.is_shut(cell):
                    self.put(picture, cell, THING)
        self.put(picture, self.where("G")[0], MARK, 1)
        for cell in self.standing() - {self.her}:
            self.piece(picture, cell, LEFT_LYING, LEFT_LYING)
        self.piece(picture, self.her, HER, HER)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        if key == "act":
            self.others = [(way, 0) for way, _turn in [*self.others, (self.way, 0)]][-2:]
            self.her = self.where("@")[0]
            self.way = [self.her]
            return False
        to = self.on(self.her, key)
        goes = self.at(to) != "#" and not self.is_shut(to)
        self.her = to if goes else self.her
        if goes or self.every_act:
            self.way.append(self.her)
            self.others = [(way, turn + 1) for way, turn in self.others]
        return self.at(self.her) == "G"


class LeftBehindAtOnce(LeftBehind):
    """The same, where the one that is left goes on with every act of hers, whether she comes from her place by it or not."""

    every_act = True


class Rolled(Waits):
    """A roller goes round a square from side to side, and colours the half of it that is nearest. The square is to look as the picture in the
    corner does. What it is dipped in is chosen by a press."""

    keys, presses, wide = ("left", "right", "act"), True, 1
    #: What makes each picture that is shown: from which side, and with which of the colours.
    maps = ((("low", 0),), (("top", 1), ("left", 0)), (("right", 0), ("low", 1), ("left", 1)))
    sides = ("top", "right", "low", "left")
    halves = {"top": np.s_[:4, :], "right": np.s_[:, 4:], "low": np.s_[4:, :], "left": np.s_[:, :4]}
    lies = {"top": np.s_[8:11, 12:20], "right": np.s_[12:20, 21:24], "low": np.s_[21:24, 12:20], "left": np.s_[12:20, 8:11]}
    dips = (OTHER, MARK)

    def begin(self) -> None:
        self.over = False
        if self.won:
            return
        self.cells, self.her = np.full((32, 32), "."), None
        self.side, self.dipped = 0, 0
        self.square, self.shown = np.full((8, 8), LEFT_LYING), np.full((8, 8), LEFT_LYING)
        for side, colour in self.maps[self.stage]:
            self.shown[self.halves[side]] = self.dips[colour]

    def over_it(self, picture: np.ndarray) -> None:
        picture[1:9, 1:9] = self.shown
        picture[12:20, 12:20] = self.square
        picture[self.lies[self.sides[self.side]]] = self.dips[self.dipped]
        for number, colour in enumerate(self.dips):
            picture[27:30, 4 + 6 * number:7 + 6 * number] = colour
        picture[31, 4 + 6 * self.dipped:7 + 6 * self.dipped] = HER

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        if cell is not None:
            for number in range(len(self.dips)):
                if 27 <= cell[0] < 30 and 4 + 6 * number <= cell[1] < 7 + 6 * number:
                    self.dipped = number
        elif key == "act":
            self.square[self.halves[self.sides[self.side]]] = self.dips[self.dipped]
        else:
            self.side = (self.side + (1 if key == "right" else -1)) % len(self.sides)
        return bool((self.square == self.shown).all())


TWENTY_FIFTH: dict[str, type[Waits]] = {"each to its own": EachToItsOwn, "image": Image, "shutter": Shutter, "left behind": LeftBehind,
                                      "left behind at once": LeftBehindAtOnce, "rolled": Rolled}
