"""A thirteenth set of small worlds that wait, written before her player had met any of them: covered tiles that go in pairs, something
that runs from her, a piece to be turned and laid in its outline, a colour of her own to be changed for each door, things to be fetched
one at a time, boxes that each have a mark of their own, arrows to be set and then run, bars to be pressed from the lowest up, a square
that turns the keys about, and wheels to be stopped in time.

Nobody tells her what one is for. The kinds of puzzle are old ones; no published game's levels are copied.
"""
from __future__ import annotations

import numpy as np

from tests.fixtures.worlds_that_wait import GROUND, HER, MARK, OTHER, STEP, THING, WALL, Waits

RED, BLUE, PALE = 2, 1, 3
OPPOSITE = {"up": "down", "down": "up", "left": "right", "right": "left"}


class Cards(Waits):
    """A press turns a tile over. Two alike stay open; two that differ are covered again at the next press."""

    keys, presses = (), True
    maps = ("....... .a.b.a. ....... .b.c.c. .......", "......... .a.b.c.d. ......... .c.a.d.b. .........")
    faces = {"a": THING, "b": MARK, "c": RED, "d": OTHER}

    def begun(self) -> None:
        self.open, self.done = [], set()

    def over_it(self, picture: np.ndarray) -> None:
        for letter, colour in self.faces.items():
            for cell in self.where(letter):
                self.put(picture, cell, WALL)
                if cell in self.open or cell in self.done:
                    self.put(picture, cell, colour, 1)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        if len(self.open) == 2:
            self.open = []
        if cell is None or self.at(cell) not in self.faces or cell in self.done or cell in self.open:
            return False
        self.open.append(cell)
        if len(self.open) == 2 and self.at(self.open[0]) == self.at(self.open[1]):
            self.done, self.open = self.done | set(self.open), []
        return len(self.done) == sum(len(self.where(letter)) for letter in self.faces)


class Flees(Waits):
    """What is there goes a step away from her when she comes near, if it can. She has to come onto it."""

    maps = ("######### #@....### #.....c.# #.....### #########", "########## #@..#....# #...#.##.# #......#.# #.#.c....# ##########")

    def begun(self) -> None:
        self.other = self.where("c")[0]

    def over_it(self, picture: np.ndarray) -> None:
        self.put(picture, self.other, OTHER, 1)
        super().over_it(picture)

    def far(self, cell: tuple[int, int]) -> int:
        return abs(cell[0] - self.her[0]) + abs(cell[1] - self.her[1])

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        to = self.on(self.her, key)
        if self.at(to) != "#":
            self.her = to
        if self.her == self.other:
            return True
        if self.far(self.other) < 4:
            free = [one for way in STEP if self.at(one := self.on(self.other, way)) != "#"]
            best = max(free, key=self.far, default=self.other)
            if self.far(best) > self.far(self.other):
                self.other = best
        return False


class Fits(Waits):
    """The keys move the piece, a space turns it a quarter round. It has to lie in its outline."""

    keys = ("up", "down", "left", "right", "space")
    maps = ("######### #.......# #.......# #....o..# #....oo.# #.......# #########",
            "########## #........# #.....oo.# #.....o..# #.....o..# #........# ##########")
    pieces = (((0, 0), (0, 1), (1, 0)), ((0, 0), (1, 0), (1, 1), (1, 2)))
    colours = {**Waits.colours, "o": PALE}

    def begun(self) -> None:
        self.piece, self.spot = list(self.pieces[self.stage]), (2, 2)

    def lies(self, piece: list[tuple[int, int]], spot: tuple[int, int]) -> list[tuple[int, int]]:
        return sorted((spot[0] + down, spot[1] + across) for down, across in piece)

    def over_it(self, picture: np.ndarray) -> None:
        for cell in self.lies(self.piece, self.spot):
            self.put(picture, cell, THING)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        piece = [(across, -down) for down, across in self.piece] if key == "space" else self.piece
        spot = self.spot if key == "space" else self.on(self.spot, key)
        if all(self.at(one) != "#" for one in self.lies(piece, spot)):
            self.piece, self.spot = piece, spot
        return self.lies(self.piece, self.spot) == sorted(self.where("o"))


class Dyes(Waits):
    """A space gives her the next of three colours. A door lets in who is of its colour."""

    keys = ("up", "down", "left", "right", "space")
    maps = ("########## #@..b...G# #...#....# ##########", "########### #@..a#...G# #.#.##.#### #...#..c..# #.#...###.# ####b#....# ###########")
    colours = {**Waits.colours, "a": THING, "b": MARK, "c": OTHER}
    turn = "abc"

    def begun(self) -> None:
        self.has = "a"

    def over_it(self, picture: np.ndarray) -> None:
        self.put(picture, self.her, HER)
        self.put(picture, self.her, self.colours[self.has], 1)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        if key == "space":
            self.has = self.turn[(self.turn.index(self.has) + 1) % 3]
            return False
        to = self.on(self.her, key)
        if self.at(to) in (".", "@", "G", self.has):
            self.her = to
        return self.at(self.her) == "G"


class Fetch(Waits):
    """She takes up what she walks onto, one at a time, and leaves it at the place of its colour. All of them have to be brought."""

    maps = ("######### #@..a...# #.......# #A..a...# #########", "########## #A..#..b.# #..a#.##.# #@.....a.# #.b.#...B# ##########")
    colours = {**Waits.colours, "A": THING, "B": MARK}

    def begun(self) -> None:
        self.has = ""

    def over_it(self, picture: np.ndarray) -> None:
        for letter in "ab":
            for cell in self.where(letter.upper()):
                self.put(picture, cell, GROUND, 1)
            for cell in self.where(letter):
                self.put(picture, cell, self.colours[letter.upper()], 1)
        super().over_it(picture)
        if self.has:
            self.put(picture, self.her, self.colours[self.has.upper()], 1)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        to = self.on(self.her, key)
        if self.at(to) != "#":
            self.her = to
        if self.at(self.her) in ("a", "b") and not self.has:
            self.has = self.at(self.her)
            self.cells[self.her] = "."
        elif self.has and self.at(self.her) == self.has.upper():
            self.has = ""
        return not self.has and not self.where("a") and not self.where("b")


class Own(Waits):
    """Each box has a mark of its own colour, and only there is it in its place."""

    maps = ("######### #@......# #..a.b..# #.......# #..B.A..# #########", "########## #@...#...# #..a...A.# #..b.....# #....#.B.# ##########")
    faces = {"a": THING, "b": OTHER}

    def begun(self) -> None:
        self.boxes = {cell: letter for letter in self.faces for cell in self.where(letter)}

    def over_it(self, picture: np.ndarray) -> None:
        for letter, colour in self.faces.items():
            for cell in self.where(letter.upper()):
                self.put(picture, cell, colour)
                self.put(picture, cell, GROUND, 1)
        for cell, letter in self.boxes.items():
            self.put(picture, cell, self.faces[letter])
        super().over_it(picture)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        to = self.on(self.her, key)
        if to in self.boxes:
            then = self.on(to, key)
            if self.at(then) == "#" or then in self.boxes:
                return False
            self.boxes[then] = self.boxes.pop(to)
        if self.at(to) != "#":
            self.her = to
        return all(self.at(cell) == letter.upper() for cell, letter in self.boxes.items())


class Plan(Waits):
    """A press turns an arrow to the next way. A space runs them, one after the other, each as far as it goes; short of the end all is as before."""

    keys, presses = ("space",), True
    maps = ("######## #@....## #.###.## #....G## ######## ..0.1... ........", "########## #@..##G.## ###.##.#.# ###....#.# ####.#...# ########## ..0.1.2.3. ..........")
    ways = ("up", "right", "down", "left")

    def begun(self) -> None:
        self.arrows, self.trail = [0] * sum(len(self.where(str(one))) for one in range(4)), []

    def over_it(self, picture: np.ndarray) -> None:
        for cell in self.trail:
            self.put(picture, cell, PALE, 1)
        super().over_it(picture)
        for number, way in enumerate(self.arrows):
            cell = self.where(str(number))[0]
            self.put(picture, cell, BLUE)
            square = picture[4 * cell[0]:4 * cell[0] + 4, 4 * cell[1]:4 * cell[1] + 4]
            square[{"up": np.s_[:2, :], "down": np.s_[2:, :], "left": np.s_[:, :2], "right": np.s_[:, 2:]}[self.ways[way]]] = MARK

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        if cell is not None:
            if self.at(cell).isdigit():
                self.arrows[int(self.at(cell))] = (self.arrows[int(self.at(cell))] + 1) % 4
            return False
        at, self.trail = self.her, []
        for way in self.arrows:
            while self.at(to := self.on(at, self.ways[way])) != "#":
                at = to
                self.trail.append(at)
                if self.at(at) == "G":
                    return True
        return False


class Lowest(Waits):
    """The bars are to be pressed from the lowest to the highest. One out of turn, and all have to be pressed again."""

    keys, presses = (), True
    maps = (".......... ......c... .a....c... .a..b.c... ..........", "............ ...d........ ...d..b..... ...d..b..a.. .c.d..b..a.. ............")
    turn = ("bac", "cabd")

    def begun(self) -> None:
        self.pressed = ""

    def over_it(self, picture: np.ndarray) -> None:
        for letter in self.turn[self.stage]:
            for cell in self.where(letter):
                self.put(picture, cell, MARK if letter in self.pressed else WALL)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        letter = "." if cell is None else self.at(cell)
        if letter not in self.turn[self.stage] or letter in self.pressed:
            return False
        self.pressed = self.pressed + letter if self.turn[self.stage].startswith(self.pressed + letter) else ""
        return self.pressed == self.turn[self.stage]


class Dizzy(Waits):
    """Once she has been on the round thing each key takes her the other way, until she has been on it again."""

    maps = ("########### #@..z....G# #...#.....# ###########", "########### #@..#.....# #.#.z.#.#.# #.#.#.#z#.# #...#...#G# ###########")

    def begun(self) -> None:
        self.about = False

    def over_it(self, picture: np.ndarray) -> None:
        for cell in self.where("z"):
            self.put(picture, cell, OTHER, 1)
        super().over_it(picture)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        to = self.on(self.her, OPPOSITE[key] if self.about else key)
        if self.at(to) != "#":
            self.her = to
            if self.at(to) == "z":
                self.about = not self.about
        return self.at(self.her) == "G"


class Reels(Waits):
    """Every wheel goes on to its next colour at each act. A space stops the first that still goes; they have to stand as shown above."""

    keys = ("space", "up")
    maps = ((("ab"), (0, 1)), (("cab"), (1, 0, 2)))
    faces = {"a": THING, "b": MARK, "c": RED}
    turn = "abc"

    def begin(self) -> None:
        self.over, self.her = False, None
        if not self.won:
            self.wanted, starts = self.maps[self.stage]
            self.wheels, self.stopped = list(starts), 0
            self.cells = np.full((6, 2 * len(self.wanted) + 1), ".")

    def over_it(self, picture: np.ndarray) -> None:
        for number, letter in enumerate(self.wanted):
            self.put(picture, (1, 2 * number + 1), self.faces[letter], 1)
            self.put(picture, (3, 2 * number + 1), self.faces[self.turn[self.wheels[number]]])
            self.put(picture, (4, 2 * number + 1), WALL if number < self.stopped else GROUND, 1)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        if key == "space":
            self.stopped += 1
        self.wheels = [face if number < self.stopped else (face + 1) % 3 for number, face in enumerate(self.wheels)]
        if self.stopped < len(self.wheels):
            return False
        if "".join(self.turn[face] for face in self.wheels) == self.wanted:
            return True
        self.stopped = 0
        return False


THIRTEENTH = {"cards": Cards, "flees": Flees, "fits": Fits, "dyes": Dyes, "fetch": Fetch, "own": Own, "plan": Plan,
              "lowest": Lowest, "dizzy": Dizzy, "reels": Reels}
