"""A ninth set of small worlds that stand still until she acts: ten kinds of rule that none of the sets before it holds. Written on
24 December 2026 before her player was tried on any of them. They copy no published game.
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

BACK = {"up": "up", "down": "down", "left": "right", "right": "left"}
QUARTER = {"up": "right", "right": "down", "down": "left", "left": "up"}


class Mirrored(Waits):
    """The other goes as she does, but left where she goes right. Both have to stand in their places at once."""

    maps = ("######### #...#...# #@..#..o# #...#...# #..G#G..# #########",
            "########### #....#....# #@.#.#...o# #....#.#..# #.#..#....# #...G#.G..# ###########")

    def begun(self) -> None:
        self.other = self.where("o")[0]

    def over_it(self, picture: np.ndarray) -> None:
        self.put(picture, self.other, THING)
        super().over_it(picture)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        to, too = self.on(self.her, key), self.on(self.other, BACK[key])
        self.her = self.her if self.at(to) == "#" else to
        self.other = self.other if self.at(too) == "#" else too
        return self.at(self.her) == self.at(self.other) == "G"


class Echo(Waits):
    """A second one does what she did four acts before. The gate is open while anything stands on the plate."""

    maps = ("######### #@..p...# #.......# ####g#### #...G...# #########",
            "######### #...@...# #.####### #p..g..G# #########")
    colours = {**Waits.colours, "p": MARK}
    after = 4

    def begun(self) -> None:
        self.came, self.second = [self.her], None

    def open(self) -> bool:
        return self.where("p")[0] in (self.her, self.second)

    def over_it(self, picture: np.ndarray) -> None:
        if not self.open():
            self.put(picture, self.where("g")[0], MARK)
            self.put(picture, self.where("g")[0], GROUND, 1)
        if self.second is not None:
            self.put(picture, self.second, OTHER)
        super().over_it(picture)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        to = self.on(self.her, key)
        if self.at(to) != "#" and (self.at(to) != "g" or self.open()):
            self.her = to
        self.came.append(self.her)
        if len(self.came) > self.after:
            self.second = self.came[-1 - self.after]
        return self.at(self.her) == "G"


class Bombs(Waits):
    """A space lays a charge where she stands. Three acts later it goes off: the crates beside it are gone, and so is she if she is there."""

    keys = ("up", "down", "left", "right", "space")
    maps = ("######### #@..c..G# #...#...# #...#...# #########", "########## #@.c..#.G# #..#..c..# #..#..#..# ##########")
    colours = {**Waits.colours, "c": 13}

    def begun(self) -> None:
        self.charge, self.left = None, 0

    def over_it(self, picture: np.ndarray) -> None:
        super().over_it(picture)
        if self.charge is not None:
            self.put(picture, self.charge, (BAD, THING, MARK)[self.left - 1], 1)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        if key == "space":
            if self.charge is None:
                self.charge, self.left = self.her, 3
                return False
        elif self.at(self.on(self.her, key)) not in "#c":
            self.her = self.on(self.her, key)
        if self.charge is not None:
            self.left -= 1
            if self.left == 0:
                near = {self.charge, *(self.on(self.charge, way) for way in STEP)}
                self.over = self.her in near
                for one in near:
                    if self.at(one) == "c":
                        self.cells[one] = "."
                self.charge = None
        return not self.over and self.at(self.her) == "G"


class Sentry(Waits):
    """A guard goes to and fro and sees along its row the way it goes, as far as a wall. To be seen is to begin again."""

    maps = ("########### #........@# #.#.#.#.#.# #.s.......# #.#.#.#.#.# #G........# ###########",
            "########### #G........# #.#.#.#.#.# #.s.......# #.#.#.#.#.# #.......s.# #.#.#.#.#.# #........@# ###########")

    def begun(self) -> None:
        self.guards = [(cell, "right") for cell in self.where("s")]

    def seen(self) -> set[tuple[int, int]]:
        found = set()
        for cell, way in self.guards:
            while self.at(cell) != "#":
                found.add(cell)
                cell = self.on(cell, way)
        return found

    def over_it(self, picture: np.ndarray) -> None:
        for cell in self.seen():
            self.put(picture, cell, 4, 1)
        for cell, _way in self.guards:
            self.put(picture, cell, BAD)
        super().over_it(picture)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        to = self.on(self.her, key)
        self.her = self.her if self.at(to) == "#" else to
        self.guards = [(self.on(at, way), way) if self.at(self.on(at, way)) != "#" else (at, BACK[way]) for at, way in self.guards]
        self.over = self.her in self.seen()
        return not self.over and self.at(self.her) == "G"


class Magnet(Waits):
    """A space draws every block that stands in line with her, with nothing between, a step to her. The blocks have to come to the marks."""

    keys = ("up", "down", "left", "right", "space")
    maps = ("######### #@......# #.......# #.m..b..# #.......# #########", "########## #........# #.b...m..# #...#....# #..m...b.# #@.......# ##########")
    colours = {**Waits.colours, "m": MARK}

    def begun(self) -> None:
        self.blocks = set(self.where("b"))

    def over_it(self, picture: np.ndarray) -> None:
        for one in self.blocks:
            self.put(picture, one, THING, 0)
            self.put(picture, one, MARK if self.at(one) == "m" else 15, 1)
        super().over_it(picture)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        if key != "space":
            to = self.on(self.her, key)
            self.her = self.her if self.at(to) == "#" or to in self.blocks else to
            return False
        for way, back in (("up", "down"), ("down", "up"), ("left", "right"), ("right", "left")):
            at = self.on(self.her, way)
            while self.at(at) != "#" and at not in self.blocks:
                at = self.on(at, way)
            if at in self.blocks and self.on(at, back) != self.her:
                self.blocks = self.blocks - {at} | {self.on(at, back)}
        return self.blocks == set(self.where("m"))


class Tilts(Waits):
    """Each key sends every block that way until something stops it. Two of a colour that meet become one. One of each ends the stage."""

    maps = ("####### #a...a# #.....# #..#..# #.....# #a....# #######", "####### #a...e# #..#..# #.....# #.#...# #e...a# #######")
    colours = {**Waits.colours, "a": GROUND, "e": GROUND}

    def begun(self) -> None:
        self.blocks = {**dict.fromkeys(self.where("a"), THING), **dict.fromkeys(self.where("e"), OTHER)}

    def over_it(self, picture: np.ndarray) -> None:
        for one, colour in self.blocks.items():
            self.put(picture, one, colour)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        way, now = STEP[key], {}
        for one in sorted(self.blocks, key=lambda at: -(at[0] * way[0] + at[1] * way[1])):
            at = one
            while self.at(self.on(at, key)) != "#" and self.on(at, key) not in now:
                at = self.on(at, key)
            if now.get(self.on(at, key)) != self.blocks[one]:
                now[at] = self.blocks[one]
        self.blocks = now
        return len(now) == len(set(now.values()))


class Sorts(Waits):
    """Press one glass and then another: what is uppermost in the first goes over, if the second is empty or has the same uppermost."""

    keys, presses, deep = (), True, 3
    maps = (((12, 12), (11, 11, 12), (11,)), ((12, 11, 12), (11, 12, 11), (), ()))

    def begin(self) -> None:
        self.over = False
        if not self.won:
            self.glasses, self.taken, self.her = [list(glass) for glass in self.maps[self.stage]], None, None
            self.cells = np.full((7, 3 * len(self.glasses) + 1), ".")

    def over_it(self, picture: np.ndarray) -> None:
        for number, glass in enumerate(self.glasses):
            left = 12 * number + 4
            picture[8:25, left:left + 8] = 1 if self.taken == number else WALL
            picture[8:23, left + 2:left + 6] = GROUND
            for height, colour in enumerate(glass):
                picture[23 - 4 * height - 4:23 - 4 * height, left + 2:left + 6] = colour

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        if cell is None:
            return False
        number = (cell[1] - 1) // 3
        if not (0 <= number < len(self.glasses) and (cell[1] - 1) % 3 < 2 and 2 <= cell[0] <= 6):
            self.taken = None
        elif self.taken is None:
            self.taken = number if self.glasses[number] else None
        else:
            one, two, self.taken = self.glasses[self.taken], self.glasses[number], None
            while one is not two and one and len(two) < self.deep and (not two or two[-1] == one[-1]):
                two.append(one.pop())
        return all(len(set(glass)) < 2 for glass in self.glasses) and len({glass[0] for glass in self.glasses if glass}) == sum(map(bool, self.glasses))


class Rails(Waits):
    """A press turns a piece of the rails a quarter. A space lets the cart run; where the rails end it stops, and stands at its place again."""

    keys, presses = ("space",), True
    maps = ("####### #S-|-G# #.....# #######", "######## #S-7...# #..-...# #..7-|G# ########")
    ends = {"-": ("left", "right"), "|": ("up", "down"), "7": ("left", "down"), "L": ("up", "right"), "J": ("up", "left"), "r": ("right", "down")}
    turned = {"-": "|", "|": "-", "7": "J", "J": "L", "L": "r", "r": "7"}

    def over_it(self, picture: np.ndarray) -> None:
        for letter, ends in self.ends.items():
            for cell in self.where(letter):
                self.put(picture, cell, 2, 1)
                for way in ends:
                    beside = cell[0] * 4 + 1 + STEP[way][0], cell[1] * 4 + 1 + STEP[way][1]
                    picture[beside[0]:beside[0] + 2, beside[1]:beside[1] + 2] = 2
        self.put(picture, self.where("S")[0], HER)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        if key == "press":
            if cell is not None and self.at(cell) in self.turned:
                self.cells[cell] = self.turned[self.at(cell)]
            return False
        at, way, back = self.where("S")[0], "right", {"up": "down", "down": "up", "left": "right", "right": "left"}
        for _ in range(self.cells.size):
            at = self.on(at, way)
            if self.at(at) == "G":
                return True
            ends = self.ends.get(self.at(at), ())
            if back[way] not in ends:
                return False
            way = next(one for one in ends if one != back[way])
        return False


class Toll(Waits):
    """Each gate shows how many she has to have taken by then, and takes that many from her."""

    maps = ("########### #@.o.2..G.# #.#.####### #o.o####### ###########",
            "########### #o..1..o..# #.@.#.o#..# #...#..#3## #####.o#.G# ###########")
    colours = {**Waits.colours, "1": OTHER, "2": OTHER, "3": OTHER}

    def begun(self) -> None:
        self.has = 0

    def over_it(self, picture: np.ndarray) -> None:
        for cell in self.where("o"):
            self.put(picture, cell, MARK, 1)
        for number in "123":
            for cell in self.where(number):
                for one in range(int(number)):
                    picture[cell[0] * 4 + 1 + one % 2, cell[1] * 4 + 1 + (one + one // 2) % 2] = MARK
        picture[1:3, 2:2 + 3 * self.has] = MARK
        for one in range(1, self.has):
            picture[1:3, 1 + 3 * one] = WALL
        super().over_it(picture)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        to = self.on(self.her, key)
        price = int(self.at(to)) if self.at(to) in "123" else 0
        if self.at(to) == "#" or price > self.has:
            return False
        self.her, self.has = to, self.has - price + (self.at(to) == "o")
        if self.at(to) in "o123":
            self.cells[to] = "."
        return self.at(to) == "G"


class Weights(Waits):
    """A press puts a weight on the scale or takes it off again. It has to hang level."""

    keys, presses = (), True
    #: What lies in the left pan for good, and the weights there are for the right one.
    maps = ((3, (1, 2, 4)), (7, (2, 3, 4, 6)))

    def begin(self) -> None:
        self.over = False
        if not self.won:
            self.there, self.on_it, self.her = self.maps[self.stage], frozenset(), None
            self.cells = np.full((12, 13), ".")

    def over_it(self, picture: np.ndarray) -> None:
        much, weights = self.there
        lean = max(-6, min(6, sum(weights[one] for one in self.on_it) - much))
        picture[2:20, 25:27] = WALL
        for left, low, heavy in ((8, 14 - lean, much), (32, 14 + lean, sum(weights[one] for one in self.on_it))):
            picture[low:low + 2, left:left + 12] = WALL
            for one in range(heavy):
                picture[low - 2 - 2 * (one // 6):low - 2 * (one // 6), left + 2 * (one % 6):left + 2 * (one % 6) + 2] = THING if left == 8 else OTHER
        for number, weight in enumerate(weights):
            left = 12 * number + 4
            picture[28:44, left:left + 8] = MARK if number in self.on_it else 4
            for one in range(weight):
                picture[42 - 2 * one:43 - 2 * one, left + 2:left + 6] = OTHER

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        if cell is not None and 7 <= cell[0] < 11 and cell[1] % 3 in (1, 2) and cell[1] // 3 < len(self.there[1]):
            self.on_it = self.on_it ^ {cell[1] // 3}
        return sum(self.there[1][one] for one in self.on_it) == self.there[0]


NINTH = {"opposite": Mirrored, "echo": Echo, "bombs": Bombs, "sentry": Sentry, "magnet": Magnet, "tilts": Tilts, "sorts": Sorts, "rails": Rails,
         "toll": Toll, "weights": Weights}
