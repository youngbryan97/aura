"""A sixth set of small worlds that stand still until she acts: rafts, belts, gates, a follower, levers, jugs, pairs, a herd, digging
and walls that crack. Written on 24 December 2026 before her player was tried on any of them. They copy no published game.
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
    STEP,
    THING,
    WALL,
    Waits,
)

WATER, SOIL = 1, 3


class Ferry(Waits):
    """A raft goes to and fro over the water, a step at each act of hers. She has to ride it; the water is the end of her."""

    maps = ("######### #@.wwwwG# ###www### #########", "########## #@wwww..G# #.wwww#### #..####### ##########")
    colours = {**Waits.colours, "w": WATER}

    def begun(self) -> None:
        self.row = [cell for cell in self.where("w") if cell[0] == 1]
        self.raft, self.way = 0, 1

    def over_it(self, picture: np.ndarray) -> None:
        self.put(picture, self.row[self.raft], THING)
        self.put(picture, self.her, HER, 1)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        to = self.on(self.her, key)
        riding = self.her == self.row[self.raft]
        if self.at(to) != "#":
            riding = riding and to == self.her
            self.her = to
            riding = self.her == self.row[self.raft]
        if not 0 <= self.raft + self.way < len(self.row):
            self.way = -self.way
        self.raft += self.way
        if riding:
            self.her = self.row[self.raft]
        self.over = self.at(self.her) == "w" and self.her != self.row[self.raft]
        return self.at(self.her) == "G"


class Belts(Waits):
    """Belts carry what stands on them a step the way they run after every act."""

    maps = ("######### #@.....G# #.>>>>v.# #...#...# #########", "########## #@.v...#G# #..v...^.# #..>>>>^.# #........# ##########")
    runs = {">": "right", "<": "left", "^": "up", "v": "down"}

    def over_it(self, picture: np.ndarray) -> None:
        for letter, way in self.runs.items():
            for cell in self.where(letter):
                self.put(picture, cell, 10)
                self.put(picture, cell, 15, 1)
                down, across = STEP[way]
                top, left = cell[0] * self.wide + 1 + down, cell[1] * self.wide + 1 + across
                picture[top:top + 2, left:left + 2] = 15
        self.put(picture, self.her, HER, 1)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        to = self.on(self.her, key)
        if self.at(to) != "#":
            self.her = to
        if self.at(self.her) in self.runs and self.at(to := self.on(self.her, self.runs[self.at(self.her)])) != "#":
            self.her = to
        return self.at(self.her) == "G"


class OneWay(Waits):
    """Gates that let her through one way only, and not back."""

    maps = ("######### #@..>..G# #...#...# #########", "########## #@.>..#.G# #..#..>..# #v##.###.# #...<....# ##########",
            "########## #@.<..>.G# ##v#..#### #...>....# #.#######^ #........# ##########")
    gates = {">": "right", "<": "left", "^": "up", "v": "down"}

    def over_it(self, picture: np.ndarray) -> None:
        for letter, way in self.gates.items():
            for cell in self.where(letter):
                self.put(picture, cell, 13)
                top, left = cell[0] * self.wide, cell[1] * self.wide
                side = {"right": np.s_[top:top + 4, left + 3], "left": np.s_[top:top + 4, left], "up": np.s_[top, left:left + 4], "down": np.s_[top + 3, left:left + 4]}[way]
                picture[side] = 15
        self.put(picture, self.her, HER, 1)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        to = self.on(self.her, key)
        if self.at(to) != "#" and self.gates.get(self.at(to), key) == key and self.gates.get(self.at(self.her), key) == key:
            self.her = to
        return self.at(self.her) == "G"


class Follower(Waits):
    """Something comes a step after her at every act, along the longer way first. It has to be led into its pen."""

    maps = ("######### #@.....f# #.......# #...P...# #########", "########## #@..#...f# #...#....# #........# #...#.P..# ##########")
    colours = {**Waits.colours, "P": GOAL}

    def begun(self) -> None:
        self.after = self.where("f")[0]

    def over_it(self, picture: np.ndarray) -> None:
        self.put(picture, self.after, THING)
        self.put(picture, self.her, HER)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        to = self.on(self.her, key)
        if self.at(to) != "#" and to != self.after:
            self.her = to
        down, across = self.her[0] - self.after[0], self.her[1] - self.after[1]
        ways = [(int(np.sign(down)), 0), (0, int(np.sign(across)))]
        for way in ways if abs(down) >= abs(across) else ways[::-1]:
            there = self.after[0] + way[0], self.after[1] + way[1]
            if way != (0, 0) and self.at(there) != "#" and there != self.her:
                self.after = there
                break
        return self.at(self.after) == "P"


class Levers(Waits):
    """A space beside a lever swings the bridge of its colour over the water, and back."""

    keys = ("up", "down", "left", "right", "space")
    maps = ("######### #@..wA.G# #.L.w...# #...w...# #########", "########## #@..wA.wBG #.L.w..w.# #...w.M.w# ##########")
    colours = {**Waits.colours, "w": WATER, "L": OTHER, "M": MARK}

    def begun(self) -> None:
        self.cells = np.array([list(row) for row in self.maps[self.stage].replace("A", ".").replace("B", ".").split()])
        self.out: set[str] = set()

    def _bridges(self) -> dict[str, tuple[int, int]]:
        return {"L": (1, 4), "M": (1, 7)} if self.stage else {"L": (1, 4)}

    def over_it(self, picture: np.ndarray) -> None:
        for lever, cell in self._bridges().items():
            if lever in self.out:
                self.put(picture, cell, self.colours[lever])
        self.put(picture, self.her, HER)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        bridges = self._bridges()
        if key == "space":
            for way in STEP:
                if (lever := self.at(self.on(self.her, way))) in bridges:
                    self.out ^= {lever}
            return False
        to = self.on(self.her, key)
        if self.at(to) in ".@G" or any(to == cell and lever in self.out for lever, cell in bridges.items()):
            self.her = to
        return self.at(self.her) == "G"


class Jugs(Waits):
    """Press one jug and then another: the first is poured into the second until the one is empty or the other full. The lines beside
    them show how much there is to be in each."""

    keys, presses, wide = (), True, 2
    maps = (((5, 3), (5, 0), (2, 3)), ((8, 5, 3), (8, 0, 0), (3, 5, 0)), ((8, 5, 3), (8, 0, 0), (6, 0, 2)))

    def begin(self) -> None:
        self.over = False
        if self.won:
            return
        self.hold, now, self.wanted = self.maps[self.stage]
        self.now, self.taken = list(now), None
        self.cells, self.her = np.full((12, 6 * len(self.hold) + 2), "."), None

    def over_it(self, picture: np.ndarray) -> None:
        for number, (hold, now, wanted) in enumerate(zip(self.hold, self.now, self.wanted, strict=True)):
            left, low = 12 * number + 2, 21
            picture[low - 2 * hold:low + 1, left:left + 8] = OTHER if self.taken == number else WALL
            picture[low - 2 * hold:low, left + 1:left + 7] = GROUND
            picture[low - 2 * now:low, left + 1:left + 7] = WATER
            picture[low - 2 * wanted - 1 if wanted else low, left + 9:left + 11] = GOAL

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        if cell is None:
            return False
        number = (cell[1] * 2 - 1) // 12
        inside = 0 <= number < len(self.hold) and 12 * number + 2 <= cell[1] * 2 < 12 * number + 10 and 21 - 2 * self.hold[number] <= cell[0] * 2 + 1 <= 22
        if not inside or number == self.taken:
            self.taken = None
        elif self.taken is None:
            self.taken = number
        else:
            much = min(self.now[self.taken], self.hold[number] - self.now[number])
            self.now[self.taken] -= much
            self.now[number] += much
            self.taken = None
        return tuple(self.now) == self.wanted


class Pairs(Waits):
    """Press a dot and then the other of its colour: a line joins them, if no other line is in its way. All joined ends the stage."""

    keys, presses = (), True
    maps = ("a...... ....... ..b.b.. ....... a......", "a.....b ....... .c...c. ....... a.....b", "a...... .b...b. ....... .c...c. a......")
    colours = {**Waits.colours, "a": MARK, "b": OTHER, "c": THING}

    def begun(self) -> None:
        self.joined, self.taken = set(), None

    def _line(self, letter: str) -> set[tuple[int, int]]:
        (top, left), (low, right) = sorted(self.where(letter))
        return {(down, across) for down in range(top, low + 1) for across in range(min(left, right), max(left, right) + 1)}

    def over_it(self, picture: np.ndarray) -> None:
        for letter in self.joined:
            for cell in self._line(letter) - set(self.where(letter)):
                self.put(picture, cell, self.colours[letter], 1)
        if self.taken is not None:
            self.put(picture, self.taken, HER, 1)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        letter = "." if cell is None else self.at(cell)
        if letter not in "abc":
            self.taken = None
        elif self.taken is None or self.at(self.taken) != letter or self.taken == cell:
            self.taken = cell
        else:
            self.taken = None
            if not any(self._line(letter) & self._line(other) for other in self.joined):
                self.joined ^= {letter}
        return self.joined == {one for one in "abc" if self.where(one)}


class Herd(Waits):
    """Every sheep goes a step at each key, where nothing is in its way. All of them have to be on the green at once."""

    maps = ("######## #s....G# #......# #s....G# ########", "######### #s..#...# #...s...# #..#....# #s....GG# #.....G.# #########")
    colours = {**Waits.colours, "s": GROUND}

    def begun(self) -> None:
        self.sheep = set(self.where("s"))

    def over_it(self, picture: np.ndarray) -> None:
        for one in self.sheep:
            self.put(picture, one, HER, 1 if one in self.where("G") else 0)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        way = STEP[key]
        for one in sorted(self.sheep, key=lambda at: -(at[0] * way[0] + at[1] * way[1])):
            to = one[0] + way[0], one[1] + way[1]
            if self.at(to) != "#" and to not in self.sheep:
                self.sheep = self.sheep - {one} | {to}
        return self.sheep == set(self.where("G"))


class Dig(Waits):
    """She digs through soil by walking. A stone with nothing under it falls, and on her is the end of her. The gem is to be taken."""

    maps = ("######### #@ssssss# #sssosss# #ssssssg# #########", "######### #sssosss# #@ssosgs# #sss.oss# #ssssssg# #########")
    colours = {**Waits.colours, "s": SOIL, "o": BAD, "g": GOAL}

    def over_it(self, picture: np.ndarray) -> None:
        self.put(picture, self.her, HER)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        to = self.on(self.her, key)
        if self.at(to) not in "#o":
            self.her = to
            self.cells[to] = "."
        for stone in sorted(self.where("o"), reverse=True):
            under = stone[0] + 1, stone[1]
            fell = False
            while self.at(under) == "." and (under != self.her or fell):
                self.cells[stone], self.cells[under] = ".", "o"
                if under == self.her:
                    self.over = True
                    break
                stone, under, fell = under, (under[0] + 1, under[1]), True
        return not self.over and not self.where("g")


class Cracks(Waits):
    """Some walls crack when she runs against them and give way at the third time; most never do."""

    maps = ("######### #@..#..G# #...c...# #...#...# #########", "########## #@.#...#.# #..c...c.# #..#...#G# #..#####.# ##########")
    colours = {**Waits.colours, "c": 7}

    def begun(self) -> None:
        self.hits = dict.fromkeys(self.where("c"), 0)

    def over_it(self, picture: np.ndarray) -> None:
        for cell, hits in self.hits.items():
            top, left = cell[0] * self.wide, cell[1] * self.wide
            if hits > 0:
                picture[top:top + 4, left + 1] = 2
            if hits > 1:
                picture[top + 2, left:left + 4] = 2
        self.put(picture, self.her, HER)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        to = self.on(self.her, key)
        if self.at(to) == "c":
            self.hits[to] += 1
            if self.hits[to] >= 3:
                del self.hits[to]
                self.cells[to] = "."
        elif self.at(to) != "#":
            self.her = to
        return self.at(self.her) == "G"


SIXTH = {"ferry": Ferry, "belts": Belts, "oneway": OneWay, "follower": Follower, "levers": Levers, "jugs": Jugs, "pairs": Pairs, "herd": Herd,
         "dig": Dig, "cracks": Cracks}
