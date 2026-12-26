"""A twenty-third set: six ways of going, all by presses, in which a rule is shown and not told.

Written before her player had seen any of them, and counted at first sight.
"""
from __future__ import annotations

import numpy as np

from tests.fixtures.worlds_that_wait import BAD, GOAL, GROUND, HER, MARK, OTHER, THING, Waits

PALE, DARK, SAND = 10, 13, 15
INKS = {"a": MARK, "b": OTHER, "c": THING, "d": HER, "e": SAND, "f": PALE, "g": GOAL}
#: Four figures of three by three squares.
FIGURES = {"a": "111101111", "b": "010111010", "c": "101010101", "d": "110110001", "e": "111010010", "f": "100110111"}


class _Presses(Waits):
    keys, presses = (), True
    colours = {**Waits.colours}

    def figure(self, picture: np.ndarray, cell: tuple[int, int], name: str, colour: int) -> None:
        there = np.array([int(one) for one in FIGURES[name]]).reshape(3, 3) == 1
        down, across = cell[0] * self.wide, cell[1] * self.wide
        picture[down:down + 3, across:across + 3][there] = colour


class Glossary(_Presses):
    """What stands for what is shown above, two by two. Under each of the row a press gives the next colour, and the row has to be put into
    the other signs."""

    #: The pairs, the row, and in what turn the colours come.
    maps = ("ac.bd ..... .aba. .___. .....", "ae.bc.cd ........ .acba... .____... ........", "ab.bc.ca.de ........... ..dabcad... ..______... ...........")
    turns = ("cd", "cde", "abce")

    def begun(self) -> None:
        rows = self.maps[self.stage].split()
        self.stands_for = {two[0]: two[1] for two in rows[0].split(".")}
        self.asked = {(2, number): one for number, one in enumerate(rows[2]) if one != "."}
        self.slots = {(3, number): "" for number, one in enumerate(rows[3]) if one == "_"}

    def draw(self) -> np.ndarray:
        if self.won:
            return np.full((32, 32), GROUND, np.int16)
        wide = max(len(row) for row in self.maps[self.stage].split())
        picture = np.full((5 * self.wide, wide * self.wide), GROUND, np.int16)
        for number, one in enumerate(self.maps[self.stage].split()[0]):
            if one != ".":
                picture[0:3, number * self.wide:number * self.wide + 3] = INKS[one]
        for (down, across), one in self.asked.items():
            picture[down * self.wide:down * self.wide + 3, across * self.wide:across * self.wide + 3] = INKS[one]
        for (down, across), one in self.slots.items():
            picture[down * self.wide:down * self.wide + 3, across * self.wide:across * self.wide + 3] = INKS[one] if one else DARK
        return picture

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        if cell not in self.slots:
            return False
        of = self.turns[self.stage]
        now = self.slots[cell]
        self.slots[cell] = of[(of.index(now) + 1) % len(of)] if now else of[0]
        return all(self.slots[down + 1, across] == self.stands_for[one] for (down, across), one in self.asked.items())


class Signs(_Presses):
    """The same by what the signs look like and not by their colour, the pairs one over the other, and each place to be set at the right of
    what is asked."""

    pairs = (("ab", "cd"), ("ad", "bc", "ce"), ("af", "bd", "ce", "db"))
    rows = ("aca", "bacb", "dcabd")
    turns = ("bd", "cde", "bdef")
    maps = ("1", "2", "3")

    def begun(self) -> None:
        self.set = [0] * len(self.rows[self.stage])

    def draw(self) -> np.ndarray:
        if self.won:
            return np.full((32, 32), GROUND, np.int16)
        picture = np.full((24, 40), GROUND, np.int16)
        for number, (one, two) in enumerate(self.pairs[self.stage]):
            self.figure(picture, (0, 2 * number), one, MARK)
            self.figure(picture, (1, 2 * number), two, OTHER)
        for number, one in enumerate(self.rows[self.stage]):
            down, across = 3 + number % 3, 4 * (number // 3)
            self.figure(picture, (down, across), one, MARK)
            self.figure(picture, (down, across + 1), self.turns[self.stage][self.set[number]], OTHER)
        return picture

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        there = {(3 + number % 3, 4 * (number // 3) + 1): number for number in range(len(self.set))}
        if cell not in there:
            return False
        self.set[there[cell]] = (self.set[there[cell]] + 1) % len(self.turns[self.stage])
        means = dict(self.pairs[self.stage])
        return all(self.turns[self.stage][self.set[number]] == means[one] for number, one in enumerate(self.rows[self.stage]))


class Quarrels(_Presses):
    """A press sets a piece on a square or takes it up. Two that touch, by a corner too, are both red. So many as can stand without a quarrel
    end the stage."""

    maps = ("...... .o.o.. .o.o.. ......", "....... .ooo... .ooo... .ooo...", "........ .o.oo... .oo.o... ..ooo... .o..o...")
    most = (2, 4, 4)

    def over_it(self, picture: np.ndarray) -> None:
        for letter in "ok":
            for cell in self.where(letter):
                self.put(picture, cell, PALE)
                picture[cell[0] * 4 + 3, cell[1] * 4:cell[1] * 4 + 4] = picture[cell[0] * 4:cell[0] * 4 + 4, cell[1] * 4 + 3] = GROUND
        red = self._red()
        for cell in self.where("k"):
            picture[cell[0] * 4 + 1, cell[1] * 4 + 1] = BAD if cell in red else GOAL

    def _red(self) -> set[tuple[int, int]]:
        stand = self.where("k")
        return {one for one in stand for two in stand if one != two and max(abs(one[0] - two[0]), abs(one[1] - two[1])) == 1}

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        if cell is None or self.at(cell) not in "ok":
            return False
        self.cells[cell] = "k" if self.at(cell) == "o" else "o"
        return len(self.where("k")) == self.most[self.stage] and not self._red()


class Once(_Presses):
    """A press gives a square the next colour. One that stands twice in a row or a column has a red dot. All filled, and no dot, ends the
    stage. Some are set from the first and do not change."""

    maps = ("a_ __", "a__ __b ___", "_b_ a__ __c")
    of = ("ab", "abc", "abc")

    def begun(self) -> None:
        self.stays = {cell for letter in "abc" for cell in self.where(letter)}

    def draw(self) -> np.ndarray:
        if self.won:
            return np.full((32, 32), GROUND, np.int16)
        rows, columns = self.cells.shape
        picture = np.full((6 * rows + 4, 6 * columns + 4), GROUND, np.int16)
        for (down, across), one in np.ndenumerate(self.cells):
            top, left = 2 + 6 * down, 2 + 6 * across
            picture[top:top + 5, left:left + 5] = DARK if one == "_" else INKS[str(one)]
            if one != "_" and (list(self.cells[down]).count(one) > 1 or list(self.cells[:, across]).count(one) > 1):
                picture[top + 2, left + 2] = BAD
        return picture

    def act(self, key: str, at: tuple[int, int] | None = None) -> None:
        super().act(key, None if at is None else ((at[0] - 2) // 6 * self.wide, (at[1] - 2) // 6 * self.wide))

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        if cell is None or self.at(cell) == "#" or cell in self.stays:
            return False
        of, now = self.of[self.stage], self.at(cell)
        self.cells[cell] = of[0] if now == "_" else of[(of.index(now) + 1) % len(of)]
        lines = [*self.cells, *self.cells.T]
        return all("_" not in line and len(set(line)) == len(line) for line in lines)


class Odd(_Presses):
    """One of them is not like the rest. A press on another costs one of three tries."""

    #: Every board of a stage, one after another: what most are, and what the one is, and where.
    boards = ((("a", "b", 3), ("c", "a", 7)), (("b", "d", 1), ("a", "c", 5), ("d", "b", 8)), (("c", "e", 4), ("f", "a", 2), ("e", "b", 6), ("b", "f", 0)))
    maps = ("1", "2", "3")

    def begun(self) -> None:
        self.at_board, self.tries = 0, 3

    def draw(self) -> np.ndarray:
        if self.won:
            return np.full((32, 32), GROUND, np.int16)
        picture = np.full((24, 24), GROUND, np.int16)
        most, one, where = self.boards[self.stage][self.at_board]
        for number in range(9):
            self.figure(picture, (2 * (number // 3), 2 * (number % 3)), one if number == where else most, OTHER)
        picture[23, :3 * self.tries] = HER
        return picture

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        if cell is None or cell[0] % 2 or cell[1] % 2 or max(cell) > 4:
            return False
        if cell[0] // 2 * 3 + cell[1] // 2 != self.boards[self.stage][self.at_board][2]:
            self.tries -= 1
            self.over = self.tries == 0
            return False
        self.at_board += 1
        if self.at_board == len(self.boards[self.stage]):
            return True
        return False


class Tally(_Presses):
    """So many dots stand beside each box, and a press puts one more into it, up to four, and then none."""

    many = ((2, 1), (3, 1, 2), (4, 2, 3, 1))
    maps = ("1", "2", "3")

    def begun(self) -> None:
        self.has = [0] * len(self.many[self.stage])

    def draw(self) -> np.ndarray:
        if self.won:
            return np.full((32, 32), GROUND, np.int16)
        picture = np.full((28, 32), GROUND, np.int16)
        for number, many in enumerate(self.many[self.stage]):
            top = 7 * number
            for one in range(many):
                picture[top + 1 + 2 * (one // 2), 1 + 2 * (one % 2)] = MARK
            picture[top:top + 5, 12:17] = DARK
            for one in range(self.has[number]):
                picture[top + 1 + 2 * (one // 2), 13 + 2 * (one % 2)] = OTHER
        return picture

    def act(self, key: str, at: tuple[int, int] | None = None) -> None:
        inside = at is not None and at[0] % 7 < 5 and 12 <= at[1] < 17
        super().act(key, (at[0] // 7 * self.wide, 0) if inside and at is not None else None)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        if cell is None or cell[0] >= len(self.has):
            return False
        self.has[cell[0]] = (self.has[cell[0]] + 1) % 5
        return tuple(self.has) == self.many[self.stage]


TWENTY_THIRD: dict[str, type[Waits]] = {"glossary": Glossary, "signs": Signs, "quarrels": Quarrels, "unrepeated": Once, "unlike": Odd, "dots": Tally}
