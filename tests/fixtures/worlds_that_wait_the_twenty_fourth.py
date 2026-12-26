"""A twenty-fourth set: seven more ways of going by presses, in each of which something has to be made out from the picture.

Written before her player had seen any of them, and counted at first sight.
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

PALE, DARK, SAND = 10, 13, 15
INKS = {"a": MARK, "b": OTHER, "c": THING, "d": HER, "e": SAND, "f": PALE, "g": GOAL}
#: Where up to six dots lie in a tile of five squares.
DOTS = ((1, 1), (3, 3), (1, 3), (3, 1), (2, 2), (2, 1))


class _Shown(Waits):
    """A picture put together from tiles of five squares."""

    keys, presses, wide = (), True, 5
    tries = 0

    def begun(self) -> None:
        self.left = self.tries

    def tile(self, picture: np.ndarray, cell: tuple[int, int], colour: int, dots: int = 0, dot: int = GROUND) -> None:
        down, across = cell[0] * self.wide, cell[1] * self.wide
        picture[down:down + 5, across:across + 5] = colour
        for one, two in DOTS[:dots]:
            picture[down + one, across + two] = dot

    def show_tries(self, picture: np.ndarray) -> None:
        for number in range(self.left):
            picture[-2, 2 * number + 1] = BAD

    def missed(self) -> bool:
        self.left -= 1
        self.over = self.left <= 0
        return False


class Sequel(_Shown):
    """What comes next in the row above is one of those below. Another costs one of three tries."""

    tries = 3
    #: The row and what may come next: the colour of each and how many dots it has.
    rows = (("a1 a2 a3", "a2 a4 a1", 1), ("a0 b0 a0 b0 a0", "c0 a0 d0 b0", 3), ("a1 b2 a3 b4", "b1 a4 b5 a5 a2", 3))
    maps = ("......... ......... ......... ......... .........", "............. ............. ............. ............. .............",
            "............. ............. ............. ............. .............")

    def over_it(self, picture: np.ndarray) -> None:
        row, below, _right = self.rows[self.stage]
        for down, tiles in ((1, row.split()), (3, below.split())):
            for number, one in enumerate(tiles):
                self.tile(picture, (down, 1 + 2 * number), INKS[one[0]], int(one[1]))
        last = 1 + 2 * len(row.split())
        self.tile(picture, (1, last), DARK)
        picture[6:9, last * 5 + 1:last * 5 + 4] = GROUND
        self.show_tries(picture)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        _row, below, right = self.rows[self.stage]
        if cell is None or cell[0] != 3 or cell[1] % 2 == 0 or cell[1] // 2 >= len(below.split()):
            return False
        return cell[1] // 2 == right or self.missed()


class Wherein(Waits):
    """The small picture lies somewhere in the large one. A press on it there ends the stage; one elsewhere costs one of six tries."""

    keys, presses, wide = (), True, 3
    maps = ("....... ....... .aabba. .babab. .bbaab. .ababb. .aabab. .......",
            "......... ......... ......... .abcabca. .bcaabbc. .ccabaab. .abbcaca. .caabcbb. .bacacab. .........",
            "........... ........... ........... .abcabacbb. .bcacabbca. .acbbacabc. .cabacbacb. .bbcabcaac. .abacbabca. .cbabcacab. .bcbacbbac. ...........")
    small = ((0, 1, 2, 3, 2), (0, 1, 3, 3, 3), (0, 1, 4, 5, 3))

    def begun(self) -> None:
        self.left = 6

    def over_it(self, picture: np.ndarray) -> None:
        for down, across in np.ndindex(*self.cells.shape):
            if (letter := self.at((down, across))) != ".":
                self.put(picture, (down, across), INKS[letter])
        top, left, _down, _across, size = self._where()
        for down, across in np.ndindex(size, size):
            picture[top + down, left + across] = INKS[self.at((_down + down, _across + across))]
        for number in range(self.left):
            picture[-2, 2 * number + 1] = BAD

    def _where(self) -> tuple[int, int, int, int, int]:
        top, left, down, across, size = self.small[self.stage]
        return top + 1, left + 2, down + 1, across, size

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        _top, _left, down, across, size = self._where()
        if cell is None or self.at(cell) == ".":
            return False
        if down <= cell[0] < down + size and across <= cell[1] < across + size:
            return True
        self.left -= 1
        self.over = self.left <= 0
        return False


class Echo(_Shown):
    """Each press on the square below lights the next lamp, and after the last none. Then the lamps are to be pressed in the order they were
    lit. One out of turn, and it is shown again."""

    maps = ("....... .l.l.l. ....... ...B... .......", "......... .l.l.l.l. ......... ....B.... .........", "......... .l.l.l.l. ......... ....B.... .........")
    orders = ((2, 0), (1, 3, 0), (3, 1, 0, 2))

    def begun(self) -> None:
        self.shown, self.pressed = -1, 0

    def over_it(self, picture: np.ndarray) -> None:
        order = self.orders[self.stage]
        for number, cell in enumerate(self.where("l")):
            lit = 0 <= self.shown < len(order) and order[self.shown] == number
            done = self.shown >= len(order) and number in order[:self.pressed]
            self.tile(picture, cell, HER if lit else GOAL if done else DARK)
        self.tile(picture, self.where("B")[0], OTHER)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        order = self.orders[self.stage]
        if cell is None or self.at(cell) not in "lB":
            return False
        if self.at(cell) == "B":
            self.shown = self.shown + 1 if self.shown < len(order) else 0
            self.pressed = 0
            return False
        if self.shown < len(order):
            return False
        if self.where("l").index(cell) != order[self.pressed]:
            self.shown, self.pressed = -1, 0
            return False
        self.pressed += 1
        return self.pressed == len(order)


class Trail(_Shown):
    """Each tile has an arrow to the one that is to be pressed after it, and the first stands in a frame. One out of turn puts all of them
    out."""

    maps = ("..... .rd.. ..d.. ..o.. .....", "...... .rrd.. .dlld. .rro.. ......", "...... .drrd. .dulo. .ruld. .urrd. ......")
    first = ((1, 1), (1, 1), (1, 1))
    ways = {"r": "right", "l": "left", "u": "up", "d": "down"}

    def begun(self) -> None:
        self.lit: list[tuple[int, int]] = []

    def over_it(self, picture: np.ndarray) -> None:
        for down, across in np.ndindex(*self.cells.shape):
            letter = self.at((down, across))
            if letter == ".":
                continue
            top, left = down * 5, across * 5
            picture[top:top + 5, left:left + 5] = WALL if (down, across) == self.first[self.stage] else GROUND
            picture[top + 1:top + 4, left + 1:left + 4] = GOAL if (down, across) in self.lit else PALE
            if letter in self.ways:
                one, two = STEP[self.ways[letter]]
                picture[top + 2, left + 2] = picture[top + 2 + one, left + 2 + two] = MARK

    def _then(self, cell: tuple[int, int]) -> tuple[int, int] | None:
        return self.on(cell, self.ways[self.at(cell)]) if self.at(cell) in self.ways else None

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        if cell is None or self.at(cell) == ".":
            return False
        wanted = self._then(self.lit[-1]) if self.lit else self.first[self.stage]
        if cell != wanted:
            self.lit.clear()
            return False
        self.lit.append(cell)
        return self.at(cell) == "o"


class ByHeight(_Shown):
    """A press on one has it change places with the one on its right. They have to stand from the shortest to the tallest."""

    heights = ((3, 1, 2), (2, 4, 1, 3), (3, 5, 1, 4, 2))
    maps = ("..... ..... ..... .....", "...... ...... ...... ...... ......", "....... ....... ....... ....... ....... .......")

    def begun(self) -> None:
        self.stand = list(self.heights[self.stage])

    def over_it(self, picture: np.ndarray) -> None:
        floor = (self.cells.shape[0] - 1) * 5
        picture[floor] = WALL
        for number, high in enumerate(self.stand):
            left = (number + 1) * 5
            picture[floor - 4 * high:floor, left + 1:left + 4] = MARK

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        if cell is None or not 1 <= cell[1] < len(self.stand):
            return False
        one = cell[1] - 1
        if cell[0] * 5 + 4 < (self.cells.shape[0] - 1) * 5 - 4 * self.stand[one]:
            return False
        self.stand[one], self.stand[one + 1] = self.stand[one + 1], self.stand[one]
        return self.stand == sorted(self.stand)


class Pipes(_Shown):
    """A press turns a piece a quarter round. The water has to come from the spring to the tree."""

    #: Straight pieces and bent ones, and how each lies at first: as many quarters round.
    maps = ("..... SsssT .....", "...... Ssb... ..bsb. ....bT ......", "....... Sb.bsb. .s.s.s. .bsb.bT .......")
    lie = ("101", "120131", "13021010213")
    opens = {"s": ("left", "right"), "b": ("left", "down")}
    round = ("up", "right", "down", "left")

    def begun(self) -> None:
        cells = [cell for cell in sorted([*self.where("s"), *self.where("b")])]
        self.lies = {cell: int(one) for cell, one in zip(cells, self.lie[self.stage], strict=False)}

    def _ends(self, cell: tuple[int, int]) -> set[str]:
        letter = self.at(cell)
        if letter not in self.opens:
            return {"right"} if letter == "S" else {"left"} if letter == "T" else set()
        return {self.round[(self.round.index(one) + self.lies[cell]) % 4] for one in self.opens[letter]}

    def _wet(self) -> set[tuple[int, int]]:
        wet, todo = set(), [self.where("S")[0]]
        while todo:
            cell = todo.pop()
            if cell in wet:
                continue
            wet.add(cell)
            for way in self._ends(cell):
                to = self.on(cell, way)
                if self.round[(self.round.index(way) + 2) % 4] in self._ends(to):
                    todo.append(to)
        return wet

    def over_it(self, picture: np.ndarray) -> None:
        wet = self._wet()
        for down, across in np.ndindex(*self.cells.shape):
            letter = self.at((down, across))
            if letter == ".":
                continue
            top, left = down * 5, across * 5
            picture[top:top + 5, left:left + 5] = {"S": OTHER, "T": GOAL}.get(letter, DARK)
            if letter in "ST":
                continue
            ink = OTHER if (down, across) in wet else PALE
            picture[top + 2, left + 2] = ink
            for way in self._ends((down, across)):
                one, two = STEP[way]
                for far in (1, 2):
                    picture[top + 2 + far * one, left + 2 + far * two] = ink

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        if cell not in self.lies:
            return False
        self.lies[cell] = (self.lies[cell] + 1) % 4
        return self.where("T")[0] in self._wet()


class AsMany(_Shown):
    """One of the boxes below has as many dots as there are things above. Another costs one of two tries."""

    tries = 2
    maps = ("......... ......... ......... ......... .........", "............. ............. ............. ............. .............",
            "............. ............. ............. ............. .............")
    many = ((3, (2, 5, 3)), (4, (6, 2, 5, 4, 3)), (6, (4, 5, 2, 6, 3)))

    def over_it(self, picture: np.ndarray) -> None:
        many, boxes = self.many[self.stage]
        for number in range(many):
            down, across = 2 + 5 * (number % 2), 4 + 8 * number
            picture[down:down + 3, across:across + 3] = THING
        for number, dots in enumerate(boxes):
            self.tile(picture, (3, 1 + 2 * number), DARK, dots, PALE)
        self.show_tries(picture)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        many, boxes = self.many[self.stage]
        if cell is None or cell[0] != 3 or cell[1] % 2 == 0 or cell[1] // 2 >= len(boxes):
            return False
        return boxes[cell[1] // 2] == many or self.missed()


TWENTY_FOURTH: dict[str, type[Waits]] = {"sequel": Sequel, "wherein": Wherein, "relit": Echo, "pointed": Trail, "byheight": ByHeight, "watered": Pipes, "asmany": AsMany}
