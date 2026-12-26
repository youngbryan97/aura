"""A small world that waits, with somebody else at work in it: what she cannot bring to its place herself she can hand on."""
from __future__ import annotations

import numpy as np

from tests.fixtures.worlds_that_wait import BAD, HER, OTHER, THING, WALL, Waits


class HandedOn(Waits):
    """A fence she cannot pass and boxes can be set into. One who goes about on the far side carries what stands in the fence to
    the place for it. The first stage has no fence. A space takes hold of a box she faces and lets it go."""

    keys = ("up", "down", "left", "right", "space")
    maps = ("######### #@..b..G# #.......# #...b..G# #########", "########## #@..|...G# #...|....# #.b.|..o.# #...|....# ##########")
    colours = {**Waits.colours, "|": BAD}

    def begun(self) -> None:
        self.boxes, self.held, self.faces = self.where("b"), None, "right"
        self.other = self.where("o")[0] if self.where("o") else None
        self.has = None

    def over_it(self, picture: np.ndarray) -> None:
        for cell in self.boxes:
            self.put(picture, cell, THING)
            self.put(picture, cell, WALL, inside=1)
        if self.other is not None:
            self.put(picture, self.other, OTHER)
        self.put(picture, self.her, HER)

    def _shut(self, cell: tuple[int, int], but: int | None = None) -> bool:
        return self.at(cell) == "#" or cell == self.other or any(box == cell for number, box in enumerate(self.boxes) if number != but)

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        if key == "space":
            faced = self.on(self.her, self.faces)
            self.held = None if self.held is not None else self.boxes.index(faced) if faced in self.boxes else None
        else:
            to = self.on(self.her, key)
            if self.held is None:
                self.faces = key
                if not self._shut(to) and self.at(to) != "|":
                    self.her = to
            else:
                box = self.on(self.boxes[self.held], key)
                if not self._shut(to, self.held) and self.at(to) != "|" and (box == self.her or not self._shut(box, self.held)):
                    self.her, self.boxes[self.held] = to, box
        self._the_other_goes_on()
        return self.held is None and all(self.at(box) == "G" for box in self.boxes)

    def _the_other_goes_on(self) -> None:
        if self.other is None:
            return
        there = [number for number, box in enumerate(self.boxes) if self.at(box) == "|" and number != self.held]
        if self.has is None and there:
            box = self.boxes[there[0]]
            beside = box[0], box[1] + 1
            if self.other == beside:
                self.has = there[0]
            else:
                self.other = self._toward(beside)
        elif self.has is not None:
            goal = self.where("G")[0]
            to = self._toward((goal[0], goal[1]))
            self.boxes[self.has] = self.other
            self.other = to
            if self.boxes[self.has] == goal:
                self.has = None

    def _toward(self, to: tuple[int, int]) -> tuple[int, int]:
        down, across = np.sign(to[0] - self.other[0]), np.sign(to[1] - self.other[1])
        step = (self.other[0], self.other[1] + int(across)) if across else (self.other[0] + int(down), self.other[1])
        return step if self.at(step) != "#" else self.other
