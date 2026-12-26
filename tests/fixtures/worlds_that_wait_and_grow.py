"""Worlds that wait and have more to them at every stage: what the stage before was about is still there, and one more thing is.

A map is letters, and every letter has its own rule, so that one engine plays them all:

``k l`` keys and ``K L`` their doors, ``o`` what has to be taken before the way out opens, ``b`` boxes she pushes, ``p`` plates and ``g`` the gate that is
open while every plate has something on it, ``m n`` guards who go to and fro across and up and down, ``i`` ice, ``< > ^ v`` floor that lets her go that
way only, ``t`` two holes that lead to each other, ``x`` a pit, which a box fills, ``1 2`` paint and ``3 4`` what lets only her in that paint by, ``s`` a
switch she steps on and ``w W`` walls of which one sort stands at a time, ``f`` more to go on.

The maps were found by trying many and keeping those whose shortest way uses all that is in them (``fewest`` holds how many acts that takes). They copy
no published game.
"""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

from tests.fixtures.worlds_that_wait import STEP, Waits

ARROWS = {"<": "left", ">": "right", "^": "up", "v": "down"}
GUARDS = {"m": ("right", "left"), "n": ("down", "up")}
Place = tuple[int, int]


class Now(NamedTuple):
    """How things stand."""

    her: Place
    has: frozenset[str] = frozenset()
    left: frozenset[Place] = frozenset()
    boxes: frozenset[Place] = frozenset()
    filled: frozenset[Place] = frozenset()
    guards: tuple[tuple[Place, int], ...] = ()
    paint: str = ""
    turned: bool = False
    fuel: int = 0


class Map:
    """One stage, and what an act does in it."""

    def __init__(self, text: str, fuel: int = 0) -> None:
        self.cells = np.array([list(row) for row in text.split()])
        self.fuel = fuel
        self.first = Now(self.where("@")[0], left=frozenset(at for letter in "klof" for at in self.where(letter)), boxes=frozenset(self.where("b")),
                         guards=tuple((at, 0) for letter in "mn" for at in self.where(letter)), fuel=fuel)
        self.goes = [GUARDS[letter] for letter in "mn" for _at in self.where(letter)]
        self.holes, self.plates = self.where("t"), self.where("p")
        self.gems = frozenset(self.where("o"))

    def where(self, letter: str) -> list[Place]:
        return [(int(down), int(across)) for down, across in zip(*np.nonzero(self.cells == letter), strict=True)]

    def at(self, cell: Place) -> str:
        rows, columns = self.cells.shape
        return str(self.cells[cell]) if 0 <= cell[0] < rows and 0 <= cell[1] < columns else "#"

    def gate_open(self, now: Now) -> bool:
        return all(plate == now.her or plate in now.boxes for plate in self.plates)

    def shut(self, now: Now, cell: Place, key: str, box: bool = False) -> bool:
        """Whether she, or a box, cannot come there by that key."""
        what = self.at(cell)
        if what == "#" or (what == "g" and not self.gate_open(now)) or (what == "w" and not now.turned) or (what == "W" and now.turned):
            return True
        if box:
            return what in "KL34tG" or cell in now.boxes or cell in now.left or any(cell == at for at, _way in now.guards) or what in ARROWS
        return (what in "KL" and what.lower() not in now.has and cell not in now.filled) or (what in "34" and now.paint != {"3": "1", "4": "2"}[what]) \
            or (what in ARROWS and ARROWS[what] != key) or (what == "G" and bool(self.gems & now.left))

    def after(self, now: Now, key: str) -> tuple[Now, set[str], str]:
        """How things stand after it, what played a part, and whether the stage is ``won`` or ``lost`` by it."""
        used: set[str] = set()
        her, end = now.her, ""
        for _slide in range(max(self.cells.shape)):
            to = her[0] + STEP[key][0], her[1] + STEP[key][1]
            if to in now.boxes:
                on = to[0] + STEP[key][0], to[1] + STEP[key][1]
                if self.shut(now, on, key, box=True) or self.shut(now._replace(boxes=now.boxes - {to}), to, key):
                    break
                now = now._replace(boxes=now.boxes - {to} | ({on} if self.at(on) != "x" or on in now.filled else set()),
                                   filled=now.filled | ({on} if self.at(on) == "x" else set()))
                used.add("b")
                if self.at(on) == "x":
                    used.add("x")
            elif self.shut(now, to, key):
                break
            her, what = to, self.at(to)
            now = now._replace(her=her)
            if what in "KL" and her not in now.filled:
                now = now._replace(filled=now.filled | {her})
                used.add(what)
            elif what in "g34wW" or what in ARROWS:
                used.add(what)
            if her in now.left:
                used.add(what)
                now = now._replace(left=now.left - {her}, has=now.has | ({what} if what in "kl" else set()), fuel=self.fuel if what == "f" else now.fuel)
            if what == "t":
                used.add("t")
                her = next(hole for hole in self.holes if hole != her)
                now = now._replace(her=her)
                break
            if what in "12":
                used.add(what)
                now = now._replace(paint=what)
            if what == "s":
                used.add("s")
                now = now._replace(turned=not now.turned)
            if what == "x" and her not in now.filled:
                return now, used, "lost"
            if what == "G":
                return now, used, "won"
            if what != "i":
                break
            used.add("i")
        now = self._the_guards_go(now)
        if self.fuel:
            now = now._replace(fuel=now.fuel - 1)
            end = "lost" if now.fuel <= 0 else end
        return now, used, "lost" if any(at == now.her for at, _way in now.guards) else end

    def _the_guards_go(self, now: Now) -> Now:
        guards = []
        for (at, way), goes in zip(now.guards, self.goes, strict=True):
            for turn in (way, 1 - way):
                step = STEP[goes[turn]]
                to = at[0] + step[0], at[1] + step[1]
                if self.at(to) in ".@mnop" and to not in now.boxes:
                    at, way = to, turn
                    break
            guards.append((at, way))
        return now._replace(guards=tuple(guards))


class Grows(Waits):
    """A world of such stages. ``shades`` says what colour each letter has, so that no two worlds look alike."""

    maps: tuple[str, ...] = ()
    fuels: tuple[int, ...] = ()
    fewest: tuple[int, ...] = ()
    shades: dict[str, int] = {}

    def begun(self) -> None:
        self.map = Map(self.maps[self.stage], self.fuels[self.stage] if self.fuels else 0)
        self.now = self.map.first

    def does(self, key: str, cell: tuple[int, int] | None) -> bool:
        self.now, _used, end = self.map.after(self.now, key)
        self.over = end == "lost"
        return end == "won"

    def draw(self) -> np.ndarray:
        if self.won:
            return np.zeros((8 * self.wide, 8 * self.wide), np.int16)
        rows, columns = self.map.cells.shape
        picture = np.full((rows * self.wide, columns * self.wide), self.shades["."], np.int16)
        for down in range(rows):
            for across in range(columns):
                self._floor(picture, (down, across), self.map.at((down, across)))
        for box in self.now.boxes:
            self.put(picture, box, self.shades["b"])
            self.put(picture, box, self.shades["#"], 1)
        for at, _way in self.now.guards:
            self.put(picture, at, self.shades["m"])
            picture[at[0] * self.wide, at[1] * self.wide] = picture[at[0] * self.wide, (at[1] + 1) * self.wide - 1] = self.shades["."]
        self.put(picture, self.now.her, self.shades["@"])
        if self.now.paint:
            self.put(picture, self.now.her, self.shades[self.now.paint], 1)
        if self.map.fuel:
            picture[0, :] = self.shades["#"]
            picture[0, :self.now.fuel] = self.shades["f"]
        return picture

    def _floor(self, picture: np.ndarray, cell: Place, what: str) -> None:
        now, wide, ground = self.now, self.wide, self.shades["."]
        part = picture[cell[0] * wide:(cell[0] + 1) * wide, cell[1] * wide:(cell[1] + 1) * wide]
        shade: Any = self.shades.get(what, ground)
        if what in "#i12":
            part[:] = shade
        elif what in "klof":
            if cell in now.left:
                self.put(picture, cell, self.shades[what], 1)
        elif what in "KL":
            if cell not in now.filled:
                part[:] = self.shades[what.lower()]
                part[1:-1, 1:-1] = self.shades["#"]
        elif what == "p":
            part[:] = shade
            part[1:-1, 1:-1] = ground
        elif what == "g" or what in "wW":
            shut = not self.map.gate_open(now) if what == "g" else now.turned == (what == "W")
            if shut:
                part[:, ::2] = shade
            else:
                part[0, 0] = part[-1, -1] = part[0, -1] = part[-1, 0] = shade
        elif what in "34":
            part[::2, ::2] = part[1::2, 1::2] = self.shades[{"3": "1", "4": "2"}[what]]
        elif what in ARROWS:
            middle = wide // 2
            for one in range(middle):
                line = np.zeros((wide, wide), bool)
                line[one + (wide % 2 == 0), middle - one - (wide % 2 == 0):middle + one + 1] = True
                part[np.rot90(line, {"^": 0, "<": 1, "v": 2, ">": 3}[what])] = self.shades["<"]
        elif what == "t":
            part[1:-1, :] = part[:, 1:-1] = shade
            part[1:-1, 1:-1] = ground
        elif what == "x" and cell not in now.filled:
            part[:] = shade
        elif what == "s":
            part[wide // 2, :] = part[:, wide // 2] = shade
        elif what == "G":
            part[:] = shade
            if self.map.gems & now.left:
                part[1:-1, 1:-1] = self.shades["#"]


def _shades(name: str) -> dict[str, int]:
    """A colour for each kind of thing, drawn by lot and always the same for one world."""
    lot = random.Random(name)
    kinds = [".", "#", "@", "G", "k", "l", "o", "b", "p", "m", "i", "1", "2", "s", "x"]
    shades = dict(zip(kinds, lot.sample(range(16), len(kinds)), strict=True))
    return {**shades, "g": shades["p"], "w": shades["s"], "W": shades["s"], "n": shades["m"], "<": shades["b"], "t": shades["l"], "f": shades["1"]}


def _worlds() -> dict[str, type[Waits]]:
    worlds: dict[str, type[Waits]] = {}
    for name, kept in json.loads(Path(__file__).with_suffix(".json").read_text()).items():
        worlds[name] = type(name.title(), (Grows,), {
            "__doc__": "One of the worlds that grow.", "maps": tuple(kept["maps"]), "fuels": tuple(kept["fuels"]), "fewest": tuple(kept["fewest"]),
            "shades": _shades(name), "wide": random.Random(name).choice((3, 4, 5))})
    return worlds


#: The first twelve, ``grows``, are for finding out what she lacks; the others, ``grown``, for seeing whether it was mended.
GROWING: dict[str, type[Waits]] = _worlds()
