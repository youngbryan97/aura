"""What places are to show, worked out from others that are set already.

Some boards stand there done, and one is left to do. Among the places of each lies a small map, drawn in the same number of squares as there
are places round it. In those that are done it can be read what a square of the map stands for: a look of its own, or the look that the middle
of the map has, or any but that. What holds in every one of them is taken for the rule, the one that says it in the fewest words first, and the
board that is left is set by it. A rule that was read once is kept for the stages where nothing is shown done (inductive learning from solved
examples: Mitchell, Version Spaces, 1977).

Nothing here knows a game.
"""
from __future__ import annotations

from collections.abc import Hashable, Iterable, Iterator
from dataclasses import dataclass, field

import numpy as np

from core.agency.places_a_press_turns import Box, PlacesThatTurn
from core.perception.a_picture_that_waits import whole_things

__all__ = ["SolvedOnes"]

#: So many squares a map has along a side at the most. It has a middle, so they are odd in number.
ALONG = 7
#: So many places at the least have to have been seen set for a rule to be read from them.
SEEN_SET = 4

#: What a square of a map shows, what the middle of the map does, and the look of the place that the square is about.
Shown = tuple[int, int, int]
#: By what a rule goes, and what it says: for a square of a map, which look, or whether it is that of the middle. None where it says nothing.
Rule = tuple[str, tuple[tuple[Hashable, int | bool | None], ...]]


def the_squares_of(there: np.ndarray) -> np.ndarray | None:
    """The map that is drawn there, one number for each of its squares: the fewest squares it can be cut into that are of one colour each."""
    tall, wide = there.shape
    if len(np.unique(there)) < 2:
        return None
    for along in range(3, ALONG + 1, 2):
        if tall % along or wide % along:
            continue
        by = there.reshape(along, tall // along, along, wide // along).swapaxes(1, 2).reshape(along, along, -1)
        if (by == by[..., :1]).all():
            return np.asarray(by[..., 0])
    return None


@dataclass
class SolvedOnes:
    """The rules that boards which were done have shown in one world."""

    rules: list[Rule] = field(default_factory=list)

    def ways(self, picture: np.ndarray, ground: int, places: PlacesThatTurn, sets: Iterable[list[Box]]) -> Iterator[tuple[tuple[Hashable, ...], dict[Box, int]]]:
        """What each place is to show by each rule, that of the fewest words first."""
        for boxes in sets:
            by = self._how_far_apart(boxes)
            if by is None:
                continue
            maps = [(int(squares[squares.shape[0] // 2, squares.shape[1] // 2]), squares, list(self._about(box, squares, by, picture, places)))
                    for box, squares in self._maps(picture, ground, boxes, by).items()]
            done = [(shows, middle, look) for middle, squares, about in maps if len(about) == squares.size - 1 and places.turned.isdisjoint(one for one, _shows, _look in about)
                    for _one, shows, look in about]
            for rule in self._read(done, places) if len(done) >= SEEN_SET else ():
                if rule not in self.rules:
                    self.rules.append(rule)
            for rule in self.rules:
                if (goal := self._by(rule, maps, places)) is not None:
                    yield (f"what those that are done show: {rule[0]}",), goal

    @staticmethod
    def _how_far_apart(boxes: list[Box]) -> tuple[int, int] | None:
        """How far it is from one place to the next, down and across."""
        tops, lefts = sorted({box[0] for box in boxes}), sorted({box[1] for box in boxes})
        tall, wide = boxes[0][2] - boxes[0][0], boxes[0][3] - boxes[0][1]
        down, across = (min((two - one for one, two in zip(at, at[1:], strict=False) if two - one >= size), default=0) for at, size in ((tops, tall), (lefts, wide)))
        return (down or across, across or down) if down or across else None

    @staticmethod
    def _maps(picture: np.ndarray, ground: int, boxes: list[Box], by: tuple[int, int]) -> dict[Box, np.ndarray]:
        """The small maps that are as large as a place: those that stand alone, and those among the places."""
        tall, wide = boxes[0][2] - boxes[0][0], boxes[0][3] - boxes[0][1]
        there = {(min(down for down, _across in squares), min(across for _down, across in squares)) for squares in whole_things(picture, ground)}
        there |= {(box[0] + down * by[0], box[1] + across * by[1]) for box in boxes for down in (-1, 0, 1) for across in (-1, 0, 1)}
        found = {}
        for top, left in sorted(there):
            box = top, left, top + tall, left + wide
            if top < 0 or left < 0 or box[2] > picture.shape[0] or box[3] > picture.shape[1] or box in boxes:
                continue
            if (squares := the_squares_of(picture[top:box[2], left:box[3]])) is not None:
                found[box] = squares
        return found

    @staticmethod
    def _about(box: Box, squares: np.ndarray, by: tuple[int, int], picture: np.ndarray, places: PlacesThatTurn) -> Iterator[tuple[Box, int, int]]:
        """The places round a map, each with what the map shows for it, and its look."""
        half = squares.shape[0] // 2
        for (row, column), shows in np.ndenumerate(squares):
            down, across = (row - half) * by[0], (column - half) * by[1]
            one = box[0] + down, box[1] + across, box[2] + down, box[3] + across
            if (row, column) != (half, half) and min(one) >= 0 and one[2] <= picture.shape[0] and one[3] <= picture.shape[1] and (look := places.look_at(picture, one)) is not None:
                yield one, int(shows), look

    @staticmethod
    def _colour(places: PlacesThatTurn, look: int) -> int:
        """The colour that a look is mostly of."""
        colours, many = np.unique(places.looks[look], return_counts=True)
        return int(colours[many.argmax()])

    def _read(self, seen: list[Shown], places: PlacesThatTurn) -> Iterator[Rule]:
        """The rules that hold for every place that was seen set. One that says nothing of some square of a map comes after those that say it of all."""
        rules: list[tuple[int, int, Rule]] = []
        kinds: dict[str, list[tuple[Hashable, int | bool]]] = {
            "a square is the look of the middle, or any but that": [(shows, self._colour(places, look) == middle) for shows, middle, look in seen],
            "each square is a look": [(shows, look) for shows, _middle, look in seen],
            "each square with its middle is a look": [((shows, middle), look) for shows, middle, look in seen]}
        for order, (name, pairs) in enumerate(kinds.items()):
            says: dict[Hashable, set[int | bool]] = {}
            for what, comes in pairs:
                says.setdefault(what, set()).add(comes)
            told = {what: next(iter(comes)) for what, comes in says.items() if len(comes) == 1}
            silent = len(says) - len(told)
            if silent > 1 or len(set(told.values())) < 2 - bool(silent):
                continue
            rules.append((silent, order, (name, tuple(sorted(((what, told.get(what)) for what in says), key=repr)))))
        yield from (rule for _silent, _order, rule in sorted(rules, key=lambda one: one[:2]))

    def _by(self, rule: Rule, maps: list[tuple[int, np.ndarray, list[tuple[Box, int, int]]]], places: PlacesThatTurn) -> dict[Box, int] | None:
        """What the places are to show by a rule. None where it says nothing of one that has turned, or no look of a place would do."""
        says, can, now = dict(rule[1]), {}, {}
        for middle, _squares, about in maps:
            whats: list[Hashable] = [(shows, middle) if "with its middle" in rule[0] else shows for _one, shows, _look in about]
            if len(about) < 2 or any(what not in says for what in whats):
                continue
            for (one, _shows, look), what in zip(about, whats, strict=True):
                now[one] = look
                looks = can.setdefault(one, places.round_from(look) or [look, *(other for other in range(len(places.looks)) if other != look)])
                if (comes := says[what]) is not None:
                    can[one] = [look for look in looks if ((self._colour(places, look) == middle) == comes if isinstance(comes, bool) else look == comes)]
        if not can or (places.turned and not places.turned & can.keys()) or not all(can.values()) or any(looks[0] != now[one] for one, looks in can.items() if one in places.silent):
            return None
        return {one: looks[0] for one, looks in can.items()}
