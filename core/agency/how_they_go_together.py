"""How several pieces go together so that every part they are joined by meets its like.

Two pieces can be laid against each other in many ways that look right, and with more than two the ways hang on one another. So the
whole is put together in her head first: one piece stays where it is, a joint of it that has met nothing yet takes a joint of
another piece, turned as it has to be, and so on until no joint is left over. Where the next piece fits nowhere the last one is
taken back. Of the wholes that come out, the one that takes the least moving is the one to build.

Nothing here knows a game.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field

import numpy as np

from core.agency.the_rules_of_a_waiting_world import Place, Shape
from core.agency.what_else_it_becomes import OtherForms
from core.perception.a_picture_that_waits import colour_groups

__all__ = ["how_they_go_together", "that_can_be_joined"]

#: The most layings of one piece against another that are tried.
MOST_TRIED = 12000
#: What a turn or a press counts for, in steps.
A_TURN = 1

Joint = tuple[int, frozenset[Place]]
Laid = tuple[Shape, Place]


def _joints(shape: Shape, colours: frozenset[int]) -> list[Joint]:
    """The parts of a shape it can be joined by, each whole."""
    picture: np.ndarray = np.full((shape.tall, shape.wide), -1, np.int16)
    for place, colour in shape.drawn:
        if colour in colours:
            picture[place] = colour
    return [(int(colour), frozenset(squares)) for colour, squares in colour_groups(picture, apart=1) if colour != -1]


def _moved(squares: frozenset[Place], by: Place) -> frozenset[Place]:
    return frozenset((down + by[0], across + by[1]) for down, across in squares)


@dataclass
class _Table:
    """The pieces being put together, and the wholes that came out."""

    pieces: list[Laid]
    room: tuple[int, int]
    steps: Place
    turns: bool
    chosen: bool = True
    forms: OtherForms = field(default_factory=OtherForms)
    tried: int = 0
    found: list[tuple[float, dict[int, Laid]]] = field(default_factory=list)
    _ways: dict[int, list[tuple[Shape, list[Joint], frozenset[Place]]]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        # A small piece may be joint for the most part. What joins is on several, and is on most of them no more than a part.
        mains = Counter(Counter(colour for _place, colour in shape.drawn).most_common(1)[0][0] for shape, _at in self.pieces)
        many = Counter(colour for shape, _at in self.pieces for colour in shape.colours)
        joining = frozenset(colour for colour, times in many.items() if times > 1 and 2 * mains[colour] < times)
        for number, (shape, _at) in enumerate(self.pieces):
            ways = []
            for turned in self.forms.ways(shape, self.turns):
                joints = _joints(turned, joining)
                ways.append((turned, joints, turned.outline - frozenset().union(*(squares for _colour, squares in joints))))
            self._ways[number] = ways

    def put(self, laid: dict[int, Laid], body: frozenset[Place], free: frozenset[Joint]) -> None:
        """Lay one more piece at a joint that has met nothing yet, in every way there is."""
        if self.tried >= MOST_TRIED:
            return
        if not free:
            left = [number for number in range(len(self.pieces)) if number not in laid]
            if not left:
                self.found.append((self._moving(laid), dict(laid)))
                return
            shape, joints, rest = self._ways[left[0]][0]
            at = self.pieces[left[0]][1]
            own = _moved(rest, at)
            if joints and not own & body:
                self.put(laid | {left[0]: (shape, at)}, body | own, frozenset((colour, _moved(squares, at)) for colour, squares in joints))
            return
        joint = min(free, key=lambda one: (one[0], min(one[1])))
        for number, shape, at, joints, rest in self._layings(laid, joint):
            self.tried += 1
            own = _moved(rest, at)
            theirs = frozenset((colour, _moved(squares, at)) for colour, squares in joints)
            met = theirs & free
            others = (free | theirs) - met
            squares = [place for _colour, part in others for place in part]
            whole = body | own
            if own & body or len(set(squares)) != len(squares) or not whole.isdisjoint(squares) or any(not part.isdisjoint(whole) for _colour, part in met):
                continue
            self.put(laid | {number: (shape, at)}, whole, others)

    def _layings(self, laid: dict[int, Laid], joint: Joint) -> Iterator[tuple[int, Shape, Place, list[Joint], frozenset[Place]]]:
        colour, squares = joint
        first = min(squares)
        for number, ways in self._ways.items():
            if number in laid:
                continue
            was = self.pieces[number][1]
            for shape, joints, rest in ways:
                for own, part in joints:
                    start = min(part)
                    at = first[0] - start[0], first[1] - start[1]
                    if own != colour or _moved(part, at) != squares or not (0 <= at[0] <= self.room[0] - shape.tall and 0 <= at[1] <= self.room[1] - shape.wide):
                        continue
                    if any(step and (at[side] - was[side]) % step for side, step in enumerate(self.steps)):
                        continue
                    yield number, shape, at, joints, rest

    def _moving(self, laid: dict[int, Laid]) -> float:
        """The keys it takes: the steps of each piece, its turns, and a press for each that is moved."""
        far = 0.0
        for number, (shape, at) in laid.items():
            was, where = self.pieces[number]
            if (shape, at) == (was, where):
                continue
            if number and not self.chosen:
                return float("inf")
            far += (number > 0) + sum(abs(at[side] - where[side]) / max(self.steps[side], 1) for side in (0, 1))
            far += A_TURN * next((turn for turn, (turned, *_rest) in enumerate(self._ways[number]) if turned == shape), 0)
        return far


def that_can_be_joined(pieces: list[Laid]) -> list[int]:
    """Which of the pieces have parts that they can be joined by."""
    return [number for number, ways in _Table(pieces, (0, 0), (0, 0), False)._ways.items() if ways[0][1]]


def how_they_go_together(pieces: list[Laid], room: tuple[int, int], steps: Place, turns: bool, chosen: bool = True,
                         forms: OtherForms | None = None) -> list[Laid] | None:
    """How each piece is to lie for every joint of all of them to have met its like, with the least moving, or None. ``room`` is
    how large the picture is, ``steps`` how far a piece goes at a key down and across, ``turns`` whether it can be turned, and ``chosen``
    whether another piece than the first can be made to go. ``forms`` tells what else each can become."""
    forms = forms or OtherForms()
    joined = that_can_be_joined(pieces)
    if len(joined) < 2:
        return None
    # What has no joint is no piece of it, and stays where it is.
    table = _Table([pieces[number] for number in joined], room, steps, turns, chosen, forms)
    for number, (_shape, at) in enumerate(table.pieces):
        for shape, joints, rest in table._ways[number][:None if forms.many(pieces[joined[number]][0]) else 1]:
            table.tried = 0
            table.put({number: (shape, at)}, _moved(rest, at), frozenset((colour, _moved(squares, at)) for colour, squares in joints))
    far, laid = min(table.found, key=lambda one: one[0], default=(float("inf"), {}))
    if far == float("inf"):
        return None
    return [laid[joined.index(number)] if number in joined else piece for number, piece in enumerate(pieces)]
