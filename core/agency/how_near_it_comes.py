"""Of all the states she has seen, those in which things lie or look most as they may be meant to.

How a stage ends is seldom said, but much of what is drawn says it all the same. A thing that goes about and a still one of the same outline, a
still one with a hollow that something would fill, a picture that changes and a still one just as large: each says how things may be meant to be.
How far a state is from that can be told by looking at it, without knowing how her acts bring it about. So where she tries what is untried she can
begin with the state that is the least far from it, as one does who is told warmer and colder.

What she goes by is one such reading at a time, each in its turn, and first the kind of reading that a stage has ended by.

Nothing here knows a game.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Collection, Iterable
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

import numpy as np

from core.agency.the_rules_of_a_waiting_world import Place, Shape

__all__ = ["HowNear", "Reading"]

#: What lies where it lies in this share of the states or more is still. Something may come to lie over it.
STILL = 0.6
#: The fewest squares on a side of a picture that shows how another is to look, and how many times as large the other may be drawn.
SMALLEST, LARGER = 3, 8
#: How many squares more than the thing that fills it a hollow may be, one way.
ROOM = 1
#: What a reading that a stage has ended by costs of what another does, in taking turns.
PROVEN = 0.25

#: The kind of a reading, and what it is of.
Reading = tuple[Any, ...]
Thing = tuple[Shape, Place]
Box = tuple[int, int, int, int]


def _within(picture: np.ndarray, box: Box) -> bytes:
    return bytes(picture[box[0]:box[0] + box[2], box[1]:box[1] + box[3]].tobytes())


@lru_cache(maxsize=4096)
def _hollow_of(kind: Shape) -> tuple[Place, int, int] | None:
    """What is left free within a thing, open on one side or not: where it begins, and how large it is."""
    own = kind.outline
    free = [(down, across) for down in range(1, kind.tall - 1) for across in range(kind.wide) if (down, across) not in own]
    if (kind.tall - 2) * (kind.wide - 2) > len(free) or not free or min(kind.tall, kind.wide) <= 2:
        # Lying down it may be open at the top or below.
        free = [(down, across) for down in range(kind.tall) for across in range(1, kind.wide - 1) if (down, across) not in own]
    if len(free) < max(2 * (len(own) // 3), 1) or min(kind.tall, kind.wide) <= 2:
        return None
    downs, acrosses = [down for down, _ in free], [across for _, across in free]
    tall, wide = max(downs) - min(downs) + 1, max(acrosses) - min(acrosses) + 1
    return ((min(downs), min(acrosses)), tall, wide) if len(free) == tall * wide else None


@dataclass
class HowNear:
    """The states of one stage by what lies in them, and what they may be meant to come to."""

    stood: dict[bytes, tuple[Thing, ...]] = field(default_factory=dict)
    pictures: dict[bytes, np.ndarray] = field(default_factory=dict)
    lain: Counter[Thing] = field(default_factory=Counter)
    #: Every box a thing of some size has lain in, and what has been seen in it, by how often.
    shown: dict[Box, Counter[bytes]] = field(default_factory=dict)
    #: How many acts each reading has been given in this stage, and how many went by no reading.
    spent: Counter[Reading] = field(default_factory=Counter)
    by_none: int = 0
    going_by: Reading | None = None
    #: The kinds of reading a stage has ended by.
    ended_by: Counter[str] = field(default_factory=Counter)
    _values: dict[tuple[Reading, bytes], float | None] = field(default_factory=dict)
    _known_at: int = 0
    _readings: list[tuple[Reading, Any]] = field(default_factory=list)

    def begin(self) -> None:
        for kept in (self.stood, self.pictures, self.lain, self.shown, self.spent, self._values, self._readings):
            kept.clear()
        self.by_none, self.going_by, self._known_at = 0, None, 0

    def saw(self, state: bytes, things: Iterable[Thing], picture: np.ndarray) -> None:
        if state in self.stood:
            return
        self.stood[state] = tuple(dict.fromkeys(things))
        self.pictures[state] = picture
        self.lain.update(self.stood[state])
        for box, seen in self.shown.items():
            seen[_within(picture, box)] += 1
        for kind, at in self.stood[state]:
            box = (*at, kind.tall, kind.wide)
            if min(kind.tall, kind.wide) >= SMALLEST and box not in self.shown:
                self.shown[box] = Counter(_within(one, box) for one in self.pictures.values())

    def ended(self, state: bytes) -> None:
        """A stage has ended by an act from this state. What had brought things nearest there than anywhere is what it may have ended by."""
        for reading, what in self._all():
            values = self._known_of(reading, what)
            here = self._how_far(reading, what, state) if state in self.stood else None
            if here is not None and here == min(values) < max(values):
                self.ended_by[reading[0]] += 1

    # -- what may be meant -----------------------------------------------------------------------------------------------------------

    def _all(self) -> list[tuple[Reading, Any]]:
        """Every reading there is, by what has been seen until now."""
        if self._known_at != len(self.stood):
            self._known_at = len(self.stood)
            apart = [*self._that_lie_apart()]
            # Where several are to come to their places, all of them are.
            readings = [*([(("all",), apart)] if len(apart) > 1 else []), *apart, *self._that_look_otherwise()]
            if self._told(readings) != self._told(self._readings):
                self._values.clear()
            self._readings = readings
        return self._readings

    @staticmethod
    def _told(readings: list[tuple[Reading, Any]]) -> list[Any]:
        """What each reading goes by. The picture meant is told whole by the reading of it."""
        return [reading if isinstance(what, np.ndarray) else (reading, what) for reading, what in readings]

    def _still(self) -> dict[Shape, tuple[Place, ...]]:
        """What lies still, by its kind, and where."""
        still: dict[Shape, list[Place]] = {}
        for (kind, at), often in self.lain.items():
            if often >= STILL * len(self.stood):
                still.setdefault(kind, []).append(at)
        return {kind: tuple(sorted(places)) for kind, places in still.items()}

    def _that_lie_apart(self) -> Iterable[tuple[Reading, Any]]:
        """A still thing with the outline of what goes about, and one with a hollow for it. Those there are fewest of come first."""
        still = self._still()
        lies = {(kind, at) for kind, places in still.items() for at in places}
        goes: dict[frozenset[Place], set[Shape]] = {}
        for kind, at in self.lain:
            if (kind, at) not in lies:
                goes.setdefault(kind.outline, set()).add(kind)
        sizes = {outline: (max(down for down, _ in outline) + 1, max(across for _, across in outline) + 1) for outline in goes}
        found = []
        for kind, places in still.items():
            if kind in goes.get(kind.outline, ()):
                # It has lain elsewhere too, so it is one of those that are moved, and marks no place for another.
                continue
            if len(kind.drawn) > 1 and kind.outline in goes:
                found.append((("outline", kind), (frozenset(goes[kind.outline]), places, lies)))
            if (hollow := _hollow_of(kind)) is not None:
                (down, across), tall, wide = hollow
                fits = frozenset(one for outline, (high, broad) in sizes.items() if high <= tall and broad <= wide and tall - high + wide - broad <= ROOM
                                 and len(outline) > 1 for one in goes[outline])
                if fits:
                    found.append((("hollow", kind), (fits, tuple((at[0] + down, at[1] + across) for at in places), lies)))
        return sorted(found, key=lambda one: (len(one[1][1]), one[0][0], sorted(one[1][1])))

    def _that_look_otherwise(self) -> Iterable[tuple[Reading, Any]]:
        """A still picture of more than one colour, and a place just as large, or so many times as large, that has not always looked the same."""
        some = next(iter(self.pictures.values())) if self.pictures else np.zeros((1, 1), np.uint8)
        lies: Counter[Box] = Counter()
        for (kind, at), many in self.lain.items():
            lies[(*at, kind.tall, kind.wide)] += many
        # What something only goes through is no place that shows anything.
        boxes = {box: seen for box, seen in self.shown.items() if lies[box] >= STILL * len(self.stood)}
        often = {box: seen.most_common(1)[0] for box, seen in boxes.items()}
        still = [(box, look) for box, (look, many) in often.items() if many >= STILL * len(self.stood) and len(set(np.frombuffer(look, some.dtype).tolist())) > 1]
        found, given = [], set()
        for (down, across, tall, wide), look in still:
            for box, seen in boxes.items():
                times = box[2] // tall
                if len(seen) > 1 and 1 <= times <= LARGER and box[2:] == (tall * times, wide * times) and (look, box) not in given and self._lie_apart((down, across, tall, wide), box):
                    given.add((look, box))
                    found.append((("look", look, box, times), np.kron(np.frombuffer(look, some.dtype).reshape(tall, wide), np.ones((times, times), some.dtype))))
        return found

    def parts_shown(self) -> list[tuple[Box, np.ndarray, Box]]:
        """The parts that have not always looked the same, each with a still picture of how it may be meant to look and where that is: what is drawn as
        large first."""
        found = []
        for (_look, look, box, times), what in sorted((one for one in self._all() if one[0][0] == "look"), key=lambda one: one[0][3]):
            size = box[2] // times, box[3] // times
            found += [(box, what, lies) for lies, seen in self.shown.items() if lies[2:] == size and seen.most_common(1)[0][0] == look and self._lie_apart(lies, box)][:1]
        return found

    @staticmethod
    def _lie_apart(one: Box, two: Box) -> bool:
        return one[0] + one[2] <= two[0] or two[0] + two[2] <= one[0] or one[1] + one[3] <= two[1] or two[1] + two[3] <= one[1]

    # -- how far a state is from it --------------------------------------------------------------------------------------------------

    def _how_far(self, reading: Reading, what: Any, state: bytes) -> float | None:
        if (known := (reading, state)) not in self._values:
            self._values[known] = (self._how_it_differs(reading[2], what, state) if reading[0] == "look" else self._how_far_they_all_are(what, state)
                                   if reading[0] == "all" else self._how_far_apart(what, state))
        return self._values[known]

    def _how_far_they_all_are(self, what: Any, state: bytes) -> float | None:
        """All of it together. What does not show in a state is as far from its place as it has been."""
        far = [self._how_far(reading, one, state) for reading, one in what]
        if all(one is None for one in far):
            return None
        return sum(max(self._known_of(reading, of), default=0.0) if value is None else value for value, (reading, of) in zip(far, what, strict=True))

    def _known_of(self, reading: Reading, what: Any) -> list[float]:
        """How far every state is from it of which that can be told."""
        return [value for one in self.stood if (value := self._how_far(reading, what, one)) is not None]

    def _how_far_apart(self, what: Any, state: bytes) -> float | None:
        """How far those that go about lie from the places for them, each from one of its own."""
        goes, places, lies = what
        there = [at for kind, at in self.stood[state] if kind in goes and (kind, at) not in lies]
        apart = sorted((abs(at[0] - to[0]) + abs(at[1] - to[1]), number, to) for number, at in enumerate(there) for to in places)
        used: set[int] = set()
        filled: set[Place] = set()
        far = 0.0
        for off, number, to in apart:
            if number not in used and to not in filled:
                used.add(number)
                filled.add(to)
                far += off
        return far if used else None

    def _how_it_differs(self, box: Box, meant: np.ndarray, state: bytes) -> float:
        """How many squares of the place look otherwise than the picture of it does."""
        return float((self.pictures[state][box[0]:box[0] + box[2], box[1]:box[1] + box[3]] != meant).sum())

    # -- which state to go on from ---------------------------------------------------------------------------------------------------

    def nearest(self, states: Collection[bytes]) -> set[bytes]:
        """Those of the states that are the least far from what the reading whose turn it is says; none where there is no such reading, or
        where it is the turn of going by none."""
        self.going_by = None
        turns = []
        for order, (reading, what) in enumerate(self._all()):
            values = {state: value for state in states if state in self.stood and (value := self._how_far(reading, what, state)) is not None}
            if values and len(set(self._known_of(reading, what))) > 1:
                # One of eleven alike says a good deal less than one there is only one of, and a small picture less than one as large as the place.
                many = 1 if reading[0] == "all" else reading[3] ** 2 if reading[0] == "look" else len(what[1])
                turns.append((self.spent[reading] * many * (PROVEN if self.ended_by[reading[0]] else 1.0), -self.ended_by[reading[0]], order, reading, values))
        if not turns or sum(self.spent.values()) * (PROVEN if any(self.ended_by.values()) else 1.0) > self.by_none:
            return set()
        *_rest, self.going_by, values = min(turns, key=lambda one: one[:3])
        least = min(values.values())
        return {state for state, value in values.items() if value == least}

    def cost(self, acts: int) -> None:
        """What going on from there took."""
        if self.going_by is None:
            self.by_none += acts
        else:
            self.spent[self.going_by] += acts
