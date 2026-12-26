"""Things that a press brings from one look to the next, each its own way round, and the presses that bring them to the looks she wants.

A press may turn the thing it is on one way and those beside it the other, or some by more than one turn. Each of them goes through the
same round of looks. What a press does to a thing is how many looks further it brings it, and that is taken to be the same about every
thing as long as nothing speaks against it. How often each has to be pressed is then one sum over the round's length for every thing, and
all the sums are solved together (elimination over the integers to a modulus; Howell, 1986).

What they are wanted to be nobody says. It is taken to be the look they all had as an earlier stage ended, or all of them alike.

Nothing here knows a game.
"""
from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from math import gcd

import numpy as np

from core.agency.the_rules_of_a_waiting_world import Place
from core.perception.a_picture_that_waits import whole_things

__all__ = ["GoingRound"]

#: The most ways of doing it that are compared for the one with the fewest presses.
MOST_COMPARED = 4096
#: The most things she works it out for.
MOST_THINGS = 100
#: The longest round of looks that is followed.
LONGEST = 12
#: By how much the middle of a thing may shift as it turns, in half squares.
AS_IT_TURNS = 2

Look = tuple[int, int, bytes]


def _things(picture: np.ndarray, ground: int) -> dict[Place, tuple[Look, Place]]:
    """Every thing by twice its middle, with its look and a square of it to press."""
    found: dict[Place, tuple[Look, Place]] = {}
    for squares in whole_things(picture, ground):
        top, left = min(down for down, _ in squares), min(across for _, across in squares)
        tall, wide = max(down for down, _ in squares) - top + 1, max(across for _, across in squares) - left + 1
        drawn: np.ndarray = np.full((tall, wide), -1, np.int16)
        for (down, across), colour in squares.items():
            drawn[down - top, across - left] = colour
        middle = top + (tall - 1) / 2, left + (wide - 1) / 2
        on = min(squares, key=lambda at: (abs(at[0] - middle[0]) + abs(at[1] - middle[1]), at))
        found[2 * top + tall - 1, 2 * left + wide - 1] = (tall, wide, drawn.tobytes()), on
    return found


def _turned(look: Look, times: int) -> Look:
    drawn = np.rot90(np.frombuffer(look[2], np.int16).reshape(look[:2]), -times)
    return drawn.shape[0], drawn.shape[1], np.ascontiguousarray(drawn).tobytes()


@dataclass
class GoingRound:
    """What presses bring round, in one world."""

    #: What each look goes on to at a press on the thing itself, or the other way round where that is how it is seen.
    onward: dict[Look, Look] = field(default_factory=dict)
    #: How many looks further a press on one thing brings the others, by thing, as far as this stage has shown, and by where they lie from it.
    brings: dict[Place, dict[Place, int]] = field(default_factory=dict)
    about: dict[Place, int] = field(default_factory=dict)
    #: Whether it is the same about every thing, and False once a press did what no such rule tells.
    alike: bool = True
    holds: bool = True
    #: How they all looked as a stage ended, and what they have all been on this one without its ending.
    ended_as: Look | None = None
    been_all: set[Look] = field(default_factory=set)
    going_for: Look | None = None
    #: What her next presses are taken to make of the picture.
    foreseen: list[dict[Place, Look]] = field(default_factory=list)

    def begin(self) -> None:
        self.brings.clear()
        self.been_all.clear()
        self.foreseen.clear()
        self.going_for = None

    def ended(self) -> None:
        self.ended_as = self.going_for or self.ended_as

    # -- what a press does -----------------------------------------------------------------------------------------------------------

    def pressed(self, at: Place, before: np.ndarray, after: np.ndarray, counts: np.ndarray, ground: int) -> bool:
        """What a press did to the things. Whether something else came of it than was foreseen."""
        if not self.holds:
            return False
        was, now = _things(np.where(counts, ground, before), ground), _things(np.where(counts, ground, after), ground)
        on = next((middle for middle, (look, _on) in was.items() if abs(2 * at[0] - middle[0]) <= look[0] and abs(2 * at[1] - middle[1]) <= look[1]), None)
        if on is None or len(was) > MOST_THINGS:
            return False
        became: dict[Place, tuple[Look, Look]] = {}
        for middle, (look, _on) in was.items():
            then = next((other for there, (other, _at) in now.items() if abs(there[0] - middle[0]) <= AS_IT_TURNS and abs(there[1] - middle[1]) <= AS_IT_TURNS
                         and sorted(other[:2]) == sorted(look[:2])), None)
            if then is None:
                # Something has gone from its place: that is no turning.
                self.holds = self.holds and bool(self.about)
                return False
            if then != look:
                became[middle] = look, then
        if on in became:
            look, then = became[on]
            if self._further(look, then) is None:
                self.onward[look] = then
        went = {middle: further for middle, (look, then) in became.items() if (further := self._further(look, then)) is not None}
        if len(went) < len(became):
            return False
        self.brings[on] = went
        there = {(middle[0] - on[0], middle[1] - on[1]): further for middle, further in went.items()}
        self.alike = self.alike and all(self.about.get(away, further) == further for away, further in there.items())
        self.about |= there
        foreseen = self.foreseen.pop(0) if self.foreseen else None
        otherwise = foreseen is not None and any(now[middle][0] != look for middle, look in foreseen.items() if middle in now)
        if otherwise:
            self.foreseen.clear()
        return otherwise

    def _round(self, look: Look) -> list[Look] | None:
        """The looks one comes to after the other from this one, if they come round to it again."""
        order, now = [look], look
        while len(order) <= LONGEST:
            then = self.onward.get(now) or self._as_the_others_turn(now)
            if then is None:
                return None
            if then == look:
                return order
            if then in order:
                return None
            order.append(then)
            now = then
        return None

    def _as_the_others_turn(self, look: Look) -> Look | None:
        """What it goes on to if each look seen so far has only been turned round, all of them the same way."""
        return next((_turned(look, times) for times in (1, 3, 2) if self.onward and all(_turned(one, times) == then for one, then in self.onward.items())), None)

    def _further(self, look: Look, then: Look) -> int | None:
        order = self._round(look)
        if order is None or then not in order:
            return None
        further = order.index(then)
        return further if 2 * further <= len(order) else further - len(order)

    # -- what to press --------------------------------------------------------------------------------------------------------------

    def next(self, picture: np.ndarray, ground: int, counts: np.ndarray) -> tuple[list[Place], str] | None:
        """Where to press, one after another, and why; None where nothing of the kind is known to serve."""
        if not self.holds or not self.about or not self.onward:
            return None
        there = _things(np.where(counts, ground, picture), ground)
        orders = {middle: self._round(look) for middle, (look, _on) in there.items()}
        first = max((order for order in orders.values() if order is not None and len(order) > 1), key=len, default=None)
        if first is None:
            return None
        mine = {middle: first.index(there[middle][0]) for middle in orders if there[middle][0] in first}
        if len(mine) < 2:
            return None
        brings = {middle: self.brings[middle] if middle in self.brings else {
            other: self.about[away] for other in mine if (away := (other[0] - middle[0], other[1] - middle[1])) in self.about} for middle in mine}
        if not self.alike:
            untried = next((middle for middle in mine if middle not in self.brings), None)
            if untried is not None:
                self.foreseen.clear()
                return [there[untried][1]], "what a press on this one brings round is not known"
        best: tuple[tuple[bool, int], Look, list[Place]] | None = None
        for look, wanted in self._wanted(mine, first):
            presses = self.fewest(mine, wanted, brings, len(first))
            if presses == []:
                self.been_all.add(look)
            if presses and look not in self.been_all and (best is None or (look != self.ended_as, len(presses)) < best[0]):
                best = (look != self.ended_as, len(presses)), look, presses
        if best is None:
            return None
        _rank, self.going_for, presses = best
        self.foreseen, lie = [], dict(mine)
        for one in presses:
            for other, further in brings[one].items():
                lie[other] = (lie[other] + further) % len(first)
            self.foreseen.append({middle: first[index] for middle, index in lie.items()})
        return [there[one][1] for one in presses], f"{len(mine)} things that go round to look alike"

    @staticmethod
    def _wanted(mine: Mapping[Place, int], order: list[Look]) -> Iterator[tuple[Look, dict[Place, int]]]:
        """What they may be wanted to be."""
        for index, look in enumerate(order):
            yield look, dict.fromkeys(mine, index)

    @staticmethod
    def fewest(mine: Mapping[Place, int], wanted: Mapping[Place, int], brings: Mapping[Place, Mapping[Place, int]], many: int) -> list[Place] | None:
        """The fewest presses that bring every thing to its look, or None. The order of presses does not matter."""
        things, pressed = sorted(wanted), sorted(brings)
        rows = [[brings[press].get(thing, 0) % many for press in pressed] + [(wanted[thing] - mine[thing]) % many] for thing in things]
        leading: list[int] = []
        for column in range(len(pressed)):
            here = len(leading)
            if here == len(rows):
                break
            for other in range(here + 1, len(rows)):
                # Euclid's way to the greatest common measure, on whole rows.
                while rows[other][column]:
                    times = rows[here][column] // rows[other][column]
                    rows[here], rows[other] = rows[other], [(one - times * two) % many for one, two in zip(rows[here], rows[other], strict=True)]
            if rows[here][column]:
                leading.append(column)
                if (rest := many // gcd(rows[here][column], many)) < many:
                    # So many times the row says something of the other columns alone.
                    alone = [rest * one % many for one in rows[here]]
                    if any(alone):
                        rows.append(alone)
        if any(row[-1] for row in rows[len(leading):] if not any(row[:-1])):
            return None
        best: list[int] | None = None
        looked = 0

        def fill(column: int, times: list[int], so_far: int) -> None:
            nonlocal best, looked
            if looked >= MOST_COMPARED or (best is not None and so_far >= sum(best)):
                return
            if column < 0:
                looked += 1
                best = list(times)
                return
            if column in leading:
                row = rows[leading.index(column)]
                rest = (row[-1] - sum(row[other] * times[other] for other in range(column + 1, len(pressed)))) % many
                fits = [one for one in range(many) if row[column] * one % many == rest]
            else:
                fits = list(range(many))
            looked += not fits
            for one in fits:
                times[column] = one
                fill(column - 1, times, so_far + one)
            times[column] = 0

        fill(len(pressed) - 1, [0] * len(pressed), 0)
        return None if best is None else [press for press, how_often in zip(pressed, best, strict=True) for _ in range(how_often)]
