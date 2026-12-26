"""How something that goes about by itself goes, where it has to do with her: after her, straight or by the shortest way round what is
between, away from her, or as she goes, at every act
or at every second or third, or only where she is far enough off, near enough or in line with it, or does one thing that takes her nowhere.

Each way it might go is a small rule that says where it will be after her next act. All of them are held against every step it is
seen to take, and one is believed once it has foretold a few and hardly ever been wrong. What is believed is part of the world
she plans in, so she can keep clear of what hunts her and lead what follows her.

Nothing here knows a game.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from itertools import product
from math import lcm
from typing import Any, NamedTuple

__all__ = ["BEATS", "Free", "HowAnotherGoes", "InTime", "WayOfGoing", "When"]

Place = tuple[int, int]
#: How many steps a rule has to have foretold, and how large a share of them it may have got wrong, to be believed.
FORETOLD = 3
WRONG = 0.1
#: So large a share of the acts it may stand still at and still be said to go all the time.
NOW_AND_THEN = 0.3
#: At every how manieth act it may go, and after how many acts all of those come round together.
EVERY = (1, 2, 3)
BEATS = lcm(*EVERY)
#: The most places a way round is looked for through. A picture has an edge; ground that has none is not gone over without end.
MOST_PLACES = 10_000


#: The turns in which the four sides are looked at by what takes the first of several ways that are as short.
SIDES = {"up": (-1, 0), "down": (1, 0), "left": (0, -1), "right": (0, 1)}
IN_TURN = (("up", "down", "left", "right"), ("left", "right", "up", "down"), ("up", "right", "down", "left"), ("right", "down", "left", "up"), ("down", "up", "right", "left"),
           ("up", "left", "down", "right"))


@dataclass
class Free:
    """Where a thing may come to be, and how many of its steps every such place is from another."""

    lets: Callable[[Place], bool]
    #: What has been worked out, by the place and the step.
    known: dict[tuple[Place, int], dict[Place, int]] = field(default_factory=dict)

    def __call__(self, to: Place) -> bool:
        return self.lets(to)

    def off(self, place: Place, far: int) -> dict[Place, int]:
        """How many steps each place it may come to is from that one."""
        if (place, far) not in self.known:
            off, ahead = {place: 0}, [place]
            for here in ahead:
                if len(off) >= MOST_PLACES:
                    break
                for down, across in SIDES.values():
                    if (to := (here[0] + down * far, here[1] + across * far)) not in off and self.lets(to):
                        off[to] = off[here] + 1
                        ahead.append(to)
            self.known[place, far] = off
        return self.known[place, far]


class WayOfGoing(NamedTuple):
    """One rule: to her, round what is between, from her or with her. ``first`` is the line it goes along first, ``else_other`` whether it goes along the
    other where it is stopped, ``by_then`` whether it looks to where she is after her act, or goes only as she did, and ``turned`` how
    her step is turned."""

    how: str
    first: str = ""
    else_other: bool = False
    by_then: bool = True
    turned: Place = (1, 1)

    def goes(self, its: Place, was: Place, now: Place, sent: Place, far: int, free: Callable[[Place], bool]) -> Place:
        """Where it is after an act that sent her by ``sent`` and took her from ``was`` to ``now``. ``far`` is as far as it goes in one
        step."""
        if self.how == "round":
            hers = now if self.by_then else was
            off = (free if isinstance(free, Free) else Free(free)).off(hers, far)
            beside = [(its[0] + down * far, its[1] + across * far) for down, across in self._sides(hers[0] - its[0], hers[1] - its[1])]
            nearer = [to for to in beside if to in off]
            return min(nearer, key=lambda to: off[to]) if nearer and its != hers else its
        if self.how == "with":
            by = (now[0] - was[0], now[1] - was[1]) if self.by_then else sent
            steps = [(by[0] * self.turned[0], by[1] * self.turned[1])]
        else:
            hers, sign = now if self.by_then else was, 1 if self.how == "to" else -1
            down, across = hers[0] - its[0], hers[1] - its[1]
            steps = [(sign * far * ((down > 0) - (down < 0)), 0), (0, sign * far * ((across > 0) - (across < 0)))]
            if self.first == "across" or (self.first == "longer" and abs(across) > abs(down)) or (self.first == "longer, else across" and abs(across) >= abs(down)):
                steps.reverse()
            if (0, 0) in steps:
                steps.remove((0, 0))
            steps = steps[:None if self.else_other else 1]
        for step in steps:
            if step != (0, 0) and free(to := (its[0] + step[0], its[1] + step[1])):
                return to
        return its

    def _sides(self, down: int, across: int) -> list[Place]:
        """The four sides in the turn in which it looks at them, with her so far down and across from it."""
        if self.first:
            return [SIDES[side] for side in self.first.split()]
        along = [(1 if down > 0 else -1, 0), (0, 1 if across > 0 else -1)]
        if abs(across) > abs(down):
            along.reverse()
        return [*along, *((-one, -two) for one, two in along[::-1])]


WAYS_OF_GOING = (
    *(WayOfGoing(how, first, other, then) for how, first, other, then in product(
        ("to", "from"), ("longer", "longer, else across", "down", "across"), (True, False), (True, False))),
    *(WayOfGoing("round", first, by_then=then) for first, then in product(("", *map(" ".join, IN_TURN)), (True, False))),
    *(WayOfGoing("with", by_then=then, turned=turned) for then, turned in product((True, False), product((1, -1), (1, -1)))),
)


class When(NamedTuple):
    """Where she has to be for it to go at all: more than so many of its steps off, no more than so many, or in line with it and nothing
    between. ``key`` is what she has to do, where that is something that takes her nowhere."""

    where: str = ""
    steps: int = 0
    key: str = ""

    def holds(self, its: Place, hers: Place, far: int, free: Callable[[Place], bool], key: str) -> bool:
        if self.key and key != self.key:
            return False
        down, across = hers[0] - its[0], hers[1] - its[1]
        if self.where == "in line":
            if down and across:
                return False
            step = far * ((down > 0) - (down < 0)), far * ((across > 0) - (across < 0))
            return all(free((its[0] + step[0] * number, its[1] + step[1] * number)) for number in range(1, (abs(down) + abs(across)) // far))
        off = abs(down) + abs(across)
        return off > self.steps * far if self.where == "far" else off <= self.steps * far if self.where == "near" else True


ALWAYS = When()


class InTime(NamedTuple):
    """One rule, and at which acts of a stage it is followed: every so manieth, from which on, and where she has to be then. It stands
    still at the others."""

    rule: WayOfGoing
    every: int = 1
    first: int = 0
    when: When = ALWAYS

    def goes(self, its: Place, was: Place, now: Place, sent: Place, far: int, free: Callable[[Place], bool], beat: int, key: str = "") -> Place:
        """The same, ``beat`` acts into the stage."""
        if beat % self.every != self.first or (self.when != ALWAYS and not self.when.holds(its, now, far, free, key)):
            return its
        return self.rule.goes(its, was, now, sent, far, free)


#: As many of its steps off as is looked at.
STEPS_OFF = range(1, 7)
WHEN = (When("in line"), *(When(where, steps) for where in ("far", "near") for steps in STEPS_OFF))
IN_TIME = tuple((every, first) for every in EVERY for first in range(every))


@dataclass
class HowAnotherGoes:
    """What has been seen of one kind of thing, and which rules have foretold it."""

    far: int = 0
    right: Counter[Any] = field(default_factory=Counter)
    seen: int = 0
    #: The keys that take her nowhere at which it has gone, how often it has gone at all, and how often each rule has foretold that it would.
    keys: set[str] = field(default_factory=set)
    went: int = 0
    #: How far off she has been, each time she did what takes her nowhere.
    asked: set[tuple[str, Place]] = field(default_factory=set)
    went_so: Counter[Any] = field(default_factory=Counter)
    #: How often it went on as it was going, or back where that was stopped, and the step each one last took, by where it is.
    to_and_fro: int = 0
    came: dict[Place, Place] = field(default_factory=dict)
    #: The rule that has foretold most, where it is to be believed.
    way: InTime | None = None

    def saw(self, its: Place, went_to: Place, was: Place, now: Place, sent: Place, free: Callable[[Place], bool], beat: int = 0, key: str = "") -> None:
        """One act: where it was and is, where she was and is, where the key sends her, how many acts of the stage came before, and the key."""
        far = max(abs(went_to[0] - its[0]), abs(went_to[1] - its[1]))
        if far > self.far:
            # It goes further than was thought, so nothing was foretold rightly before.
            self.far, self.seen, self.to_and_fro = far, 0, 0
            self.right.clear()
            self.went, self.went_so = 0, Counter()
        if not self.far:
            return
        free = free if isinstance(free, Free) else Free(free)
        self.seen += 1
        self.went += went_to != its
        if sent == (0, 0) and key:
            self.asked.add((key, (its[0] - now[0], its[1] - now[1])))
        if went_to != its and sent == (0, 0) and key:
            self.keys.add(key)
        whens = [when for when in (*WHEN, *(When(at.where, at.steps, one) for one in sorted(self.keys) for at in (ALWAYS, *WHEN)))]
        held = {when: when.holds(its, now, self.far, free, key) for when in whens}
        self.to_and_fro += self._goes_on(its, went_to, free)
        for rule in WAYS_OF_GOING:
            goes = rule.goes(its, was, now, sent, self.far, free) == went_to
            for every, first in IN_TIME:
                self.right[rule, every, first] += goes if beat % every == first else went_to == its
            for when, holds in held.items():
                self.right[rule, when] += goes if holds else went_to == its
                self.went_so[rule, when] += goes and holds and went_to != its
        self.way = self._believed()

    @property
    def goes_all_the_time(self) -> bool:
        """Whether it goes at nearly every act: when it goes is no question then."""
        return self.seen >= FORETOLD and self.seen - self.went <= NOW_AND_THEN * self.seen

    def _goes_on(self, its: Place, went_to: Place, free: Callable[[Place], bool]) -> bool:
        """Whether it went on as it last did, or back where it could not. The first step seen of one tells nothing against that."""
        last = self.came.pop(its, None)
        self.came[went_to] = by = went_to[0] - its[0], went_to[1] - its[1]
        if last is None or last == (0, 0):
            return True
        ahead = its[0] + last[0], its[1] + last[1]
        return by == last if free(ahead) else by in ((-last[0], -last[1]), (0, 0))

    def _believed(self) -> InTime | None:
        """The rule that has foretold most. One that has to do with her has to do better than that it only goes to and fro. One that goes by
        where she is comes before one that goes by the count of the acts where it has foretold more, and before one that always goes where
        it has done so by as much as makes a rule believed."""
        where = self._believed_of_where_she_is()
        for every in EVERY:
            if self.seen < FORETOLD * every:
                break
            best = max(((rule, every, first) for rule in WAYS_OF_GOING for first in range(every)), key=lambda one: self.right[one])
            if self.right[best] >= (1 - WRONG) * self.seen and self.right[best] > self.to_and_fro:
                better = 0 if where is None else self.right[where.rule, where.when] - self.right[best]
                return where if better >= (FORETOLD if every == 1 else 1) else InTime(*best)
        return where

    def _believed_of_where_she_is(self) -> InTime | None:
        """The rule that goes by where she is, or by what she does, and has foretold every so often when it goes and when it does not. The
        plainest of those that have foretold most."""
        if self.went < FORETOLD or self.seen - self.went < FORETOLD:
            return None
        told = [one for one, right in self.right.items() if isinstance(one[1], When) and right >= (1 - WRONG) * self.seen and right > self.to_and_fro
                and self.went_so[one] >= FORETOLD]
        if not told:
            return None
        rule, when = max(told, key=lambda one: (self.right[one], -bool(one[1].where), -one[1].steps))
        return InTime(rule, when=when)
