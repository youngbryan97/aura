"""What bears her along at every act whatever key she presses: she falls, or drifts, until something is in the way.

It is looked for where a key has taken her to differing places. Each way she might be borne is a small rule: which way and how far,
once an act or until something stops her, whether a key the other way takes her only from a footing, and whether such an act is
borne back at once. All are held against what her keys have done, and one is believed where it foretells nearly all of it and
more than the keys alone do.

Nothing here knows a game.
"""
from __future__ import annotations

from collections import Counter, deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace
from itertools import product
from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    from core.agency.how_a_waiting_world_goes import Floor

__all__ = ["Bearing", "WhatBearsHer"]

Place = tuple[int, int]
#: How many of her last acts are looked at, how many a rule has to have foretold, and the share of them it may have got wrong.
LAST = 40
FORETOLD = 6
WRONG = 0.1


def _on(at: Place, step: Place, times: int = 1) -> Place:
    return at[0] + times * step[0], at[1] + times * step[1]


class Bearing(NamedTuple):
    """One rule: the step that bears her, whether she is borne ``on`` until something stops her, whether a key the other way needs a
    ``footing``, and whether an act that has taken her the other way ``holds`` until the next."""

    by: Place
    on: bool = False
    footing: bool = True
    holds: bool = True

    def against(self, step: Place) -> int:
        """How many steps of its own length a key takes her the other way; none, where it goes no such way."""
        along = step[0] * self.by[0] + step[1] * self.by[1]
        far = self.by[0] ** 2 + self.by[1] ** 2
        return -along // far if along < 0 and not along % far else 0

    def sent(self, at: Place, step: Place, free: Callable[[Place], bool]) -> Place:
        """Where the key itself takes her."""
        many = self.against(step)
        if not many:
            return to if step != (0, 0) and free(to := _on(at, step)) else at
        if self.footing and free(_on(at, self.by)):
            return at
        for _ in range(many):
            if not free(to := _on(at, self.by, -1)):
                break
            at = to
        return at

    def borne(self, was: Place, at: Place, step: Place, free: Callable[[Place], bool]) -> Place:
        """Where she is borne to from where the key has taken her."""
        if self.holds and at != was and self.against(step):
            return at
        while free(to := _on(at, self.by)):
            at = to
            if not self.on:
                break
        return at

    def goes(self, at: Place, step: Place, free: Callable[[Place], bool]) -> Place:
        return self.borne(at, self.sent(at, step, free), step, free)

    def steps(self, went: Iterable[Place]) -> list[Place]:
        """What the key's own step could be, for where it has taken her: what is left of it without what bears her."""
        far = self.by[0] ** 2 + self.by[1] ** 2
        found: Counter[Place] = Counter()
        for step in went:
            along = (step[0] * self.by[0] + step[1] * self.by[1]) / far
            aside = step[0] - along * self.by[0], step[1] - along * self.by[1]
            if along < 0 and aside == (0, 0):
                found[step] += 1
            elif aside != (0, 0):
                found[int(aside[0]), int(aside[1])] += 1
        # A key that goes the other way is known by the farthest it has gone.
        ways = sorted(found, key=lambda step: (-self.against(step), -found[step]))
        return ways[:2] or [(0, 0)]


@dataclass
class _Act:
    was: Place
    key: str
    now: Place
    floor: Floor


@dataclass
class WhatBearsHer:
    """What her keys have done, and the rule that foretells it."""

    acts: deque[_Act] = field(default_factory=lambda: deque(maxlen=LAST))
    way: Bearing | None = None
    keys: dict[str, Place] = field(default_factory=dict)

    def saw(self, was: Place, key: str, now: Place, floor: Floor) -> bool:
        """One act of a key, with the floor as it was. Whether another rule is believed now than was."""
        self.acts.append(_Act(was, key, now, floor))
        went: dict[str, Counter[Place]] = {}
        for act in self.acts:
            went.setdefault(act.key, Counter())[act.now[0] - act.was[0], act.now[1] - act.was[1]] += 1
        before = self.way
        if not any(len(steps.keys() - {(0, 0)}) > 1 for steps in went.values()):
            self.way = None
            return before is not None
        if self.way is not None and self._right(self.way, self.keys) >= (1 - WRONG) * len(self.acts):
            return False
        self.way, self.keys = self._fitted(went)
        return self.way != before

    def _fitted(self, went: dict[str, Counter[Place]]) -> tuple[Bearing | None, dict[str, Place]]:
        for act in self.acts:
            # What keeps her out may be known by now, that was not then.
            act.floor = replace(act.floor, _met={}, _answers=None)
        plain = sum(self._as_the_key_alone(act, went[act.key]) for act in self.acts)
        found: list[tuple[int, Bearing, dict[str, Place]]] = []
        for by in self._ways(went):
            for on, footing, holds in product((False, True), repeat=3):
                rule, keys, right = Bearing(by, on, footing, holds), {}, 0
                for key, steps in went.items():
                    hers = [act for act in self.acts if act.key == key]
                    many, keys[key] = max(((sum(rule.goes(act.was, step, self._free(act)) == act.now for act in hers), step) for step in rule.steps(steps)),
                                          key=lambda one: one[0])
                    right += many
                found.append((right, rule, keys))
        if not found:
            return None, {}
        right, rule, keys = max(found, key=lambda one: one[0])
        if right < FORETOLD or right <= plain or right < (1 - WRONG) * len(self.acts):
            return None, {}
        return rule, keys

    @staticmethod
    def _free(act: _Act) -> Callable[[Place], bool]:
        return lambda at: act.floor.opens(at) is not False

    def _as_the_key_alone(self, act: _Act, went: Counter[Place]) -> bool:
        step = next((step for step, _many in went.most_common() if step != (0, 0)), (0, 0))
        to = _on(act.was, step)
        return act.now == (to if self._free(act)(to) else act.was)

    def _right(self, rule: Bearing, keys: dict[str, Place]) -> int:
        return sum(rule.goes(act.was, keys.get(act.key, (0, 0)), self._free(act)) == act.now for act in self.acts)

    def _ways(self, went: dict[str, Counter[Place]]) -> set[Place]:
        """The steps that could be what bears her: what one act of a key went farther than another, straight, and no farther than she
        is long or the shortest she has gone."""
        steps = [step for one in went.values() for step in one if step != (0, 0)]
        shape = self.acts[-1].floor.shape
        ways: set[Place] = set()
        for one in went.values():
            for first, other in product(one, repeat=2):
                by = other[0] - first[0], other[1] - first[1]
                if by != (0, 0) and 0 in by:
                    ways |= {by, (shape.tall * ((by[0] > 0) - (by[0] < 0)), shape.wide * ((by[1] > 0) - (by[1] < 0)))}
        most = min(max(abs(down), abs(across)) for down, across in steps)
        return {by for by in ways if max(abs(by[0]), abs(by[1])) <= most}
