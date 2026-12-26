"""Pieces that go to a press from some places and not from others: by their own way of going, and not by how near the press is.

A piece may go two squares one way and one the other, or straight on as far as nothing is in its way, and stay where it is at any other
press. Each press tells one step it goes or one it does not. What it goes one way it is taken to go the other ways as well, turned and
mirrored, until a press says otherwise. Then the way to any place is thought through square by square (Moore, 1959).

Nothing here knows a game.
"""
from __future__ import annotations

from collections import Counter, deque
from collections.abc import Iterable
from dataclasses import dataclass, field
from math import gcd, hypot

import numpy as np

from core.agency.the_rules_of_a_waiting_world import Place, Shape

__all__ = ["Leaping"]

Thing = tuple[Shape, Place]


def _as_it_may_be_turned(step: Place) -> set[Place]:
    down, across = step
    return {(one * sign, two * other) for one, two in ((down, across), (across, down)) for sign in (1, -1) for other in (1, -1)}


@dataclass
class Leaping:
    """What she knows of how the pieces of one world go to a press. Steps are counted in the piece's own size."""

    goes: dict[Shape, Counter[Place]] = field(default_factory=dict)
    stays: dict[Shape, set[Place]] = field(default_factory=dict)
    #: The steps that were not taken where something lay, or lay in between: that may have been why.
    kept: dict[Shape, set[tuple[Place, Place]]] = field(default_factory=dict)
    #: Whether one has gone that was not pressed on just before, and what was pressed on last.
    goes_untaken: bool = False
    taken: Thing | None = None
    #: What one came onto as a stage ended, and what one has come onto on this one without its ending.
    ended_on: Counter[Shape] = field(default_factory=Counter)
    been_on: set[Thing] = field(default_factory=set)

    def begin(self) -> None:
        self.taken = None
        self.been_on.clear()

    @staticmethod
    def _step(thing: Thing, to: Place) -> Place:
        kind, at = thing
        return (to[0] - at[0]) // kind.tall, (to[1] - at[1]) // kind.wide

    @staticmethod
    def _lies_at(things: Iterable[Thing], place: Place) -> Thing | None:
        return next(((kind, at) for kind, at in things if 0 <= place[0] - at[0] < kind.tall and 0 <= place[1] - at[1] < kind.wide), None)

    def pressed(self, at: Place, before: list[Thing], after: list[Thing], ground: np.ndarray, ended: bool = False) -> None:
        """A press, with what stood there before and after it. ``ground`` is where there was nothing before it."""
        on = self._lies_at(before, at)
        if ended:
            if on is not None:
                self.ended_on[on[0]] += 1
            return
        gone = [thing for thing in before if thing not in after]
        came = [(kind, to) for kind, to in after if (kind, to) not in before and any(kind == one for one, _at in gone)]
        if len(gone) in (1, 2) and len(came) == 1 and (kind := came[0][0]) and self._lies_at(came, at) is not None:
            thing = next(one for one in gone if one[0] == kind)
            step = self._step(thing, at)
            if (thing[1][0] + step[0] * kind.tall, thing[1][1] + step[1] * kind.wide) == came[0][1]:
                self.goes.setdefault(kind, Counter())[step] += 1
                self.stays.setdefault(kind, set()).discard(step)
                self.goes_untaken |= self.taken is None or self.taken != thing
                if on is not None:
                    self.been_on.add(on)
                self.taken = None
                return
        if not gone:
            for thing in before:
                step = self._step(thing, at)
                if step != (0, 0) and (self.goes_untaken or not self.goes or self.taken == thing) and thing[0] not in (on or ())[:1]:
                    if ground[at] and self._is_free(thing, step, ground):
                        self.stays.setdefault(thing[0], set()).add(step)
                    else:
                        self.kept.setdefault(thing[0], set()).add((thing[1], step))
        self.taken = on

    @staticmethod
    def _is_free(thing: Thing, step: Place, ground: np.ndarray) -> bool:
        """Whether nothing lies between it and where the step takes it, if the step is a straight one."""
        (kind, at), many = thing, gcd(*step)
        for one in range(1, many + 1):
            top, left = at[0] + step[0] // many * one * kind.tall, at[1] + step[1] // many * one * kind.wide
            if top < 0 or left < 0 or top + kind.tall > ground.shape[0] or left + kind.wide > ground.shape[1]:
                return False
            if not ground[top:top + kind.tall, left:left + kind.wide].all():
                return False
        return True

    def leaps(self, kind: Shape) -> bool:
        """Whether it goes by a way of its own: it has stayed at a press nearer than one it went to."""
        goes, stays = self.goes.get(kind), self.stays.get(kind)
        return bool(goes and stays) and min(hypot(*step) for step in stays or ()) < max(hypot(*step) for step in goes or ())

    def _steps(self, kind: Shape, far: int) -> list[Place]:
        """Every step it is known or taken to go, the known ones first."""
        known, stays = self.goes.get(kind, Counter()), self.stays.get(kind, set())
        supposed = {turned for step in known for turned in _as_it_may_be_turned(step)}
        lines: dict[Place, set[int]] = {}
        for step in known:
            many = gcd(*step)
            down, across = sorted((abs(step[0]) // many, abs(step[1]) // many))
            lines.setdefault((down, across), set()).add(many)
        for one, times in lines.items():
            if len(times) > 1:
                supposed |= {(down * many, across * many) for down, across in _as_it_may_be_turned(one) for many in range(1, far + 1)}
        return [*known, *sorted(supposed - known.keys() - stays, key=lambda step: (hypot(*step), step))]

    def next(self, things: list[Thing], ground: np.ndarray) -> tuple[list[Place], str] | None:
        """Where to press, one after the other, to bring a piece that goes so onto something it has not been on."""
        for piece in things:
            if not self.leaps(piece[0]):
                continue
            kind, at = piece
            steps = self._steps(kind, max(ground.shape) // min(kind.tall, kind.wide))
            wanted = {self._step(piece, (one[0] + (other.tall - 1) // 2, one[1] + (other.wide - 1) // 2)): (other, one)
                      for other, one in things if (other, one) != piece and (other, one) not in self.been_on and other != kind}
            came: dict[Place, Place | None] = {(0, 0): None}
            ahead, ends = deque([(0, 0)]), []
            while ahead:
                now = ahead.popleft()
                here = at[0] + now[0] * kind.tall, at[1] + now[1] * kind.wide
                for step in steps:
                    to = now[0] + step[0], now[1] + step[1]
                    if to in came or (here, step) in self.kept.get(kind, ()):
                        continue
                    if to in wanted:
                        came[to] = now
                        ends.append(to)
                    elif self._is_free((kind, here), step, ground):
                        came[to] = now
                        ahead.append(to)
            if ends:
                end = max(ends, key=lambda to: self.ended_on[wanted[to][0]])
                way: list[Place] = []
                now = end
                while (before := came[now]) is not None:
                    way.append((at[0] + now[0] * kind.tall + (kind.tall - 1) // 2, at[1] + now[1] * kind.wide + (kind.wide - 1) // 2))
                    now = before
                first = [] if self.goes_untaken else [(at[0] + (kind.tall - 1) // 2, at[1] + (kind.wide - 1) // 2)]
                return [*first, way[-1]], f"by the steps it goes, {len(way)} from what it has not been on"
        return None
