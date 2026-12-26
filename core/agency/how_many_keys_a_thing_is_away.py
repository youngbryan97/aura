"""How many keys, at the least, there are still to press before a thing she takes along or pushes stands where it is wanted.

Where it stands and which side of it she is on are all that matters to that: from the same side it goes on a step a key, and to get to
another side she has to walk round it. So the keys are counted back from where it is wanted over those two alone (Dijkstra, 1959), which
are few, instead of over everything that can be the case in the stage. A way that is looked for by the count goes nearly straight to
its end, and where there is no count there is no way.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterable
from heapq import heappop, heappush
from math import inf

from core.agency.how_a_waiting_world_goes import World
from core.agency.the_rules_of_a_waiting_world import Place, Standing

Side = tuple[Place, Place]


class KeysAway:
    """The count for one thing and the places it is wanted at: ``rooms`` are from which row to which, and from which column."""

    def __init__(self, world: World, now: Standing, keys: Iterable[str], rooms: list[tuple[int, int, int, int]]) -> None:
        self.kind, self.rooms = world.kinds[0], rooms
        self.steps = list({step for key in keys if (step := world.rules.step(key))})
        self.clings = world.rules.clings[self.kind] > 0
        self.carried, self.pushed = self.kind in world.rules.carried or self.clings, self.kind in world.rules.pushed
        self.hers = world._goes_about(now.at, self.steps)
        self.start, self.world, self.floor = now.things[0], world, world._floor_of(self.kind)
        self.from_there: dict[Place, dict[Place, float]] = {}
        self.away = self._counted_back()

    @classmethod
    def of(cls, world: World, now: Standing, keys: Iterable[str], rooms: list[tuple[int, int, int, int]]) -> Callable[[Standing], float] | None:
        """The count, where the stage is one it can be made for: a thing of her size and steps as long as that, on ground that stays as
        it is and lets her come to rest where she means to."""
        kind, hers, rules = world.kinds[0], world.floor.shape, world.rules
        if (kind.tall, kind.wide) != (hers.tall, hers.wide) or rules.slides or rules.bears.way is not None or rules.filled or kind in rules.sent or world.into or world.opens_by \
                or (world.swings is not None and world.swings.pieces):
            return None
        steps = [step for key in keys if (step := rules.step(key))]
        if not steps or any(step not in ((hers.tall, 0), (-hers.tall, 0), (0, hers.wide), (0, -hers.wide)) for step in steps):
            return None
        return cls(world, now, keys, rooms).left

    def _wanted(self, at: Place) -> bool:
        return any(top <= at[0] <= bottom and left <= at[1] <= right for top, bottom, left, right in self.rooms)

    def _can(self, at: Place, side: Place) -> bool:
        """Whether it can stand there with her on that side of it."""
        return (at[0] + side[0], at[1] + side[1]) in self.hers and (at == self.start or self.floor.opens(at) is not False)

    def _counted_back(self) -> dict[Side, float]:
        tall, wide = self.floor.picture.shape
        sides = [(-down, -across) for down, across in self.steps]
        lets_go = 1.0 if self.carried and not self.clings else 0.0
        ahead: list[tuple[float, Side]] = []
        # It goes by whole steps from where it stands.
        over, on = self.start[0] % self.kind.tall, self.start[1] % self.kind.wide
        for top, bottom, left, right in self.rooms:
            for down in range(max(top, 0) + (over - max(top, 0)) % self.kind.tall, min(bottom, tall - 1) + 1, self.kind.tall):
                for across in range(max(left, 0) + (on - max(left, 0)) % self.kind.wide, min(right, wide - 1) + 1, self.kind.wide):
                    ahead += [(lets_go, ((down, across), side)) for side in sides if self._can((down, across), side)]
        ahead.sort()
        away: dict[Side, float] = {}
        while ahead:
            keys, (at, side) = heappop(ahead)
            if (at, side) in away:
                continue
            away[at, side] = keys
            for step in self.steps if self.carried else [(-side[0], -side[1])]:
                was = at[0] - step[0], at[1] - step[1]
                if (was, side) not in away and self._can(was, side):
                    heappush(ahead, (keys + 1, (was, side)))
            for other, walked in self._round(at, side, sides).items():
                if (at, other) not in away and self._can(at, other):
                    heappush(ahead, (keys + walked + 2 * lets_go, (at, other)))
        return away

    def _round(self, at: Place, side: Place, sides: list[Place]) -> dict[Place, int]:
        """The keys it takes her to walk from one side of it to each of the others."""
        wanted = {(at[0] + other[0], at[1] + other[1]): other for other in sides if other != side}
        start = at[0] + side[0], at[1] + side[1]
        found: dict[Place, int] = {}
        came, edge = {start: 0}, deque([start])
        while edge and len(found) < len(wanted):
            here = edge.popleft()
            for step in self.steps:
                to = here[0] + step[0], here[1] + step[1]
                if to == at or to in came or to not in self.hers:
                    continue
                came[to] = came[here] + 1
                edge.append(to)
                if to in wanted:
                    found[wanted[to]] = came[to]
        return found

    def _walked(self, at: Place) -> dict[Place, float]:
        """The keys left from everywhere she can stand while it lies there and she has no hold of it."""
        if at not in self.from_there:
            takes = 1.0 if self.carried and not self.clings else 0.0
            came: dict[Place, float] = {}
            ahead = [(keys + takes, (at[0] + side[0], at[1] + side[1])) for side in ((-down, -across) for down, across in self.steps)
                     if (keys := self.away.get((at, side))) is not None]
            ahead.sort()
            while ahead:
                keys, here = heappop(ahead)
                if here in came:
                    continue
                came[here] = keys
                for step in self.steps:
                    to = here[0] + step[0], here[1] + step[1]
                    if to != at and to not in came and to in self.hers:
                        heappush(ahead, (keys + 1, to))
            self.from_there[at] = came
        return self.from_there[at]

    def left(self, now: Standing) -> float:
        """How many keys are left from there, at the least; without end where it cannot be done."""
        at = now.things[0]
        if now.held is not None:
            return self.away.get((at, (now.at[0] - at[0], now.at[1] - at[1])), inf)
        return 0.0 if self._wanted(at) else self._walked(at).get(now.at, inf)
