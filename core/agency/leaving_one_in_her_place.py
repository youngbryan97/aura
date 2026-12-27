"""Having one stand for her where something goes only as long as somebody is there (core/agency/one_in_her_place.py says how that is learned).

She goes to the plate by the shortest way, presses the key that leaves one, and goes to the gate while the other is on its way.

Nothing here knows a game.
"""
from __future__ import annotations

from core.agency.going_on_with_enough import GoesOnWithEnough
from core.agency.how_a_waiting_world_goes import Standing
from core.agency.the_rules_of_a_waiting_world import Place
from core.agency.what_an_act_swings import OFF, ONTO
from core.agency.what_is_there import Act

__all__ = ["LeavesOneInHerPlace"]

#: So often she tries to have one stand in the same place.
SEVERAL = 2


class LeavesOneInHerPlace(GoesOnWithEnough):
    """One such world, played with one left where she cannot stay."""

    def _held_open(self) -> set[Place]:
        """Where something is otherwise only as long as she stands there."""
        brings = self.swings.brings
        return {at for how, at in brings if how == ONTO and brings[how, at] and brings.get((OFF, at))}

    def _leave_one_there(self) -> Act | None:
        """Where something goes only as long as she stands in a place, one left there for her. Where the one that is left would be long on its
        way, or others stand about for nothing, she begins the stage again first and goes straight there."""
        there = self.in_her_place
        if self.body is None or self.held is not None or (key := there.key) is None or key not in self.keys:
            return None
        held = self._held_open()
        if (act := self._go_where_it_is_open(held)) is not None:
            return act
        wanted = {at for at in held - there.stand.keys() - there.due.keys() if there.tried[at] < SEVERAL}
        if not wanted:
            return self._go_near_while_it_comes(held) if not held.isdisjoint(there.due) else None
        why = "one left in her place, where something goes only while she is there"
        world, now, _numbers = self._world()

        def is_there(_was: Standing, then: Standing, _key: str, _sure: bool) -> bool:
            return then.at in wanted

        way = [] if self.at in wanted else world.way_there(now, self._keys_that_go(), is_there)
        if way is None:
            return None
        if self.first is not None and held.isdisjoint(there.stand.keys() | there.due.keys()) and there.since:
            anew = [] if self.first in wanted else world.way_there(now._replace(at=self.first), self._keys_that_go(), is_there)
            if anew is not None and (there.stand or not there.leaves_another() or len(way) + there.since > 1 + 2 * len(anew)):
                self.why = why
                return Act("restart")
        if way:
            return self._take(way, why)
        there.tried[self.at] += 1
        self.why = why
        return Act(key)

    def _go_where_it_is_open(self, held: set[Place]) -> Act | None:
        """Into what is open now that one stands there for her, and on to where she has not been."""
        for at in [one for one in self.in_her_place.stand if one in held - self.in_her_place.used]:
            free = {place for number in self.swings.brings[ONTO, at] for place in self.swings.pieces[number] if self.picture[place] == self.ground}
            if not free or any(not free.isdisjoint(self.hers.squares(one)) for one in self.in_her_place.been):
                self.in_her_place.used.add(at)
                if not free.isdisjoint(self.hers.squares(self.at)) and (act := self._go_everywhere()) is not None:
                    return act
                continue
            world, now, _numbers = self._world()
            way = world.way_there(now, self._keys_that_go(), lambda _was, then, _key, _sure, free=free: not free.isdisjoint(self.hers.squares(then.at)))
            if (act := self._take(way, "what is open now that one stands there for her")) is not None:
                return act
        return None

    def _go_near_while_it_comes(self, held: set[Place]) -> Act | None:
        """As near as she can come to what will go once the one that is on its way has come there."""
        # The last that was left is there for what she could not do before. Those before it only go their way again.
        at = [one for one in self.in_her_place.due if one in held][-1]
        gates = frozenset(place for number in self.swings.brings[ONTO, at] for place in self.swings.pieces[number])
        world, now, _numbers = self._world()
        keys, near = self._keys_that_go(), {now.at: _how_far(now.at, gates)}

        def all_there_is(_was: Standing, then: Standing, _key: str, _sure: bool) -> bool:
            near.setdefault(then.at, _how_far(then.at, gates))
            return False

        # It may be there for a moment and go away again before it stays, as she did: until then she does not go in.
        world.way(now, keys, all_there_is, stays=bool(now.things), past=gates)
        best = min(near, key=near.__getitem__)
        self.why = "one is on its way to stand there for her"
        if near[best] < near[now.at]:
            return self._take(world.way(now, keys, lambda _was, then, _key, _sure: then.at == best, stays=bool(now.things), past=gates), self.why)
        # As near as she can be: a step aside and back again, as the one that is left goes on with each step of hers.
        goes = [(then[0].at == now.at, not then[1], turn, key) for turn, key in enumerate(keys) if (then := world.after(now, key))
                and (step := self.rules.step(key)) and self.hers.squares((now.at[0] + step[0], now.at[1] + step[1])).keys().isdisjoint(gates)]
        return Act(min(goes)[3]) if goes else None


def _how_far(at: Place, places: frozenset[Place]) -> int:
    return min(abs(at[0] - down) + abs(at[1] - across) for down, across in places)
