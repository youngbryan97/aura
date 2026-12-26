"""Going on for as long as there is enough to go on with, and to what gives her more before it is too late.

Where a row of marks runs down as she acts, and something fills it again, that is worth most when little is left. So she leaves it where it lies, and steps
round it, for as long as she can do what she is about to do and still come to it afterwards. One drives past a filling station by the same rule.

Nothing here knows a game.
"""
from __future__ import annotations

from collections.abc import Callable, Hashable

from core.agency.how_a_waiting_world_goes import Standing
from core.agency.one_round_of_them_all import MOST_IN_A_ROUND, Round, the_shortest_round
from core.agency.the_rules_of_a_waiting_world import Shape
from core.agency.what_an_act_swings import ONTO
from core.agency.what_is_there import Act, Place
from core.agency.what_she_brings_about import BringsAbout

__all__ = ["GoesOnWithEnough"]

#: The looks by which a stage is ended as the one before it was: after them she needs no more to go on with.
LAST = frozenset({"_go_where_the_last_ended", "_do_there_what_ended_the_last"})
WHAT_FILLS_IT = "what gives her more to go on with"


class GoesOnWithEnough(BringsAbout):
    """One such world, played with an eye on how many acts are left."""

    def _in_time(self, act: Act, look: Callable[[], Act | None]) -> Act:
        """The act she has chosen, or where more acts belong to it than are left, the same sooner by a way that is less careful, if there is one:
        to run out on the careful one is no better."""
        left = self.running_down.left(self.picture, self.counts)
        if left is None or act.key == "restart" or 1 + len(self.plan) <= left:
            return act
        kept = list(self.plan), self.foreseen, self.why, self.sets_out_on
        self.in_haste = True
        try:
            self.plan.clear()
            sooner = look()
        finally:
            self.in_haste = False
        if sooner is not None and sooner.key != "restart" and 1 + len(self.plan) <= left:
            return sooner
        self.plan.clear()
        plan, self.foreseen, self.why, self.sets_out_on = kept
        self.plan.extend(plan)
        return act

    def _fill_up_first(self, act: Act, look: str) -> Act:
        """The act she has chosen, or the first of a way that goes by what fills the row, where she could not come to that any more once she
        has done what she has chosen. She turns off to it where it lies nearest to her way, of the places from which she has enough to come to
        it, and enough after it to end what she has begun."""
        left, full = self.running_down.left(self.picture, self.counts), self.running_down.would_be(self.picture, self.counts)
        if self.has_enough or act.key == "restart" or left is None or full is None or self.body is None:
            self.has_enough = False
            return act
        world, now, _numbers = self._world()
        goes = self.sets_out_on if self.sets_out_on and Act(self.sets_out_on[0][0]) == act and len(self.sets_out_on) == len(self.plan) + 1 else [(act.key, now)]
        # A way can have been found with other things in mind than those that can be moved now. She goes by them as they lie then.
        goes = [(key, then if len(then.things) == len(now.things) else now._replace(at=then.at, facing=then.facing, look=then.look)) for key, then in goes]
        # Where she cannot come to what she goes for with what is left, and nothing is known to fill it, what she has never been on may.
        spots = self._where_it_is_filled() or (self._where_nothing_is_known_of() if len(goes) > left else set())
        if not spots:
            return act
        if (look in LAST and len(goes) <= left) or any(not spots.isdisjoint(self._hers_then(then)) for _key, then in goes):
            return act
        keys = self._keys_that_go()

        def to_it(start: Standing) -> list[tuple[str, Standing]] | None:
            return world.way_there(start, keys, lambda was, to, _key, _sure: to.at != was.at and not spots.isdisjoint(self._hers_then(to)))

        stands = [now, *(then for _key, then in goes)]
        if len(goes) < left and (after := to_it(stands[-1])) is not None and len(goes) + len(after) <= left:
            return act
        turns = [(done, way) for done, then in enumerate(stands[:min(left, len(goes))]) if (way := to_it(then)) is not None and done + len(way) <= left]
        if not turns:
            return act
        enough = [(done, way) for done, way in turns if len(way) + len(goes) - done <= full]
        done, way = min(enough, key=lambda one: (len(one[1]), -one[0])) if enough else turns[-1]
        if done + len(way) >= left + 1 or full - len(way) <= left - done:
            return act
        return self._instead([*goes[:done], *way], act)

    def _instead(self, way: list[tuple[str, Standing]], act: Act) -> Act:
        """The first act of another way, where it can be taken, and else the act as it was."""
        plan, foreseen, why = list(self.plan), self.foreseen, self.why
        self.plan.clear()
        first = self._take(way, f"{WHAT_FILLS_IT}, before {why}")
        if first is not None:
            return first
        self.plan.extend(plan)
        self.foreseen, self.why = foreseen, why
        return act

    def _begin_again_with_what_got_stuck(self) -> Act | None:
        """Where nothing new is left to come to, and something that goes before her can no more be brought to where it could as the stage
        began: the stage begun again. What was done with it is not done again."""
        if self.body is None or self.held is not None or not any(kind in self.rules.pushed for kind, _at in self.things_first):
            return None

        def goes_to() -> int:
            found = 0
            for number, (kind, _at) in enumerate(self.things):
                if kind in self.rules.pushed:
                    world, now, _numbers = self._world(number)
                    found += len(set(world.within_reach(now, self.keys)))
            return found

        from_here = goes_to()
        act = self._again_as_this_came_to_nothing(lambda: goes_to() > from_here)
        if act is not None:
            self.why = "something that went before her can no more be brought where it could"
        return act

    def _take_what_can_be_taken(self) -> Act | None:
        """Everything she takes, on the shortest round of it all that ends where the last stage did. Where there is not enough left for that,
        or she could not come to the end any more after it, and from the beginning it would be otherwise, the stage is begun again."""
        left, full = self.running_down.left(self.picture, self.counts), self.running_down.would_be(self.picture, self.counts)
        found = self._round_of_them_all(left, full)
        if self.ends_there and (not found.whole if found else left is not None and self._round_of_them_all(None, None) is not None):
            again = self._again_once_if(lambda: (round_of_all := self._round_of_them_all(full, full)) is not None and round_of_all.whole)
            if again is not None:
                return again
        if found is None:
            return super()._take_what_can_be_taken()
        self.has_enough = left is not None
        return self._take(found.first, "what goes when she comes onto it")

    def _take_them_all_and_end(self) -> Act | None:
        """Where it is known what a stage is to end at, and one round of all there is to take leads there, she goes that round: what an act
        of hers has changed on the way need not be looked at first. Where no way leads there any more, and one would from the beginning,
        the stage is begun again. Where stages have ended with what she takes still lying there, they are not for having it all."""
        if not self.ends_there or self.body is None or self.held is not None or self.rules.taken & self.left_lying:
            return None
        left, full = self.running_down.left(self.picture, self.counts), self.running_down.would_be(self.picture, self.counts)
        found = self._round_of_them_all(left, full)
        if found is not None and found.whole:
            return None if self._lets_her_in_sooner(found.acts) else self._take_what_can_be_taken()
        if found is None and self._comes_to_the_end():
            return None
        return self._again_once_if(lambda: (round_of_all := self._round_of_them_all(full, full)) is not None and round_of_all.whole)

    def _lets_her_in_sooner(self, acts: int) -> bool:
        """Whether what the stage is to end at is come to in fewer than so many acts, and nothing of its kind has yet been shut to her."""
        ends, rules = {what for onto in self.ended_on for what in onto}, self.rules
        if self.ends_while_shut or any(what in rules.solid or rules.kept_out[what] for what in ends):
            return False
        world, now, _numbers = self._world()
        out = self._out()
        way = world.way_there(now, self._keys_that_go(), lambda was, then, _key, _sure: then.at != was.at and not out.isdisjoint(self._hers_then(then)))
        return way is not None and len(way) < acts

    def _comes_to_the_end(self) -> bool:
        """Whether a way that she knows leads to what the stage is to end at, whether or not it lets her in yet."""
        world, now, _numbers = self._world()
        return world.way_there(now, self._keys_that_go(), self._goes_at(self._out())) is not None

    def _out(self) -> set[Place]:
        """The squares of what the stage is to end at, as far as she knows it."""
        ends = {what for onto in self.ended_on for what in onto if isinstance(what, Shape)}
        return {place for kind, at in {*self.ends_there, *(one for one in self.things if one[0] in ends | self.ends_while_shut)}
                if kind not in self.rules.taken for place in kind.squares(at)}

    def _goes_at(self, out: set[Place]) -> Callable[[Standing, Standing, str, bool], bool]:
        def goes_at_it(was: Standing, _then: Standing, key: str, _sure: bool) -> bool:
            step = self.rules.step(key)
            return step is not None and not out.isdisjoint(self.hers.squares((was.at[0] + step[0], was.at[1] + step[1])))
        return goes_at_it

    def _round_of_them_all(self, left: int | None, full: int | None) -> Round | None:
        """That round, with so much ``left`` to go on with."""
        ends = {what for onto in self.ended_on for what in onto if isinstance(what, Shape)}
        spared = self.running_down.fills - ends
        lie = [one for one in self.things if one[0] in self.rules.taken and one[0] not in spared and one[1] not in self.been]
        fills = [one for one in self.things if one[0] in spared and one[1] not in self.been] if left is not None else []
        if self.body is None or not lie or len(lie) + len(fills) > MOST_IN_A_ROUND or self.rules.tail or self.rules.closes_behind(self.ground):
            return None
        world, now, _numbers = self._world()
        keys = self._keys_that_go()
        squares = {one: set(one[0].squares(one[1])) for one in (*lie, *fills)}
        # What she swings something by may be worth going by before she turns off to fill up.
        by = [where for how, where in self.swings.brings if how == ONTO] if fills else []
        by = by if len(lie) + len(fills) + len(by) <= MOST_IN_A_ROUND else []
        out = self._out()

        def way(stands: Standing, one: Hashable) -> list[tuple[str, Standing]] | None:
            if one in by:
                return world.way_there(stands, keys, lambda was, then, _key, _sure: then.at != was.at and then.at == one)
            return world.way_there(stands, keys, lambda was, then, _key, _sure: then.at != was.at and not squares[one].isdisjoint(self._hers_then(then)))

        def comes_by(leg: list[tuple[str, Standing]]) -> set[Hashable]:
            on = {place for _key, then in leg for place in self._hers_then(then)}
            return {one for one in lie if not squares[one].isdisjoint(on)}

        def as_it_is(stands: Standing) -> Hashable:
            return stands if world.perils or world.movers else stands._replace(beat=0, moment=0)

        def last(stands: Standing) -> int | None:
            # The way out may be shut until all are taken, so to go at it is enough.
            if not out:
                return 0
            to_it = world.way_there(stands, keys, self._goes_at(out))
            return len(to_it) if to_it else None

        within = [one for one in lie if way(now, one)]
        return the_shortest_round(now, within, fills, way, comes_by, as_it_is, last, left, full, by) if within else None

    def _where_it_is_filled(self) -> set[Place]:
        return {place for kind, at in self.things if kind in self.running_down.fills for place in kind.squares(at)}

    def _where_nothing_is_known_of(self) -> set[Place]:
        rules = self.rules
        known = rules.entered | rules.solid | rules.pushed | rules.alive | rules.deadly | {what for onto in self.ended_on for what in onto} | self.ends_while_shut
        return {place for kind, at in self.things if kind not in known and not self._is_of_the_walls(kind) for place in kind.squares(at)}

    def _take_what_gives_her_more(self) -> Act | None:
        """What fills the row, once nothing else is left to do: a stage may be for having taken all there is."""
        return self._go_onto(self.running_down.fills.__contains__, WHAT_FILLS_IT, spared=False)
