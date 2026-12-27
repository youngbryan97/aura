"""How the things of a stage are brought to where they are wanted: one after another in an order in which none bars the way of the next, and
her own thing so that a part of it meets one drawn alike.

Nothing here knows a game.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterator
from itertools import chain

from core.agency.how_many_keys_a_thing_is_away import KeysAway
from core.agency.how_one_thing_is_brought import BringsOneThing, how_far_from
from core.agency.how_they_go_together import that_can_be_joined
from core.agency.like_parts_that_meet import Meeting, ways_to_meet
from core.agency.the_rules_of_a_waiting_world import Place, Shape, Standing
from core.agency.what_became_of_things import HALF
from core.agency.what_is_there import Act, End
from core.agency.what_presses_send import SMALLEST

__all__ = ["BringsThingsThere"]

#: So many things to be brought somewhere can bar each other's way, and so many ways are looked for to find an order in which none does.
SEVERAL = 2
ORDERS = 24


class BringsThingsThere(BringsOneThing):
    """How things are brought to where they are wanted, and in what order."""

    def _go_for_an_end(self) -> Act | None:
        """What can be moved brought to what cannot. Ends of a sort that ended a stage before come first, and others who may be at those are
        let do it before anything else is tried."""
        if (act := self._make_what_is_wanted() or self._bring_all_of_them()) is not None:
            return act
        sorts = {(ended.brought, ended.to.colours) for ended in self.ended}
        ends = sorted(self._ends(), key=lambda end: (end.brought, end.to.colours) not in sorts)
        waits = False
        for end in chain(ends, self._ends_for_what_cannot_come_there(ends)):
            if (end.brought, end.to.colours) in sorts:
                waits = True
            elif waits:
                waits = False
                if (act := self._let_the_others_do_it() or self._try_what_is_only_likely()) is not None:
                    return act
            if (act := self._bring(end)) is not None:
                return act
        return None

    def _cover_a_mark(self) -> Act | None:
        """Something brought over the whole of a smaller thing. That one may be hers to come onto: where she has, and nothing came of it, it
        is a mark for another to cover."""
        met = self.rules.entered - self.rules.taken
        return next((act for end in self._ends(marks=True) if end.to in met and (act := self._bring(end)) is not None), None)

    def _ends_for_what_cannot_come_there(self, ends: list[End]) -> Iterator[End]:
        """What else there is for things that cannot be brought to where they are meant, from where they lie."""
        meant: dict[Shape, list[tuple[Shape, Place]]] = {}
        for end in ends:
            meant.setdefault(end.brought, []).extend(one for one in self.things if one[0] == end.to)
        can: dict[Shape, bool] = {}
        for end in self._ends(beside=True):
            kind = end.brought
            if kind not in can:
                rooms = self._rooms(kind, meant.get(kind, []))
                can[kind] = any(how_far_from(at, rooms) == 0 for number, (one, _at) in enumerate(self.things) if one == kind
                                for world, now, _numbers in (self._world(number),) for at in world.within_reach(now, self.keys))
            if not can[kind]:
                yield end

    def _bring_all_of_them(self) -> Act | None:
        """Several things, each wanted at a place like it: in an order in which none that is there already bars the way of those still to
        come. Where there is none from here and there was one as the stage began, it is begun again."""
        if self.body is None or self.held is not None or self.rules.alive or self.rules.carried or self.missing.total():
            return None
        seen = tuple(self.things), self.at, len(self.rules.pushed)
        if seen in self.no_order:
            return None
        if len(self._still_to_bring()) < SEVERAL:
            return None
        self.looks_left = ORDERS
        order = self._an_order()
        if order:
            end, way = order[0]
            self.going_for = end
            self.brought_there.append((end.brought, way[-1][1].things[0]))
            return self._take(way, f"all of them in turn, now {len(end.brought.drawn)} squares of {sorted(end.brought.colours)} to {sorted(end.to.colours)}")
        self.no_order.add(seen)
        if self.looks_left <= 0:
            return None
        self.looks_left = ORDERS
        return self._again_as_this_came_to_nothing(lambda: bool(self._an_order()))

    def _still_to_bring(self) -> list[tuple[int, End, list[tuple[Shape, Place]]]]:
        """The things that are not yet at a place of their colour, or, where nothing is of the colour of a place, at the likeliest."""
        ends = [end for end in self._ends() if self._rooms(end.brought, [one for one in self.things if one[0] == end.to])]
        sorts = {(ended.brought, ended.to.colours) for ended in self.ended}
        alike = [end for end in ends if end.brought.colours & end.to.colours] or [end for end in ends if (end.brought, end.to.colours) in sorts] or ends[:1]
        found = []
        for end in alike:
            there = [(kind, at) for kind, at in self.things if kind == end.to and self._rooms(end.brought, [(kind, at)])]
            lie = {number: [one for one in there if self._stands_there(end.brought, at, [one])] for number, (kind, at) in enumerate(self.things) if kind == end.brought}
            free = [one for one in there if all(one not in on for on in lie.values())]
            found += [(number, end, free) for number, on in lie.items() if not on and free]
        return found

    def _an_order(self) -> list[tuple[End, list[tuple[str, Standing]]]] | None:
        """One thing after another brought where it is wanted, each by the way there is once those before it are there. None where no
        order is found."""
        todo = self._still_to_bring()
        if not todo:
            return []
        for number, end, free in todo:
            if self.looks_left <= 0:
                return None
            self.looks_left -= 1
            rooms = self._rooms(end.brought, free)
            world, now, _numbers = self._world(number)
            if min(how_far_from(at, rooms) for at in world.within_reach(now, self.keys)):
                continue

            def in_one(_was: Standing, then: Standing, _key: str, sure: bool, kind: Shape = end.brought, free: list[tuple[Shape, Place]] = free) -> bool:
                return sure and self._stands_there(kind, then.things[0], free) and (*self.brought_there, (kind, then.things[0])) not in self.came_to_nothing

            way = world.way(now, self.keys, in_one, left=KeysAway.of(world, now, self.keys, rooms) or self._keys_left(end.brought, rooms))
            if not way:
                continue
            things, at, facing, brought = list(self.things), self.at, self.facing, list(self.brought_there)
            try:
                self.things[number] = end.brought, way[-1][1].things[0]
                self.brought_there.append(self.things[number])
                self.at, self.facing = way[-1][1].at, way[-1][1].facing
                rest = self._an_order()
            finally:
                self.things, self.at, self.facing, self.brought_there[:] = things, at, facing, brought
            if rest is not None:
                return [(end, way), *rest]
        return None

    def _again_as_this_came_to_nothing(self, could: Callable[[], bool]) -> Act | None:
        """Begin the stage again, if it could be done from there without what has been brought so far being brought in that order again."""
        self.brought_there[:] = brought = [one for one in self.brought_there if one in self.has_lain]
        new = {tuple(brought)} - self.came_to_nothing if brought else set()
        self.came_to_nothing |= new
        self.brought_there.clear()
        act = self._again_if(could)
        self.brought_there[:] = brought
        if act is None:
            self.came_to_nothing -= new
        return act

    def _begin_again_for_an_end(self) -> Act | None:
        """Where what a stage is for can no longer be brought about, and could be as the stage began, it is begun again. What she has never
        been on, on any stage, and can come onto from here, she comes onto before that."""
        if self.body is None or self.first is None or self.state(self.picture) == self.began or not self.things_first:
            return None
        ends, came_to_nothing, begun = [end for end in self._ends() if end not in self.came_about], set(self.came_to_nothing), self.begun_again
        again = self._again_as_this_came_to_nothing(lambda: any(self._bring(end, all_the_way=True) is not None for end in ends))
        if again is None:
            return None
        known, why = self.rules.entered | self.rules.solid | self.rules.pushed | self.rules.alive, self.why
        new = self._go_onto(lambda what: isinstance(what, Shape) and what not in known and not self._is_of_the_walls(what), "a thing she has not been on")
        if new is not None:
            # She does not begin again yet.
            self.came_to_nothing, self.begun_again = came_to_nothing, begun
            return new
        self.why = why
        return again

    def _bring_like_parts_together(self) -> Act | None:
        """Turn and move her own thing so that a part of it lies on a part drawn alike of another."""
        if self.body is None:
            return None
        act = self._bring_hers(ways_to_meet, "{:.0%} of like parts together")
        return act if act is not None or not self.presses else self._make_another_hers(ways_to_meet)

    def _see_what_they_are_joined_by(self, pieces: list[tuple[Shape, Place]]) -> Act | None:
        """Where what is hers has parts that none of the others shows, and a press has made another hers: each of the others may
        show its own once it is."""
        parts = self.hers.colours - {self.hers.main} - self.marked_by
        if not self.presses or not parts or (self.asked_of and not self.chosen):
            return None
        for kind, at in pieces[1:]:
            if (kind.outline, at) not in self.asked_of and len(kind.colours) == 1 and len(kind.drawn) >= SMALLEST and not any(
                    self.counts[place] for place in kind.squares(at)):
                came = self.pressed[self._pressed_on(self.picture, self._where_to_press(kind, at)).kind]
                if came["nothing"] and not came["chosen"]:
                    continue
                self.asked_of.add((kind.outline, at))
                self.why = "what another is joined by may show once it is hers"
                return Act("press", self._where_to_press(kind, at))
        return None

    def _see_what_else_they_become(self, pieces: list[tuple[Shape, Place]]) -> Act | None:
        """Where the pieces go together in no way she knows, one of them may become another at the key that turns: she uses it on each
        that she has not seen it used on, the one first that shows something the others do not."""
        key = next((key for key in self.keys if key in self.rules.turns), None)
        new = [pieces[number] for number in that_can_be_joined(pieces) if not self.rules.forms.known(pieces[number][0])]
        if key is None or not new:
            return None
        self.why = "what else a piece can become"
        if pieces[0] in new:
            return Act(key)
        many = Counter(colour for kind, _at in pieces for colour in kind.colours - {kind.main})
        kind, at = min(new, key=lambda one: min((many[colour] for colour in one[0].colours - {one[0].main}), default=len(pieces)))
        return self._unless_in_a_ring(Act("press", self._where_to_press(kind, at))) if self.presses else None

    def _still_building(self, pieces: list[tuple[Shape, Place]]) -> bool:
        """Whether the pieces are those of the whole she is building, and lie as they did but for the one that is hers."""
        if self.building is None or len(self.building) != len(pieces):
            return False
        left, now = list(self.building), []
        for kind, at in pieces[1:]:
            known = next((one for one in left if one[0][1] == at and one[0][0].alike(kind)), None)
            if known is None:
                return False
            left.remove(known)
            now.append(((kind, at), known[1]))
        if len(left) != 1 or not any(turned.alike(self.hers) for turned in left[0][0][0].turned()):
            return False
        self.building = [(pieces[0], left[0][1]), *now]
        return True

    def _make_another_hers(self, ways: Callable[..., list[Meeting]]) -> Act | None:
        """The one that is hers now is where it belongs, or belongs nowhere: press on another that could go where it belongs, or use
        the key that makes another hers. One that she has only just left is not gone back to before the one she left it for has done
        anything."""
        if not self._acts_done or (self._acts_done[-1].at is None and self._acts_done[-1].key not in self.rules.hands_on):
            self.just_left.clear()
        self.just_left.add(self.at)
        # What is cut like the one she has is the likeliest to be another such.
        things = sorted(((kind, at) for kind, at in self.things if kind not in self.rules.alive), key=lambda one: one[0].outline != self.body.outline)
        by_key = next((key for key in self.keys if key in self.rules.hands_on), None)
        for kind, at in things:
            came = self.pressed[self._pressed_on(self.picture, self._where_to_press(kind, at)).kind]
            if (kind, at) in self.met or (kind, at) in self.unanswered or at in self.just_left or (came.total() and not came["chosen"]):
                continue
            if by_key is not None and kind not in self.chosen:
                continue
            fits = [way for way in ways(kind, [one for one in things if one != (kind, at)] + [(self.body, self.at)]) if way.met >= HALF]
            if fits and not any(way.at == at and way.shape == kind for way in fits):
                self.why = "another that could be hers and is not where it belongs"
                act = self._unless_in_a_ring(Act("press", self._where_to_press(kind, at)) if by_key is None else Act(by_key))
                if act is not None:
                    return act
        return None

    def _bring_hers(self, ways: Callable[..., list[Meeting]], why: str) -> Act | None:
        """Turn and move her own thing to the best of the ways it can stand that she can bring about."""
        if not (moving := [key for key in self.keys if self.rules.step(key)]):
            return None
        steps = [step for key in moving if (step := self.rules.step(key))]
        apart = tuple(min((abs(step[side]) for step in steps if step[side]), default=0) for side in (0, 1))
        turning = next((key for key in self.keys if key in self.rules.turns), None)
        for way in ways(self.body, self.things, (self.at, apart)):
            if (way.shape, way.at) in self.met or way.met < HALF or (way.shape != self.body and turning is None):
                continue
            self.why = why.format(way.met)
            if way.shape != self.body and turning is not None:
                return self._unless_in_a_ring(Act(turning))
            if way.at == self.at:
                self.met.add((way.shape, way.at))
                continue
            world, now, _numbers = self._world()

            def there(_was: Standing, then: Standing, _key: str, sure: bool, to: Place = way.at) -> bool:
                return sure and then.at == to

            known = self._take(world.way_there(now, moving, there), self.why)
            if known is not None:
                return known
            left = way.at[0] - self.at[0], way.at[1] - self.at[1]
            comes = {key: world.after(now, key) for key in moving}
            # No way there is known. She goes nearer, and shoves nothing for that: it may lie where it can never be brought out again.
            nearer = [key for key, step in zip(moving, steps, strict=True) if abs(left[0] - step[0]) + abs(left[1] - step[1]) < abs(left[0]) + abs(left[1])
                      and (comes[key][0].at != now.at or not comes[key][1]) and not world.has_shoved(now, comes[key][0])]
            act = next((act for key in nearer if (act := self._unless_in_a_ring(Act(key))) is not None), None)
            if act is not None:
                return act
            self.met.add((way.shape, way.at))
        return None
