"""What she does in a world that waits to bring something about: a thing brought to another, a piece put where it fits, pieces put
together, one thing made like another, what is shown done as it is shown.

What a stage is for has been told by nobody. It is taken from what stands there, the likeliest first, and once a stage has ended,
from what she was bringing about when it did.

Nothing here knows a game.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Hashable, Iterator
from itertools import chain

import numpy as np

from core.agency.a_key_does_what_a_press_does import in_the_middle, nearest_first, without_her
from core.agency.how_many_keys_a_thing_is_away import KeysAway
from core.agency.how_one_thing_is_brought import BringsOneThing, how_far_from
from core.agency.how_they_go_together import how_they_go_together, that_can_be_joined
from core.agency.like_parts_that_meet import Meeting, ways_to_meet
from core.agency.the_rules_of_a_waiting_world import Place, Shape, Standing
from core.agency.what_an_act_swings import ONTO
from core.agency.what_became_of_things import HALF
from core.agency.what_goes_on_there import TRIED_AT
from core.agency.what_is_there import Act, End
from core.agency.what_is_to_be_copied import OFTEN, TURNS
from core.agency.what_is_to_match import Control
from core.agency.what_presses_send import SMALLEST
from core.agency.where_it_fits import ways_to_fit
from core.perception.a_picture_that_waits import whole_things

__all__ = ["BringsAbout", "BringsThingsThere"]

#: So many things to be brought somewhere can bar each other's way, and so many ways are looked for to find an order in which none does.
SEVERAL = 2
ORDERS = 24


def _most_of(part: np.ndarray) -> int:
    """The colour that most of a part of the picture is."""
    return int(np.bincount(part.ravel()).argmax())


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
            lie = {number: [one for one in there if self._within(end.brought, at, [one])] for number, (kind, at) in enumerate(self.things) if kind == end.brought}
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
                return sure and self._within(kind, then.things[0], free) and (*self.brought_there, (kind, then.things[0])) not in self.came_to_nothing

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
        brought = list(self.brought_there)
        new = {tuple(brought)} - self.came_to_nothing if brought else set()
        self.came_to_nothing |= new
        self.brought_there.clear()
        act = self._again_if(could)
        self.brought_there[:] = brought
        if act is None:
            self.came_to_nothing -= new
        return act

    def _begin_again_for_an_end(self) -> Act | None:
        """Where what a stage is for can no longer be brought about, and could be as the stage began, it is begun again."""
        if self.body is None or self.first is None or self.state(self.picture) == self.began or not self.things_first:
            return None
        return self._again_as_this_came_to_nothing(lambda: any(self._bring(end, all_the_way=True) is not None for end in self._ends()))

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
        things = [(kind, at) for kind, at in self.things if kind not in self.rules.alive]
        by_key = next((key for key in self.keys if key in self.rules.hands_on), None)
        for kind, at in things:
            came = self.pressed[self._pressed_on(self.picture, self._where_to_press(kind, at)).kind]
            if (kind, at) in self.met or (kind, at) in self.unanswered or at in self.just_left or (came["nothing"] and not came["chosen"]):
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
            nearer = [key for key, step in zip(moving, steps, strict=True) if abs(left[0] - step[0]) + abs(left[1] - step[1]) < abs(left[0]) + abs(left[1])
                      and (world.after(now, key)[0].at != now.at or not world.after(now, key)[1])]
            act = next((act for key in nearer if (act := self._unless_in_a_ring(Act(key))) is not None), None)
            if act is not None:
                return act
            self.met.add((way.shape, way.at))
        return None


class BringsAbout(BringsThingsThere):
    """One such world, and what a stage of it may be for."""

    def _put_them_together(self) -> Act | None:
        """Bring every piece to where, with the others, no joint is left over. It is worked out for all of them at once, and kept
        to for as long as the pieces lie as she has brought them."""
        moving = [step for key in self.keys if (step := self.rules.step(key))]
        if self.body is None or not moving:
            return None
        pieces = [(self.body, self.at), *((kind, at) for kind, at in self.things if kind not in self.rules.alive)]
        if not self._still_building(pieces):
            if (act := self._see_what_they_are_joined_by(pieces)) is not None:
                return act
            down, across = (min((abs(step[side]) for step in moving if step[side]), default=0) for side in (0, 1))
            whole = how_they_go_together(pieces, self.picture.shape, (down, across), bool(self.rules.turns), self.presses, self.rules.forms)
            if whole is None and (act := self._see_what_else_they_become(pieces)) is not None:
                return act
            self.building = None if whole is None else list(zip(pieces, whole, strict=True))
        if self.building is None:
            return None
        why = f"{sum(piece != wanted for piece, wanted in self.building)} pieces still to go together"
        (_piece, (shape, at)), *others = self.building
        if at != self.at or not shape.alike(self.body):
            act = self._bring_hers(lambda one, _things, _reach: [Meeting(one if one.alike(shape) else shape, at, 1.0, 0)], why)
            if act is not None:
                return act
        for piece, (kind, where) in others:
            if self.presses and (piece[1] != where or not piece[0].alike(kind)):
                self.why = why
                act = self._unless_in_a_ring(Act("press", self._where_to_press(*piece)))
                if act is not None:
                    return act
        return None

    def _put_it_where_it_fits(self) -> Act | None:
        """Bring her own thing into a hollow or an outline that it fits, and then the next one that a press makes hers."""
        if self.body is None:
            return None
        others = [(kind, at) for kind, at in self.things if kind not in self.rules.alive]
        # What a thing fits may be larger than a thing that goes about.
        without = self.picture.copy()
        for place in self.body.squares(self.at):
            without[place] = self.ground
        others += [one for squares in whole_things(without, self.ground) if (one := Shape.of(squares)) not in others]
        act = self._bring_hers(lambda one, _things, reach: self._ways_it_fits(one, others, reach), "a place it fits")
        if act is not None or not self.chosen:
            return act
        return self._make_another_hers(self._ways_it_fits)

    def _ways_it_fits(self, one: Shape, things: list[tuple[Shape, Place]], reach: tuple[Place, Place] | None = None) -> list[Meeting]:
        """Where one of hers fits. Of several that are not of one form, what is of the very form of one is that one's place."""
        ways = ways_to_fit(one, things, reach)
        if not self.rules.hands_on or len({kind.outline for kind in self.chosen}) < SEVERAL:
            return ways
        no_place = self.chosen | self.rules.solid | self.rules.pushed
        return [Meeting(one, at, 1.0, 0) for kind, at in things if kind.outline == one.outline and len(kind.colours) == 1 and kind not in no_place] + ways

    def _do_as_is_shown(self) -> Act | None:
        """Press pieces in the order others stand in, or bring them to lie as others do."""
        if not self.presses or (found := self.shown.next(self.picture, self.ground, self.taken)) is None:
            return None
        where, self.why = found
        self.plan.extend((Act("press", at), None) for at in where)
        return self._go_on()

    def _put_with_what_it_goes_with(self) -> Act | None:
        """Take hold of one by a press, and press what it goes with, as others have gone."""
        if not self.presses:
            return None
        pressed = {act.at for act in self.tried.get(self.state(self.picture), {}) if act.at is not None}
        at = self.goes_with.next(self.picture, self.taken, self.ground, self.counts, pressed)
        if at is None:
            return None
        self.why = "one that goes with another"
        return Act("press", at)

    def _put_what_is_in_hand(self) -> Act | None:
        """Take hold of one, have it come to look as it is to look, and put it where such ones go."""
        if not self.presses or (found := self.in_hand.next(self.picture, self.ground, self.counts)) is None:
            return None
        where, self.why = found
        self.plan.extend((Act("press", at), None) for at in where)
        return self._go_on()

    def _make_one_like_another(self) -> Act | None:
        """Press the part of the picture that answers to presses until it is like the part beside it that does not."""
        on = None if self.presses or self.body is None else in_the_middle(self.body, self.at)
        return self._press_all(lambda picture: self.copying.next(picture, on)) or self._write_it_as_shown()

    def _write_it_as_shown(self) -> Act | None:
        """The same where a press writes further off than where it is: from how things are, or else from how the stage began."""
        if not self.presses or self.drawn_now is None:
            return None
        drawn = self.drawn_now
        if (act := self._press_all(lambda picture: self.writing.next(drawn, picture))) is not None:
            return act
        if (found := self.writing.from_the_start(self.picture)) is None:
            return None
        where, self.why = found
        self.begins_with = tuple(Act("press", at) for at in where)
        return Act("restart")

    def _press_where_two_parts_differ(self) -> Act | None:
        """Press the few places in which two parts of the picture are not alike."""
        return self._press_all(self.differing.next) if self.presses and self.body is None else None

    def _paint_what_is_shown(self) -> Act | None:
        """Walk so that the floor comes to be painted like the part of the picture beside it."""
        if self.body is None or not self.painting.colours or not self._goes_from_place_to_place():
            return None

        looks = self._how_she_looks(self.picture, self.at)

        def walk(look: Hashable | None) -> list[tuple[str, Place]] | None:
            world, now, _numbers = self._world()
            middle = in_the_middle(self.hers, now.at)
            for turn in self.copying.turns:
                for shown, own in self.copying.pairs(self.picture, [middle]):
                    part = TURNS[turn](self.picture[shown[0]:shown[2], shown[1]:shown[3]])
                    if (part.tobytes(), own, turn) in self.painting.made:
                        continue
                    beside = self._where_her_steps_take_her(world, now.at)
                    asked, lies = {}, {}
                    for at in beside:
                        down, across = at[0] - own[0], at[1] - own[1]
                        if 0 <= down <= part.shape[0] - self.hers.tall and 0 <= across <= part.shape[1] - self.hers.wide:
                            asked[at] = _most_of(part[down:down + self.hers.tall, across:across + self.hers.wide])
                            lies[at] = _most_of(self.still[at[0]:at[0] + self.hers.tall, at[1]:at[1] + self.hers.wide])
                    if self.painting.under is not None and now.at in lies and look is looks:
                        lies[now.at] = self.painting.under
                    if asked == lies:
                        self.painting.made.add((part.tobytes(), own, turn))
                    elif look is not None and (way := self.painting.next(now.at, look, beside, asked, lies)):
                        self.copying.at = turn
                        return way
            return None

        way = walk(looks)
        if way is None:
            return self._again_if(lambda: walk(self.painting.first) is not None)
        self.plan.extend((Act(key), at) for key, at in way)
        self.why = "to paint what is shown beside it"
        return self._go_on()

    def _walk_till_all_are_alike(self) -> Act | None:
        """Walk so that all the places that look otherwise when she has come onto them look alike."""
        if self.body is None or self.rules.by_look.holds or (size := self._a_place()) is None:
            return None
        world, now, _numbers = self._world()
        beside = self._where_her_steps_take_her(world, now.at)
        by_place = {at: self._place_of(at, size) for at in beside}
        stands = {place: at for at, place in by_place.items()}
        found = self.coming.way(by_place[now.at], {by_place[at]: {key: by_place[to] for key, to in on.items()} for at, on in beside.items()}, size, self.picture)
        if found is None:
            return None
        self.plan.extend((Act(key), stands[place]) for key, place in found[0])
        self.why = "till all the places she comes onto look alike"
        return self._go_on()

    def _join_what_is_alike(self) -> Act | None:
        """Lay pieces by presses so that they lead from one thing to another drawn like it."""
        return self._press_all(lambda picture: self.joining.next(picture, self.things)) if self.presses else None

    def _press_all(self, wanted: Callable[[np.ndarray], tuple[list[Place], str] | None]) -> Act | None:
        """The presses that are wanted, as things stand, or the keys that do the same: to each piece, and the key there."""
        seen = (self.picture, 0) if self.presses else None if self.as_a_press is None or self.body is None else without_her(self.body, self.at, self.picture)
        if seen is None:
            return None
        asked: Counter[Place] = Counter()
        while (found := wanted(seen[0])) is not None and self.presses and self._does_nothing_here(found[0][0]):
            # What is wanted may be had in another way, or there may be another part to be made like one.
            asked[found[0][0]] += 1
            if asked[found[0][0]] > OFTEN:
                return None
        if found is None:
            return None
        where, why = found
        if self.presses:
            self.plan.extend((Act("press", at), None) for at in where)
        elif self.as_a_press is not None and not self._go_and_press(where, self.as_a_press):
            return None
        self.why = why
        return self._go_on()

    def _does_nothing_here(self, at: Place) -> bool:
        """Whether a press there has been tried with everything as it is now, and all stayed so."""
        here = self.state(self.picture)
        return self.tried.get(here, {}).get(self.as_kept(Act("press", at), self.picture)) == here

    def _go_and_press(self, where: list[Place], key: str) -> bool:
        """Plan to come to each of the pieces, the nearest first, and use the key there as often as it is to be pressed."""
        world, now, _numbers = self._world()
        moving, planned = self._keys_that_go(), []
        middle = in_the_middle(self.hers, (0, 0))
        for place, times in nearest_first(where, now.at, lambda at: (at[0] - middle[0], at[1] - middle[1])):
            def on_it(_was: Standing, then: Standing, _key: str, _sure: bool, place: Place = place) -> bool:
                return abs(then.at[0] - place[0]) <= self.hers.tall // 2 - 1 and abs(then.at[1] - place[1]) <= self.hers.wide // 2 - 1

            if not on_it(now, now, "", True):
                way = world.way_there(now, moving, on_it)
                if way is None:
                    return False
                planned += [(Act(one), then.at) for one, then in way]
                now = way[-1][1]
            planned += [(Act(key), now.at)] * times
        self.plan.extend(planned)
        return bool(planned)

    def _put_one_on_each(self) -> Act | None:
        """Where a key leaves something where she stands: one onto each thing of a kind she can stand on, those first that have swung something."""
        if self.body is None or not self.rules.puts or self.put_none:
            return None
        swung = {what for how, what in self.swings.kinds if how == ONTO}
        kinds = {kind for kind, _at in self.things if (kind in self.rules.entered or kind in swung) and kind not in self.rules.taken | self.rules.deadly}
        down, across = in_the_middle(self.hers, (0, 0))
        for kind in sorted(kinds, key=lambda kind: (kind not in swung, -len(kind.drawn))):
            put = self.put_at | ({self.at} if self.did_here in self.rules.puts else set())
            bare = [(at[0] + down, at[1] + across) for one, at in self.things if one == kind and not any(self.hers.meets(where, kind, at) for where in put)]
            if bare and self._go_and_press(bare, min(self.rules.puts)):
                self.why = "one of what she can leave on each"
                return self._go_on()
        return None

    def _send_them_there(self) -> Act | None:
        """Press what sends other things until they stand where they may be wanted."""
        if not self.presses or self.buttons or (found := self.sending.next(self.picture)) is None:
            return None
        where, self.why = found
        self.plan.extend((Act("press", at), None) for at in where)
        return self._go_on()

    def _leap_there(self) -> Act | None:
        """Press where a piece goes by steps of its own, one after the other, till it has come onto what it has not been on."""
        if not self.presses or self.buttons or (found := self.leaping.next(self.things, self.picture == self.ground)) is None:
            return None
        where, self.why = found
        self.plan.extend((Act("press", at), None) for at in where)
        return self._go_on()

    def _turn_them(self) -> Act | None:
        """Press the pieces that turn at a press until they are what they may be wanted to be."""
        return self._press_all(lambda picture: self.turning.next(picture, self.ground))

    def _bring_them_round(self) -> Act | None:
        """Press the things that go through a round of looks, each its own way, until they look as they may be wanted to."""
        return self._press_all(lambda picture: self.going_round.next(picture, self.ground, self.counts)) if self.presses else None

    def _carry_it_round(self) -> Act | None:
        """Press the buttons that carry what lies on a board round until it lies as on the board beside it."""
        return self._press_all(lambda picture: self.carrying_round.next(picture, self.ground)) if self.presses else None

    def _fill_the_hollow(self) -> Act | None:
        """Put the pieces where they fill a hollow together, or begin the stage again where one lies wrong already."""
        if not self.presses:
            return None
        if (act := self._press_all(lambda picture: self.filling.next(picture, self.ground, self.taken))) is not None:
            return act
        if self.begun_again < TRIED_AT and self.filling.could_from_the_first(self.picture, self.ground, self.taken):
            self.begun_again += 1
            self.why = "the hollow could be filled from the beginning, and not from here"
            return Act("restart")
        return None

    def _make_it_as_large_as_is_shown(self) -> Act | None:
        """Where her keys set how large a thing is and where it lies: until it lies just in the frame."""
        if (keys := self.growing.next(self.picture)) is None:
            return None
        self.why = "as large as the frame, and just in it"
        return Act(keys[0])

    def _set_it_as_shown(self) -> Act | None:
        """Use what sets a part of the picture until that is like the part beside it that shows how it is to be."""
        if self.presses:
            if (found := self.matching.next(self.picture, self.ground)) is None:
                return None
            controls, self.why = found
            self.plan.extend((Act("press", by.at), None) for by in controls)
            return self._go_on()
        if self.body is None or not self.matching.areas or (seen := without_her(self.body, self.at, self.picture)) is None:
            return None
        while (found := self.matching.next(seen[0], self.ground, self._places_about())) is not None:
            controls, why = found
            if self._go_and_use(controls):
                self.why = why
                return self._go_on()
            self.matching.others.update(controls)
        return None

    def _places_about(self) -> list[Place]:
        """Where she has been in this stage and a step on from there, the nearest first."""
        steps = [step for key in self.keys if (step := self.rules.step(key))]
        been = {at for at, _shape in self.stood_in.values()} | {self.at}
        been |= {(at[0] + step[0], at[1] + step[1]) for at in been for step in steps}
        return sorted(been, key=lambda at: (abs(at[0] - self.at[0]) + abs(at[1] - self.at[1]), at))

    @staticmethod
    def _comes_to(there: Place) -> Callable[[Standing, Standing, str, bool], bool]:
        return lambda _was, then, _key, _sure: then.at == there

    def _go_and_use(self, controls: list[Control]) -> bool:
        """Plan to come to each place in turn and use the key there."""
        world, now, _numbers = self._world()
        planned: list[tuple[Act, Place | None]] = []
        for by in controls:
            if now.at != by.at:
                way = world.way_there(now, self._keys_that_go(), self._comes_to(by.at))
                if way is None:
                    return False
                planned += [(Act(key), then.at) for key, then in way]
                now = way[-1][1]
            planned.append((Act(by.name), by.at))
        self.plan.extend(planned)
        return bool(planned)

    def _clear_them_away(self) -> Act | None:
        """Press until nothing is left of what goes at a press, or begin the stage again where that can be done only from there."""
        if not self.presses:
            return None
        if where := self.clearing.next(self.picture, self.ground):
            self.why = "all of them cleared away"
            self.plan.extend((Act("press", at), None) for at in where)
            return self._go_on()
        if self.clearing.could_from_the_first() and self.state(self.picture) != self.began and self.begun_again < TRIED_AT:
            self.begun_again += 1
            self.why = "all could be cleared away from the beginning, and no more from here"
            return Act("restart")
        return None

    def _press_it_there(self) -> Act | None:
        """Bring what comes to a press to a place like it. The same press as things stood the same before would go round in a ring."""
        here = self.state(self.picture)
        if self.presses and self.begun_again < TRIED_AT and self.pressing.cannot_be_done(self.picture, self.ground):
            self.begun_again += 1
            self.why = "too little is left to make what is wanted of it"
            return Act("restart")
        while self.presses:
            found = self.pressing.next(self.picture, self.ground, self.counts)
            if self.pressing.filled:
                key = next((key for key in self.keys if Act(key) not in self.tried.get(here, {})), None)
                if key is not None:
                    self.why = "everything is in its place"
                    return Act(key)
                if self.pressing.refuse():
                    continue
            if found is None:
                return None
            if (here, Act("press", found[0])) not in self.this_time and not self._does_nothing(Act("press", found[0])):
                self.why = found[1]
                return Act("press", found[0])
            self.pressing.let_be()
        return None
