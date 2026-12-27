"""What she does in a world that waits to bring something about: a thing brought to another, a piece put where it fits, pieces put
together, one thing made like another, what is shown done as it is shown.

What a stage is for has been told by nobody. It is taken from what stands there, the likeliest first, and once a stage has ended,
from what she was bringing about when it did.

Nothing here knows a game.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Hashable

import numpy as np

from core.agency.a_key_does_what_a_press_does import in_the_middle, nearest_first, without_her
from core.agency.how_they_go_together import how_they_go_together
from core.agency.how_things_are_brought_there import SEVERAL, BringsThingsThere
from core.agency.like_parts_that_meet import Meeting
from core.agency.the_rules_of_a_waiting_world import WAYS, Place, Shape, Standing
from core.agency.what_an_act_swings import ONTO
from core.agency.what_goes_on_there import TRIED_AT
from core.agency.what_is_there import Act
from core.agency.what_is_to_be_copied import OFTEN, TURNS
from core.agency.what_is_to_match import Control
from core.agency.where_it_fits import ways_to_fit
from core.perception.a_picture_that_waits import ground_colour, whole_things

__all__ = ["BringsAbout"]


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
        # What she shoves or takes along gives way before she is in it.
        gives_way = self.rules.alive | self.rules.pushed | self.rules.carried.keys()
        others = [(kind, at) for kind, at in self.things if kind not in gives_way]
        # What a thing fits may be larger than a thing that goes about.
        without = self.picture.copy()
        for place in self.body.squares(self.at):
            without[place] = self.ground
        wholes = [one for squares in whole_things(without, self.ground) if (one := Shape.of(squares)) not in others and one[0] not in gives_way - self.rules.alive]
        others += wholes
        taken = {at for _kind, at in self.met & set(self.things)}
        act = self._bring_hers(lambda one, _things, reach: [way for way in self._ways_it_fits(one, others, reach) if way.at not in taken], "a place it fits")
        if act is not None or not self.chosen:
            return act
        return self._make_another_hers(lambda one, things, reach=None: self._ways_it_fits(one, [*things, *wholes], reach))

    def _lead_it_where_it_fits(self) -> Act | None:
        """What goes as she goes, whichever way about, onto what it fits: she goes to where that takes it there, or first takes in hand what
        has it go that way."""
        if self.body is None:
            return None
        if self.leads_it is not None:
            kind, to, hers, led_by = self.leads_it
            # On its way it may lie over something and not show. It goes on as she does all the same.
            if self.at != hers and self.body == led_by and (act := self._lead_on(hers)) is not None:
                return act
            # Where she has come to where that was to take it there, the stage has not ended by it.
            self.led_to_fit[kind, to] += self.at == hers
            self.leads_it = None
        goes = self.goes_too.those() - {self.body}
        others = [(kind, at) for kind, at in self.things if kind not in goes | self.rules.pushed | self.rules.carried.keys()]
        ways = [(abs(to[0] - at[0]) + abs(to[1] - at[1]), to, at, kind) for kind, at in self.things if kind in goes
                for fits in ways_to_fit(kind, others) if fits.shape == kind and (to := fits.at) != at and self.led_to_fit[kind, to] < SEVERAL]
        ways.sort(key=lambda one: one[:3])
        if ways and (act := self._put_it_where_it_fits()) is not None:
            # Where what is hers has a place of its own, that comes first: what goes as she goes would only be led off again.
            return act
        for _far, to, at, kind in ways:
            hers, all_the_way = self.goes_too.where_she_has_to_be(self.body, self.at, kind, at, to) or (self.at, False)
            if hers != self.at and (act := self._lead_on(hers)) is not None:
                self.leads_it = (kind, to, hers, self.body) if all_the_way else None
                return act
        return self._take_in_hand_what_leads_it(ways)

    def _lead_on(self, hers: Place) -> Act | None:
        world, now, _numbers = self._world()

        def there(_was: Standing, then: Standing, _key: str, _sure: bool) -> bool:
            return then.at == hers

        return self._take(world.way_there(now, self._keys_that_go(), there), "what goes as she does, onto what it fits")

    def _take_in_hand_what_leads_it(self, ways: list[tuple[int, Place, Place, Shape]]) -> Act | None:
        """What is hers does not take it there. Whether it does at all is seen by going a step the way that thing is to go. Where another
        that has been hers would, the key that makes another hers; and where no key is known to, one that has done nothing yet as things
        stand, for it may."""
        done = self.tried.get(self.state(self.picture), {})
        for _far, to, at, kind in ways:
            toward = {key: (to[0] - at[0]) * WAYS[key][0] + (to[1] - at[1]) * WAYS[key][1] for key in self.keys if key in WAYS and Act(key) not in done}
            side = self.goes_too.side_not_gone(self.body, kind)
            if (side is not None or (self.body, kind) not in self.goes_too.known) and self.goes_too.asked[self.body, kind] < SEVERAL:
                toward = {key: far for key, far in toward.items() if far > 0 and (side is None or WAYS[key][side])}
                if toward:
                    self.goes_too.asked[self.body, kind] += 1
                    self.why = "whether it goes with what is hers now, to where it fits"
                    return Act(max(toward, key=toward.__getitem__))
        by_key = next((key for key in self.keys if key in self.rules.hands_on), None)
        for _far, to, at, kind in ways if by_key is not None else ():
            for other in self.goes_too.with_what(kind):
                lies = next((where for one, where in self.things if one.outline == other.outline), None)
                if other != self.body and lies is not None and (self.goes_too.where_she_has_to_be(other, lies, kind, at, to) or (lies,))[0] != lies:
                    self.why = "what would take it to where it fits is not hers now"
                    return self._unless_in_a_ring(Act(by_key))
        untried = next((key for key in self.keys if self.rules.step(key) is None and key not in WAYS and Act(key) not in done), None)
        if not ways or untried is None:
            return None
        self.why = "whether another can be taken in hand, that would take it to where it fits"
        return Act(untried)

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

    def _make_the_part_as_shown(self) -> Act | None:
        """What makes a part of the picture look as it is shown to, where she can work that out from what her acts have made of it."""
        shown = self.near.parts_shown()
        if (doing := self.made_of_a_part.next(self.picture, self.counts, shown)) is None:
            if self.began == self.state(self.picture) or self.begun_again >= TRIED_AT or not self.made_of_a_part.could_from_the_first(self.counts, shown):
                return None
            self.begun_again += 1
            self.why = "a part of the picture could be made as it is shown from the beginning, and no more from here"
            return Act("restart")
        act = Act(*doing)
        if (self.state(self.picture), act) in self.this_time:
            # What was to come of it did not.
            self.rounds += 1
            if self.rounds > TRIED_AT:
                return None
        self.why = "to make a part of the picture as it is shown"
        return act

    def _find_out_what_makes_the_part(self) -> Act | None:
        """What tells her most of what her acts make of such a part. Where she goes about from place to place there is too much to be found
        out that way."""
        if not self._goes_by_a_part():
            return None
        if (doing := self.made_of_a_part.to_find_out(self.picture, self.counts, self.near.parts_shown(), self.keys)) is None:
            return None
        self.why = "what this does to a part that is shown how to be"
        return Act(*doing)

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

    def _press_where_it_points(self) -> Act | None:
        """What the last one that was pressed points at, where such a mark has pointed right before: here, or by the acts that led to where one
        did and that has not been gone by."""
        if not self.presses or self.taken is not None or not self.comes_next.marks_point:
            return None
        pointed = {state: act for state in self.comes_next.led_here if (act := self._pointed_at(state)) is not None}
        here = self.state(self.picture)
        if not pointed or (way := (here, []) if here in pointed else self._way_to(set(pointed), here)) is None:
            return None
        state, acts = way
        self.why = "what the last one points at"
        self.plan.extend((act, None) for act in [*acts, pointed[state]])
        return self._go_on()

    def _pointed_at(self, state: bytes) -> Act | None:
        """What was pointed at there and has not been pressed from there."""
        done = {act.at for act in self.tried.get(state, {})}
        there = [act for rank, act in self.open.get(state, []) if rank == 0 and act.at is not None]
        return there[0] if there and done.isdisjoint(act.at for act in there) else None

    def _set_as_those_that_are_done(self) -> Act | None:
        """The same, by a rule read from others that stand there set already: that tells more than how things look."""
        return self._set_each_place(by_those_done=True)

    def _set_each_place(self, *, by_those_done: bool = False) -> Act | None:
        """Turn each of the places that a press turns to what it is to show."""
        if not self.presses or self.body is not None or self.taken is not None:
            return None
        # A key that has changed something is for something else than to hand in what is set.
        keys = tuple(key for key in self.keys if all(done.get(Act(key), state) == state for state, done in self.tried.items()))
        if (found := self.each_place.next(self.picture, self.ground, keys, by_those_done=by_those_done)) is None:
            return None
        (what,), self.why = found
        return Act(what) if isinstance(what, str) else Act("press", what)

    def _press_the_one_unlike_the_rest(self) -> Act | None:
        if not self.presses or self.body is not None or self.taken is not None:
            return None
        return self._press_all(lambda picture: self.each_place.the_one_unlike_the_rest(picture, self.ground))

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
                    if part.shape != (own[2] - own[0], own[3] - own[1]) or (part.tobytes(), own, turn) in self.painting.made:
                        continue
                    beside = self._where_her_steps_take_her(world, now.at)
                    asked, lies = {}, {}
                    for at in beside:
                        down, across = at[0] - own[0], at[1] - own[1]
                        if 0 <= down <= part.shape[0] - self.hers.tall and 0 <= across <= part.shape[1] - self.hers.wide:
                            asked[at] = ground_colour(part[down:down + self.hers.tall, across:across + self.hers.wide])
                            lies[at] = ground_colour(self.still[at[0]:at[0] + self.hers.tall, at[1]:at[1] + self.hers.wide])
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
        asked: Counter[Place] = Counter()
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
            asked[found[0]] += 1
            if asked[found[0]] > OFTEN:
                return None
            self.pressing.let_be()
        return None
