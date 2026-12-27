"""The ways to a thing or a place of a kind that nothing of hers has met yet."""
from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Collection, Hashable
from dataclasses import replace
from itertools import pairwise
from typing import Any

import numpy as np

from core.agency.how_a_waiting_world_goes import World
from core.agency.how_another_goes import HowAnotherGoes, When
from core.agency.the_rules_of_a_waiting_world import EDGE, Place, Shape, Standing, square_of
from core.agency.what_an_act_swings import AS_SHE_DOES, INTO, LAID, OFF, ONTO
from core.agency.what_goes_on_there import TRIED_AT
from core.agency.what_her_act_did import LearnsFromHerActs
from core.agency.what_is_there import Act

__all__ = ["TriesWhatIsNew"]

#: How many things side by side show a turn.
A_LINE = 3
#: From how many places she does again what made something go elsewhere, to see when it does.
MOST_ASKED = 8


class TriesWhatIsNew(LearnsFromHerActs):
    """The ways to a thing or a place of a kind that nothing of hers has met yet."""

    def _try_each_key(self) -> Act | None:
        done = {act.key for act in self._acts_done}
        for key in self.keys:
            if key not in done and self.rules.step(key) is None:
                self.why = f"{key} has not been tried"
                self.tried_at[key].add(self.at)
                return Act(key)
        # A key that took her nowhere may have had a wall before it: it is tried again from other places.
        if self.body is not None and self.held is None:
            for key in self.keys:
                if self.rules.step(key) is None and key not in self.rules.turns | self.rules.hands_on and self.at not in self.tried_at[key] and len(self.tried_at[key]) < TRIED_AT \
                        and not any(did for (used, _met), did in self.rules.used.items() if used == key):
                    self.why = f"{key} may have been stopped before"
                    self.tried_at[key].add(self.at)
                    return Act(key)
        return None

    def _see_which_is_hers(self) -> Act | None:
        """Where she does not know any more which thing is hers, and her keys have taken one about: what goes at a key is."""
        if self.body is not None:
            return None
        here = self.tried.get(self.state(self.picture), {})
        key = next((key for key in self.keys if self.rules.steps.get(key) and Act(key) not in here), None)
        if key is None:
            return None
        self.why = "which thing is hers now"
        return Act(key)

    def _meet_what_is_new(self) -> Act | None:
        """Go into the nearest place of which she does not know whether it can be gone into. What an act of hers opens is not one: she knows
        how it lets her through, and how it looks when it is not open says little that would help her."""
        return self._go_where_she_does_not_know(lambda world, was, key: not world.opens_otherwise(was, key), "a kind of place nothing of hers has met")

    def _meet_what_is_shut_for_now(self) -> Act | None:
        """The same with what an act of hers opens, where nothing else is left."""
        return self._go_where_she_does_not_know(lambda _world, _was, _key: True, "what may let her through as it is")

    def _go_where_she_does_not_know(self, which: Callable[[World, Standing, str], bool], why: str) -> Act | None:
        if self.body is None:
            return None
        world, now, _numbers = self._world()
        # A kind of thing she has not been on is still to be seen, though its place looks like another.
        world = replace(world.afresh(), by_its_look=False)
        done, keys = self.tried.get(self.state(self.picture), {}), self._keys_that_go()

        def not_known(was: Standing, _then: Standing, key: str, sure: bool) -> bool:
            return not sure and not (was == now and Act(key) in done) and which(world, was, key) and not self._comes_on_her_own(was.at, key)

        way = world.way(now, keys, not_known)
        shoves = [world.has_shoved(was, then) for was, then in pairwise([now, *(then for _key, then in way or ())])]
        if way and any(shoves) and not shoves[-1]:
            # To the same place past what goes before her, where there is a way past it: what she does not know is there, and not of what
            # she shoves.
            there = way[-1][1].at
            way = world.way(now, keys, lambda was, then, key, sure: then.at == there and not_known(was, then, key, sure), stays=True) or way
        return self._take(way, why)

    def _try_what_is_only_likely(self) -> Act | None:
        """Go into the nearest thing that she takes to keep her out for no more than its colours, those of others that did."""
        if self.body is None or self.held is not None:
            return None
        world, now, _numbers = self._world()
        there = [(kind, at) for kind, at in self.things if kind not in self.rules.solid and kind not in self.rules.alive and kind not in self.rules.deadly
                 and self.rules.lets_onto(kind) is False and self.rules.opening.lets_in(kind, self.rules.taken_now) is None]
        if not there:
            return None

        def into(was: Standing, then: Standing, key: str, _sure: bool) -> bool:
            step = self.rules.step(key)
            return step is not None and was.at == then.at and any(self.hers.meets((was.at[0] + step[0], was.at[1] + step[1]), kind, at) for kind, at in there)

        return self._take(world.way(now, [key for key in self.keys if self.rules.step(key)], into), "what may let her in after all")

    def _try_again_what_kept_her_out(self) -> Act | None:
        """Go into a colour that has kept her out, where she has taken something since that she had not then: of what there is least first."""
        if self.body is None or self.held is not None:
            return None
        rules = self.rules
        again = [colour for colour in rules.kept_out if colour not in rules.deadly and rules.opens(colour, self.ground) is False
                 and rules.opening.may_have_changed(square_of(colour), rules.taken_now)]
        for colour in sorted(again, key=lambda one: (int((self.picture == one).sum()), one)):
            world, now, _numbers = self._world()

            def into(was: Standing, then: Standing, key: str, _sure: bool, world: World = world, colour: int = colour) -> bool:
                step = rules.step(key)
                if step is None or was.at != then.at:
                    return False
                met = world.floor.met((was.at[0] + step[0], was.at[1] + step[1]))
                return colour in met and all(what == colour or what != EDGE and world.floor.lets_in(what) for what in met)

            if way := world.way(now, [key for key in self.keys if rules.step(key)], into):
                return self._take(way, "what kept her out before she had what she has now")
        return None

    def _may_let_her_through(self, kind: Shape, key: str) -> bool:
        """Whether what kept her out may do otherwise by that key. What stayed where it was with room behind it does not go before her, and may
        still let her through the other way; from the sides too, where she has met what lets her in by one key and not by another."""
        did = self.stayed_put.get((self.hers, kind), set())
        return not did or bool(self.rules.gates) and key not in did

    def _from_the_other_way(self, kind: Shape, key: str) -> bool:
        """Whether it lay there as the stage began, and has kept her out by the one key alone that goes the other way."""
        down, across = self.rules.step(key) or (0, 0)
        if self._is_of_the_walls(kind) or not any(one == kind for one, _at in self.things_first):
            return False
        return self.stayed_put.get((self.hers, kind), set()) == {other for other in self.keys if self.rules.step(other) == (-down, -across)} != set()

    def _try_it_from_another_side(self) -> Act | None:
        """Against a thing no larger than a place that kept her out while something stood behind it, or that lets her in by some keys and not
        by others: with room there it may go, or let her through."""
        return self._go_against_it(self._may_let_her_through)

    def _try_it_the_other_way(self) -> Act | None:
        """Against what she has come to from one side only, from the side over against it. It may let her through that way."""
        return self._go_against_it(self._from_the_other_way)

    def _go_against_it(self, by: Callable[[Shape, str], bool]) -> Act | None:
        if self.body is None or self.held is not None:
            return None
        most = max(self.hers.tall, self.hers.wide, self.rules.stride)
        keys = {key: step for key in self.keys if (step := self.rules.step(key))}
        # Of these she can tell where they will be. What only slides about as she does is no less in the way for that.
        goes = {kind for kind in self.rules.alive if kind in self.rules.ways and self.rules.ways[kind].way is not None}
        room = {(number, key) for number, (kind, at) in enumerate(self.things) for key, step in keys.items()
                if kind in self.rules.solid and kind not in self.rules.pushed and by(kind, key)
                and max(kind.tall, kind.wide) <= most and self._has_room_behind(kind, at, step, but_for=goes)}
        if not room:
            return None
        world, now, _numbers = self._world()

        def against(was: Standing, then: Standing, key: str, _sure: bool) -> bool:
            if key not in keys or was.at != then.at:
                return False
            met = self._on_the_way(self.hers, was.at, keys[key])
            if len(met) != 1 or (met[0], key) not in room:
                return False
            # What goes about may stand behind it at one act and not at the next.
            (kind, at), (down, across) = self.things[met[0]], keys[key]
            return world.where_others_are(was).isdisjoint(kind.squares((at[0] + down, at[1] + across)))

        # It hangs on where the others are by then, so they are not left out at first.
        way = world.way(now, list(keys), against, leads=True)
        return self._take(way, "what kept her out, from where it has room to go") if way else None

    def _bring_what_comes_with_her(self) -> Act | None:
        """What goes with her once she is on it: with one, to where it belongs, and with none, onto the next that is not there yet."""
        # What fills the row of what she has to go on with is used up as she takes it, and does not come along.
        fills = self.running_down.fills
        kinds, kind = {one for one in self.with_her.kinds if one not in fills}, None if self.with_her.now in fills else self.with_her.now
        if self.body is None or not kinds:
            return None
        home = {place for one, at in self.things if any(one in places for places in self.with_her.places.values()) for place in one.squares(at)}
        left = [(one, at) for one, at in self.things if one in kinds and home.isdisjoint(one.squares(at))]
        # One that she has just come onto will come.
        kind = kind or next((one for one, at in left if one.squares(at).keys() <= self.hers.all_of_it(self.at)), None)
        if kind is not None:
            for places in self.with_her.belongs(kind, (one for one, _at in self.things)):
                if act := self._go_to_one([(one, at) for one, at in self.things if one in places], "where what is with her belongs"):
                    return act
            return None
        return self._go_to_one(left, "the next that comes with her")

    def _go_to_one(self, those: list[tuple[Shape, Place]], why: str) -> Act | None:
        """The nearest way she knows onto one of those things, whether she has been on it or not."""
        spots = {place for kind, at in those for place in kind.squares(at)}
        if not spots:
            return None
        world, now, _numbers = self._world()
        return self._take(world.way_there(now, self._keys_that_go(), lambda _was, then, _key, _sure: not spots.isdisjoint(self._hers_then(then))), why)

    def _go_onto(self, wanted: Callable[[Shape | int], bool], why: str, but: Collection[tuple[Hashable, ...]] | None = None, swings: str = "",
                 spared: bool = True) -> Act | None:
        """The nearest way she knows onto something she has not been on since the stage began, and not where it is known what ``swings`` by it,
        whatever she looks like. With ``but`` she has been on it, and goes again if things would not stand there as they do in any of those."""
        if self.body is None:
            return None
        world, now, numbers = self._world()
        spared_for_later = self.running_down.fills - {what for onto in self.ended_on for what in onto} if spared else set()
        spots = {place for kind, at in self.things if wanted(kind) and kind not in spared_for_later and (but or at not in self.been) and not kind.colours <= self.clock.harms
                 and (swings, self.hers.in_the_middle_of(kind, at)) not in self.swings.done and not (swings and self._is_held_down(kind, at)) for place in self._all_of_its_place(kind, at)}
        spots |= {(int(down), int(across)) for colour in np.unique(self.still) if colour != self.ground and wanted(int(colour))
                  for down, across in zip(*np.nonzero(self.still == colour), strict=True) if but or (int(down), int(across)) not in self.stood}
        # Where one stands for her there is nothing to be come onto.
        spots -= self._on_her_own()
        if not spots:
            return None
        moving = self._keys_that_go()
        if self.rules.by_look.holds:
            looking = self.rules.by_look.ended_as if but is not None else set()
            return self._take(world.way_there(now, moving, lambda was, then, _key, _sure: (then.at, then.look) != (was.at, was.look) and not spots.isdisjoint(
                self._hers_then(then)) and (not looking or then.look in looking) and self._as_things_would_be(then, numbers) not in (but or ()), somewhere=not but), why)
        # What she stands on already she comes onto by leaving it first.
        way = world.way_there(now, moving, lambda was, then, _key, _sure: then.at != was.at and not spots.isdisjoint(self._hers_then(then)), somewhere=not but)
        return None if way and but and self._as_things_would_be(way[-1][1], numbers) in but else self._take(way, why)

    def _is_held_down(self, kind: Shape, at: Place) -> bool:
        """Whether what swings something by a thing lying on it has one on it already: to come onto it now would only take that off."""
        return (LAID, kind) in self.swings.kinds and any(
            (other in self.rules.pushed or other in self.rules.carried) and not kind.squares(at).keys().isdisjoint(other.squares(where))
            for other, where in self.things if (other, where) != (kind, at))

    def _look_as_it_lets_her_in(self) -> Act | None:
        """Where something keeps her out as she looks: onto what makes her look as she did when the same let her in."""
        return self._look_otherwise(True, "what makes her look as it lets her in")

    def _look_as_she_has_not_there(self) -> Act | None:
        """Where something keeps her out as she looks: onto what makes her look as she has not come to it yet."""
        return self._look_otherwise(None, "what makes her look as she has not come to it")

    def _go_on_where_she_ran_out(self) -> Act | None:
        """Straight to what she was about when what she goes on with ran out, by what made her look as she did then. What she went out of her
        way for before that is left out."""
        if self.was_about is None or self.body is None or self.held is not None:
            return None
        look, about = self.was_about
        if self.body != look:
            act = self._go_to_one([(kind, at) for kind, at in self.things if self.rules.changes_her.get(kind) == look], "what makes her look as she did when it ran out")
        else:
            act, self.by = getattr(self, about)(), about
        if act is None:
            self.was_about = None
        return act

    def _look_otherwise(self, lets: bool | None, why: str) -> Act | None:
        shut = {kind for kind, _at in self.things if kind in self.rules.solid}
        if self.body is None or not shut:
            return None
        these = {kind for kind, look in self.rules.changes_her.items() if look != self.body and any(self._would_let_her_in(look, one) is lets for one in shut)}
        return self._go_to_one([(kind, at) for kind, at in self.things if kind in these], why) if these else None

    def _would_let_her_in(self, look: Shape, kind: Shape) -> bool | None:
        """Whether a thing lets her in when she looks like that, as far as is known."""
        rules, now = self.rules, (self.rules.kept_out, self.rules.solid, self.rules.let_in, self.rules.entered)
        try:
            rules.kept_out, rules.solid, rules.let_in, rules.entered = self.as_she_looked.get(look, (Counter(), set(), Counter(), set()))
            return rules.lets_onto(kind)
        finally:
            rules.kept_out, rules.solid, rules.let_in, rules.entered = now

    def _go_in_the_turn_shown(self) -> Act | None:
        """Where things she cannot come to stand in a line, and one like each of them lies about: onto those, in the turn of the line."""
        if self.body is None:
            return None
        self.why = "the next in the turn that is shown"
        for line in self._lines():
            there = [[(kind, at) for kind, at in self.things if kind == one[0] and (kind, at) not in line] for one in line]
            left = [found for found in there if found]
            if not left or any(len(found) > 1 for found in there) or len(left) < len(line) - self.gone_in_turn(line, there):
                continue
            (kind, at), others = left[0][0], {found[0][0] for found in left[1:]}
            deadly = self.rules.deadly
            try:
                # To come onto another on the way would be out of turn.
                self.rules.deadly = deadly | others
                world, now, _numbers = self._world()
                squares = set(kind.squares(at))

                def onto_it(_was: Standing, then: Standing, _key: str, _sure: bool, squares: set[Place] = squares) -> bool:
                    return not squares.isdisjoint(self._hers_then(then))

                way = world.way_there(now, self._keys_that_go(), onto_it)
            finally:
                self.rules.deadly = deadly
            act = self._take(way, "the next in the turn that is shown")
            if act is not None:
                return act
        return None

    @staticmethod
    def gone_in_turn(line: list[tuple[Shape, Place]], there: list[list[tuple[Shape, Place]]]) -> int:
        """How many of the line, from its first on, have none like them left."""
        return next((number for number, found in enumerate(there) if found), len(line))

    def _lines(self) -> list[list[tuple[Shape, Place]]]:
        """Three things or more, each of another colour, that stand in a row or a column at like steps and that she cannot come to."""
        found = []
        for side in (0, 1):
            rows: dict[tuple[int, int, int], list[tuple[Shape, Place]]] = {}
            for kind, at in self.things:
                rows.setdefault((at[side], kind.tall, kind.wide), []).append((kind, at))
            for row in rows.values():
                row.sort(key=lambda one: one[1])
                steps = {two[1][1 - side] - one[1][1 - side] for one, two in zip(row, row[1:], strict=False)}
                if len(row) >= A_LINE and len({kind for kind, _at in row}) == len(row) and len(steps) == 1:
                    found.append(row)
        if not found:
            return []
        world, now, _numbers = self._world()
        moving = self._keys_that_go()

        def shut(row: list[tuple[Shape, Place]]) -> bool:
            squares = {place for kind, at in row for place in kind.squares(at)}
            return world.way(now, moving, lambda _was, then, _key, _sure: not squares.isdisjoint(self._hers_then(then))) is None

        return [row for row in found if shut(row)]

    def _one_of(self, onto: frozenset[Shape | int]) -> Callable[[Shape | int], bool]:
        return lambda what: what in onto and what not in self.rules.pushed

    def _go_where_the_last_ended(self) -> Act | None:
        """Onto what she came onto as an earlier stage ended, or what is most like it. Of what goes when she runs against it, where it
        went is what ended the stage."""
        as_it_is = self._as_things_are() if self.not_yet and self.body is not None else ()
        for onto in reversed(self.ended_on):
            if (onto, as_it_is) in self.not_yet:
                continue
            but = {how for one, how in self.not_yet if one == onto}
            act = self._go_onto(self._one_of(onto), "what she was on when the last stage ended", but)
            if act is not None:
                return act
        return None

    def _lead_it_there(self) -> Act | None:
        """Lead what goes after her, or drive what goes from her, onto what it was on as an earlier stage ended, she being where she
        was then."""
        return self._lead([*reversed(self.led), *((kind, what, frozenset()) for kind, what, onto in reversed(self.led) if onto)],
                          "led to where it was when the last stage ended") or self._lead(self._one_on_each(), "one on each of them at one time")

    def _one_on_each(self) -> list[tuple[Shape, Shape | int, frozenset[Shape | int]]]:
        """Where there are several of what a stage has ended on, or others cut like it, and she on one has ended nothing here: another
        that goes about on one, and she on one."""
        tried, many = {onto for onto, _how in self.not_yet}, Counter(kind for kind, _at in self.things)
        others = [kind for kind in many if kind in self.rules.alive and self.rules.ways[kind].way is not None]
        return [(one, like, frozenset({what})) for onto in reversed(self.ended_on) if onto in tried for what in onto if isinstance(what, Shape)
                for like in sorted((kind for kind in many if kind.outline == what.outline), key=lambda kind: kind != what)
                if like != what or many[what] > 1 for one in others if one != like]

    def _lead_it_to_what_is_there(self) -> Act | None:
        """The same onto each kind of thing it has not been led to yet, to see what comes of it."""
        kinds = {kind for kind, _at in self.things}
        return self._lead([(one, what, frozenset()) for one in kinds if one in self.rules.alive for what in kinds - {one} if what not in self.rules.alive
                           and (one, what) not in self.led_in_vain], "what goes about by itself, led to something")

    def _lead(self, ends: list[tuple[Shape, Shape | int, frozenset[Shape | int]]], why: str) -> Act | None:
        if self.body is None:
            return None
        for kind, what, onto in ends:
            spots, hers = self._where_it_lies(what), {place for one in onto for spot in self._where_it_lies(one) for place in spot}
            led = frozenset(number for number, (one, _at) in enumerate(self.things) if one == kind)
            if not led or not spots or (onto and not hers) or self.rules.ways[kind].way is None:
                continue
            there = sum(any(not spot.isdisjoint(kind.squares(self.things[number][1])) for number in led) for spot in spots)
            if not onto and there == min(len(spots), len(led)):
                self.led_in_vain.add((kind, what))
                continue
            world, now, _numbers = self._world(led=led)
            if (way := self._way_to_lead(world, now, kind, spots, there, hers)) and (act := self._take(way, why)) is not None:
                return act
            if not onto and way is None:
                self.led_in_vain.add((kind, what))
        return None

    def _see_when_it_goes(self) -> Act | None:
        """Something went as she did what takes her nowhere. She does the same from other places in line with it, until she knows when it goes."""
        if self.body is None:
            return None
        for kind, at in self.things:
            goes = self.rules.ways[kind] if kind in self.rules.alive else None
            if goes is None or goes.way is not None or not goes.keys or goes.goes_all_the_time:
                continue
            world, now, _numbers = self._world()
            in_line, its_ways = When("in line"), goes

            def lets(to: Place, kind: Shape = kind) -> bool:
                return self._lets(kind, to)

            # What went as she pressed something is no key to press again from elsewhere.
            for key in sorted(goes.keys.intersection(self.keys)):
                def may_go(_was: Standing, then: Standing, _key: str, _sure: bool, at: Place = at, seen: HowAnotherGoes = its_ways, key: str = key,
                           lets: Callable[[Place], bool] = lets, in_line: When = in_line) -> bool:
                    by = at[0] - then.at[0], at[1] - then.at[1]
                    return abs(by[0]) + abs(by[1]) > seen.far and (key, by) not in seen.asked and in_line.holds(at, then.at, seen.far, lets, key)

                if sum(one == key for one, _by in goes.asked) >= MOST_ASKED:
                    continue
                way = [] if may_go(now, now, "", True) else world.way(now, self._keys_that_go(), may_go)
                if way is not None:
                    self.why = "when it goes"
                    self.plan.extend([*((Act(one), then.at) for one, then in way), (Act(key), way[-1][1].at if way else now.at)])
                    return self._go_on()
        return None

    def _where_it_lies(self, what: Shape | int) -> list[set[Place]]:
        """The squares of each such thing, or all of those of such a colour."""
        if isinstance(what, Shape):
            return [self._all_of_its_place(one, at) for one, at in self.things if one == what]
        there = {(int(down), int(across)) for down, across in zip(*np.nonzero(self.still == what), strict=True)}
        return [there] if there else []

    def _way_to_lead(self, world: World, now: Standing, kind: Shape, spots: list[set[Place]], there: int, hers: set[Place]) -> list[tuple[str, Standing]] | None:
        """The fewest keys after which more of the spots than now have on them one of what goes about by itself, and she is on one of hers,
        where there are any. Where they all were already, so they are to stay."""
        led, far = [number for number, one in enumerate(world.movers) if one == kind], max(self.rules.ways[kind].far, 1)
        if not led:
            return None
        wanted = min(there + 1, len(spots), len(led))
        about = [(min(down for down, _ in spot), max(down for down, _ in spot), min(across for _, across in spot), max(across for _, across in spot))
                 for spot in spots]

        def on_them(then: Standing) -> int:
            lie = [kind.squares(then.others[number]).keys() for number in led]
            return sum(any(not spot.isdisjoint(one) for one in lie) for spot in spots)

        def left(then: Standing) -> float:
            """How far the nearest of them is from a spot that has none on it."""
            off = [min(max(top - down - kind.tall + 1, down - low, west - across - kind.wide + 1, across - east, 0) for down, across in (then.others[number] for number in led))
                   for top, low, west, east in about]
            return sorted(off)[wanted - 1] / far

        return world.way(now, self._keys_that_go(), lambda _was, then, _key, sure: sure and on_them(then) >= wanted
                         and (not hers or not hers.isdisjoint(self._hers_then(then))), left=left, leads=True)

    def _on_her_own(self) -> set[Place]:
        """Where ones stand for her."""
        return {place for at in self.in_her_place.stand for place in self.hers.squares(at)}

    def _comes_on_her_own(self, at: Place, key: str) -> bool:
        """Whether the key takes her against one that stands somewhere for her: that is nothing new."""
        step = self.rules.step(key)
        return bool(self.in_her_place.stand) and step is not None and not self._on_her_own().isdisjoint(self.hers.squares((at[0] + step[0], at[1] + step[1])))

    def _go_and_see_what_changed(self) -> Act | None:
        """Into the nearest place that an act of hers changed and she has not been at since, by a way on which it stays as it is: a gate that
        shuts as she leaves the plate is no news once she has left it."""
        if self.body is None or not self.changed_elsewhere.news:
            return None
        world, now, _numbers = self._world()
        swung = {frozenset(piece): number for number, piece in enumerate(self.swings.pieces)}
        # What one that stands for her holds open she has it stand there for, and has been told of.
        held = {number for at in self.in_her_place.stand for number in self.swings.brings.get((ONTO, at), ())}
        spots = [(piece, swung.get(piece)) for piece in self.changed_elsewhere.news if swung.get(piece) not in held]
        done = self.tried.get(self.state(self.picture), {})

        def into(was: Standing, then: Standing, key: str, _sure: bool) -> bool:
            step = self.rules.step(key)
            if step is None or (was == now and Act(key) in done):
                return False
            hers = self.hers.squares((was.at[0] + step[0], was.at[1] + step[1])).keys()
            return any(not piece.isdisjoint(hers) and (number is None or was.shows[number:number + 1] == now.shows[number:number + 1]) for piece, number in spots)

        if (way := world.way_there(now, self._keys_that_go(), into)) is None and self._may_pass_one():
            # The one way there may be through one that goes about.
            self.rules.passes_them = True
            world, now, _numbers = self._world()
            return self._past_it(world.way_there(now, self._keys_that_go(), into))
        return self._take(way, "what an act of hers changed")

    def _do_what_swung_something(self) -> Act | None:
        """To a thing of a kind that has swung something elsewhere, in this stage or another, and has not been tried where it is now.
        What did so for something she brought there is left to bringing it."""
        if self.body is None:
            return None
        world, now, _numbers = self._world()
        moving = self._keys_that_go()
        for how in {how for how, _what in self.swings.kinds} - AS_SHE_DOES.keys() - {self.as_a_press}:
            kinds = {what for was, what in self.swings.kinds if was == how}
            if how in (ONTO, OFF) and (act := self._go_onto(kinds.__contains__, "what swung something elsewhere", swings=how)) is not None:
                return act
            if how in (ONTO, OFF):
                continue

            def at_one(was: Standing, then: Standing, pressed: str, _sure: bool, how: str = how, kinds: set[Any] = kinds) -> bool:
                step = self.rules.step(pressed)
                if step is None or was.at != then.at or was.held is not None:
                    return False
                if (how, to := (was.at[0] + step[0], was.at[1] + step[1])) in self.swings.done:
                    return False
                met = {world.floor.kinds.get(what, what) for what in world.floor.met(to)}
                return not kinds.isdisjoint(met if (ahead := world.ahead(then)) is None else {*met, world.kinds[ahead]})
            way = world.way_there(now, moving, at_one, somewhere=False)
            if way:
                return self._take(way if how == INTO else [*way, (how, way[-1][1])], "what swung something elsewhere")
        return None

    def _take_what_can_be_taken(self) -> Act | None:
        return self._go_onto(self.rules.taken.__contains__, "what goes when she comes onto it")

    def _go_to_each_thing(self) -> Act | None:
        # What she shoves is not there any more when she comes to where it was.
        other = self.rules.changes_her.keys() | self.rules.pushed
        # What lies in a place where she can stand is no wall, whatever its colour.
        walls = [(kind, at) for kind, at in self.things if self._is_of_the_walls(kind)] if self.body is not None else []
        leaves_room = {kind for kind, at in walls if self._leaves_her_room(kind, at)}
        return self._go_onto(lambda what: isinstance(what, Shape) and what not in other and (what in leaves_room or not self._is_of_the_walls(what)),
                             "a thing she has not been on")

    def _leaves_her_room(self, kind: Shape, at: Place) -> bool:
        """Whether she could stand in the place it lies in without touching it."""
        own, all_of_it = kind.squares(at).keys(), self._all_of_its_place(kind, at)
        if len(all_of_it) == len(own) or (size := self._a_place()) is None:
            return False
        first, off = min(all_of_it), self._place_of((0, 0), size)
        there = first[0] - off[0], first[1] - off[1]
        return self.hers.squares(there).keys().isdisjoint(own) and self._world()[0].floor.opens(there) is not False

    def _is_of_the_walls(self, what: Shape) -> bool:
        """Whether it is only a piece of what has kept her out all over."""
        return all(self.rules.kept_out[colour] and not self.rules.let_in[colour] for colour in what.colours)
