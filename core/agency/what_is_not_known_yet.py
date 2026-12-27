"""What she does in a world that waits to find out how it goes: a key not tried, a kind of thing not met, a place not been at.

What is not known yet is taken to be possible, so the first thing her plan runs into is the next thing she learns (optimism where
nothing is known: R-max, Brafman and Tennenholtz, 2002).

Nothing here knows a game.
"""
from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from math import ldexp

import numpy as np

from core.agency.a_way_over_all_of_it import lay_it_all_on, onto_them_all, over_all_of_it
from core.agency.how_a_waiting_world_goes import World
from core.agency.the_rules_of_a_waiting_world import EDGE, WAYS, Place, Shape, Standing
from core.agency.what_goes_on_there import a_bar_at_the_edge
from core.agency.what_is_new_to_her import TriesWhatIsNew
from core.agency.what_is_there import A_CELL, A_PART, A_THING, STILL_KNOWN, Act
from core.agency.what_presses_send import SMALLEST
from core.agency.what_she_does_there import COMING
from core.perception.a_picture_that_waits import Patch, lies_on, patches

__all__ = ["FindsOut"]

logger = logging.getLogger(__name__)

#: How many things of a colour have to have given nothing before another of that colour is nothing new, and how often one place, before it is not one that answers.
SEVERAL = 3
#: From where on one act is as unlikely to do something as another.
UNLIKELY = 6
#: How many times its size from a button another may stand.
NEXT_TO = 4


class LeftToVisit:
    """Which of the things she wants she has not been on, for one standing after another on the ways she looks at.

    What is left after a step is what was left before it, without what she came onto. So a trail is gone over whole only where the
    looking begins. Gone over again for each of thirty thousand standings, one act took more than forty minutes."""

    def __init__(self, wanted: Sequence[tuple[Shape, Place]], tall: int, wide: int) -> None:
        self.wanted, self.tall, self.wide = wanted, tall, wide
        self._left: dict[Standing, tuple[int, ...]] = {}

    def after(self, then: Standing, was: Standing | None = None) -> tuple[int, ...]:
        """The numbers of those left once she stands so, having stood as ``was`` the step before."""
        if then not in self._left:
            self._left[then] = (self._without((then.at,), self._left[was]) if was in self._left
                                else self._without((*then.trail, then.at), range(len(self.wanted))))
        return self._left[then]

    def far(self, then: Standing, one: int) -> int:
        """How far off the thing of that number is."""
        kind, at = self.wanted[one]
        return (max(at[0] - then.at[0] - self.tall + 1, then.at[0] - at[0] - kind.tall + 1, 0)
                + max(at[1] - then.at[1] - self.wide + 1, then.at[1] - at[1] - kind.wide + 1, 0))

    def _without(self, places: Iterable[Place], of: Iterable[int]) -> tuple[int, ...]:
        return tuple(one for one in of if not any(self._is_on(place, one) for place in places))

    def _is_on(self, place: Place, one: int) -> bool:
        kind, at = self.wanted[one]
        return at[0] < place[0] + self.tall and place[0] < at[0] + kind.tall and at[1] < place[1] + self.wide and place[1] < at[1] + kind.wide


class FindsOut(TriesWhatIsNew):
    """One such world, and what in it she has not found out."""

    def _see_for_herself(self) -> Act | None:
        """Onto what she has only likened to something that keeps her out, and has never come against."""
        if self.body is None or not (likened := {kind for kind, _at in self.things if self.rules.is_only_likened(kind)}):
            return None
        self.rules.to_be_seen |= likened
        return self._go_onto(lambda what: what in likened, "a thing only likened to what keeps her out")

    def _take_it_where_it_goes(self) -> Act | None:
        """She has a colour on her that she did not have as the stage began: onto what is of that colour, and is not of what she took it from."""
        fresh = frozenset() if self.body is None else self.body.colours - self.came_as
        return self._go_onto(lambda what: isinstance(what, Shape) and bool(what.colours & fresh) and what not in self.rules.taken,
                             "a thing of the colour she has on her now") if fresh else None

    def _take_them_all_at_one_go(self) -> Act | None:
        """Where every place she leaves closes behind her: the way that comes onto everything she takes before it is shut in. The same
        where she has a tail."""
        if self.body is not None and self.rules.tail is not None and self._goes_from_place_to_place():
            return self._take_them_all_with_her_tail()
        if self.body is None or not self.rules.closes_behind(self.ground):
            return None
        kinds = self.rules.taken | {what for onto in self.ended_on for what in onto if isinstance(what, Shape)}

        def at_one_go() -> list[tuple[str, Standing]] | None:
            wanted = [(kind, at) for kind, at in self.things if kind in kinds]
            world, now, _numbers = self._world()
            tall, wide = self.hers.tall, self.hers.wide
            step = max((abs(by[0]) + abs(by[1]) for key in self.keys if (by := self.rules.step(key))), default=1)

            left = LeftToVisit(wanted, tall, wide)
            moving = [key for key in self.keys if self.rules.step(key)]
            return world.way(now, moving, lambda was, then, _key, _sure: not left.after(then, was),
                             left=lambda then: max(max((left.far(then, one) for one in left.after(then)), default=0) / step, len(left.after(then)))) if wanted else None

        way = at_one_go()
        if way:
            return self._take(way, "all of them at one go")
        return self._again_if(lambda: at_one_go() is not None)

    def _take_them_all_with_her_tail(self) -> Act | None:
        """Everything she takes, on one way that never crosses her own tail. Where nothing is left to take: the whole of her tail onto
        a floor that is not like the rest, the smallest first."""
        def at_one_go() -> list[tuple[str, Standing]] | None:
            world, now, _numbers = self._world()
            tail = now.trail if isinstance(now.trail, tuple) else ()
            beside = self._where_her_steps_take_her(world, now.at)
            wanted = frozenset(place for kind, at in self.things if kind in self.rules.taken for place in beside
                               if place[0] <= at[0] < place[0] + self.hers.tall and place[1] <= at[1] < place[1] + self.hers.wide)
            keys = None
            if wanted:
                keys = onto_them_all(beside, now.at, tail, wanted, self.rules.grows, False) or onto_them_all(beside, now.at, tail, wanted, self.rules.grows)
            elif tail and not any(kind in self.rules.taken for kind, _at in self.things):
                floors: dict[int, set[Place]] = {}
                for place in {*beside, *tail}:
                    if (floor := self._floor_there(place)) is not None and floor != self.ground:
                        floors.setdefault(floor, set()).add(place)
                for floor, places in sorted(floors.items(), key=lambda one: (len(one[1]), one[0])):
                    if places.issuperset(tail):
                        self.lain_on.add((floor, len(tail)))
                    if keys is None and len(places) >= len(tail) and (floor, len(tail)) not in self.lain_on:
                        keys = (lay_it_all_on(beside, now.at, tail, frozenset(places), False)
                                or lay_it_all_on(beside, now.at, tail, frozenset(places)))
            way = []
            for key in keys or ():
                down, across = self.rules.step(key) or (0, 0)
                now = now._replace(at=(now.at[0] + down, now.at[1] + across), trail=(*tail, now.at)[1:] if tail else now.trail)
                tail = now.trail if isinstance(now.trail, tuple) else ()
                way.append((key, now))
            return way or None

        way = at_one_go()
        return self._take(way, "her whole tail, at one go") if way else self._again_if(lambda: at_one_go() is not None)

    def _walk_over_all_of_it(self) -> Act | None:
        """Where every place she leaves closes behind her, and nothing is left there to take: one way over the whole of the floor."""
        if self.body is None or not self.rules.closes_behind(self.ground):
            return None
        if not self._goes_from_place_to_place():
            return None

        def at_one_go() -> list[tuple[str, Standing]] | None:
            world, now, _numbers = self._world()
            way = []
            for key in over_all_of_it(self._where_her_steps_take_her(world, now.at), now.at) or ():
                now, _sure = world.after(now, key)
                way.append((key, now))
            return way or None

        way = at_one_go()
        return self._take(way, "over all of the floor at one go") if way else self._again_if(lambda: at_one_go() is not None)

    def _where_her_steps_take_her(self, world: World, start: Place) -> dict[Place, dict[str, Place]]:
        """Every place she can come to from there, each with where the keys take her from it."""
        steps = {key: step for key in self.keys if (step := self.rules.step(key))}
        beside: dict[Place, dict[str, Place]] = {}
        ahead = [start]
        while ahead:
            at = ahead.pop()
            if at not in beside:
                beside[at] = {key: to for key, (down, across) in steps.items() if world.floor.opens(to := (at[0] + down, at[1] + across)) is not False}
                ahead += beside[at].values()
        return beside

    def _keys_for_there(self) -> list[str]:
        """The keys that take her nowhere, where such a key is for what is under her: she goes from place to place, and holds nothing."""
        if self.body is None or self.held is not None or self.rules.by_look.holds or not self._goes_from_place_to_place():
            return []
        if self.does_there.under is None:
            self.does_there.begin(self.picture, self.at, self._her_size(), self.ground)
        return [key for key in self.keys if key not in WAYS and key not in self.rules.hands_on and key != self.in_her_place.key and self.rules.step(key) is None]

    def _try_it_on_what_she_is_on(self) -> Act | None:
        """A key that has not been pressed on the kind of thing she stands on, she looking as she does."""
        if not (keys := self._whose_use_is_not_known(self._keys_for_there())):
            return None
        key = self.does_there.untried(self.picture, self.at, self._her_size(), keys, self.ground)
        if key is None or (act := self._unless_in_a_ring(Act(key))) is None:
            return None
        self.why = f"{key} has not been tried standing on that"
        return act

    def _whose_use_is_not_known(self, keys: list[str]) -> list[str]:
        """Without those that take hold of what is beside her: such a key has its use, and what it ends is ended by where the thing lies."""
        return [key for key in keys if key not in self.holds_beside]

    def _do_there(self, to_the_end: bool, why: str) -> Act | None:
        keys = self._keys_for_there()
        if not (keys := keys if to_the_end else self._whose_use_is_not_known(keys)):
            return None
        world, now, _numbers = self._world()
        beside = {at: list(to.values()) for at, to in self._where_her_steps_take_her(world, now.at).items()}
        found = self.does_there.next(self.picture, self.at, self._her_size(), keys, self.ground, beside, self.counts, to_the_end)
        if found is None:
            return None
        (place, key), self.why = found, why
        if place == self.at:
            return Act(key)
        way = world.way_there(now, self._keys_that_go(), lambda _was, then, _key, _sure: then.at == place)
        return self._take([*way, (key, way[-1][1])] if key != COMING else way, why) if way else None

    def _do_there_what_ended_the_last(self) -> Act | None:
        """Fetch what it takes, and use it where it ended the last stage."""
        return self._do_there(True, "a key used where it ended the last stage")

    def _do_beside_what_ended_the_last(self) -> Act | None:
        """Use a key beside the kind of thing that it ended the last stage beside, once it is as it was then, fetching what that takes."""
        if not self.does_beside.ended or not (keys := self._whose_use_is_not_known(self._keys_for_there())):
            return None
        world, now, _numbers = self._world()
        beside = {at: list(to.values()) for at, to in self._where_her_steps_take_her(world, now.at).items()}
        found = self.does_beside.next(self.picture, self.at, self._her_size(), keys, self._where_things_stand(), beside)
        if found is None:
            return None
        (place, key), self.why = found, "a key used beside what it ended the last stage beside"
        if place == self.at:
            return Act(key)
        way = world.way_there(now, self._keys_that_go(), lambda _was, then, _key, _sure: then.at == place)
        return self._take([*way, (key, way[-1][1])], self.why) if way else None

    def _try_it_where_it_is_untried(self) -> Act | None:
        return self._do_there(False, "a key not tried there, she looking so")

    def _push_it_into_what_is_there(self) -> Act | None:
        """Push something into what keeps her out, colour or thing, and nothing has been pushed into yet. What there is most of is the
        wall of the place, and what is pushed against that may never come away from it: so what there is least of is tried first."""
        if self.body is None or not self.movable():
            return None
        stands = {kind.colours for number, (kind, _at) in enumerate(self.things) if kind in self.rules.solid and number not in self.movable()}
        undoes = {what for what in self.rules.deadly if isinstance(what, int) and what != EDGE}
        # What undoes her where it stands is as well worth trying as what does so wherever its colour is.
        undoes |= {colour for kind, _at in self.things if kind in self.rules.deadly - self.rules.alive and len(kind.colours) == 1 for colour in kind.colours}
        untried = {into for into in {*(frozenset({colour}) for colour in {*self.rules.kept_out, *undoes}), *stands} if not into <= self.rules.pushed_against}
        for into in sorted(untried, key=lambda colours: (not colours <= undoes, int(np.isin(self.picture, list(colours)).sum()), sorted(colours))):
            for number in self.movable():
                world, now, _numbers = self._world(number, into)
                # What runs over the floor need not fill the place it runs over.
                lies = world.lies_over if into <= undoes else world.lies_in
                if not any(lies(0, at, into) for at in world.within_reach(now, self.keys)):
                    continue

                def pushed_in(_was: Standing, then: Standing, _key: str, sure: bool, lies: Callable[[int, Place, frozenset[int]], bool] = lies,
                              into: frozenset[int] = into) -> bool:
                    return (sure or into <= undoes) and lies(0, then.things[0], into)

                way = world.way(now, self.keys, pushed_in)
                if way:
                    return self._take(way, "nothing has been pushed into that")
        return None

    def _cut_it_off(self) -> Act | None:
        """Push something into what runs over the floor, there where most is opened to her by what is then gone."""
        if self.body is None or not self.cut_off.runs_from or not self.movable():
            return None
        steps = [step for key in self.keys if (step := self.rules.step(key))]

        def comes_to(still: np.ndarray, things: list[tuple[Shape, Place]]) -> set[Place]:
            floor = self._floor_with(still, things, [])[0]
            been, edge = {self.at}, [self.at]
            while edge:
                here = edge.pop()
                for step in steps:
                    to = here[0] + step[0], here[1] + step[1]
                    if to not in been and floor.opens(to):
                        been.add(to)
                        edge.append(to)
            return been

        now_open, found = None, []
        for number in self.movable():
            kind, lies = self.things[number]
            for colour in self.cut_off.runs_from:
                if any(int(self.still[place]) == colour for place in kind.squares(lies)):
                    # That one stops it already.
                    continue
                world, now, _numbers = self._world(number, frozenset({colour}))
                now_open = comes_to(self.still, self.things) if now_open is None else now_open
                for at, far in world.within_reach(now, self.keys).items():
                    if at == lies or not world.lies_over(0, at, frozenset({colour})):
                        continue
                    things = [(kind, at) if other == number else one for other, one in enumerate(self.things)]
                    opened = len(comes_to(self.cut_off.without(self.still, self.ground, colour, (kind, at), things), things) - now_open)
                    if opened:
                        found.append((opened, far, number, colour, at))
        if not found:
            return None
        # Of those that open much the nearest will do.
        most = max(found)[0]
        _far, number, colour, at = min((far, number, colour, at) for opened, far, number, colour, at in found if opened >= A_PART * most)
        world, now, _numbers = self._world(number, frozenset({colour}))
        return self._take(world.way(now, self.keys, lambda _was, then, _key, _sure: then.things[0] == at), "what runs there is cut off by it")

    def _may_pass_one(self) -> bool:
        """Whether there is one that goes about here, and it is not known what comes of going on to where it was as it comes to where she was."""
        return not (self.body is None or self.rules.passes_them is not None or self.rules.met_where_it_was or self.rules.alive.isdisjoint(self.rules.deadly))

    def _pass_one_that_goes_about(self) -> Act | None:
        """Where something she has not been on is behind one that goes about in the only way there: through it, as each goes on to where the
        other was. It is not known that the stage is lost by that until it has been."""
        if not self._may_pass_one():
            return None
        moving = self._keys_that_go()
        lie = [set(kind.squares(at)) for kind, at in self.things if self.stood.isdisjoint(kind.squares(at)) and kind not in self.rules.alive
               and kind not in self.rules.pushed and self.rules.lets_onto(kind) is not False]

        def ways() -> list[list[tuple[str, Standing]] | None]:
            world, now, _numbers = self._world()
            return [world.way_there(now, moving, lambda was, then, _key, _sure, squares=squares: then.at != was.at and not squares.isdisjoint(self._hers_then(then)))
                    for squares in lie]

        as_it_is = ways() if lie else []
        if None not in as_it_is:
            return None
        self.rules.passes_them = True
        found = [way for before, way in zip(as_it_is, ways(), strict=True) if before is None and way]
        return self._past_it(min(found, key=len, default=None))

    def _pass_one_to_where_she_has_not_been(self) -> Act | None:
        """The same for the nearest place she has not been at, once there is none left that she can come to."""
        if not self._may_pass_one():
            return None
        self.rules.passes_them = True
        world, now, _numbers = self._world()
        return self._past_it(world.way_there(now, self._keys_that_go(), lambda _was, then, _key, _sure: then.at not in self.been and not self._has_stood_so(now, then), somewhere=False))

    def _past_it(self, way: list[tuple[str, Standing]] | None) -> Act | None:
        if not way:
            self.rules.passes_them = None
            return None
        logger.info("the only way there is through one that goes about: she tries it")
        return self._take(way, "past one that goes about")

    def _begin_again_for_what_she_left_behind(self) -> Act | None:
        """Where nothing is left to do from here but to walk over bare ground, and something that shows still, and that she has not been on, can no
        more be come to and could be as the stage began: the stage begun again, and to that first."""
        if self.body is None or self.held is not None:
            return None
        lie = [(kind, at) for kind, at in self.things_first if kind.shows(self.picture, at) >= STILL_KNOWN and self.stood.isdisjoint(kind.squares(at))
               and kind not in self.rules.alive and kind not in self.rules.pushed and self.rules.lets_onto(kind) is not False]
        if not lie:
            return None
        moving = self._keys_that_go()

        def way_onto(squares: set[Place], all_known: bool = False) -> list[tuple[str, Standing]] | None:
            world, now, _numbers = self._world()
            way = world.way_there(now, moving, lambda was, then, _key, _sure: then.at != was.at and not squares.isdisjoint(self._hers_then(then)))
            return None if way and all_known and not all(world.after(was, key)[1] for was, (key, _then) in zip([now, *(then for _key, then in way)], way, strict=False)) else way

        left = [squares for kind, at in lie if way_onto(squares := set(kind.squares(at))) is None]
        ways: list[list[tuple[str, Standing]]] = []

        def could() -> bool:
            ways.extend(way for squares in left if (way := way_onto(squares, all_known=True)) is not None)
            return bool(ways)

        act = self._again_if(could) if left else None
        if act is not None and not any(kind in self.rules.alive for kind, _at in self.things_first):
            # What goes about stands elsewhere as the stage begins than it does now: there she looks for the way when she is there.
            self.begins_with = tuple(Act(key) for key, _then in min(ways, key=len))
        return act

    def _go_everywhere(self) -> Act | None:
        """To the nearest place she has not stood at."""
        if self.body is None:
            return None
        world, now, _numbers = self._world()
        moving = self._keys_that_go()
        return self._take(world.way_there(now, moving, lambda _was, then, _key, _sure: then.at not in self.been and not self._has_stood_so(now, then), somewhere=False),
                          "a place she has not been at")

    def _try_a_key_on_what_is_new(self) -> Act | None:
        """Face what a key that moves nothing has not been pressed at yet, and press it."""
        if self.body is None:
            return None
        world, now, _numbers = self._world()
        moving = [key for key in self.keys if self.rules.step(key)]
        there: set[Shape | int] = {kind for kind, _at in self.things} | {int(colour) for colour in np.unique(self.still)} - {self.ground}
        for key in self.keys:
            pressed_at = {what for used, met in self.rules.used if used == key for what in met}
            if self.rules.step(key) or key in self.rules.hands_on or key == self.in_her_place.key or there <= pressed_at:
                continue

            def new(was: Standing, then: Standing, pressed: str, _sure: bool, pressed_at: set[Shape | int] = pressed_at) -> bool:
                step = self.rules.step(pressed)
                if was.at != then.at or was.held is not None or step is None:
                    return False
                met = {world.floor.kinds.get(what, what) for what in world.floor.met((was.at[0] + step[0], was.at[1] + step[1]))} - {self.ground}
                ahead = world.ahead(then)
                met |= set() if ahead is None else {world.kinds[ahead]}
                return EDGE not in met and not met <= pressed_at
            way = world.way_there(now, moving, new, somewhere=False)
            if way:
                return self._take([*way, (key, way[-1][1])], f"{key} has not been tried on that")
        return None

    def _where_to_press(self, kind: Shape, at: Place) -> Place:
        """A square of a thing that lies under no other, the nearest to its middle."""
        others = {place for one, where in [*self.things, (self.hers, self.at)] if (one, where) != (kind, at) for place in one.squares(where)}
        own = kind.squares(at).keys()
        return min(own - others or own, key=lambda place: abs(place[0] - at[0] - kind.tall / 2) + abs(place[1] - at[1] - kind.wide / 2))

    def _press_what_is_new(self) -> Act | None:
        if not self.presses:
            return None
        done = self.tried.get(state := self.state(self.picture), {})
        here = {at for patch in patches(self.picture) if self.as_kept(Act("press", at := patch.middle), self.picture) in done} if self.where_pressed else {
            act.at for act in done}
        only = self.parts.those(self.picture, self.ground, A_THING * self.picture.size)
        if self.body is not None:
            # A thing by itself that is cut like hers is no part of another that it lies against.
            only -= {place for kind, at in self.things if kind.outline == self.body.outline for place, colour in kind.squares(at).items() if place in only and colour == kind.main}
        # What a press drew about the one that is taken hold of is the sign of that, and no other thing.
        sign = self.marked.keys() if self.taken is not None else set()
        choices = [patch for patch in self._to_be_pressed(self.picture) if patch.colour != self.ground and patch.middle not in only and patch.middle not in sign
                   and not self._has_lost(self.picture, patch.middle) and not (self.pressed["hers"]["nothing"] and self._is_on_hers(patch.middle))]
        if (taken := self.taken) is not None:
            # With one taken hold of, a press elsewhere may say where to: on what is about as large first, and of which there are most.
            with_it = [patch for patch in choices if patch.kind != taken.kind and (taken.shape, patch.kind) not in self.pressed_with
                       and patch.size >= SMALLEST and patch.middle not in here]
            if with_it:
                size = max(taken.mask.shape)
                patch = min(with_it, key=lambda one: (one.shape == taken.shape, abs(max(one.mask.shape) - size) > size / 2, -sum(two.kind == one.kind for two in with_it),
                                                      abs(max(one.mask.shape) - size)))
                self.why = "with one taken hold of, not pressed yet"
                return Act("press", patch.middle)
        new = [patch for patch in choices if not self.pressed.get(patch.kind) and patch.middle not in here and not self._never_answers(patch.colour)]
        if new:
            patch = min(new, key=lambda one: (sum(self.pressed[one.colour,].values()), self._goes_round_or_along(one, choices), one.size > A_THING * self.picture.size or one.size < SMALLEST,
                                              sum(two.kind == one.kind for two in choices), -one.size))
            self.why = "a kind of thing she has not pressed"
            return Act("press", patch.middle)
        elsewhere = [patch for patch in choices if patch.middle not in here and SMALLEST <= patch.size <= A_THING * self.picture.size and self.pressed.get(patch.kind) and not self._answers(patch)
                     and not self.pressed.get(("on", patch.kind, lies_on(patch, self.picture)))]
        if elsewhere:
            self.why = "a kind of thing she has pressed in vain, where it lies on something else"
            return Act("press", elsewhere[0].middle)
        if (one := self._next_to_one_that_answers(choices)) is not None:
            self.why = "one in a row with what answers"
            return Act("press", one.middle)
        beside = self.pressing.by_the_side_of(self.things, self.picture, self.ground)
        if beside is not None:
            self.why = "beside a thing she has not pressed beside"
            return Act("press", beside)
        foretold: list[Place] = []
        # Where a press has done something before one where it has not, and there the one that has been silent the least.
        for patch in sorted(choices, key=lambda one: (0 if one.middle in self.answered_at else self.silent_at[one.middle], self.comes_next.how_far_off(state, one.middle))):
            if patch.kind in self.buttons.values():
                continue
            if self._answers(patch) and patch.middle not in here and (patch.middle in self.answered_at or self.silent_at[patch.middle] < SEVERAL):
                if self.known.is_foretold(patch.middle, self.picture) or self._is_foretold_of_the_part(patch.middle):
                    foretold.append(patch.middle)
                    continue
                self.why = "a thing that answers, not pressed as things stand"
                return Act("press", patch.middle)
        did = self.pressed.get(A_CELL) or Counter()
        if (not did or sum(did.values()) > did["nothing"]) and (bare := [at for at in self._bare_cells(self.picture) if at not in here and not self._has_lost(self.picture, at)]):
            self.why = "a cell of the board with nothing on it"
            return Act("press", bare[len(bare) // 2])
        for patch in choices:
            if self._ends_may_tell(patch) and (end := next((end for end in self._ends_of(patch) if end not in here), None)) is not None:
                self.why = "an end of something long"
                return Act("press", end)
        if foretold:
            # What it draws is known. What the whole then comes to is not, and it is one act from here.
            self.why = "a thing that answers as is known, not pressed as things stand"
            return Act("press", foretold[0])
        return None

    def _next_to_one_that_answers(self, choices: list[Patch]) -> Patch | None:
        """One not pressed that stands next to a button, in a line with it and about as large: buttons stand together, though what is drawn
        like it elsewhere does nothing. The nearest first, and of what is drawn of several colours only one."""
        pressed = [*self.answered_at, *self.silent_at]
        found: list[tuple[int, Place, Patch]] = []
        # Where a press can lose the stage, none is made for being near another.
        for other in choices if self.taken is None and not any(lost.total() for lost in self.lost_at.values()) else ():
            if other.middle not in self.buttons_at:
                continue
            large = max(other.mask.shape)
            for patch in choices:
                tall, wide = patch.mask.shape
                off, along = sorted((abs(patch.middle[0] - other.middle[0]), abs(patch.middle[1] - other.middle[1])))
                if 2 * off < large and 0 < along <= NEXT_TO * large and large <= 2 * max(tall, wide) <= 4 * large and not any(
                        patch.top - 1 <= down <= patch.top + tall and patch.left - 1 <= across <= patch.left + wide for down, across in pressed):
                    found.append((along, patch.middle, patch))
        return min(found, key=lambda one: one[:2])[2] if found else None

    def _goes_round_or_along(self, patch: Patch, choices: list[Patch]) -> bool:
        """Whether it is what goes round the rest, as a wall does, or a bar along an edge of the picture. Neither is what a press is for."""
        top, left, low, right = patch.box
        within = sum(top < one.middle[0] < low - 1 and left < one.middle[1] < right - 1 for one in choices if one is not patch)
        if patch.size < 0.5 * (low - top) * (right - left) and 2 * within >= len(choices) - 1 > 0:
            return True
        there = np.zeros(self.picture.shape, bool)
        there[patch.places] = True
        return a_bar_at_the_edge(there)

    def _ends_may_tell(self, patch: Patch) -> bool:
        """Whether a press on an end of it is worth making: ends of its kind have answered, or have not been pressed and either its
        middle does nothing or the ends of another kind have answered."""
        did = self.pressed.get(("end", patch.kind), Counter())
        if did:
            return sum(did.values()) > did["nothing"]
        others = any(kind[0] == "end" and sum(what.values()) > what["nothing"] for kind, what in self.pressed.items())
        return others or not (self._answers(patch) or self._never_answers(patch.colour))

    def _never_answers(self, colour: int) -> bool:
        """Whether several things of that colour have been pressed, and nothing came of any."""
        did = self.pressed.get((colour,), Counter())
        return did["nothing"] == sum(did.values()) >= SEVERAL

    def _answers(self, patch: Patch) -> bool:
        did = self.pressed.get(patch.kind, Counter())
        return sum(did.values()) > did["nothing"]

    def _where_something_is_untried(self) -> Act | None:
        """The nearest state, by the acts she has seen lead there, in which something is left to do, the likeliest kind of act
        first. Where none can be come to from here, the stage is begun again. After Rudakov, Shock and Cowley, Graph-Based
        Exploration for ARC-AGI-3 (2025): what is likely is tried everywhere before what is not is tried anywhere."""
        here = self.state(self.picture)
        if self.body is not None:
            self.stood_in[here] = self.at, self.body
        likely = {state: left for state in self.open if (left := self._left_to_do(state)) is not None}
        if not likely:
            return None
        # Begin where things lie or look most as they may be meant to, and by turns where it is the least far to go. That they look so is a
        # guess, and the stage is not begun again for it.
        wanted = self.near.nearest([state for state, (rank, _act) in likely.items() if rank <= 1])
        way, again = self._way_to(wanted, here) if wanted else None, False
        if way is None:
            self.near.going_by = None
        most = -1.0
        for best in sorted({rank for rank, _act in likely.values()}) if way is None else ():
            # What led to a state once need not lead there now. Of what can be come to, what promises the most that is new for what it costs.
            those = {state for state, (rank, _act) in likely.items() if rank == best}
            found, from_the_top = self._way_to(those, here), False
            if found is None and self.began != here:
                found, from_the_top = self._way_to(those, self.began), True
            if found is not None and (worth := self._how_likely_new(best) / (len(found[1]) + 1 + from_the_top)) > most:
                way, again, wanted, most = found, from_the_top, those, worth
        if way is None:
            return None
        state, acts = way
        act = likely[state][1]
        self.near.cost(len(acts) + 1)
        self.trying = min(likely[state][0], UNLIKELY)
        if again:
            if walk := self._to_where_it_is_untried(wanted):
                return walk
            self.why, self.begins_with = "nothing more can be done from here", (*acts, act)
            return Act("restart")
        self.why = "something not tried from there" if self.near.going_by is None else f"something not tried from where it is nearest to what it may be meant to be: {self.near.going_by[0]}"
        self.plan.extend((act, None) for act in [*acts, act])
        return self._go_on()

    def _how_likely_new(self, rank: int) -> float:
        """How often an act that likely has come to something new here. Before one is tried, it is taken that it would half as often as the one
        that stands before it: that order is what is known of them till then."""
        often = 1.0
        for one in range(min(rank, UNLIKELY) + 1):
            often = (self.new_of[one] + often) / (self.tries_of[one] + 2)
        # The least likely are counted as one kind, and still have their order.
        return ldexp(often, -max(rank - UNLIKELY, 0))

    def _to_where_it_is_untried(self, wanted: set[bytes]) -> Act | None:
        """The way from here to where she stood in one of those states, looking as she looks now, for the key that was not tried there:
        things stand otherwise by now, and to go there costs less than to begin again."""
        if self.body is None:
            return None
        there = {self.stood_in[state][0] for state in wanted if state in self.stood_in and self.stood_in[state][1] == self.body
                 and (left := self._left_to_do(state)) is not None and left[1].at is None}
        there.discard(self.at)
        if not there:
            return None
        world, now, _numbers = self._world()
        return self._take(world.way_there(now, self._keys_that_go(), lambda _was, then, _key, _sure: then.at in there and not self._has_stood_so(now, then), somewhere=False),
                          "something not tried where she has been")
