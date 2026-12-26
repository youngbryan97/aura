"""What she takes an act to come to, and how the picture is held against that afterwards."""
from __future__ import annotations

import logging
from collections.abc import Collection
from dataclasses import replace
from itertools import zip_longest

import numpy as np

from core.agency.how_a_waiting_world_goes import World
from core.agency.how_another_goes import BEATS
from core.agency.how_she_looks_by_then import makes_her_look, the_looks_of_hers
from core.agency.the_rules_of_a_waiting_world import Place, Shape, Standing, square_of
from core.agency.what_goes_by_itself_there import AHEAD, MeetsWhatGoes, _in_the_round
from core.agency.what_is_there import STILL_KNOWN, Act, End
from core.agency.what_lies_there_then import THING, Floor

logger = logging.getLogger("Aura.AWorldThatWaits")

__all__ = ["ReckonsWithAnAct"]


class ReckonsWithAnAct(MeetsWhatGoes):
    """What she takes an act to come to, and how the picture is held against that afterwards."""

    def _brought_by(self, key: str) -> list[End]:
        """What the key brings to what, as far as she knows its step: the thing she pushes or holds, and what lies where it comes."""
        step = self.rules.step(key)
        if self.body is None or step is None:
            return []
        going = {number for number in self._on_the_way(self.body, self.at, step) if self.things[number][0] in self.rules.pushed}
        going |= set() if self.held is None else {self.held}
        ends = []
        for number in going:
            kind, at = self.things[number]
            to = kind.squares(self._sent_to(number, key) if kind in self.rules.sent else (at[0] + step[0], at[1] + step[1])).keys()
            ends += [End(kind, other) for place, (other, where) in enumerate(self.things) if place not in going and to & other.squares(where).keys()]
        return ends

    def _sent_to(self, number: int, key: str) -> Place:
        """Where a thing that goes on until something stops it comes to by the key."""
        world, now, numbers = self._world()
        return world.after(now, key)[0].things[numbers.index(number)] if number in numbers else self.things[number][1]

    def _marked_before_her(self, kind: Shape, was: Place, picture: np.ndarray) -> list[Place]:
        """Where one that goes about has come to stand right before her, a step from where it was, with a part of it in a colour that nothing
        there had: some games mark what she is turned to."""
        step = self.rules.step(self.facing) if self.body is not None and self.facing else None
        if step is None:
            return []
        before_her = self.at[0] + step[0], self.at[1] + step[1]
        stride = max((abs(part) for part in self.rules.gaits.get(kind, ())), default=0) or max(kind.tall, kind.wide)
        found = []
        for down, across in ((0, 0), (-stride, 0), (stride, 0), (0, -stride), (0, stride)):
            at = was[0] + down, was[1] + across
            there = {place: colour for place, colour in kind.squares(at).items() if 0 <= place[0] < picture.shape[0] and 0 <= place[1] < picture.shape[1]}
            other = {int(picture[place]) for place, colour in there.items() if picture[place] != colour}
            if (len(there) == len(kind.drawn) and self.hers.meets(before_her, kind, at) and len(other) == 1 and any(picture[place] == colour for place, colour in there.items())
                    and other.isdisjoint({self.ground, *(int(self.still[place]) for place in there)})):
                found.append(at)
        return found

    def _beside_what_is_out_of_sight(self, stood: list[tuple[Shape, Place]]) -> set[Place]:
        """The squares a step from where one that goes about was last seen, or is seen again. It has gone on there and looks otherwise while
        it is there, so what has changed there is its doing."""
        found: set[Place] = set()
        for seen, unseen in ((stood, self.things), (self.things, stood)):
            for kind, at in seen:
                if (kind, at) not in unseen and kind in self.rules.alive and sum(one == kind for one, _at in seen) > sum(one == kind for one, _at in unseen):
                    stride = max((abs(part) for part in self.rules.gaits.get(kind, ())), default=0)
                    for down, across in ((-stride, 0), (stride, 0), (0, -stride), (0, stride)) if stride else ():
                        found.update(kind.squares((at[0] + down, at[1] + across)))
        return found

    def _changed_as_it_came(self, kind: Shape, was: Place, picture: np.ndarray) -> list[Place]:
        """A step from where it was, where most of it shows now and did not before: some things look a little otherwise where they are wanted.
        Where she herself stands over it, that is why it looks so."""
        stride = max((abs(part) for part in self.rules.gaits.get(kind, ())), default=0)
        steps = ((-stride, 0), (stride, 0), (0, -stride), (0, stride)) if stride else ()
        return [at for step in steps if kind.shows(picture, at := (was[0] + step[0], was[1] + step[1])) >= STILL_KNOWN > kind.shows(self.picture, at)
                and (self.body is None or not self.body.meets(self.at, kind, at))]

    def _how_far_it_went(self, number: int, gone: list[int], picture: np.ndarray) -> int:
        """Where several of a kind have gone, how far the nearest place one like it shows now is from where this one was. The one that
        went least is found first: where one of two is struck down and the other goes a step, the place is the other's."""
        kind, was = self.things[number]
        if sum(self.things[other][0] == kind for other in gone) < 2:
            return 0
        stood = {at for other, (one, at) in enumerate(self.things) if one == kind and other not in gone}
        return min((abs(at[0] - was[0]) + abs(at[1] - was[1]) for at in kind.found(picture) if at not in stood), default=0)

    def _what_stands(self) -> set[int]:
        """The colours of what stands still in the stage, but for the ground."""
        going = self.rules.alive | self.rules.pushed | self.rules.carried.keys()
        return {int(colour) for colour in np.unique(self.still)}.union(*(kind.colours for kind, _at in self.things if kind not in going)) - {self.ground}

    def _only_what_stands_shows(self, kind: Shape, at: Place, hers: Collection[Place], picture: np.ndarray) -> bool:
        """Whether, where a thing was that can be taken along or goes about by itself, nothing of it shows and only what stands still does."""
        if kind not in self.rules.carried and kind not in self.rules.pushed and kind not in self.rules.alive:
            return False
        there = {place: colour for place, colour in kind.squares(at).items() if place not in hers}
        return bool(there) and {int(picture[place]) for place in there} <= self._what_stands() | {self.ground} and not any(
            picture[place] == colour for place, colour in there.items())

    def _see_what_they_lay_on(self, left: list[tuple[Shape, Place]], hers: set[Place], picture: np.ndarray, but: Collection[int] = ()) -> None:
        """What shows where a thing that she can take with her has gone from is what it lay on, where it is of what stands still in the
        stage. Such a thing can lie on more of that, whether or not she can."""
        left = [(kind, was) for kind, was in left if kind in self.rules.carried or kind in self.rules.pushed]
        if not left:
            return
        lies = {place for number, (kind, at) in enumerate(self.things) if number not in but for place in kind.squares(at)} | hers
        stands = self._what_stands()
        for kind, was in left:
            shows = {int(picture[place]) for place in kind.squares(was).keys() - lies} & stands - self.rules.seen_on[kind]
            if shows:
                logger.info("a thing of %d squares of %s lay on %s", len(kind.drawn), sorted(kind.colours), sorted(shows))
                self.rules.seen_on[kind] |= shows
                self.given_up.clear()

    def _shows_beside_hers(self, kind: Shape, at: Place, picture: np.ndarray) -> float:
        """How much of what her own thing does not cover shows there, or looks as it did before. Where all of it is covered she takes it to be there."""
        hers = self.body.squares(self.at).keys() if self.body is not None else set()
        rows, columns = picture.shape
        left = [picture[place] in (colour, self.picture[place]) for place, colour in kind.squares(at).items()
                if place not in hers and 0 <= place[0] < rows and 0 <= place[1] < columns]
        return sum(left) / len(left) if left else 1.0

    def _was_sent_on(self, kind: Shape, was: Place, now: Place) -> bool:
        """Whether it went on from where she ran against it, the way she went, by more than one step: that was her doing, and it goes on
        until something stops it."""
        if self.ran_at is None or self.ran_at[0] != (kind, was) or (kind in self.rules.alive and kind not in self.rules.sent):
            return False
        _thing, step, stood = self.ran_at
        side = 0 if step[0] else 1
        far = now[side] - was[side]
        if now[1 - side] != was[1 - side] or step[1 - side] or far * step[side] <= 0 or far % step[side]:
            return False
        if far == step[side] and kind not in self.rules.sent:
            return False
        if kind not in self.rules.sent:
            logger.info("a thing of %d squares of %s goes on until something stops it", len(kind.drawn), sorted(kind.colours))
        self.rules.sent[kind] = self.at != stood
        self.rules.pushed.add(kind)
        self.rules.solid.discard(kind)
        return True

    def _was_reckoned_with(self, kind: Shape, its: Place, to: Place) -> bool:
        """Whether what goes about by itself went where a plan of hers had it. Where it has to do with her, that is seen once she knows
        where she is herself."""
        if kind not in self.rules.deadly:
            return False
        return self.rules.ways[kind].way is not None or self.due.get((kind, its), frozenset()) >= kind.squares(to).keys()

    def _comes_next(self, kind: Shape, its: Place) -> frozenset[Place]:
        frames, first = self._its_way(kind, its)
        return frames[_in_the_round(1, len(frames), first)]

    def _is_told_by_the_clock(self) -> bool:
        """Whether what harms her by the clock is a thing that goes about, so that she can no more change places with it than with any other."""
        goes_about = {colour for kind, _at in self.things if kind in self.rules.alive and kind in self.rules.deadly for colour in kind.colours}
        return bool(self.clock.harms) and self.clock.harms <= goes_about

    def _world(self, only: int | None = None, into: frozenset[int] = frozenset(), led: frozenset[int] = frozenset()) -> tuple[World, Standing, list[int]]:
        """The stage in her head. With ``only``, the one thing in it that is to be moved: the rest stay where they are. ``led`` are
        things that go about by themselves and are to be reckoned with though they do her no harm."""
        self._what_there_is()
        numbers = self.movable() if only is None else [only]
        others = [number for number, (kind, _at) in enumerate(self.things) if number not in numbers and (number in led or kind in self.rules.deadly)
                  and kind in self.rules.alive and self.rules.ways[kind].way is not None]
        by_the_clock, still, not_there = self.clock.perils(), self.still, others
        if by_the_clock is not None and self.clock.harms <= {colour for number in others for colour in self.things[number][0].colours}:
            # She knows how that goes about, and it has to do with her: the clock says nothing of it.
            by_the_clock = None
        if by_the_clock is None:
            perils, round_from = self._foreseen_of_what_goes()
        else:
            perils, round_from, goes_by_it = by_the_clock
            going, seen_to = self._foreseen_of_what_goes()[0], self.clock.seen_ahead()
            if seen_to is None:
                perils, round_from = self._foreseen_of_what_goes(by_the_clock)
            elif len(going) > seen_to + 1:
                # As far as another try has shown what comes, that; and from there on, what she expects of it and where she has lost.
                nothing: frozenset[Place] = frozenset()
                further = zip_longest(perils[seen_to + 1:], going[seen_to + 1:], fillvalue=nothing)
                perils = (*perils[:seen_to + 1], *(lost_there | expected for lost_there, expected in further), nothing)
                round_from = len(perils) - 1
            still = np.where(goes_by_it, self.ground, still)
            not_there = [*others, *(number for number, (kind, at) in enumerate(self.things) if number not in numbers and any(goes_by_it[place] for place in kind.squares(at)))]
        not_there = [*not_there, *self._will_have_gone_on(numbers)]
        tail = tuple(self.walked[-self.rules.tail:]) if self.rules.tail else None
        if tail:
            still = still.copy()
            for at in tail:
                beneath = self._floor_there(at)
                still[at[0]:at[0] + self.hers.tall, at[1]:at[1] + self.hers.wide] = self.ground if beneath is None else beneath
        shows = self.swings.now(self._but_for_her())
        floor, looks = self._floor_with(still, self.things, numbers, not_there)
        world = World(self.rules, floor, tuple(self.things[number][0] for number in numbers), perils, round_from, self.rules.closes_behind(self.ground),
                      into, looks, frozenset(one for one, looked in self.stopped.items() if self._looks_ahead(*one, self.picture) == looked and not self._opens_now(*one)),
                      self.swings, shows, lambda then: self._floor_swung(then, shows, numbers), self.came_onto, self.counts,
                      tuple(self.things[number][0] for number in others),
                      frozenset(what for kind in {*floor.kinds.values(), *map(square_of, self.rules.kept_out)} for need in self.rules.opening.opened_by(kind)
                                for what in (need.kind, kind)),
                      are_things=by_the_clock is None or self._is_told_by_the_clock(), look=self._her_look(), comes_and_goes=self._comes_and_goes(), leads_to=self.leads_to,
                      has_gone=self.has_gone.get(self._as_all_else_stands(), {}), lie_now=tuple(self.things[number][1] for number in numbers),
                      spares=frozenset(place for kind, at in self.things if kind in self.running_down.fills for place in kind.squares(at)),
                      ends_it=self._lost_by(), stands_at=self.at, wary=not self.in_haste)
        if not self.rules.by_look.holds and self.body is not None:
            stand = [one for number, one in enumerate(self.things) if number not in numbers]
            if wears := the_looks_of_hers(self.rules, self.body, self.as_she_looked, self.came_onto, self.came_onto_as, {kind for kind, _at in stand}):
                world.wears, world.puts_on = wears, makes_her_look(self.rules, wears, stand)
        held = numbers.index(self.held) if self.held in numbers else None
        now = Standing(self.at, self.facing, held, tuple(self.things[number][1] for number in numbers), trail=tail or frozenset(), shows=shows,
                       others=tuple(self.things[number][1] for number in others), beat=self.acts_here % BEATS,
                       look=self._her_look())
        if otherwise := self._went_otherwise(world, now):
            world = replace(world, stopped=world.stopped | otherwise)
        return world, now, numbers

    def _comes_and_goes(self) -> np.ndarray | None:
        """The squares whose look comes and goes, where there is something here that has been the end of her."""
        there = self.clock.comes_and_goes
        return there if self.rules.deadly and there.shape == self.picture.shape and there.any() else None

    def _went_otherwise(self, world: World, now: Standing) -> frozenset[tuple[Place, str, tuple[Shape, Place] | None]]:
        """The keys that have not taken her from here, everything standing as it does, to where she would think: she does not reckon with
        them again."""
        came = {act.key: self.stood_in[to][0] for act, to in self.tried.get(self.state(self.picture), {}).items() if act.at is None and to in self.stood_in}
        in_hand = self._in_hand(self.at)
        return frozenset((self.at, key, in_hand) for key, to in came.items()
                         if to != self.at and self.rules.step(key) is not None and (then := world.after(now, key))[1] and then[0].at not in (to, self.at))

    def _in_hand(self, hers: Place) -> tuple[Shape, Place] | None:
        """What she has hold of and how it lies to her, she being there."""
        if self.held is None:
            return None
        kind, at = self.things[self.held]
        return kind, (at[0] - hers[0], at[1] - hers[1])

    def _lost_by(self) -> frozenset[str]:
        """The keys the stage has been lost by from here, everything having stood as it does."""
        now = self.state(self.picture)
        return frozenset(key for key in self.keys if self.lost[now, Act(key)] > 0)

    def _will_have_gone_on(self, numbers: list[int]) -> list[int]:
        """What goes about by itself, does her no harm and is on its way somewhere is in her way only where she would come against it
        at once. By the time she is further on it is somewhere else."""
        if self.body is None:
            return []
        near = [(self.body, self.at)] if self.held is None else [(self.body, self.at), self.things[self.held]]
        far = max((abs(step[0]) + abs(step[1]) for key in self.keys if (step := self.rules.step(key))), default=0)
        going = []
        for number, (kind, at) in enumerate(self.things):
            if number in numbers or number == self.held or kind not in self.rules.alive or kind in self.rules.deadly:
                continue
            if self.acts_here - self.came_at.get((kind, at), -self.acts_here - AHEAD) <= 1 and all(
                    max(at[0] - to[0] - one.tall, to[0] - at[0] - kind.tall, 0) + max(at[1] - to[1] - one.wide, to[1] - at[1] - kind.wide, 0) >= far
                    for one, to in near):
                going.append(number)
        return going

    def _opens_now(self, at: Place, key: str, _held: object) -> bool:
        """Whether what stopped her there may let her in for what she has taken since."""
        has = self.rules.taken_now
        if not has.got or (step := self.rules.step(key)) is None:
            return False
        there = at[0] + step[0], at[1] + step[1]
        return any(self.rules.opening.lets_in(kind, has) or self.rules.opening.may_have_changed(kind, has)
                   for kind, where in self.things if self.hers.meets(there, kind, where))

    def _floor_swung(self, then: tuple[int, ...], now: tuple[int, ...], numbers: list[int]) -> tuple[Floor, np.ndarray]:
        """The same as it would be with pieces that her acts swing elsewhere looking otherwise."""
        # Thinking of the stage begun again, or of a thing brought elsewhere, she has other things lying about than now.
        stands = then, now, tuple(numbers), tuple(self.things), self.still.tobytes()
        if (known := self.swung_to.get(stands)) is not None:
            return known
        still = self.swings.drawn(self._but_for_her(), then, now)
        others = {place for piece, one, two in zip(self.swings.pieces, then, now, strict=True) if one != two for place in piece}
        for number in numbers:
            # What can be moved shows in the picture, and what it lies on does not.
            for place in self.things[number][0].squares(self.things[number][1]).keys() - others:
                still[place] = self.still[place]
        same = [number for number, (kind, at) in enumerate(self.things) if number in numbers or others.isdisjoint(kind.squares(at))]
        things = [self.things[number] for number in same]
        kept = {place for kind, at in things for place in kind.squares(at)}
        things += [(kind, at) for kind, at in self._things_in(still) if not others.isdisjoint(squares := kind.squares(at).keys()) and kept.isdisjoint(squares)]
        floor, looks = self._floor_with(still, things, [same.index(number) for number in numbers])
        # Each thing keeps the number it had: what she has taken by then is known by it.
        called = np.array([*same, *range(len(self.things), len(self.things) + len(things) - len(same))], dtype=np.int32)
        a_thing = floor.picture >= THING
        floor.picture[a_thing] = THING + called[floor.picture[a_thing] - THING]
        floor.kinds = {**{THING + number: kind for number, (kind, _at) in enumerate(self.things)},
                       **{THING + int(number): kind for number, (kind, _at) in zip(called, things, strict=True)}}
        for place in others:
            # A post of which only the middle has gone is still the post, and looks otherwise.
            looks[place] = still[place]
        self.swung_to[stands] = floor, looks
        return floor, looks
