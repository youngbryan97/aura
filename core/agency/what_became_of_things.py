"""What became of each thing by one act of hers: stood, went, came, grew, was covered, or looks otherwise."""
from __future__ import annotations

import logging
from math import gcd
from typing import Any

import numpy as np

from core.agency.how_a_picture_is_taken_apart import laid_out_in
from core.agency.the_rules_of_a_waiting_world import (
    EDGE,
    Place,
    Shape,
    goes,
    how_it_looks,
    square_of,
)
from core.agency.what_an_act_swings import LAID, ONTO
from core.agency.what_her_look_has_to_do_with_it import GoesByHerLook
from core.agency.what_is_there import A_PART, A_THING, STILL_KNOWN, Act
from core.perception.a_picture_that_waits import Change, whole_things

logger = logging.getLogger("Aura.AWorldThatWaits")

__all__ = ["SeesWhatBecameOfThings"]

#: The least part of what two things have alike that has to meet for a way of standing to be gone for.
HALF = 0.5


class SeesWhatBecameOfThings(GoesByHerLook):
    """What became of each thing by one act of hers: stood, went, came, grew, was covered, or looks otherwise."""

    def _was_kept_where_she_was(self, key: str, picture: np.ndarray) -> bool:
        """Whether, as the stage was lost, she stood where she had stood: what she went against is known to keep her out."""
        step = self.rules.step(key)
        if self.body is None or step is None or self.body.shows(picture, (self.at[0] + step[0], self.at[1] + step[1])) >= STILL_KNOWN:
            return False
        return any(what in self.rules.solid or self.rules.kept_out[what] and not self.rules.let_in[what] for what in self._coming_onto(key))

    def _stood_by_the_clock(self, act: Act, picture: np.ndarray, hers: set[Place], lost: bool) -> None:
        """Tell the clock where the act has brought her, or was to bring her as the stage was lost."""
        if act.key == "restart":
            return
        at, step = self.at, self.rules.step(act.key) if act.at is None else None
        if lost and step is not None and not self._was_kept_where_she_was(act.key, picture):
            at = self.at[0] + step[0], self.at[1] + step[1]
        self.clock.counts = self.counts
        self.clock.acted(picture, set() if self.body is None else set(self.body.squares(at)), hers | self._her_doing(), lost)

    def _where_others_may_be(self) -> set[Place]:
        """Every square that something which goes about by itself is on, or may come onto by its next step."""
        found: set[Place] = set()
        for kind, at in self.things:
            if kind in self.rules.alive:
                down, across = self.came_by.get((kind, at)) or self.rules.gaits.get(kind, (0, 0))
                for step in ((0, 0), (down, across), (-down, -across)):
                    found |= kind.squares((at[0] + step[0], at[1] + step[1])).keys()
        return found

    def _as_it_came_out(self, does: dict[str, tuple[Place, frozenset[Any]]], was: Place, stood: list[tuple[Shape, Place]]) -> dict[str, tuple[Place, frozenset[Any]]]:
        """The same where she slid on, and what went before her with her: what she came onto and what that was laid on are where they
        came to rest."""
        if self.body is None or ONTO not in does or self.at in (was, does[ONTO][0]):
            return does

        def under(kind: Shape, at: Place) -> frozenset[Any]:
            return frozenset({other for other, where in self.things if (other, where) != (kind, at) and kind.meets(at, other, where)}
                             | self._lies_under(kind, at) - {self.ground, EDGE})
        came = {ONTO: (self.at, under(self.body, self.at))}
        if len(gone := [(kind, at) for kind, at in self.things if kind in self.brought and (kind, at) not in stood]) == 1:
            kind, at = gone[0]
            came[LAID] = self.body.in_the_middle_of(kind, at), under(kind, at)
        return {**does, **came}

    def _is_borne_otherwise(self) -> None:
        """What bears her along is thought to be another than it was: what was read of her keys without that no longer holds."""
        logger.info("she is borne along: %s, with keys that go %s", self.rules.bears.way, self.rules.bears.keys)
        for read in (self.rules.slides, self.rules.gates, self.rules.by_way, self.rules.onto, self.stopped, self.came_onto, self.came_onto_as, self.leads_to, self.given_up, self.plan):
            read.clear()

    def _another_is_there(self, was: Place, after: np.ndarray) -> bool:
        """Whether what goes about by itself has come to the place she has just left: it is not of her making, then."""
        return any(self.hers.meets(was, kind, at) and kind.shows(after, at) >= STILL_KNOWN
                   for kind in self.rules.alive for at in kind.found(after))

    def _what_follows_her(self, was: Place, before: np.ndarray, after: np.ndarray) -> None:
        """A tail: what lies on the places she left last, and goes from the furthest of them by itself."""
        left_some = self.rules.closes_behind(self.ground) is not False or self.rules.leaves is not None or self.rules.tail is not None
        pieces = self.rules.taken - self.rules.alive
        if self.body is None or was == self.at or not (left_some or pieces):
            return
        self.walked.append(was)

        def lies(picture: np.ndarray, at: Place) -> int | Shape | None:
            """The one colour that fills the place, or the thing of a kind she takes that lies in the middle of it."""
            for kind in pieces:
                if kind.shows(picture, (at[0] + (self.hers.tall - kind.tall) // 2, at[1] + (self.hers.wide - kind.wide) // 2)) >= STILL_KNOWN:
                    return kind
            there = np.unique(picture[at[0]:at[0] + self.hers.tall, at[1]:at[1] + self.hers.wide])
            return int(there[0]) if left_some and len(there) == 1 else None

        last = None if self._another_is_there(was, after) else lies(after, was)
        if last is None or last == self.ground or last == self._floor_there(was):
            self.rules.tail = 0 if self.rules.tail is not None else None
            return
        long = next((far for far, at in enumerate(reversed(self.walked)) if lies(after, at) != last), len(self.walked))
        gone = any(lies(before, at) == last and lies(after, at) != last for at in self.walked[:-1] if at != self.at)
        if self.rules.tail is None and not gone:
            return
        self.rules.grows |= long > (self.rules.tail or 1)
        self.rules.tail, self.rules.leaves = long, None
        tail = set(self.walked[-long:])
        self.things = [(kind, at) for kind, at in self.things
                       if not (kind == last and any(at == (one[0] + (self.hers.tall - kind.tall) // 2, one[1] + (self.hers.wide - kind.wide) // 2) for one in tail)
                               or at in tail and kind.colours == {last})]

    def _came_out_otherwise(self, looked: Shape, was: Place, went: Place, before: np.ndarray, after: np.ndarray) -> None:
        """What stood before her has gone on by her step and looks otherwise there: what it came onto has made it so. Of what she is not known
        to push it is told by its outline, which is there now to the square and is not where she has gone."""
        for number in self._on_the_way(looked, was, went):
            kind, at = self.things[number]
            to = at[0] + went[0], at[1] + went[1]
            there = kind.squares(to)
            tall, wide = self._a_place() or (kind.tall, kind.wide)
            top, left = to[0] - max(tall - kind.tall, 0) // 2, to[1] - max(wide - kind.wide, 0) // 2
            low, right = max(top + tall, to[0] + kind.tall), max(left + wide, to[1] + kind.wide)
            if kind in self.rules.entered - self.rules.pushed or kind.shows(before, at) < STILL_KNOWN or kind.shows(after, to) >= STILL_KNOWN or not (
                    0 <= top and low <= after.shape[0] and 0 <= left and right <= after.shape[1]):
                continue
            place_there = np.full(after.shape, self.ground)
            place_there[top:low, left:right] = after[top:low, left:right]
            now = max(whole_things(place_there, self.ground), key=len, default={})
            # Where every square is as the one or the other was, the two of them only lie on one another.
            if len(now) <= HALF * len(there) or all(colour in (there.get(place), int(before[place])) for place, colour in now.items()):
                continue
            new, lies = Shape.of(now)
            itself = lies == to and new.outline == kind.outline
            if kind not in self.rules.pushed and not itself:
                continue
            under = [one for other, (one, place) in enumerate(self.things) if other != number and one.shows(before, place) >= STILL_KNOWN
                     and all(top <= down < low and left <= across < right for down, across in one.squares(place)) and (itself or len(one.drawn) > HALF * len(there))]
            if len(under) > 1 or not under and new not in self.rules.pushed:
                continue
            self.comes_out.saw(kind, under[0] if under else None, new)
            logger.info("a thing of %s came out as one of %s", sorted(kind.colours), sorted(new.colours))
            self.things[number] = new, lies
            self.rules.pushed |= {kind, new}
            self.rules.solid -= {kind, new}

    def _how_it_slides(self, key: str, went: Place) -> None:
        """Gone further than she is long, over something that carries her on until something stops her or it is left behind. What
        stopped her lies against her and not round her. What she comes to rest on with room before her does not carry her: where that
        is all there is, she goes by steps longer than she is. A key that mostly takes her another way has had her sent there."""
        mostly, often = self.rules.steps[key].most_common(1)[0]
        if key in self.rules.slides and not goes(self.rules.slides[key], mostly):
            # She was sent the first time she went by it, and did not slide.
            del self.rules.slides[key]
            if not self.rules.slides:
                self.rules.carried_on.clear()
        if often > self.rules.steps[key][went] and not goes(went, mostly):
            return
        far = abs(went[0]) + abs(went[1])
        by = self.hers.tall if went[0] else self.hers.wide
        if self.rules.rested:
            # As soon as she has come to rest of herself, her step is what goes into every way she has gone.
            by = gcd(*(abs(down) + abs(across) for seen in self.rules.steps.values() for down, across in seen))
            if by != self.rules.stride:
                self.rules.stride = by
                self.rules.carried_on.clear()
                self.rules.slides.clear()
        if (went[0] and went[1]) or far < by or far % by:
            return
        next_to = int(np.sign(went[0])), int(np.sign(went[1]))
        for back in range(by, far, by):
            self.rules.carried_on.update(self._under_her((self.at[0] - next_to[0] * back, self.at[1] - next_to[1] * back)))
        if self._into(self.hers, self.at, next_to) <= {self.ground, *self.rules.slick} and all(
                self._within(self.hers, self.at, [self.things[number]]) for number in self._on_the_way(self.hers, self.at, next_to)):
            self.rules.rested.update(self._under_her(self.at))
        if not self.rules.slick:
            self.rules.slides.clear()
        elif far > by:
            self.rules.slides[key] = next_to[0] * by, next_to[1] * by

    def _looks_otherwise(self, before: np.ndarray, after: np.ndarray, near: Place) -> bool:
        """Whether she went where the key takes her and looks otherwise now: all of where she was has changed, and of where she should
        be most has, or something that has shows what she showed there."""
        rows, columns = after.shape
        left, to = self.hers.squares(self.at), self.hers.squares(near).keys()
        fresh = to - left.keys()
        if near == self.at or not all(0 <= down < rows and 0 <= across < columns for down, across in to) or any(
                before[place] == after[place] and (self.covered is None or colour != self.ground) for place, colour in left.items() if place not in to):
            return False
        if self.covered is not None and near in self.covered.found(after):
            self._is_now(self.covered)
            self.at, self.covered = near, None
            logger.info("she looks as she did before: %s", self.hers.colours)
            return True
        changed, showed = [place for place in fresh if before[place] != after[place]], self.hers.squares(near)
        came = self._what_came_to_stand(before, after, near)
        if came is None and len(changed) < STILL_KNOWN * len(fresh) and not any(after[place] == showed[place] for place in changed):
            return False
        under = any(not to.isdisjoint(kind.squares(at)) for kind, at in self.things)
        self.covered = (self.covered or self.hers) if under else None
        look, self.at = came or (Shape.of({place: int(after[place]) for place in to})[0], near)
        self._is_now(look)
        logger.info("she looks otherwise now: %s", self.hers.colours)
        return True

    def _has_grown(self, before: np.ndarray, after: np.ndarray) -> None:
        """More of her own colours than she had lies all round her now, within the place she is on: she has grown."""
        own = self.hers.squares(self.at).keys()
        a_place = [max((abs(step[side]) for key in self.keys if (step := self.rules.step(key))), default=0) for side in (0, 1)]
        came = {(int(down), int(across)) for down, across in np.argwhere((before != after) & np.isin(after, list(self.hers.colours - {self.ground})))} | set(own)
        whole, left = set(own), list(own)
        while left:
            down, across = left.pop()
            for beside in ((down - 1, across), (down + 1, across), (down, across - 1), (down, across + 1)):
                if beside in came and beside not in whole:
                    whole.add(beside)
                    left.append(beside)
        if whole == own:
            return
        look, at = Shape.of({place: int(after[place]) for place in whole})
        out = self.at[0] - at[0], self.at[1] - at[1], at[0] + look.tall - self.at[0] - self.hers.tall, at[1] + look.wide - self.at[1] - self.hers.wide
        if min(out) < 1 or look.tall > a_place[0] > 0 or look.wide > a_place[1] > 0:
            return
        self._is_now(look)
        self.at = at
        self._without_her_own()
        logger.info("she has grown: %d by %d", look.tall, look.wide)

    def _what_came_to_stand(self, before: np.ndarray, after: np.ndarray, near: Place) -> tuple[Shape, Place] | None:
        """The whole of what stands now where she should be, if it is a figure and does not fill its place: all that came there and hangs
        together, and what is of one colour with it that looked so before. Nothing where that is more than would stand in a place."""
        to, was = self.hers.all_of_it(near), self.hers.all_of_it(self.at)
        came = {(int(down), int(across)) for down, across in np.argwhere((before != after) & (after != self.ground))} - (was - to)
        here, left = set(), [place for place in came if place in to]
        while left:
            place = left.pop()
            if place not in here:
                here.add(place)
                left += [beside for down in (-1, 0, 1) for across in (-1, 0, 1) if (beside := (place[0] + down, place[1] + across)) in came]
        if len(here) < A_PART * len(self.hers.drawn):
            return None
        top, low, west, east = min(down for down, _ in here), max(down for down, _ in here), min(across for _, across in here), max(across for _, across in here)
        a_place = max((abs(far) for key in self.keys for far in self.rules.step(key) or ()), default=0)
        if low - top >= max(a_place, self.hers.tall) or east - west >= max(a_place, self.hers.wide):
            return None
        left = list(here)
        while left:
            down, across = left.pop()
            for beside in ((down - 1, across), (down + 1, across), (down, across - 1), (down, across + 1)):
                if top <= beside[0] <= low and west <= beside[1] <= east and beside not in here and after[beside] == after[down, across]:
                    here.add(beside)
                    left.append(beside)
        fills = len(here) == (low - top + 1) * (east - west + 1) and all(
            after[place] != self.ground for place in to if 0 <= place[0] < after.shape[0] and 0 <= place[1] < after.shape[1])
        return None if fills else Shape.of({place: int(after[place]) for place in here})

    def _what_she_holds_was_kept_out(self, looked: Shape, was: Place, step: Place) -> None:
        """Where nothing was in her own way and one thing alone in the way of what she holds, that thing keeps out what she holds."""
        if self.held is None or any(number != self.held for number in self._on_the_way(looked, was, step)) or not all(
                self.rules.let_in[colour] or colour == self.ground for colour in self._into(looked, was, step)):
            return
        kind, at = self.things[self.held]
        ahead = {self.things[number][0] for number in self._on_the_way(kind, at, step) if number != self.held}
        if len(ahead) == 1 and all(self.rules.let_in[colour] or colour == self.ground for colour in self._into(kind, at, step)):
            self.rules.others_onto[kind].setdefault(ahead.pop(), False)

    def _what_it_does_not_go_onto(self, kind: Shape, at: Place, step: Place) -> None:
        """What stopped a thing she pushes where only one thing it could be stood before it. It may well let her in: a hole that takes her
        through and no box."""
        if not {place for piece in self.swings.pieces for place in piece}.isdisjoint(kind.squares((at[0] + step[0], at[1] + step[1]))):
            # An act of hers opens and shuts what is there: it stopped it as it looks now, and that is kept.
            return
        ahead = {self.things[number][0] for number in self._on_the_way(kind, at, step)} - self.rules.pushed
        others = any(self.things[number][0] in self.rules.pushed for number in self._on_the_way(kind, at, step))
        floor = {colour for colour in self._into(kind, at, step) if colour != self.ground}
        if not others and len(ahead) + len(floor) == 1:
            self.rules.others_onto[kind].setdefault((ahead or floor).pop(), False)

    def _what_did_not_let_her_in(self, looked: Shape, was: Place, step: Place) -> list[int]:
        """The one colour before her, where it has kept her out more often than it has let her in: that once may have been misread."""
        ahead = [colour for colour in self._into(looked, was, step) if colour not in (self.ground, EDGE)]
        if len(ahead) != 1 or self.rules.bears.way is not None:
            # Where she rests on things, what lets her in from beside it may stop her from above.
            return []
        self.rules.stopped_after_all[ahead[0]] += 1
        if self.rules.stopped_after_all[ahead[0]] <= self.rules.let_in[ahead[0]]:
            return []
        logger.info("%s keeps her out after all", ahead[0])
        self.rules.let_in[ahead[0]] = self.rules.stopped_after_all[ahead[0]] = 0
        return ahead

    def _stayed(self, key: str, looked: Shape, was: Place, step: Place | None, change: Change) -> None:
        """A key that took her thing nowhere: something kept it out, or the key does something else."""
        if step is not None:
            self.facing = key
            if self.leads_to.get(was) == (to := (was[0] + step[0], was[1] + step[1])) or self.leads_to.get(to) == was:
                # What sent her on from the one place put her down at the other, so nothing keeps her out of it: it has sent her back.
                self.leads_to[to] = was
                return
            if (way := self.rules.bears.way) is not None and (step == (0, 0) or way.against(step)):
                # She rests on what is under her, or is up against what is over her.
                step = way.by if step == (0, 0) else (-way.by[0], -way.by[1])
            if key in self.rules.goes_round and not self.rules.goes_round[key][0] and not (
                    0 <= was[0] + step[0] <= self.still.shape[0] - looked.tall and 0 <= was[1] + step[1] <= self.still.shape[1] - looked.wide):
                # That side does not take her round.
                del self.rules.goes_round[key]
            in_hand = self._in_hand(was)
            self.stopped[was, key, in_hand] = self._looks_ahead(was, key, in_hand, self.picture)
            if key not in self.rules.slides:
                self.kept_by.add((looked, self._looks_ahead(was, key, None, self.picture)))
                if not change and in_hand is None:
                    # With something in her hand it may have been that which was kept out.
                    shown = self._but_for_her()
                    to = was[0] + step[0], was[1] + step[1]
                    self.rules.went_by((looked, how_it_looks(shown, looked, to, self.counts), how_it_looks(shown, looked, was, self.counts)), key, False)
            for number in self._on_the_way(looked, was, step):
                kind, at = self.things[number]
                if kind in self.rules.pushed:
                    against = self._into(kind, at, step) | {
                        colour for other in self._on_the_way(kind, at, step) for colour in self.things[other][0].colours}
                    # The ground that shows beside what stood there stopped nothing.
                    self.rules.pushed_against |= against - {self.ground} or against
                    self._what_it_does_not_go_onto(kind, at, step)
                    row = [self.things[other] for other in self._on_the_way(kind, at, step)]
                    if self.rules.in_a_row is None and row and all(one in self.rules.pushed and self._has_room_behind(one, there, step) for one, there in row):
                        self.rules.in_a_row = False
            self._what_she_holds_was_kept_out(looked, was, step)
            stood = [colour for colour in self._into(looked, was, step) if not self.rules.let_in[colour] and colour not in (self.ground, EDGE)]
            on_the_way = [self.things[number] for number in self._on_the_way(looked, was, step) if number != self.held]
            if barred := [(kind, at) for kind, at in on_the_way if kind in self.rules.pushed and (
                    self._into(kind, at, step) - {self.ground} or any(self.things[other] != (kind, at) for other in self._on_the_way(kind, at, step)))]:
                # What goes before her and could not says enough: what lies beside or under it is not known to have stopped her.
                on_the_way, stood = barred, []
                self.stopped.pop((was, key, self._in_hand(was)), None)
                for kind, at in barred:
                    self.stopped[at, key, (kind, (0, 0))] = self._looks_ahead(at, key, (kind, (0, 0)), self.picture)
            met = {kind for kind, _at in on_the_way}
            stood += self._what_did_not_let_her_in(looked, was, step) if not stood and not met else []
            if not stood and met <= self.rules.entered and met <= {kind for kind, at in on_the_way if at in self.been} and any(at not in self.been for _kind, at in on_the_way):
                # She has been in there among things of this kind, and there is one more of them now. That it is shut as it looks now is kept already.
                return
            # Of several things in the way any may have kept her out. What is alone in it did, whatever she thought of it before.
            if len(stood) + len(met) == 1:
                # It kept her out and she is still there: whatever the stage was once lost on, it was not that.
                self.rules.deadly -= {*stood, *(met - self.rules.alive)}
            if len(stood) + len(met) == 1 or not self.rules.solid & met and not any(self.rules.kept_out[colour] for colour in stood):
                self.rules.solid |= met
                self.rules.entered -= met
                for kind, at in on_the_way:
                    if self._has_room_behind(kind, at, step):
                        self.stayed_put[looked, kind].add(key)
                there = looked.squares((was[0] + step[0], was[1] + step[1])).keys()
                for kind, at in on_the_way:
                    self.rules.opening.kept_her_out(kind, self.rules.taken_now)
                    self.rules.came_against[kind.colours].update(colour for place, colour in kind.squares(at).items() if place in there)
                    self.rules.came_against_there[kind].update((place[0] - at[0], place[1] - at[1]) for place in kind.squares(at) if place in there)
                self.rules.kept_out.update(stood)
                for colour in stood:
                    self.rules.opening.kept_her_out(square_of(colour), self.rules.taken_now)
            return
        ahead = self.faced()
        new = (key, ahead) not in self.rules.used
        self.rules.used[key, ahead] = bool(change)
        self.tried_at[key].add(self.at)
        if self.held is not None:
            self.held = None
            return
        faced = self._thing_faced()
        if faced is None:
            return
        if self.rules.carried.get(self.things[faced][0]) == key:
            self.held = faced
        elif (change or new) and not self.does_beside.knows(key, self.picture, self.at, self._her_size(), self._where_things_stand()):
            # Whether it has been taken hold of shows in the next step: it comes along or it stays. Straight away from it there is
            # room for both.
            back = self.rules.step(self.facing)
            ways = sorted((other for other in self.keys if other != self.facing and self.rules.step(other)),
                          key=lambda other: back is None or self.rules.step(other) != (-back[0], -back[1]))
            away = next((other for other in ways
                         if all(self.rules.opens(colour, self.ground) for colour in self._into(self.hers, self.at, self.rules.step(other) or (0, 0)))), None)
            if away:
                self.plan.clear()
                self.plan.append((Act(away), None))

    def _is_a_thing_after_all(self, looked: Shape, was: Place, went: Place, before: np.ndarray, after: np.ndarray, change: Change) -> None:
        """What went with her and was not known for a thing is one, with all that are drawn like it. It may have stood against a
        wall that is partly of its colour, and been taken for a piece of that."""
        hers = looked.squares(was).keys()
        self._part_what_went_in_part({place for thing in change.went if thing.by == went for place in thing.drawn} - hers, went, before, after)
        known = {place for kind, at in self.things for place in kind.squares(at)}
        left = np.full(before.shape, EDGE)
        for thing in change.went:
            if thing.by == went:
                for place, colour in thing.drawn.items():
                    if place not in hers and place not in known and not self.counts[place]:
                        left[place] = colour
        for squares in whole_things(left, EDGE):
            kind, at = Shape.of(squares)
            if kind in self.rules.specks or kind.tall * kind.wide > A_THING * before.size or self._only_covered(kind, at, went, before, after):
                continue
            known = {place for one, at in self.things for place in one.squares(at)} | squares.keys() | hers
            self.things += [(kind, at), *((kind, other) for other in kind.alone(before) if not known & kind.squares(other).keys())]
            self.given_up.clear()
            logger.info("%d squares of %s that went with her are a thing", len(kind.drawn), sorted(kind.colours))

    def _part_what_went_in_part(self, went: set[Place], by: Place, before: np.ndarray, after: np.ndarray) -> None:
        """What she took for one thing, and of which a part went and the rest stayed as it was, is two that touched. The part that went is
        left for the look at what went with her."""
        parted: list[tuple[Shape, Place]] = []
        come_to = {(down + by[0], across + by[1]) for down, across in went}
        for number, (kind, at) in enumerate(self.things):
            own = kind.squares(at)
            rest = own.keys() - went
            if number == self.held or not rest or len(rest) == len(own) or any(before[place] != after[place] for place in rest - come_to) \
                    or any(before[place] != colour for place, colour in own.items() if place not in rest):
                # What went lay over that part of it, or it is not so that the rest has stayed.
                parted.append((kind, at))
                continue
            stayed = np.full(before.shape, EDGE)
            for place in rest:
                stayed[place] = own[place]
            # What went may have stood in a row of others like it.
            alike = laid_out_in({place: own[place] for place in rest}, Shape.of({place: own[place] for place in own.keys() - rest})[0])
            parted += [Shape.of(squares) for squares in alike or whole_things(stayed, EDGE)]
        if len(parted) != len(self.things) or parted != self.things:
            held = None if self.held is None else self.things[self.held]
            self.things, self.held = parted, None if held is None else parted.index(held)

    def _only_covered(self, kind: Shape, at: Place, went: Place, before: np.ndarray, after: np.ndarray) -> bool:
        """Whether the thing is where it was and she stands on it or a part of it, or what she holds lies there: the squares it would
        have left look as they did."""
        rows, columns = after.shape
        hers, on = set(self.hers.squares(self.at)), kind.squares((at[0] + went[0], at[1] + went[1])).keys()
        if self.held is not None and self.things[self.held] != (kind, at):
            held, was = self.things[self.held]
            hers |= held.squares((was[0] + went[0], was[1] + went[1])).keys()
        behind = [after[place] == before[place] for place in kind.squares(at).keys() - hers - on if 0 <= place[0] < rows and 0 <= place[1] < columns]
        if behind:
            return bool(sum(behind) >= STILL_KNOWN * len(behind))
        # Where she covers all of it, one that was there before beyond it is no sign that it went. A ring of its colour that is full now is.
        beyond = at[0] + went[0], at[1] + went[1]
        return STILL_KNOWN <= kind.shows(before, beyond) >= kind.shows(after, beyond)
