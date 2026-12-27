"""What goes on in a world that waits, over and above what she does herself: things that go about at each act of hers, that bring
other things with them, that come at her, and the marks that only count her acts.

What goes by itself is learned from where it went, and foreseen by its own steps for as long as it keeps to them. Where something
is not where her plan had it the plan is dropped.

Nothing here knows a game.
"""
from __future__ import annotations

import logging
from collections.abc import Callable

import numpy as np

from core.agency.the_rules_of_a_waiting_world import EDGE, Place, Shape, Standing, goes
from core.agency.what_an_act_will_come_to import ReckonsWithAnAct
from core.agency.what_goes_by_itself_there import AHEAD
from core.agency.what_is_there import STILL_KNOWN, TO_AND_FRO, Act
from core.perception.a_picture_that_waits import Change

logger = logging.getLogger("Aura.AWorldThatWaits")

__all__ = ["GoesOnThere"]

#: From how many places a key is tried that takes her nowhere, before it is taken for one that does something else.
TRIED_AT = 4
#: At how many acts a strip goes further along its line before it is taken for a bar that counts.
COUNTED = 3
#: The part of a picture's side that a bar there is as wide as at the most, and that far from the edge.
THIN = 16
#: How far one strip of such a bar may begin from where the last ended.
NEAR = 2


def a_bar_at_the_edge(places: np.ndarray) -> bool:
    """Whether these squares are one thin bar, full and straight, that goes along most of an edge of the picture."""
    rows, columns = np.nonzero(places)
    if not len(rows):
        return False
    (top, left), (low, right), side = (int(rows.min()), int(columns.min())), (int(rows.max()), int(columns.max())), max(places.shape)
    tall, wide, near = low - top + 1, right - left + 1, side // THIN
    if len(rows) != tall * wide or min(tall, wide) > near or max(tall, wide) < side // 2:
        return False
    return bool(min(top, places.shape[0] - 1 - low) < near if wide > tall else min(left, places.shape[1] - 1 - right) < near)


def _off_the_end(before: np.ndarray, was: int, strip: tuple[int, int, int, int]) -> int | None:
    """Whether a strip of this colour was the end of such a bar, over the whole of its width: 0 where the bar lies across the picture and
    1 where it goes down. A bar like that is there to count, and one strip is enough to know it by."""
    from scipy import ndimage

    numbered, _many = ndimage.label(before == was)
    bar = numbered == numbered[strip[0], strip[2]]
    if not a_bar_at_the_edge(bar):
        return None
    rows, columns = np.nonzero(bar)
    top, low, left, right = int(rows.min()), int(rows.max()), int(columns.min()), int(columns.max())
    if low - top < right - left:
        return 0 if strip[:2] == (top, low) and (strip[2] == left or strip[3] == right) else None
    return 1 if strip[2:] == (left, right) and (strip[0] == top or strip[1] == low) else None


def _further_along(strips: list[tuple[int, int, int, int]], across: int) -> bool:
    """Whether strips lie in the same rows (``across`` 0) or columns (1), each against the one before it, all the one way. Places
    filled one after the other with room between them are no bar: they may be what she has done so far."""
    if len({one[2 * across:2 * across + 2] for one in strips}) > 1:
        return False
    along = [one[2 - 2 * across:4 - 2 * across] for one in strips]
    pairs = list(zip(along, along[1:], strict=False))
    return all(0 < two[0] - one[1] <= NEAR for one, two in pairs) or all(0 < one[0] - two[1] <= NEAR for one, two in pairs)


def _nearest(places: list[Place], to: Place) -> Place:
    return min(places, key=lambda one: abs(one[0] - to[0]) + abs(one[1] - to[1]))


class GoesOnThere(ReckonsWithAnAct):
    """One such world, with what goes on in it that no act of hers has done."""

    def _look_again(self, picture: np.ndarray) -> None:
        """Where each thing is now. What is not where it should be went by no act of hers, and her plan did not reckon with it."""
        hers = self.body.squares(self.at).keys() if self.body is not None else set()
        # She has come to where one that goes about was. It is under her, or it has gone on and shows somewhere else.
        under_her = {number for number, (kind, at) in enumerate(self.things) if kind in self.rules.alive and number != self.held and kind.squares(at).keys() <= hers
                     and any((kind, to) not in self.things for to in kind.found(picture))}
        gone = [number for number, (kind, at) in enumerate(self.things) if number != self.held and (number in under_her or not kind.squares(at).keys() <= hers)
                and kind.shows(picture, at) < (1.0 if kind in self.rules.alive else STILL_KNOWN)
                and (kind in self.rules.alive or self._shows_beside_hers(kind, at, picture) < STILL_KNOWN)]
        went, over = [], set(hers)
        left: list[tuple[Shape, Place]] = []
        beside_her = {(down + one, across + two) for down, across in hers for one in (-1, 0, 1) for two in (-1, 0, 1)}
        for number in sorted(gone, key=lambda number: (-len(self.things[number][0].drawn), self._how_far_it_went(number, gone, picture))):
            kind, was = self.things[number]
            if number not in under_her and kind.squares(was).keys() <= over:
                # Something larger has come to lie over it.
                gone.remove(number)
                continue
            taken = {at for other, (one, at) in enumerate(self.things) if other != number and one == kind}
            # A part of what has stood there all along, something larger or others like it side by side, is no place it has gone to.
            stands = {one for other, (what, at) in enumerate(self.things) if other not in gone and len(what.drawn) >= len(kind.drawn) for one in what.squares(at).items()}
            places = [at for at in kind.found(picture) if at not in taken and not kind.squares(at).items() <= stands]
            if was in self.been and not self.rules.alive | self.rules.pushed | self.rules.carried.keys() >= {kind}:
                # She has been on it and it is gone. One like it that shows anywhere but against her tells what she has, and is not it.
                places = [at for at in places if not beside_her.isdisjoint(kind.squares(at))]
            if not places and kind in self.rules.alive:
                places = self._marked_before_her(kind, was, picture) or [at for at in self._changed_as_it_came(kind, was, picture) if at not in taken]
            if places:
                now = min(places, key=lambda at: abs(at[0] - was[0]) + abs(at[1] - was[1]))
                self.things[number] = kind, now
                went.append((kind, now[0] - was[0], now[1] - was[1]))
                left.append((kind, was))
                over |= kind.squares(now).keys()
                if self.in_her_place.called_back:
                    # The stage has been set as it was. What is elsewhere now was put there, and has not gone by itself.
                    continue
                if self._was_sent_on(kind, was, now):
                    for place in kind.squares(was):
                        self.still[place] = self.ground if place in hers else picture[place]
                    continue
                if not self._was_reckoned_with(kind, was, now):
                    self._drop_a_way()
                self.waited = 0
                if kind in self.rules.carried or kind in self.rules.pushed:
                    self.rules.moved_by_others.add(kind)
                self.rules.alive.add(kind)
                self.seen_going.add((kind, now))
                if self.key_goes is not None and not goes((now[0] - was[0], now[1] - was[1]), self.key_goes):
                    self.rules.goes_its_own_way.add(kind)
                self.came_at[kind, now] = self.acts_here
                self._see_where_it_turns(kind, was, (now[0] - was[0], now[1] - was[1]), picture)
                self.rules.gaits[kind] = self.came_by[kind, now] = now[0] - was[0], now[1] - was[1]
                if not self.acts_here:
                    self.sets_out[kind, was] = self.came_by[kind, now]
                for place in kind.squares(was):
                    self.still[place] = self.ground if place in hers else picture[place]
        self._see_what_they_lay_on(left, set(hers), picture)
        if len(went) == 1 and went[0][0] not in self.rules.goes_alone and len(self.rules.came_in_hand[went[0][0]]) < 2 and 0 in went[0][1:] and max(map(abs, went[0][1:])) <= max(went[0][0].tall, went[0][0].wide):
            # What goes with nothing else going goes of itself, and what goes only with another is brought. Of what she has had in hand
            # this way and that, that she could not see who brought it says nothing.
            self.rules.goes_alone.add(went[0][0])
            logger.info("a thing of %d squares of %s goes of itself, by %s", len(went[0][0].drawn), sorted(went[0][0].colours), went[0][1:])
            self.rules.carried.pop(went[0][0], None)
        for kind, at in self.things:
            if kind in self.rules.alive:
                for place, colour in kind.squares(at).items():
                    if self.still[place] == colour:
                        self.still[place] = self.ground
        if any(self.things[number][0] in self.rules.alive for number in gone):
            # What could not be come to with that in the way may be come to now.
            self.given_up.clear()
        # Where it stood there is bare floor now: it is gone. What only looks otherwise is still there.
        bare = self._other_floors() | {self.ground}
        lost = [number for number in gone if all(picture[place] in bare or place in hers for place in self.things[number][0].squares(self.things[number][1]))]
        # What can be taken along may have lain on something else, and only that shows there now.
        others = [number for number in gone if number not in lost and self._only_what_stands_shows(*self.things[number], hers, picture)]
        self._see_what_they_lay_on([self.things[number] for number in others], set(hers), picture, but=others)
        for number in others:
            for place in self.things[number][0].squares(self.things[number][1]).keys() - hers:
                self.still[place] = picture[place]
        lost = sorted([*lost, *others])
        for kind in [kind for kind, many in self.missing.items() if many]:
            taken = {at for one, at in self.things if one == kind}
            larger = [one.squares(at).items() for one, at in self.things if len(one.drawn) > len(kind.drawn)]
            shows = [at for at in kind.told_apart(picture) if not any(kind.squares(at).items() <= one for one in larger)]
            for at in shows:
                if at not in taken and self.missing[kind] and not (self.took[kind] and beside_her.isdisjoint(kind.squares(at))):
                    # It went out of sight, as a thing does that another carries, and is back.
                    self.things.append((kind, at))
                    self.missing[kind] -= 1
                    if (went_from := self.gone_from[kind]) and (kind in self.rules.carried or kind in self.rules.pushed):
                        came = _nearest(went_from, at)
                        went_from.remove(came)
                        if came != at:
                            self.rules.moved_by_others.add(kind)
                    self.given_up.clear()
        if lost:
            # With that gone, what it barred may be done now.
            self.given_up.clear()
        for number in reversed(lost):
            kind, at = self.things.pop(number)
            self.missing[kind] += 1
            self.gone_from[kind].append(at)
            if number != self.held and self._within(kind, at, [(to, where) for to, where in self.things if any(
                    ended.brought == kind and ended.to.colours == to.colours for ended in self.ended)]):
                self.taken_off.add(kind)
                by = {(down + one, across + two) for down, across in kind.squares(at) for one, two in ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1))}
                self.rules.takes_off |= {other for other, where in self.things if other in self.rules.alive and other != kind and not by.isdisjoint(other.squares(where))}
            self.went_whole.add(kind)
            if at in self.been and (kind, at) not in self.not_as_it_was:
                self.rules.taken.add(kind)
                self.took[kind] += 1
            self.held = None if self.held == number else self.held - (number < self.held) if self.held is not None else None
        self._one_look_at_a_place(picture)
        self._what_ended_one_comes_to_show(picture)
        # What was seen of a thing while the rest of it looked otherwise is a part of it again.
        whole = [kind.squares(at).items() for kind, at in self.things if len(kind.colours) > 1 and (kind in self.rules.carried or kind in self.rules.pushed)]
        for number in reversed(range(len(self.things))):
            kind, at = self.things[number]
            if number != self.held and any(kind.squares(at).items() < one for one in whole):
                self.things.pop(number)
                self.held = self.held - (number < self.held) if self.held is not None else None
        if lost:
            self._drop_a_way(has_gone=True)

    def _what_ended_one_comes_to_show(self, picture: np.ndarray) -> None:
        """What ended an earlier stage is to be seen now in something larger that was taken for one thing: a way out that looked otherwise
        while it was shut, read as one with the post it lies against."""
        for kind in {what for onto in self.ended_on for what in onto if isinstance(what, Shape)} - {kind for kind, _at in self.things}:
            for at in kind.alone(picture):
                own = kind.squares(at).keys()
                for number, (other, its) in enumerate(self.things):
                    if number != self.held and own < (lies := other.squares(its)).keys():
                        rest = {place: colour for place, colour in lies.items() if place not in own}
                        parts = [(kind, at), *map(Shape.of, self._pieces_of(rest, other.colours, picture.shape))]
                        self.things[number:number + 1] = parts
                        self.held = self.held + len(parts) - 1 if self.held is not None and self.held > number else self.held
                        # She may have been on the one of them and not on the other.
                        hers = {place for where in self.been - {its} for place in self.hers.squares(where)} if self.body is not None else set()
                        self.been -= {where for part, where in parts if hers.isdisjoint(part.squares(where))}
                        return

    def _one_look_at_a_place(self, picture: np.ndarray) -> None:
        """What she can take along, and looks otherwise now, as another thing does that she can take along and that is taken to lie in the very
        same place, is that one: there is one thing there and not two. What an earlier stage ended by is kept, whatever it looks like for now."""
        hers = self.rules.pushed | self.rules.carried.keys()
        for number in reversed(range(len(self.things))):
            kind, at = self.things[number]
            if number == self.held or kind not in hers or any(ended.brought == kind for ended in self.ended) or kind.shows(picture, at) >= STILL_KNOWN:
                continue
            squares = kind.squares(at).keys()
            if any(other != number and one in hers and one.squares(where).keys() == squares and one.shows(picture, where) >= STILL_KNOWN
                   for other, (one, where) in enumerate(self.things)):
                self.things.pop(number)
                self.missing[kind] += 1
                self.gone_from[kind].append(at)
                self.held = self.held - (number < self.held) if self.held is not None else None

    def _what_counts(self, act: Act, change: Change, before: np.ndarray) -> None:
        """A bar that counts loses a strip at an act, of any thickness, always from one colour to one other, and always further along
        the same line. It lies away from her and from where she pressed: what she leaves behind her goes along with her."""
        most = max(before.shape) // 8
        strips = {}
        for way in {(was, now) for _, _, was, now in change.left_over}:
            places = [(down, across) for down, across, was, now in change.left_over if (was, now) == way]
            rows, columns = {down for down, _ in places}, {across for _, across in places}
            if max(len(rows), len(columns)) <= most and len(places) == len(rows) * len(columns) and not self._is_by_her(rows, columns, act):
                strips[way] = min(rows), max(rows), min(columns), max(columns)
        self.strips = strips
        for (was, now), strip in strips.items():
            # What has gone back is no count, but for what is known to count her steps.
            if self.counted.pop((now, was), None) and not self.her_steps.is_the_row(was, now):
                self.went_back[now, was] += 1
                lines = np.zeros(before.shape, bool)
                lines[strip[0]:strip[1] + 1] = lines[:, strip[2]:strip[3] + 1] = True
                self.counts[np.isin(before, (was, now)) & lines] = False
                self.counted[was, now].clear()
        for way, strip in strips.items():
            seen = self.counted[way]
            if seen and not any(_further_along([*seen, strip], line) for line in (0, 1)):
                seen.clear()
            seen.append(strip)
            along = _off_the_end(before, way[0], strip)
            if len(seen) < COUNTED and along is None or self.went_back[way] >= 2:
                continue
            across = along if along is not None else 0 if _further_along(seen, 0) else 1
            first, last = strip[2 * across], strip[2 * across + 1] + 1
            of_it = np.isin(before if across == 0 else before.T, way)[first:last].all(axis=0)
            numbered = np.cumsum(~of_it)
            run = of_it & np.isin(numbered, [numbered[one[2 - 2 * across]] for one in seen])
            (self.counts if across == 0 else self.counts.T)[first:last] |= run

    def _is_by_her(self, rows: set[int], columns: set[int], act: Act) -> bool:
        """Whether a strip touches her own thing or the place she pressed."""
        hers = [] if self.body is None else list(self.body.squares(self.at))
        return any(min(rows) - 1 <= down <= max(rows) + 1 and min(columns) - 1 <= across <= max(columns) + 1
                   for down, across in ([*hers, act.at] if act.at is not None else hers))

    def _gone(self, kind: Shape, at: Place, went: Place, before: np.ndarray, after: np.ndarray, over: frozenset[Place] = frozenset()) -> bool:
        """Whether the thing is a step on: it shows there, as it was drawn or as it looked last, and no longer where it was. What lay
        ``over`` it says nothing of it."""
        rows, columns = before.shape
        squares = [place for place in kind.squares(at) if 0 <= place[0] < rows and 0 <= place[1] < columns]
        on = (at[0] + went[0], at[1] + went[1])
        if len(squares) < len(kind.drawn) or not (0 <= on[0] <= rows - kind.tall and 0 <= on[1] <= columns - kind.wide):
            return False
        if kind.shows(after, on) >= STILL_KNOWN > kind.shows(after, at) and kind.shows(before, at) >= STILL_KNOWN:
            return True
        # Bare ground there says nothing of it, and is as bare a step on.
        bare = [place for place in squares if place not in over and before[place] != self.ground]
        if not bare:
            return False
        there = sum(before[place] == after[place[0] + went[0], place[1] + went[1]] for place in bare) / len(bare)
        here = sum(before[place] == after[place] for place in bare) / len(bare)
        return bool(max(kind.shows(after, on), there) >= STILL_KNOWN > max(kind.shows(after, at), here))

    def _go_on(self) -> Act | None:
        if not self.plan:
            self.foreseen = None
            return None
        act, self.foreseen = self.plan.popleft()
        return act

    def _make_way(self) -> Act | None:
        """Where she and one that goes about keep stepping aside for each other, the same way each time, a step away from it to where she
        has not been of late, so that it can go by."""
        here = list(self.lately)
        if self.body is None or len(here) < TO_AND_FRO or here[0] == here[1] or here[2:] != here[:-2]:
            return None
        near = [at for kind, at in self.things if kind in self.rules.alive and self.acts_here - self.came_at.get((kind, at), -AHEAD) <= 1
                and max(abs(at[0] - self.at[0]) - self.hers.tall, abs(at[1] - self.at[1]) - self.hers.wide) < max(self.hers.tall, self.hers.wide)]
        if not near:
            return None
        world, now, _numbers = self._world()
        ways = [(min(abs(then[0].at[0] - at[0]) + abs(then[0].at[1] - at[1]) for at in near), -turn, key) for turn, key in enumerate(self.keys)
                if self.rules.step(key) and (then := world.after(now, key)) and then[1] and then[0].at not in here and then[0].things == now.things]
        if not ways:
            return None
        self.lately.clear()
        self.why = "out of the way of one that goes about"
        return Act(max(ways)[2])

    def _keys_that_go(self) -> list[str]:
        """The keys a way is made of: those that take her somewhere, those that have swung something where she faced it, and those that make
        another thing go."""
        send = {seen.way.when.key for kind in self.rules.alive if (seen := self.rules.ways[kind]).way is not None}
        if self.rules.by_look.holds:
            # What only turns her is a part of a way too.
            return [key for key in self.keys if key in self.rules.by_look.keys() or key in send or any(how == key for how, _at in self.swings.brings)]
        return [key for key in self.keys if self.rules.step(key) or key in send or any(how == key for how, _at in self.swings.brings)]

    def _take(self, way: list[tuple[str, Standing]] | None, why: str) -> Act | None:
        if not way or self._does_nothing(Act(way[0][0])):
            return None
        if (self.state(self.picture), Act(way[0][0])) in self.this_time:
            self.rounds += 1
            if self.rounds > TRIED_AT:
                return None
        self.why = why
        self.plan.extend((Act(key), then.at) for key, then in way)
        self.sets_out_on = list(way)
        return self._go_on()

    def _part_what_lay_there_first(self) -> None:
        """What she can take along was read as one with what it lay against as the stage began, while she did not know that it goes. Known
        now, it is a thing of its own there too."""
        goes = {kind for kind in (*self.rules.pushed, *self.rules.carried)}
        for number in range(len(self.things_first)):
            whole, at = self.things_first[number]
            lies = whole.squares(at)
            there = np.full(self.still_first.shape, EDGE)
            for place, colour in lies.items():
                if 0 <= place[0] < there.shape[0] and 0 <= place[1] < there.shape[1]:
                    there[place] = colour
            for kind in sorted((kind for kind in goes if len(kind.drawn) < len(whole.drawn) and kind.colours <= whole.colours), key=lambda kind: -len(kind.drawn)):
                for where in kind.told_apart(there):
                    own = kind.squares(where)
                    rest = {place: colour for place, colour in lies.items() if place not in own}
                    self.things_first[number:number + 1] = [(kind, where), *map(Shape.of, self._pieces_of(rest, whole.colours, there.shape))]
                    return self._part_what_lay_there_first()

    def _again_once_if(self, could: Callable[[], bool]) -> Act | None:
        """The same, but not a second time from where it has been begun again before: what was to be otherwise has not come out otherwise."""
        stands = self.state(self.picture)
        act = None if stands in self.begun_from else self._again_if(could)
        if act is not None:
            self.begun_from.add(stands)
        return act

    def _again_if(self, could: Callable[[], bool]) -> Act | None:
        """The stage begun again, if what cannot be done from here could be done from its beginning."""
        if self.first is None or self.state(self.picture) == self.began or not self.things_first or self.begun_again >= TRIED_AT:
            return None
        self._part_what_lay_there_first()
        now = self.things, self.at, self.held, self.facing, self.still, self.given_up, self.walked, self.been
        try:
            self.things, self.at, self.held, self.facing = list(self.things_first), self.first, None, ""
            self.still, self.given_up, self.walked, self.been = self.still_first, set(), [], set()
            can = could()
        finally:
            self.things, self.at, self.held, self.facing, self.still, self.given_up, self.walked, self.been = now
            self.plan.clear()
            self.foreseen = None
        if not can:
            return None
        self.begun_again += 1
        self.why = "it could be done from the beginning, and no more from here"
        return Act("restart")
