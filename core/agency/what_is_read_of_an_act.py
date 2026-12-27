"""What one act of hers changed, told from the pictures before and after it."""
from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Iterable

import numpy as np

from core.agency.a_key_does_what_a_press_does import in_the_middle, without_her
from core.agency.how_a_picture_is_taken_apart import laid_out_in
from core.agency.the_rules_of_a_waiting_world import Place, Shape
from core.agency.what_became_of_things import HALF, SeesWhatBecameOfThings
from core.agency.what_is_there import A_CELL, A_THING, LARGEST, STILL_KNOWN, Act
from core.agency.what_is_to_match import Control
from core.agency.what_presses_send import SMALLEST
from core.perception.a_picture_that_waits import Change, Patch, lies_on

logger = logging.getLogger("Aura.AWorldThatWaits")

__all__ = ["ReadsWhatAnActDid"]


def _as_it_looks(kind: Shape, at: Place, picture: np.ndarray, parts: frozenset[int] = frozenset()) -> Shape:
    """A thing whose colour has changed: what is most of it is of the colour it has there now, and its parts are what they were.
    ``parts`` are the colours that others have parts of."""
    many = Counter(colour for _place, colour in kind.drawn)
    main = max(many, key=lambda colour: (colour not in parts, many[colour]))
    now = Counter(int(picture[at[0] + down, at[1] + across]) for (down, across), colour in kind.drawn if colour == main).most_common(1)[0][0]
    return Shape(tuple((place, now if colour == main else colour) for place, colour in kind.drawn))


class ReadsWhatAnActDid(SeesWhatBecameOfThings):
    """What one act of hers changed, told from the pictures before and after it."""

    def _was_to_go_there(self, kind: Shape, at: Place, step: Place, over: frozenset[Place]) -> bool:
        """Whether what goes its own way, and has gone before nobody so far, was to take that step of its own, or stood before her and
        turned back. ``over`` is where she was."""
        if kind not in self.rules.goes_its_own_way or kind in self.rules.pushed or kind in self.rules.carried or (kind, at) not in self.seen_going:
            return False
        there, back = self._comes_next(kind, at), self.came_by.get((kind, at), self.rules.gaits.get(kind))
        return there >= kind.squares((at[0] + step[0], at[1] + step[1])).keys() or (
            back is not None and (-back[0], -back[1]) == step and not over.isdisjoint(kind.squares((at[0] + back[0], at[1] + back[1]))))

    def _went_along(self, looked: Shape, was: Place, went: Place, before: np.ndarray, after: np.ndarray) -> list[int]:
        """What went by the same step as her thing: it was pushed where it stood in the way, and carried where it did not."""
        in_the_way = self._on_the_way(looked, was, went)
        over = frozenset(looked.squares(was)) | (frozenset(self.things[self.held][0].squares(self.things[self.held][1])) if self.held is not None else frozenset())
        along = [number for number, (kind, at) in enumerate(self.things)
                 if self._gone(kind, at, went, before, after, frozenset() if number == self.held else over)
                 and not self._only_covered(kind, at, went, before, after)]
        # What lies under a thing that went along looked as that did, and stayed where it was. Of two of one colour it is the one that
        # has not been known to go.
        go = [self.things[number][0] in self.rules.pushed or self.things[number][0] in self.rules.carried for number in range(len(self.things))]
        along = [number for number in along if not any(
            other != number and self.things[other][0].shows(before, self.things[other][1]) >= STILL_KNOWN
            and (go[other] and not go[number] or self.things[number][0].shows(before, self.things[number][1]) < STILL_KNOWN)
            and self.things[number][0].squares(self.things[number][1]).keys() & self.things[other][0].squares(self.things[other][1]).keys() for other in along)]
        # What goes about by itself may have gone the same way at the same time: it came with her where it was against her, or what she holds.
        against = {(down + one, across + two) for down, across in over for one, two in ((-1, 0), (1, 0), (0, -1), (0, 1))}
        along = [number for number in along if number in in_the_way or number == self.held or self.things[number][0] not in self.rules.alive
                 or not against.isdisjoint(self.things[number][0].squares(self.things[number][1]))]
        # And where it would have gone there without her, that it did so before her says nothing of her having sent it.
        along = [number for number in along if number == self.held or not self._was_to_go_there(*self.things[number], went, over)]
        along += self._one_of_two_alike(went, before, after, along)
        row = self._behind_one_another([number for number in along if number in in_the_way], along, went)
        if row:
            self.rules.in_a_row = True
            in_the_way = [*in_the_way, *row]
        self._was_no_shove([self.things[number][0] for number in in_the_way if number not in along and number != self.held])
        for number in along if not self.presses else ():
            self._leave_there_what_it_lay_against(number, went, after)
        left = [self.things[number] for number in along]
        for number, to in self._went_before_her(went, before, after, along):
            kind, at = self.things[number]
            self.things[number] = kind, to
            self.brought.append(kind)
            left.append((kind, at))
            self.rules.pushed.add(kind)
            self.rules.solid.discard(kind)
        ahead = {(down + (went[0] > 0) - (went[0] < 0), across + (went[1] > 0) - (went[1] < 0)) for down, across in over}
        for number in along:
            kind, at = self.things[number]
            self.things[number] = kind, (at[0] + went[0], at[1] + went[1])
            self.brought.append(kind)
            if number in in_the_way and self.held != number:
                if kind.wide > self.hers.wide if went[0] else kind.tall > self.hers.tall:
                    self.rules.of_one_piece.add(kind)
                self.rules.pushed.add(kind)
                self.rules.solid.discard(kind)
                self.rules.went_before_her[kind] += 1
            elif self.held not in along and self._comes_along_every_way(kind, went, against.isdisjoint(kind.squares(at))):
                use = next((act.key for act in reversed(self._last_keys) if act.key != "restart" and self.rules.step(act.key) is None), None)
                if use is not None:
                    self.rules.carried[kind], self.held = use, number
                    if not any(was[0] <= down < was[0] + self.hers.tall and was[1] <= across < was[1] + self.hers.wide for down, across in kind.squares(at)):
                        self.holds_beside.add(use)
                    logger.info("a thing of %d squares comes along once %s is pressed at it", len(kind.drawn), use)
                elif kind in self.rules.pushed and not against.isdisjoint(kind.squares(at)) and kind not in self.rules.alive:
                    # It lies still but for what she does. Where it lay before her she sent it on, however far they went. Else it has come after
                    # her with nothing done to it.
                    if ahead.isdisjoint(kind.squares(at)):
                        if not self.rules.clings[kind]:
                            self.given_up.clear()
                        self.rules.clings[kind] += 1
                        logger.info("a thing of %d squares comes along from where it lies against her", len(kind.drawn))
                elif len(self.came_along[kind]) > 1:
                    # She has done nothing to it, and it goes as she goes: another that goes about, and where things stop it is its own.
                    self.rules.alive.add(kind)
                    logger.info("a thing of %d squares goes as she goes", len(kind.drawn))
        for number, (kind, at) in enumerate(self.things) if self.rules.clings else ():
            if number not in along and self.rules.clings[kind] > 0 and not against.isdisjoint(kind.squares(at)) and self._has_room_behind(kind, at, went):
                self.rules.clings[kind] -= 1
        self._see_what_they_lay_on(left, set(looked.squares((was[0] + went[0], was[1] + went[1]))), after)
        if self.held is not None:
            kind = self.things[self.held][0]
            if self.held not in along:
                self.held = None
                if kind in self.rules.supposed:
                    del self.rules.carried[kind]
                    self.rules.not_so.add(kind)
            else:
                self.rules.came_in_hand[kind].add(went)
            self.rules.supposed.discard(kind)
        return along

    def _was_no_shove(self, stood_there: list[Shape]) -> None:
        """What goes about by itself and stood where she went, and did not go before her: when it once did, that was its own way."""
        for kind in stood_there:
            if kind in self.rules.alive and kind in self.rules.pushed:
                self.rules.went_before_her[kind] -= 1
                if self.rules.went_before_her[kind] <= 0:
                    self.rules.pushed.discard(kind)

    def _comes_along_every_way(self, kind: Shape, went: Place, apart: bool) -> bool:
        """Whether that it came with her tells that she has hold of it. What goes about by itself, or is taken along somewhere else by one
        that does, may have gone the same way at the same time: that it does so whichever way she goes is another matter."""
        ways = self.came_along.setdefault(kind, set())
        ways.add(went)
        return (kind not in self.rules.alive and not (apart and self.rules.alive)) or len(ways) > 1

    def _went_before_her(self, went: Place, before: np.ndarray, after: np.ndarray, along: list[int]) -> list[tuple[int, Place]]:
        """What she came up against as she slid, and where it is now: it went before her for no more than the rest of the way."""
        if not self.rules.slick:
            return []
        way, came = (int(np.sign(went[0])), int(np.sign(went[1]))), []
        ahead = {(down + way[0], across + way[1]) for down, across in self.hers.squares(self.at)}
        for number, (kind, at) in enumerate(self.things):
            if number in along or number == self.held or kind.shows(before, at) < STILL_KNOWN or kind.shows(after, at) >= STILL_KNOWN:
                continue
            for to in kind.found(after):
                by = to[0] - at[0], to[1] - at[1]
                if (int(np.sign(by[0])), int(np.sign(by[1]))) == way and max(map(abs, by)) < max(map(abs, went)) and not ahead.isdisjoint(kind.squares(to)):
                    came.append((number, to))
        return came

    def _behind_one_another(self, run_against: list[int], along: list[int], went: Place) -> list[int]:
        """Those that went because the one before them in the row did."""
        row, ahead = [], list(run_against)
        while ahead:
            kind, at = self.things[ahead.pop()]
            beyond = [number for number in self._on_the_way(kind, at, went) if number in along and number not in row and number not in run_against and number != self.held]
            row += beyond
            ahead += beyond
        return row

    def _part_what_is_alike(self, picture: np.ndarray) -> None:
        """One has gone before her by itself. What was too large for a thing, or was one with it, may be several of those side by side."""
        held = None if self.held is None else self.things[self.held]
        several = {kind for kind in self.rules.pushed - self.rules.of_one_piece for one in self.rules.pushed
                   if len(one.drawn) < len(kind.drawn) and len(kind.drawn) % len(one.drawn) == 0 and laid_out_in(kind.squares((0, 0)), one)}
        if several:
            # Those have gone together already.
            self.rules.pushed -= several
            self.rules.in_a_row = True
            self.things = [one for number, one in enumerate(self.things) if number == self.held or one[0] not in several]
            self.held = None if self.held is None else next(number for number, one in enumerate(self.things) if one == held)
        known = {place for kind, at in self.things for place in kind.squares(at)} | self.hers.squares(self.at).keys()
        self.things += [(kind, at) for kind, at in self._things_in(picture) if kind in self.rules.pushed and known.isdisjoint(kind.squares(at))]

    def _one_of_two_alike(self, went: Place, before: np.ndarray, after: np.ndarray, along: list[int]) -> list[int]:
        """What she had with her was over another like it, which shows there still. That one like it is with her now tells that one went."""
        there: dict[tuple[Shape, Place], list[int]] = {}
        for number, one in enumerate(self.things):
            there.setdefault(one, []).append(number)
        found = []
        for (kind, at), numbers in there.items():
            on = at[0] + went[0], at[1] + went[1]
            if len(numbers) > 1 and not set(numbers) & set(along) and (kind in self.rules.pushed or kind in self.rules.carried or kind in self.with_her.kinds) and kind.squares(
                    on).keys() <= self.hers.all_of_it(self.at) and kind.shows(after, on) >= STILL_KNOWN > kind.shows(before, on):
                found.append(numbers[0])
        return found

    def _what_it_did_to_what_she_is_on(self, act: Act, hers: tuple[Shape | None, Place], before: np.ndarray, after: np.ndarray) -> None:
        """Whether a key that leaves her where she is did what a press on what she is on would do."""
        body, was = hers
        if act.at is not None or self.presses or body is None or body != self.body:
            return
        one, two = without_her(body, was, before), without_her(body, self.at, after)
        if one is not None and two is not None:
            if was != self.at:
                self.matching.passed(one[0], two[0], self.counts)
            else:
                self.matching.acted(Control(act.key, was), one[0], two[0], self.counts, self.ground)
        if was != self.at or self.rules.step(act.key) is not None:
            return
        if one is None or two is None or (one[1] == two[1] and act.key != self.as_a_press):
            return
        if one[1] != two[1]:
            self.as_a_press = act.key
        at = in_the_middle(body, was)
        self.turning.pressed(at, one[0], two[0], self.counts, self.ground)
        self.copying.pressed(at, one[0], two[0], self.counts)

    def _what_it_went_over(self, before: np.ndarray, after: np.ndarray, change: Change) -> None:
        """Where one thing alone has gone at her press, what shows where it was and lay where it is now is the ground of the place, if
        there is more of it there than any one thing is large: a piece round a hole is no ground."""
        from scipy import ndimage

        if self.body is not None or len(change.went) != 1:
            return
        was = change.went[0].drawn.keys()
        now = {(down + change.went[0].by[0], across + change.went[0].by[1]) for down, across in was}
        over = {int(after[place]) for place in was - now} | {int(before[place]) for place in now - was}
        if len(over) == 1:
            patch, _many = ndimage.label(after == (shows := over.pop()))
            if all((patch == number).sum() > A_THING * after.size for number in {int(patch[place]) for place in was - now}):
                self.floor = shows

    def _what_the_press_did(self, act: Act, before: np.ndarray, after: np.ndarray, change: Change) -> None:
        patch = self._pressed_on(before, act.where)
        if self._chose_another(act.where, after):
            self.pressed[patch.kind]["chosen"] += 1
            return
        did = "nothing"
        if change:
            did = ("went" if change.went else "coloured" if change.coloured else "turned" if change.turned
                   else "nothing" if all(self.counts[down, across] for down, across, _, _ in change.left_over) else "redrew")
        self._what_it_went_over(before, after, change)
        self.pressing.pressed(act.where, before, after, change, self.ground)
        self.turning.pressed(act.where, before, after, self.counts, self.ground)
        if self.going_round.pressed(act.where, before, after, self.counts, self.ground):
            self.plan.clear()
        self.carrying_round.pressed(act.where, before, after, self.counts, self.ground)
        if patch.colour != self.ground:
            self.matching.acted(Control(patch.kind, patch.middle), before, after, self.counts, self.ground)
        if self.clearing.pressed(act.where, before, after, self.counts, self.ground):
            self.plan.clear()
        self.shown.pressed(act.where, before, after, self.ground)
        self.copying.pressed(act.where, before, after, self.counts)
        if self.drawn_before is not None and self.drawn_now is not None and self.drawn_before.shape == self.drawn_now.shape == self.counts.shape and (
                self.writing.pressed(act.where, self.drawn_before, self.drawn_now, self.counts)):
            self.plan.clear()
        self.differing.pressed(act.where, before, after, self.counts)
        if self.each_place.pressed(act.where, before, after, self.counts, self.ground):
            self.plan.clear()
        self.joining.pressed(act.where, before, after)
        self.sending.pressed(act.where, before, after, change)
        self.leaping.pressed(act.where, self._things_in(before), self._things_in(after), before == self.ground)
        if did == "nothing" and self.shown.in_order is None:
            # Of several to be pressed one after another, each is to do something, as far as she knows.
            self.plan.clear()
        if did == "nothing":
            self.unanswered |= {(kind, where) for kind, where in self.things if act.where in kind.squares(where)}
        self.filling.pressed(act.where, self.taken, before, after)
        self.in_hand.pressed(act.where, before, after, self.counts, self.ground)
        self._is_only_marked(patch, before, after, did)
        self._is_a_button(patch, act.where, after, change)
        was, now = self.state(before), self.state(after)
        self.parts.pressed(act.where, before, was, now, self.ground, A_THING * before.size)
        if self.as_one.pressed(act.where, before, after, self.ground, round(LARGEST * before.size)):
            self._known_by_what_is_pressed()
        patch = self.as_one.whole(before, act.where, self.ground) or patch
        changed = (before != after) & ~self.counts
        alone = bool(changed[patch.places].all()) and int(changed.sum()) == patch.size
        if self.as_one.came_of(was, act, now, f"{did}, it alone" if alone else did):
            self.tried[now].setdefault(self.as_kept(act, after), was)
        if did == "nothing" and self._is_on_hers(act.where):
            # What is in her hand already is not taken into it. Of the others that look like it this says nothing.
            self.pressed["hers"][did] += 1
            return
        if act.where in self._ends_of(patch):
            self.pressed["end", patch.kind][did] += 1
        else:
            self.pressed[patch.kind][did] += 1
        self.pressed["on", patch.kind, lies_on(patch, before)][did] += 1
        self.pressed[patch.colour,][did] += 1
        if act.where in self._bare_cells(before):
            self.pressed[A_CELL][did] += 1

    def _is_on_hers(self, at: Place) -> bool:
        return self.body is not None and self.at is not None and at in self.hers.squares(self.at)

    def _chose_another(self, at: Place, after: np.ndarray) -> bool:
        """Whether the press made another thing hers: the one she had lost its mark, and the one that was pressed has it."""
        if self.body is None or self.body.shows(after, self.at) == 1.0:
            return False
        there = [number for number, (kind, where) in enumerate(self.things) if at in kind.squares(where)
                 and any(after[place] != self.picture[place] for place in kind.squares(where))]
        if not there:
            return False
        # Where one lies on another, it is the one that shows.
        number = max(there, key=lambda number: self.things[number][0].shows(self.picture, self.things[number][1]))
        kind, where = self.things[number]
        parts = frozenset(colour for one, _at in self.things for colour in one.colours - {one.main})
        old, old_at = _as_it_looks(self.body, self.at, after, parts), self.at
        new, new_at = _as_it_looks(kind, where, after), where
        # What it is joined by may show only once it is hers. Where another lies over it, it is as it was.
        over = self.body.squares(self.at).keys() | {place for other, (one, there) in enumerate(self.things) if other != number for place in one.squares(there)}
        shown = {place: int(after[where[0] + place[0], where[1] + place[1]]) for place, _colour in new.drawn}
        new = Shape(tuple((place, colour if shown[place] == self.ground or (colour != new.main and (where[0] + place[0], where[1] + place[1]) in over)
                           else shown[place]) for place, colour in new.drawn))
        # What the one has lost and the other got, all of it in the same places of it, only marks which is hers.
        lost = set(self.body.drawn) - {(place, colour) for place, colour in Shape.of({one: int(after[one]) for one in self.body.squares(self.at)})[0].drawn}
        got = set(new.drawn) - set(kind.drawn)
        both = {colour for _place, colour in lost} & {colour for _place, colour in got}
        marks = {colour for colour in both if {one for one in lost if one[1] == colour} == {one for one in got if one[1] == colour}}
        self.marked_by = (self.marked_by | marks) - (both - marks)
        old = self._as_it_shows(old, old_at, after, over=kind.squares(where).keys())
        if marks:
            old = Shape(tuple((place, old.main if (place, colour) in lost and colour in marks else colour) for place, colour in old.drawn))
        self._is_hers_now(number, new, new_at, old, old_at)
        return True

    def _is_marked_now(self, number: int, marks: Iterable[Place], after: np.ndarray) -> None:
        """The marks that show which is hers lie in the hollows of that thing now, and what was hers has none."""
        kind, where = self.things[number]
        new = Shape.of(kind.squares(where) | {place: int(after[place]) for place in marks})
        left = {place: int(after[place]) for place in self.body.squares(self.at) if after[place] != self.ground}
        # Where nothing shows any more of what was hers, it keeps the look it had: it is known to have been there, and may show again.
        self._is_hers_now(number, *new, *(Shape.of(left) if left else (self.body, self.at)))

    def _is_hers_now(self, number: int, new: Shape, new_at: Place, old: Shape, old_at: Place) -> None:
        kind, where = self.things[number]
        logger.info("another thing is hers now, at %s", where)
        self.things[number] = old, old_at
        # Where the one could not be brought to the other may come. What has been left in a place that it fits stays there.
        self.met = {one for one in self.met if one in self.things} | ({(old, old_at)} if (self.body, self.at) in self.met else set())
        self.body, self.at = new, new_at
        self.chosen |= {new, old}
        self.rules.solid -= {kind, old, new}
        self.plan.clear()
        self.facing, self.held = "", None
        self.given_up.clear()

    def _as_it_shows(self, one: Shape, at: Place, picture: np.ndarray, over: Iterable[Place]) -> Shape:
        """The thing that was hers with those parts of it that show now in a colour of their own, neither that of most of it, then or
        now, nor the ground. A colour of it that lay over such a part only marked it as hers, wherever on it that was."""
        covered = set(over) | {place for kind, where in self.things for place in kind.squares(where)}
        now = {place: int(picture[at[0] + place[0], at[1] + place[1]]) for place, _colour in one.drawn}
        seen = {place for place in now if (at[0] + place[0], at[1] + place[1]) not in covered and now[place] != self.ground}
        plain = {one.main, *(colour for colour, _many in Counter(now[place] for place in seen).most_common(1))}
        own = {place for place in seen if now[place] not in plain}
        laid_over = {colour for place, colour in one.drawn if place in own and colour not in (now[place], one.main)}
        self.marked_by |= laid_over
        return Shape(tuple((place, now[place] if place in own or (place in seen and colour in laid_over) else colour) for place, colour in one.drawn))

    def _is_only_marked(self, patch: Patch, before: np.ndarray, after: np.ndarray, did: str) -> None:
        """Whether the press only marked what it was on: that stays as it is, and what changed is a little round about it."""
        if self.taken is not None and patch.shape != self.taken.shape:
            self.pressed_with.add((self.taken.shape, patch.kind))
            self.goes_with.tried(self.taken, patch, before, after)
        if did != "nothing" and self.marked and not any(patch.top <= down < patch.top + patch.mask.shape[0] and patch.left <= across < patch.left + patch.mask.shape[1]
                                                        for down, across in self.marked):
            self.marks_went += all(after[place] == was for place, (was, _is) in self.marked.items())
            self.marks_stayed += all(after[place] == now for place, (_was, now) in self.marked.items())
        if did == "nothing":
            if self.taken is not None and not self._marks_show(after):
                self.taken = None
            return
        rows, columns = np.nonzero((before != after) & ~self.counts)
        self.marked = {(int(down), int(across)): (int(before[down, across]), int(after[down, across])) for down, across in zip(rows, columns, strict=True)}
        beside = max(patch.mask.shape) // 2 + 1
        top, left, past_down, past_across = patch.box
        near = (rows >= top - beside) & (rows < past_down + beside) & (columns >= left - beside) & (columns < past_across + beside)
        stays = (after[patch.places] == patch.colour).mean() >= HALF
        if stays and near.any() and patch.size >= SMALLEST and (near.all() or self.taken is not None) and self.marks_stayed <= self.marks_went:
            self.taken = patch
            self.marks = after[top - min(top, beside):past_down + beside, left - min(left, beside):past_across + beside].copy()
        else:
            self.taken = None
