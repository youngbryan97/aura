"""What a key did to her and to what lay before her, kept as a rule."""
from __future__ import annotations

import logging
from collections import Counter
from typing import Any

import numpy as np

from core.agency.the_rules_of_a_waiting_world import EDGE, WAYS, Place, Shape, goes
from core.agency.what_an_act_swings import INTO, LAID, LIFTED, OFF, ONTO
from core.agency.what_is_read_of_an_act import ReadsWhatAnActDid
from core.agency.what_is_there import LARGEST, STILL_KNOWN, Act
from core.perception.a_picture_that_waits import NEARLY_ALL, Change, Together, whole_things

logger = logging.getLogger("Aura.AWorldThatWaits")

__all__ = ["LearnsWhatAKeyDoes"]

#: The ideas that are for finding out what an act does. What they try is untried, so none of it was in vain.
FINDS_OUT = frozenset({"_where_something_is_untried", "_press_what_is_new", "_find_out_what_makes_the_part", "_try_each_key"})


def _stayed_behind(whole: dict[Place, int], went: Together, after: np.ndarray) -> bool:
    """Whether all that did not go with the part that went shows where it was, and not where it would have gone with it."""
    rest = {place: colour for place, colour in whole.items() if place not in went.drawn}

    def shows(by: Place) -> bool:
        return all(0 <= down + by[0] < after.shape[0] and 0 <= across + by[1] < after.shape[1] and after[down + by[0], across + by[1]] == colour
                   for (down, across), colour in rest.items())

    return bool(rest) and shows((0, 0)) and not shows(went.by)


class LearnsWhatAKeyDoes(ReadsWhatAnActDid):
    """What a key did to her and to what lay before her, kept as a rule."""

    def _what_she_runs_at(self, act: Act) -> tuple[tuple[Shape, Place], Place, Place] | None:
        """The one thing right before her that the key has her run against, by which step, and from where."""
        step = self.rules.step(act.key) if act.at is None and self.body is not None and self.held is None else None
        met = [] if step is None or self.body is None else self._on_the_way(self.body, self.at, step)
        return None if step is None or len(met) != 1 else (self.things[met[0]], step, self.at)

    def _what_is_done(self, act: Act) -> dict[str, tuple[Place, frozenset[Any]]]:
        """What the act may come to, at which place, and at what: a key at what she faces, coming onto something, leaving
        something or running against it, and what she brings coming onto something or leaving it."""
        if self.body is None or act.at is not None:
            return {}
        step = self.rules.step(act.key)
        if step is None:
            way = self.rules.step(self.facing) if self.facing else None
            return {act.key: ((self.at[0] + way[0], self.at[1] + way[1]), self.faced())} if way else {}
        on = frozenset({kind for kind, at in self.things if self.body.meets(self.at, kind, at)} | self._into(self.body, self.at, (0, 0)) - {self.ground, EDGE})
        if self.stands_on[0] == self.at:
            # What she came onto is under her, though it may look otherwise since she is there.
            on |= self.stands_on[1]
        to, onto = (self.at[0] + step[0], self.at[1] + step[1]), self._coming_onto(act.key)
        does = {ONTO: (to, onto), OFF: (self.at, on), INTO: (to, onto)}
        before_her = self._on_the_way(self.body, self.at, step) if self.held is None else [self.held]
        # Of several there, the open posts of a gate and a box between them, the one that goes before her is the box.
        with_her = before_her if len(before_her) == 1 else [number for number in before_her if self.things[number][0] in self.rules.pushed]
        if len(with_her) == 1:
            kind, at = self.things[with_her[0]]
            for how, by in ((LAID, step), (LIFTED, (0, 0))):
                lies = at[0] + by[0], at[1] + by[1]
                under = {other for other, where in self.things if (other, where) != (kind, at) and kind.meets(lies, other, where)}
                does[how] = self.body.in_the_middle_of(kind, lies), frozenset(under | self._into(kind, at, by) - {self.ground, EDGE})
        return does

    def _what_changed_elsewhere(self, act: Act, does: dict[str, tuple[Place, frozenset[Any]]], hers: tuple[Shape | None, Place], moved: set[Place],
                                before: np.ndarray, picture: np.ndarray, change: Change, took: Counter[Shape]) -> None:
        """What the act changed that is not of her own going, nor of a thing that went. Where she has gone, or tried to, is no news.
        She had so many of each kind before it as ``took`` says."""
        body, was = hers
        if body is None or self.body is None or self.in_her_place.called_back:
            # As the stage is set as it was, everything in it may look otherwise, and none of it has to do with where she was.
            return
        step = self.rules.step(act.key) if act.at is None else None
        own = set(body.squares(was)) | set(self.body.squares(self.at))
        if before.shape == picture.shape:
            own |= self.changed_elsewhere.between_her_parts(body.all_of_it(was) - own, self.body.all_of_it(self.at) - own, before, picture)
        went = {place for thing in change.went for place in (*thing.drawn, *((down + thing.by[0], across + thing.by[1]) for down, across in thing.drawn))}
        # One that goes where she went and stands there for her is no news either.
        own |= {place for at in self.in_her_place.where_they_go() for place in body.all_of_it(at)}
        by_other_means = {place for kind, at in self.things if kind in self.rules.alive or kind in self.rules.pushed or kind in self.rules.carried
                          # What she pushes hides what lies under it, also where it is drawn with nothing in its middle.
                          for place in (kind.all_of_it(at) if kind in self.rules.pushed else kind.squares(at))}
        to = set() if step is None else body.all_of_it((was[0] + step[0], was[1] + step[1]))
        # What she pushed has gone on, though it does not show where it went: into a pit, with it.
        by_other_means |= {place for kind, at in self.went_from if step is not None and kind in self.rules.pushed
                           for place in kind.squares((at[0] + step[0], at[1] + step[1]))}
        self.changed_elsewhere.been_at(own | to)
        pieces = self.changed_elsewhere.saw(before, picture, own | went | by_other_means | moved, self.counts, to, body, self.ground)
        # What goes as somebody stands there has gone because one that goes there for her has come to it or left it.
        known_by_it = {self.swings.pieces[number] for at in self.in_her_place.where_they_go() for way in (ONTO, OFF) for number in self.swings.brings.get((way, at), ())}
        pieces = [piece for piece in pieces if tuple(sorted(piece)) not in known_by_it]
        hers_first = [OFF, ONTO] if (ONTO, was) in self.swings.brings and (ONTO, self.at) not in self.swings.brings else [ONTO, OFF]
        ways = [act.key] if act.key in does else [INTO] if was == self.at else [LAID, LIFTED, *hers_first] if self.brought else hers_first
        how = next((way for way in ways if way in does and (does[way][1] or way == act.key)), None)
        known = self.swings.brings.keys() | set()
        self.swings.saw(pieces, before, picture, None if how is None else (how, does[how][0]), () if how is None else does[how][1])
        if self.swings.brings.keys() - known and any(
                at is not None and not self.body.squares(at).keys().isdisjoint(piece) for _act, at in self.plan for piece in self.swings.pieces):
            # It was not reckoned with as she set out: the gate she was going through may have shut behind her first step.
            self.plan.clear()
        if was != self.at:
            self.stands_on = does[ONTO] if ONTO in does else (self.at, frozenset())
        for kind in Counter(self.took) - took:
            lay = kind.squares(self.gone_from[kind][-1]).keys() if self.gone_from[kind] else set()
            beyond = lay - own
            if beyond and beyond != lay and any(self._is_one_place(beyond.union(piece)) for piece in pieces):
                # A lever and the wall right against it were read as one thing. She came onto the lever, and the wall opened: she has nothing by that.
                self.rules.taken.discard(kind)
                self.took[kind] -= 1
        if to and was != self.at and self.held is None and not self.brought and all(way in does and not does[way][1] for way in (ONTO, OFF)):
            self._these_only_count(self.her_steps.at_a_bare_step(self.strips, picture) & ~self.counts)

    def _is_one_place(self, squares: set[Place]) -> bool:
        """Whether they lie no further apart than the squares of what is hers do."""
        down, across = zip(*squares, strict=True)
        return max(down) - min(down) < self.hers.tall and max(across) - min(across) < self.hers.wide

    def _keep_the_way(self, act: Act, before: np.ndarray, picture: np.ndarray, over: bool, done: Act) -> None:
        """Which state led to which by the act. Where the stage was lost nothing is left to do. What was ``done`` counts as tried under its
        own name too: a press on a key that is drawn would otherwise be left to do there for ever."""
        was = self.state(before) if self.body is not None else self.under_one_look.came_to(
            self._look(before), done, self._look(picture), self.tried, self.open, lambda look: self._what_can_be_done(self._picture_of(look)))
        now = self.state(picture)
        if was not in self.open:
            self.open[was] = self._what_can_be_done(before)
        if act.at is not None:
            self.known.pressed(act.at, before, picture, self.counts)
        if act.at is not None and (was != now or over):
            self.answered_at.add(act.at)
            on = self._pressed_on(before, act.at)
            tall, wide = on.mask.shape
            about = np.s_[max(on.top - tall, 0):on.top + 2 * tall, max(on.left - wide, 0):on.left + 2 * wide]
            (self.buttons_at.discard if over or ((before != picture) & ~self.counts)[about].any() else self.buttons_at.add)(act.at)
        elif act.at is not None and act not in self.tried[was]:
            self.silent_at[act.at] += 1
        if done.at is not None:
            bare = bool(before[done.at] == self.ground)
            if bare or done.at in self.pressed_once:
                self.in_vain[not bare] = self.in_vain[not bare] + 1 if now in {was, *self.tried[was].values()} else 0
            self.comes_next.pressed(was, now, done.at, before, self.ground, now not in self.open and not over, done not in self.tried[was])
            if not bare:
                self.pressed_once.update(zip(*(line.tolist() for line in self._pressed_on(before, done.at).places), strict=True))
        self._was_it_worth_it(now not in self.open)
        for one in {act, done, self.as_kept(act, before)}:
            self.tried[was][one] = now
            self.this_time.add((was, one))
            self.lost[was, one] = self.lost[was, one] + 1 if over else 0
        if self.body is not None:
            self.stood_in[was] = self.at, self.body
        if over:
            self.open[now] = []
        elif now not in self.open:
            # What the last one points at is as likely as a key, and of the rest the nearest to it comes first.
            acts = [(0 if one.at is not None and self.comes_next.is_pointed_at(now, one.at) else rank, one) for rank, one in self._what_can_be_done(picture)]
            self.open[now] = sorted(acts, key=lambda one: (one[0], self.comes_next.how_far_off(now, one[1].at)))

    def _was_it_worth_it(self, new: bool) -> None:
        """Told of each act, and whether it came to what she had not had before her on this stage."""
        if self.by in FINDS_OUT:
            self.went_to_try += 1
            if self.trying is not None and not self.plan:
                # This was the act itself, and not one on the way to where it was to be tried.
                self.tries_of[self.trying] += 1
                self.new_of[self.trying] += new
                self.trying = None
        else:
            # The way to somewhere leads over what is known. What a go at it was worth shows where it ends.
            self.this_go = 0 if new else self.this_go + 1
            if not self.plan:
                self.in_vain_by[self.by] += self.this_go
                self.goes_in_vain[self.by] += self.this_go > 0
                self.this_go = 0

    def _as_they_were_before_they_came_out(self, picture: np.ndarray) -> None:
        """Begun again, what had become something else is what it was."""
        came = set(self.comes_out.became.values())
        if any(kind in came and kind.shows(picture, at) < STILL_KNOWN for kind, at in self.things):
            self.things = [(kind, at) for kind, at in self.things if kind not in came or kind.shows(picture, at) >= STILL_KNOWN]
            self.things += [one for one in self.things_first if one not in self.things and one[0].shows(picture, one[1]) >= STILL_KNOWN]

    def _fell_in(self, numbers: list[int], went: Place, before: np.ndarray, after: np.ndarray) -> bool:
        """Whether a thing she pushed went into what lay beyond it, and there is ground there now, or she stands there herself, having
        slid on over it."""
        rows, columns = after.shape
        hers = self.hers.squares(self.at).keys()
        for number in numbers:
            kind, at = self.things[number]
            if kind not in self.rules.pushed:
                continue
            to = [place for place in kind.squares((at[0] + went[0], at[1] + went[1])) if 0 <= place[0] < rows and 0 <= place[1] < columns]
            lay = {int(before[place]) for place in to} - {self.ground}
            self.rules.pushed_against |= lay
            if not lay or any(after[place] != self.ground and place not in hers for place in to):
                continue
            if not hers.isdisjoint(to) and (at in kind.found(after) or any(place not in kind.found(before) for place in kind.found(after))):
                # It is seen elsewhere, so it is not what lies under her.
                continue
            logger.info("a thing of %d squares went into colours %s and made ground of them", len(kind.drawn), sorted(lay))
            self.rules.filled |= lay
            self.things.pop(number)
            self.held = None
            where = np.zeros(after.shape, bool)
            for place in to:
                where[place] = True
                self.still[place] = self.ground
            self._look_afresh(after, where)
            self.given_up.clear()
            return True
        return False

    def _handed_on(self, key: str, before: np.ndarray, after: np.ndarray) -> bool:
        """Whether a key that takes her nowhere made another thing hers: nothing has changed but the one she had, which has lost a
        colour, and one other, which has got it."""
        if self.body is None or self.rules.step(key) is not None or before.shape != after.shape:
            return False
        changed = {(int(down), int(across)) for down, across in np.argwhere((before != after) & ~self.counts)}
        own = changed & self.body.squares(self.at).keys()
        elsewhere = changed - own
        # What it stands on is changed with it. It is the smallest that has changed.
        others = sorted(((kind, at) for kind, at in self.things if elsewhere & kind.squares(at).keys()), key=lambda one: len(one[0].drawn))
        marked = None
        if own and elsewhere and not others:
            # What marks it may lie where the one that is not hers has holes.
            about = [number for number, (kind, at) in enumerate(self.things) if elsewhere <= kind.all_of_it(at)]
            marked = min(about, key=lambda number: len(self.things[number][0].drawn), default=None)
        if marked is None and (not own or not others or elsewhere - others[0][0].squares(others[0][1]).keys()):
            return False
        lost = {int(before[place]) for place in own} - {int(after[place]) for place in own}
        got = {int(after[place]) for place in elsewhere} - {int(before[place]) for place in elsewhere}
        if not lost & got:
            return False
        if marked is not None:
            self._is_marked_now(marked, elsewhere, after)
        elif not self._chose_another(min(elsewhere), after):
            return False
        self.rules.hands_on.add(key)
        self.rules.turns.discard(key)
        return True

    def _another_is_hers(self, key: str, before: np.ndarray, after: np.ndarray, change: Change) -> bool:
        """Whether the key took another thing a step its way and left the one she took for hers: that one is hers now. Where something
        lay before hers, and hers has gone as more than one key goes, that is why it stayed, and the other may well go about by itself."""
        step = self.rules.step(key)
        if step is None or not self.hers.shows(after, self.at) >= STILL_KNOWN:
            return False
        if len(self.gone_by.get(self.hers.colours, ())) > 1 and (self._into(self.hers, self.at, step) - {self.ground} or self._on_the_way(self.hers, self.at, step)):
            return False
        # What goes about by itself goes her way too at times.
        by_themselves = {place for kind, at in self.things if kind in self.rules.alive for place in kind.squares(at)}
        # So does what is known to go when she runs against it.
        by_themselves |= {place for kind, at in ([] if self.ran_at is None else [self.ran_at[0]]) if kind in self.rules.sent for place in kind.squares(at)}
        # And what it is against may be taken along by it.
        by_themselves |= {(down + one, across + two) for down, across in by_themselves for one, two in ((-1, 0), (1, 0), (0, -1), (0, 1))}
        about = [whole.keys() for whole in whole_things(before, self.ground)] if by_themselves else []
        led = set().union(*(whole for whole in about if whole & by_themselves))
        # Nor is one she knows to go about by itself, though something hides a part of it, or it has grown into one with what it is at.
        alive = [kind.colours for kind in self.rules.alive]
        others = [thing for thing in change.went if thing.by == step and not (self.hers.squares(self.at).keys() | by_themselves | led) & thing.drawn.keys()
                  and set(thing.drawn.values()) not in alive]
        if len(others) != 1:
            return False
        self.things.append((self.hers, self.at))
        self.body = None
        return True

    def _only_a_part_is_hers(self, key: str, after: np.ndarray, change: Change) -> None:
        """Whether a part of what she took for herself went the key's way without the rest: that part is hers, and the rest is what
        she had pushed along. It stayed behind, or went into something and is gone. Or it went another way: that goes about by itself, and
        had only gone her way at the same time. Where she is there whole, or turned, she has no such part, and one that only shifts within
        her is none."""
        if any(way.found(after) for way in self.hers.turned()):
            return
        whole, step = self.hers.squares(self.at), self.rules.step(key)
        for thing in change.went:
            part = thing.drawn
            rest = {place: colour for place, colour in whole.items() if place not in part}
            if not rest or not part.keys() < whole.keys() or set(part.values()) & set(rest.values()) or not (
                    thing.by == step or key in WAYS and goes(thing.by, WAYS[key])):
                continue
            down, across = thing.by
            left = {(place[0] + by[0], place[1] + by[1]) for place in rest for by in ((0, 0), thing.by)} - {(place[0] + down, place[1] + across) for place in part}
            gone = all(after[place] == self.ground for place in left if 0 <= place[0] < after.shape[0] and 0 <= place[1] < after.shape[1])
            aside = next((other.by for other in change.went if other.by != thing.by and other.drawn == rest), None)
            if aside is None and not gone and (any(after[place] != colour for place, colour in rest.items())
                             or all((place[0] + down, place[1] + across) in whole for place in part)):
                continue
            (hers, at), (other, there) = Shape.of(part), Shape.of(rest)
            if at[0] < there[0] + other.tall and there[0] < at[0] + hers.tall and at[1] < there[1] + other.wide and there[1] < at[1] + hers.wide:
                # One lies in the other: a ring round something is one thing.
                continue
            if self.first is not None:
                began = self.first[0] - self.at[0], self.first[1] - self.at[1]
                self.first = at[0] + began[0], at[1] + began[1]
                self.things_first = [*self.things_first, (other, (there[0] + began[0], there[1] + began[1]))]
            # Where she has been was kept by the corner of the two together, which may be the other's corner and not hers.
            self.been = {(one[0] + at[0] - self.at[0], one[1] + at[1] - self.at[1]) for one in self.been}
            self.body, self.at, self.first_look = hers, at, hers
            self.things.append((other, there))
            if aside is None:
                self.rules.pushed.add(other)
            self.stopped.clear()
            logger.info("only %d squares are hers, and %d went with them", len(part), len(rest))
            return

    def _part_her_from_what_she_lay_against(self, after: np.ndarray) -> None:
        """She was read as one with what she lay against as the stage began, and something sent her elsewhere before she knew which thing
        is hers. She began there, and the rest is a thing of its own. Where she can press things, one may be elsewhere for a press."""
        if self.body is None or self.presses:
            return
        for number, (whole, where) in enumerate(self.things):
            if len(self.body.drawn) >= len(whole.drawn) or any(whole.shows(picture, where) >= STILL_KNOWN for picture in (self.picture, after)):
                continue
            there = np.full(after.shape, EDGE)
            lay = {place: colour for place, colour in whole.squares(where).items() if 0 <= place[0] < after.shape[0] and 0 <= place[1] < after.shape[1]}
            for place, colour in lay.items():
                there[place] = colour
            if len(began := self.body.found(there)) != 1:
                continue
            rest = {place: colour for place, colour in lay.items() if place not in self.body.squares(began[0])}
            pieces = [one for one in map(Shape.of, self._pieces_of(rest, whole.colours, after.shape)) if one[0].shows(after, one[1]) >= STILL_KNOWN]
            self.things[number:number + 1] = [one for one in pieces if one not in self.things]
            self.first = began[0]
            self._what_was_under_her(after)
            return

    def _something_answers(self, key: str, before: np.ndarray, after: np.ndarray, change: Change) -> None:
        for thing in sorted(change.went, key=lambda one: -len(one.drawn)):
            squares = thing.drawn
            if len(squares) > LARGEST * before.size or any(self.counts[place] for place in squares):
                continue
            kind, at = next(((kind, at) for kind, at in self.things if len(squares) < len(kind.drawn) <= LARGEST * before.size
                             and squares.keys() <= kind.squares(at).keys()
                             and kind.shows(after, at) < STILL_KNOWN
                             and kind.shows(after, (at[0] + thing.by[0], at[1] + thing.by[1])) >= NEARLY_ALL
                             and not _stayed_behind(kind.squares(at), thing, after)), Shape.of(squares))
            by = thing.by
            if (whole := self._went_and_turned(squares, by, after)) is not None:
                number, kind, by = whole
                at = self.things[number][1]
                if by == (0, 0):
                    # It has only turned to that side where it stood.
                    self.things[number] = kind, at
                    continue
            if key in WAYS and not goes(by, WAYS[key]) and not all(self.tried_at[other] for other in self.keys if other in WAYS):
                # Named for a way and gone another: it may well go by itself, and something that does as the key says may yet be found.
                continue
            if (frozenset(squares.values()), len(squares)) in self.not_hers or any(known == kind and goes(one, WAYS.get(other, one)) is False for other, known, one in self.went_by_itself):
                continue
            self.body = kind
            self.at, self.facing = (at[0] + by[0], at[1] + by[1]), key
            self.rules.steps[key][by] += 1
            self.first, self.first_look = at, kind
            self._part_her_from_what_she_lay_against(after)
            self._what_she_stood_on(at, after)
            self._how_it_slides(key, by)
            self._without_her_own(at, after)
            logger.info("a thing of %d squares answers to %s: %s", len(kind.drawn), key, by)
            return

    def _went_and_turned(self, part: dict[Place, int], by: Place, after: np.ndarray) -> tuple[int, Shape, Place] | None:
        """The thing of which this is a part, how it looks now and which way it has gone, if it has turned as it went. What goes as
        it is has not."""
        now = {(down + by[0], across + by[1]) for down, across in part}
        for number, (kind, was) in enumerate(self.things):
            if len(part) >= len(kind.drawn) or len(kind.drawn) > LARGEST * after.size or not part.keys() <= kind.squares(was).keys():
                continue
            turned = [(abs(at[0] - was[0]) + abs(at[1] - was[1]), at, look) for look in kind.turned()[1:] if (look.tall, look.wide) == (kind.tall, kind.wide)
                      for at in look.found(after) if now <= look.squares(at).keys()]
            if turned and kind.shows(after, was) < STILL_KNOWN:
                _far, at, look = min(turned, key=lambda one: one[0])
                return number, look, (at[0] - was[0], at[1] - was[1])
        return None

    def _became_another(self, before: np.ndarray, after: np.ndarray) -> bool:
        """Whether her thing has another form where it stands: some of it is gone, or there is more of it, in colours that it had, and of
        what was there before some looks otherwise as well. A turn of it is no other form."""
        own = {place for place in self.hers.squares(self.at) if 0 <= place[0] < after.shape[0] and 0 <= place[1] < after.shape[1]}
        stays = {place for place in own if after[place] != self.ground}
        if not stays or all(before[place] == after[place] for place in own) or any(turned.found(after) for turned in self.hers.turned()):
            return False
        came = {(int(down), int(across)) for down, across in np.argwhere((before == self.ground) & np.isin(after, list(self.hers.colours - {self.ground})))}
        now, left = set(), [min(stays)]
        while left:
            place = left.pop()
            if place in now:
                continue
            now.add(place)
            left += [beside for one, two in ((-1, 0), (1, 0), (0, -1), (0, 1)) if (beside := (place[0] + one, place[1] + two)) in stays or beside in came]
        if now == own or not stays <= now:
            return False
        look, self.at = Shape.of({place: int(after[place]) for place in now})
        self._is_now(look)
        logger.info("her thing has another form now, of %d squares", len(look.drawn))
        return True
