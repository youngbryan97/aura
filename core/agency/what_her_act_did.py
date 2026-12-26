"""What an act of hers did in a world that waits, and what that says of how the world goes.

A key is learned by what went when it was pressed, a colour by whether it let her in, and a kind of thing by whether it kept her
out, went along, stayed with her or was gone. All of it is kept as rules of the world (core/agency/how_a_waiting_world_goes.py),
which hold in every stage, and none of it as a picture.

Nothing here knows a game.
"""
from __future__ import annotations

import logging
from collections import Counter

import numpy as np

from core.agency.how_a_waiting_world_goes import Floor
from core.agency.the_rules_of_a_waiting_world import (
    WAYS,
    Place,
    Shape,
    goes,
    how_it_looks,
    square_of,
)
from core.agency.what_a_key_does_to_her import LearnsWhatAKeyDoes
from core.agency.what_is_there import A_PART, STILL_KNOWN, Act
from core.perception.a_picture_that_waits import Change, what_changed

logger = logging.getLogger("Aura.AWorldThatWaits")

__all__ = ["LearnsFromHerActs"]

#: The looks that serve an end, and are no finding out: what a stage ended by of these comes first in the next.
SERVING = frozenset({"_bring_like_parts_together", "_put_it_where_it_fits", "_turn_them", "_do_as_is_shown", "_press_it_there", "_make_one_like_another",
                     "_go_for_an_end", "_send_them_there", "_take_what_can_be_taken", "_put_with_what_it_goes_with", "_put_what_is_in_hand", "_do_there_what_ended_the_last",
                     "_do_beside_what_ended_the_last"})


class LearnsFromHerActs(LearnsWhatAKeyDoes):
    """One such world, and what every act in it has shown."""

    def acted(self, act: Act, picture: np.ndarray, stage: int, over: bool = False) -> Change:
        """What came of an act: the picture after it, and the stage it is at."""
        before, self.acts = self.picture, self.acts + 1
        act = self.by_name(act, before)
        self._what_there_is()
        if stage != self.stage:
            logger.info("a stage ended after %s, going for %s", act, self.why)
            if self.by in SERVING:
                self.ended_by = [self.by, *(name for name in self.ended_by if name != self.by)]
            if self.going_for is not None and self.going_for not in self.ended:
                self.ended.append(self.going_for)
            self.ended += [end for end in self._brought_by(act.key) if end not in self.ended]
            if (onto := self._coming_onto(act.key) - self.rules.pushed) and onto not in self.ended_on:
                self.ended_on.append(onto)
            for kind in onto:
                if isinstance(kind, Shape):
                    self.rules.opening.let_her_in(kind, self.rules.taken_now)
            self._what_it_was_led_to(act.key)
            if self.rules.by_look.holds and self.rules.by_look.now is not None and (known := self.rules.by_look.comes_to(self.rules.by_look.now[0], act.key)) is not None:
                self.rules.by_look.ended_as.add(known[1])
            self.open.clear()
            self.lost_at.clear()
            self.silent_at.clear()
            self.writing.begin()
            self.answered_at.clear()
            self.buttons_at.clear()
            self.tried.clear()
            self.lost.clear()
            self.often_from.clear()
            self.stood_in.clear()
            self.stopped.clear()
            self.turning.ended()
            self.turning.begin()
            self.carrying_round.begin()
            self.filling.begin()
            self.in_hand.ended(act.at, self.picture)
            if act.at is None and self.body is not None and self.rules.step(act.key) is None and self._goes_from_place_to_place():
                self.does_there.ends(act.key, before, self.at, self._her_size(), self.ground)
                self.does_beside.ends(act.key, before, self.at, self._her_size(), self._where_things_stand())
            self.does_there.begin()
            self.matching.ended()
            self.matching.begin()
            self.growing.begin()
            self.clearing.begin()
            if act.at is not None:
                self.shown.pressed(act.at, before, before, self.ground)
            self.shown.ended(before, self.ground)
            self.copying.ended()
            self.painting.ended()
            if self.by == "_walk_till_all_are_alike":
                self.coming.ended()
            if self.by == "_bring_them_round":
                self.going_round.ended()
            self.joining.ended()
            if act.at is not None:
                self.sending.ended(act.at, before)
                self.leaping.pressed(act.at, self._things_in(before), [], before == self.ground, ended=True)
            self.shown.begin()
            self.see(picture, stage)
            return Change()
        change = what_changed(before, picture, ground=self.ground)
        if act.key != "restart":
            counted = self.counts.copy()
            self._what_counts(act, change, before)
            if (self.counts & ~counted).any():
                self._known_without_what_counts()
        if act.at is None and (over or self._sent_back(before, picture)):
            kept = self._was_kept_where_she_was(act.key, picture)
            for what in self._coming_onto(act.key) if self.body is not None and not self.rules.by_look.holds else ():
                if self.body is not None and isinstance(what, Shape) and self.body not in self.rules.met_as.get(what, ()) and not (kept and what in self.rules.solid):
                    self.rules.undid.setdefault(what, set()).add(self.body)
                    self.rules.fears_as(self.body)
            self.rules.deadly |= {what for what in self._coming_onto(act.key) if what not in self.rules.entered and not self.rules.let_in[what]
                                  and not (kept and (what in self.rules.solid or self.rules.kept_out[what]))}
            self.rules.deadly |= self._came_at_her(act.key, change)
            over = True
        if act.at is not None:
            lost, drawn = self.lost_at.setdefault(act.at, Counter()), self._pressed_on(before, act.at).kind
            lost[drawn] = lost[drawn] + 1 if over else 0
        self._keep_the_way(act, before, picture, over)
        if act.at is None and act.key != "restart" and not over:
            self.growing.saw(act.key, before, picture, self.counts)
        if over:
            if act.at is None and act.key != "restart" and self.body is not None and self.rules.step(act.key) is None and self._goes_from_place_to_place():
                self.does_beside.lost(act.key, before, self.at, self._her_size(), self._where_things_stand())
            self._stood_by_the_clock(act, picture, set(), True)
            self.plan.clear()
            self.picture = picture
            if self.body is not None:
                self._found(picture, self.at)
            return change
        body, was, does = self.body, self.at, self._what_is_done(act)
        self.brought.clear()
        self.ran_at = self._what_she_runs_at(act)
        stood, hers = list(self.things), self._her_doing()
        moved = {place for number in self.movable() for place in self.things[number][0].squares(self.things[number][1])} | self._where_others_may_be()
        if act.at is None:
            faced = self._thing_faced() if self.held is None and self.rules.step(act.key) is None else None
            used_at = None if faced is None else self.things[faced]
            self._what_the_key_did(act.key, before, picture, change)
        else:
            used_at = None
            self._what_the_press_did(act, before, picture, change)
        if act.key == "restart":
            self._as_they_were_before_they_came_out(picture)
        self._look_again(picture)
        self._what_follows_her(was, before, picture)
        if act.at is None and body is not None and self.body is not None and self.at == was and self.rules.step(act.key) is None \
                and (looked := self._how_she_looks(before, was)) != (looks := self._how_she_looks(picture, was)):
            self.painting.changed(looked, act.key, looks)
        if act.at is None and body is not None and self.at == was and self.rules.step(act.key) is None:
            self.did_here = act.key
        if used_at is not None and all(picture[place] == self.ground != before[place] for place in used_at[0].squares(used_at[1])) and used_at[0] not in {
                kind for kind, _at in self.things}:
            self.rules.gone_by[used_at[0]] = act.key
            logger.info("a thing of %d squares of %s goes away by %s", len(used_at[0].drawn), sorted(used_at[0].colours), act.key)
        self._how_others_went(stood, was, self.at, act.key)
        self._what_it_did_to_what_she_is_on(act, (body, was), before, picture)
        if act.at is None and self.body is not None and self._goes_from_place_to_place():
            self.does_there.saw(act.key, self.rules.step(act.key) is None, was, self.at, self._her_size(), before, picture, self.ground, self.counts)
            if was != self.at:
                self.does_beside.went(picture, self.at, self._her_size())
            elif self.rules.step(act.key) is None:
                self.does_beside.saw(act.key, before, picture, was, self._her_size(), self._where_things_stand(stood), self.counts)
        self.acts_here += 1
        self.lately.append(self.at)
        moved |= self.clock.foretold(picture, self.clock.moment + 1)
        self._stood_by_the_clock(act, picture, hers, False)
        self._what_changed_elsewhere(act, self._as_it_came_out(does, was, stood), (body, was), moved, before, picture, change)
        if laid := [one for one in self.things if one[0] in self.rules.pushed and one not in stood]:
            self.cut_off.saw(before, picture, laid, self.things)
        if self.foreseen is not None and self.at != self.foreseen:
            self.plan.clear()
        self.picture = picture
        self._has_met_unharmed()
        self._did_not_end()
        return change

    def _what_the_key_did(self, key: str, before: np.ndarray, after: np.ndarray, change: Change) -> None:
        if self._goes_by_her_look(key, before, after):
            return
        if key in WAYS:
            self.went_by_itself += [(key, Shape.of(thing.drawn)[0], thing.by) for thing in change.went if not goes(thing.by, WAYS[key])]
        if self._handed_on(key, before, after):
            return
        if self.body is None or self._another_is_hers(key, before, after, change):
            self._something_answers(key, before, after, change)
            return
        self._only_a_part_is_hers(key, after, change)
        was, step, looked, shown = self.at, self.rules.step(key), self.body, self._but_for_her()
        near = self._borne_to(was, step) if step else was
        floor = Floor(shown.astype(np.int32), looked, self.ground, self.rules)
        if step is None and self._became_another(before, after):
            self.rules.turns.add(key)
            self.rules.forms.saw(looked, self.body)
            self._stayed(key, looked, was, step, change)
            return
        known = self._found(after, near)
        if not known and not self._looks_otherwise(before, after, near):
            return
        # What looks otherwise may begin at another square of its place, and has gone as far as she goes for that.
        in_place = not known and step is not None and max(abs(self.at[0] - near[0]), abs(self.at[1] - near[1])) < max(abs(step[0]), abs(step[1]))
        went = (near[0] - was[0], near[1] - was[1]) if in_place else (self.at[0] - was[0], self.at[1] - was[1])
        if self.body != looked and step is None:
            self.rules.turns.add(key)
        if key in self.rules.turns:
            self.rules.forms.saw(looked, self.body)
        if (step is not None or went != (0, 0)) and self.rules.bears.saw(was, key, self.at, floor):
            self._is_borne_otherwise()
        if went == (0, 0):
            self._stayed(key, looked, was, step, change)
            return
        self.facing = key
        self.let_by.add((looked, self._looks_ahead(was, key, None, self.picture)))
        self.rules.steps[key][went] += 1
        # Where she was sent, she has been on what sent her. What she came out at may send her on once she comes onto it herself.
        sent = step is not None and went != step and not (self.rules.slick and goes(went, step))
        self.been |= {self.things[number][1] for number in self._on_the_way(looked, was, step if sent and step is not None else went)}
        if not sent:
            self.been.add(self.at)
        if went == step:
            self.came_onto[self.at, key] = came = how_it_looks(shown, looked, self.at, self.counts)
            self.rules.went_by((looked, came, how_it_looks(shown, looked, was, self.counts)), key, True)
        if self.rules.bears.way is None:
            self._how_it_slides(key, went)
        if key in self.rules.slides and self._under_her(self.at) <= self.rules.slick:
            self._stayed(key, self.body, self.at, self.rules.slides[key], change)
        for colour in self._into(looked, was, went):
            self.rules.let_in[colour] += 1
            if self.rules.kept_out[colour]:
                self.rules.opening.let_her_in(square_of(colour), self.rules.taken_now)
        self._is_a_thing_after_all(looked, was, went, before, after, change)
        lay, gone_before = list(self.things), len(self.rules.pushed)
        self._came_out_otherwise(looked, was, went, before, after)
        along = self._went_along(looked, was, went, before, after)
        self._what_came_with_her(looked, was, lay, along, after)
        self._what_she_leaves(was, before, after, lay)
        self._what_is_only_a_speck(was, self.still, after)
        fell_in = self._fell_in([number for number in self._on_the_way(looked, was, went) if number not in along], went, before, after)
        for number in self._on_the_way(looked, was, went) if not fell_in else ():
            kind, at = self.things[number]
            if number not in along and kind.shows(before, at) >= STILL_KNOWN:
                if kind not in self.rules.entered:
                    # Where she can go now, what she could not bring about before may be open to her.
                    self.given_up.clear()
                self.rules.entered.add(kind)
                self.rules.solid.discard(kind)
                self.rules.met_as.setdefault(kind, set()).add(looked)
                self.rules.opening.let_her_in(kind, self.rules.taken_now)
                if self.body != looked and looked in self.as_she_looked:
                    # She looks otherwise by it: it let her in as she was.
                    self.as_she_looked[looked][1].discard(kind)
                    self.as_she_looked[looked][3].add(kind)
                    self.rules.changes_her[kind] = self.hers
        seen = np.ones(after.shape, bool)
        for place in [*self.body.squares(self.at), *(place for number in self.movable() for place in self.things[number][0].squares(self.things[number][1]))]:
            if place[0] < seen.shape[0] and place[1] < seen.shape[1]:
                seen[place] = False
        self.still[seen] = after[seen]
        if len(self.rules.pushed) > gone_before:
            self._part_what_is_alike(after)
        self._has_grown(before, after)

    def _what_she_leaves(self, was: Place, before: np.ndarray, after: np.ndarray, lay: list[tuple[Shape, Place]]) -> None:
        """What shows where she was, and is not what lay there before she came."""
        self._what_she_put_there(was, after)
        if (size := self._a_place()) is not None:
            goes_about = self.rules.pushed | self.rules.carried.keys() | self.rules.alive | self.rules.taken
            about = {place for kind, at in (*lay, *self.things) if kind in goes_about for place in kind.squares(at)}
            own = [colour for colour in self.hers.colours if colour != self.ground and not self.rules.let_in[colour]]
            shows = {(int(down), int(across)) for down, across in np.argwhere(np.isin(before, own) | np.isin(after, own))} - self.hers.squares(was).keys() - self.hers.squares(self.at).keys()
            self.coming.came(self._place_of(was, size), self._place_of(self.at, size), size, before, after, about | shows)
        hers = self.hers.squares(self.at).keys()
        shown = {(int(self.still[place]), int(after[place])) for place in self.hers.squares(was).keys() - hers
                if 0 <= place[0] < after.shape[0] and 0 <= place[1] < after.shape[1]}
        if len(shown) == 1 and not self._another_is_there(was, after):
            under, lies = shown.pop()
            self.rules.leaves = lies if lies != under and lies != self.ground else None if lies == under else self.rules.leaves
            self.painting.went(self._how_she_looks(before, was), under, lies, self._how_she_looks(after, self.at))

    def _what_she_put_there(self, was: Place, after: np.ndarray) -> None:
        """Whether the key she used where she was has left something there."""
        key, self.did_here = self.did_here, ""
        if not key or not self._goes_from_place_to_place() or self.rules.leaves is not None or self._another_is_there(was, after):
            return
        there = np.s_[was[0]:was[0] + self.hers.tall, was[1]:was[1] + self.hers.wide]
        if (after[there] != self.still[there]).mean() >= A_PART:
            if key not in self.rules.puts:
                logger.info("%s leaves something where she stands", key)
            self.rules.puts.add(key)
            self.put_at.add(was)
        elif key in self.rules.puts and was not in self.put_at:
            self.put_none = True

    def _what_came_with_her(self, looked: Shape, was: Place, lay: list[tuple[Shape, Place]], along: list[int], after: np.ndarray) -> None:
        """Whether something that lay on her went on with her, and where what did so stayed."""
        hers, on = looked.all_of_it(was), self.hers.all_of_it(self.at)
        under = [kind for number, (kind, at) in enumerate(lay) if number not in along and not on.isdisjoint(kind.squares(at))]
        came = [lay[number][0] for number in along if number != self.held and lay[number][0] not in self.rules.alive and lay[number][0].squares(lay[number][1]).keys() <= hers]
        if came:
            self.with_her.went(came[0], under)
        elif (kind := self.with_her.now) is not None:
            self.with_her.stayed(under, any(one == kind and at in hers and kind.shows(after, at) >= STILL_KNOWN for one, at in lay))
