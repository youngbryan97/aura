"""What an act of hers did in a world that waits, and what that says of how the world goes.

A key is learned by what went when it was pressed, a colour by whether it let her in, and a kind of thing by whether it kept her
out, went along, stayed with her or was gone. All of it is kept as rules of the world (core/agency/how_a_waiting_world_goes.py),
which hold in every stage, and none of it as a picture.

Nothing here knows a game.
"""
from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Hashable

import numpy as np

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
from core.agency.what_lies_there_then import Floor
from core.perception.a_picture_that_waits import Change, what_changed

logger = logging.getLogger("Aura.AWorldThatWaits")

__all__ = ["LearnsFromHerActs"]

#: The looks that serve an end, and are no finding out: what a stage ended by of these comes first in the next.
SERVING = frozenset({"_bring_like_parts_together", "_put_it_where_it_fits", "_turn_them", "_do_as_is_shown", "_press_it_there", "_make_one_like_another",
                     "_go_for_an_end", "_send_them_there", "_take_what_can_be_taken", "_put_with_what_it_goes_with", "_put_what_is_in_hand", "_do_there_what_ended_the_last",
                     "_do_beside_what_ended_the_last", "_set_each_place"})


class LearnsFromHerActs(LearnsWhatAKeyDoes):
    """One such world, and what every act in it has shown."""

    def acted(self, act: Act, picture: np.ndarray, stage: int, over: bool = False) -> Change:
        """What came of an act: the picture after it, and the stage it is at."""
        before, self.acts = self.picture, self.acts + 1
        done, act = act, self.by_name(act, before)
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
            self.left_lying |= {kind for kind, _at in self.things} - onto
            for kind in onto:
                if isinstance(kind, Shape):
                    self.rules.opening.let_her_in(kind, self.rules.taken_now)
            self._what_it_was_led_to(act.key)
            if self.rules.by_look.holds and self.rules.by_look.now is not None and (known := self.rules.by_look.comes_to(self.rules.by_look.now[0], act.key)) is not None:
                self.rules.by_look.ended_as.add(known[1])
            self.open.clear()
            self.lost_at.clear()
            self.silent_at.clear()
            self.pressed_once.clear()
            self.comes_next.begin()
            self.under_one_look.forget()
            self.ran_out_at.clear()
            self.was_about = None
            self.in_vain.clear()
            self.writing.begin()
            self.answered_at.clear()
            self.buttons_at.clear()
            self.tried.clear()
            self.lost.clear()
            self.often_from.clear()
            self.begun_from.clear()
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
            self.each_place.ended()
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
            self.running_down.begin()
            self.ends_there.clear()
            self.sets_out.clear()
            self.turned.clear()
            self.see(picture, stage)
            return Change()
        change = what_changed(before, picture, ground=self.ground)
        if act.key != "restart":
            counted = self.counts.copy()
            self._what_counts(act, change, before)
            self._these_only_count(self.counts & ~counted)
        over = over or (act.at is None and self._sent_back(before, picture, act.key))
        # Where there was one act left, that was it, and nothing she came onto has to do with it.
        ran_out = over and self.running_down.ran_out(before, self.counts)
        if act.at is None and over and not ran_out:
            kept = self._was_kept_where_she_was(act.key, picture)
            onto = frozenset(self._part_she_came_onto(what, act.key) for what in self._coming_onto(act.key))
            stood, going = self._may_have_met_her(act.key)
            came = self._came_at_her(act.key, change) if (stood or going) and not onto & self.rules.deadly else set()
            if came:
                # What goes about by itself came to her just then. What she went at has done nothing yet that she knows of,
                # but that where only staying could have been the end of her, it kept her back.
                if stood and not going and onto and self.body is not None:
                    self._stayed(act.key, self.body, self.at, self.rules.step(act.key), Change())
                onto = frozenset()
            for what in onto if self.body is not None and not self.rules.by_look.holds else ():
                if self.body is not None and isinstance(what, Shape) and what not in self.rules.pushed and self.body not in self.rules.met_as.get(what, ()) \
                        and not (kept and what in self.rules.solid):
                    self.rules.undid.setdefault(what, set()).add(self.body)
                    self.rules.fears_as(self.body)
            self.rules.deadly |= {what for what in onto if what not in self.rules.entered | self.rules.pushed and not self.rules.let_in[what]
                                  and not (kept and (what in self.rules.solid or self.rules.kept_out[what]))}
            self.rules.deadly |= came or self._came_at_her(act.key, change)
        if act.at is not None:
            lost, drawn = self.lost_at.setdefault(act.at, Counter()), self._pressed_on(before, act.at).kind
            lost[drawn] = lost[drawn] + 1 if over else 0
        # To run out of what she goes on with says nothing of the act it came at.
        self._keep_the_way(act, before, picture, over and not ran_out, done)
        if act.at is None and act.key != "restart" and not over:
            self.growing.saw(act.key, before, picture, self.counts)
        if over:
            if act.at is None and act.key != "restart" and self.body is not None and self.rules.step(act.key) is None and self._goes_from_place_to_place():
                self.does_beside.lost(act.key, before, self.at, self._her_size(), self._where_things_stand())
            if not ran_out:
                self._stood_by_the_clock(act, picture, set(), True)
            elif self.body is not None and self.by:
                self.ran_out_at[self.body, self.by] += 1
                self.was_about = (self.body, self.by) if self.ran_out_at[self.body, self.by] == 1 else None
            self.plan.clear()
            self.picture = picture
            if self.body is not None:
                self._found(picture, self.at)
            return change
        if act.key != "restart":
            self.running_down.saw(before, picture, self.counts)
        body, was, does, took = self.body, self.at, self._what_is_done(act), Counter(self.took)
        self.brought.clear()
        self.ran_at = self._what_she_runs_at(act)
        stood, hers = list(self.things), self._her_doing()
        all_else = self._as_all_else_stands() if body is not None else b""
        step = self.rules.step(act.key) if act.at is None and body is not None else None
        self.key_goes = step
        self.went_from = [self.things[number] for number in self._on_the_way(body, was, step)] if body is not None and step else []
        moved = {place for number in self.movable() for place in self.things[number][0].squares(self.things[number][1])} | self._where_others_may_be()
        # Before the picture is taken in: where one has come to, it would seem to stand in its own way.
        self.due = self._is_due()
        to_go = self._to_go_on(self.due)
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
        if to_go & set(self.things):
            # It was to go on and has been kept where it was: from now on it is elsewhere than she had it.
            self._drop_a_way()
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
            if self.does_there.saw(act.key, self.rules.step(act.key) is None, was, self.at, self._her_size(), before, picture, self.ground, self.counts):
                self.plan.clear()
            if was != self.at:
                self.does_beside.went(picture, self.at, self._her_size())
            elif self.rules.step(act.key) is None:
                self.does_beside.saw(act.key, before, picture, was, self._her_size(), self._where_things_stand(stood), self.counts)
        self.acts_here += 1
        self.stood_for.update({one: max(self.acts_here, self.stood_for.get(one, 0)) for one in self.things
                               if one[0] in self.rules.alive and one[0] in self.rules.deadly and one not in self.came_at})
        self.lately.append(self.at)
        moved |= self.clock.foretold(picture, self.clock.moment + 1) | self._beside_what_is_out_of_sight(stood)
        self._stood_by_the_clock(act, picture, hers, False)
        self._what_changed_elsewhere(act, self._as_it_came_out(does, was, stood), (body, was), moved, before, picture, change, took)
        if laid := [one for one in self.things if one[0] in self.rules.pushed and one not in stood]:
            self.cut_off.saw(before, picture, laid, self.things)
        if self.foreseen is not None and self.at != self.foreseen:
            self.plan.clear()
        self.picture = picture
        if act.at is None and act.key != "restart" and body is not None and body == self.body and self.held is None:
            self._keep_where_it_took_her(act.key, was, all_else)
        self.has_lain.update(one for one in self.things if one[0] in self.rules.pushed or one[0] in self.rules.carried)
        self._has_met_unharmed()
        self._where_it_may_end()
        self._did_not_end()
        # What she stands on may be seen to have gone only as she leaves it.
        by_this = Counter(self.took) - took or ([] if self.body is None else [kind for kind, at in self.things if self.hers.meets(self.at, kind, at)])
        if self.running_down.filled and self.body is not None:
            self.running_down.was_filled_by(by_this)
        self.running_down.was_kept_up_by(by_this)
        return change

    def _where_it_may_end(self) -> None:
        """What a stage has ended on may show only once something is done. Where it shows, and what stood there until then, is kept."""
        for kind in {what for onto in self.ended_on for what in onto if isinstance(what, Shape)}:
            for own, at in self.things:
                if own.outline == kind.outline and own not in self.rules.taken and (own == kind or kind.shows(self.picture, at) == 1.0):
                    self.ends_there.add((kind, at))
                    self.ends_while_shut |= {own} - {kind}

    def _part_she_came_onto(self, what: Hashable, key: str) -> Hashable:
        """What was the end of her, of what she came onto: that part of it, and not what it lies against."""
        step = self.rules.step(key)
        if self.body is not None and step is not None and isinstance(what, Shape):
            for kind, at in self.things:
                if kind == what and (part := self._part_under_her(kind, at, (self.at[0] + step[0], self.at[1] + step[1]))):
                    return Shape.of(part)[0]
        return what

    def _part_under_her(self, kind: Shape, at: Place, there: Place) -> dict[Place, int]:
        """The part of a thing of several colours that lies where she comes to, if only one colour of it does and the rest lies
        elsewhere: a pit or a hole may have the way out right behind it. What has been seen to go about whole has no parts."""
        if len(kind.colours) < 2 or kind in self.went_whole or kind in self.rules.pushed or kind in self.rules.carried:
            return {}
        lies, hers = kind.squares(at), self.hers.squares(there).keys()
        under = {place: colour for place, colour in lies.items() if place in hers}
        if len(colours := set(under.values())) != 1:
            return {}
        pieces = [piece for piece in self._pieces_of(lies, frozenset(colours), self.picture.shape) if not hers.isdisjoint(piece)]
        return {place: colour for piece in pieces for place, colour in piece.items()} if len(pieces) == 1 or len(under) == sum(map(len, pieces)) else {}

    def _keep_where_it_leads(self, looked: Shape, was: Place, step: Place, after: np.ndarray) -> None:
        """Something lies where the key has taken her and is there still, and she has come out elsewhere: she will again, by whatever key she
        comes to it. What carries her on may have brought her to it."""
        there = was[0] + step[0], was[1] + step[1]
        for _step in range(max(self.still.shape)):
            if met := self._on_the_way(looked, (there[0] - step[0], there[1] - step[1]), step):
                if all(self.things[number][0].shows(after, self.things[number][1]) >= STILL_KNOWN for number in met):
                    self.leads_to[there] = self.at
                return
            if not self.rules.slick or not self._under_her(there) <= self.rules.slick:
                return
            there = there[0] + step[0], there[1] + step[1]

    def _went_over_more_of_the_same(self, looked: Shape, was: Place, step: Place, shown: np.ndarray) -> bool:
        """Whether she has come straight on over several places that all look like the first of them, and not like the bare ground: that lies
        there as a floor and has carried her on. A hole puts her down elsewhere, and what lies between is as it may be."""
        went = self.at[0] - was[0], self.at[1] - was[1]
        if not goes(went, step):
            return False
        far = (abs(went[0]) + abs(went[1])) // (abs(step[0]) + abs(step[1]))
        if far <= 2:
            # Over one place only: that may be a hole and what it leads to, right behind it.
            return False
        over = {how_it_looks(shown, looked, (was[0] + step[0] * by, was[1] + step[1] * by), self.counts) for by in range(1, far)}
        return len(over) == 1 and not (np.frombuffer(over.pop(), np.int32) == self.ground).all()

    def _sent_to_another_like_it(self, there: Place) -> None:
        """Where she has come out at a thing like the one that sent her, that one is taken to send her back."""
        if self.leads_to.get(there) != self.at:
            return
        for kind, (down, across) in [(kind, at) for kind, at in self.things if self.hers.meets(there, kind, at)]:
            by = there[0] - down, there[1] - across
            if (kind, (self.at[0] - by[0], self.at[1] - by[1])) in self.things and kind not in self.rules.alive:
                self.rules.sends[kind] = by
                self._two_that_send()

    def _has_gone_round(self, key: str, was: Place, went: Place, step: Place) -> bool:
        """Whether she went off one side of the picture and came in at the other. She is then taken to come back by the key that goes the
        other way, and to go round the other sides too where it is the picture's own sides that do it, until one of them stops her."""
        size, by = self.still.shape, (went[0] - step[0], went[1] - step[1])
        to, body = (was[0] + step[0], was[1] + step[1]), (self.hers.tall, self.hers.wide)
        along = 0 if step[0] else 1
        if 0 <= to[along] <= size[along] - body[along] or step[1 - along] or went[1 - along] or not goes(went, (-step[0], -step[1])):
            return False
        far = None if abs(by[along]) == size[along] else by
        self.rules.goes_round[key] = True, far
        for other in self.keys:
            way = self.rules.step(other)
            if way is not None and other != key and way != (0, 0) and (far is None or goes(way, by)):
                self.rules.goes_round.setdefault(other, (False, None if far is None else (-by[0], -by[1])))
        return True

    def _part_what_sent_her(self, there: Place) -> None:
        """Coming there has taken her somewhere else. That was the part of a thing that she came onto, and what lies against it is
        something she has not been on."""
        for number, (kind, at) in enumerate(self.things):
            if part := self._part_under_her(kind, at, there):
                rest = {place: colour for place, colour in kind.squares(at).items() if place not in part}
                self.things[number:number + 1] = [one := Shape.of(part), *map(Shape.of, self._pieces_of(rest, kind.colours, self.picture.shape))]
                self.rules.entered.add(one[0])
                return

    def _note_what_goes_by_itself(self, key: str, change: Change) -> None:
        """What went another way than the key is named for goes by itself. Farther than it is large, and only once, it was put there."""
        for thing in change.went:
            if goes(thing.by, WAYS[key]):
                continue
            kind = Shape.of(thing.drawn)[0]
            if max(map(abs, thing.by)) > max(kind.tall, kind.wide) and kind not in self.was_put:
                self.was_put.add(kind)
                continue
            self.went_by_itself.append((key, kind, thing.by))

    def _what_the_key_did(self, key: str, before: np.ndarray, after: np.ndarray, change: Change) -> None:
        if self._goes_by_her_look(key, before, after):
            return
        if key in WAYS:
            self._note_what_goes_by_itself(key, change)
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
        by_key = step if step is not None and went != step and self._has_gone_round(key, was, went, step) else went
        self.rules.steps[key][by_key] += 1
        self.gone_by.setdefault(looked.colours, set()).add(key)
        # Where she was sent, she has been on what sent her. What she came out at may send her on once she comes onto it herself.
        sent = step is not None and by_key != step and not (
            self.rules.slick and goes(went, step) and self._under_her((was[0] + step[0], was[1] + step[1])) <= self.rules.slick) and not (
            # She came on behind what went before her. What sends her on would have been under it.
            goes(went, step) and any(self.things[number][0] in self.rules.pushed for number in self._on_the_way(looked, was, step))) and not (
            self._went_over_more_of_the_same(looked, was, step, shown))
        if sent and step is not None:
            self._keep_where_it_leads(looked, was, step, after)
            self._part_what_sent_her((was[0] + step[0], was[1] + step[1]))
            self._sent_to_another_like_it((was[0] + step[0], was[1] + step[1]))
        through = sent and step is not None and self.leads_to.get((was[0] + step[0], was[1] + step[1])) == self.at
        if through:
            # That was the hole's doing. The key takes her no other way than before, and over nothing that lies between.
            self.rules.steps[key][by_key] -= 1
            self.rules.steps[key] += Counter()
        over = [self.things[number] for number in self._on_the_way(looked, was, step if sent and step is not None else went)]
        self.been |= {at for _kind, at in over}
        self.not_as_it_was |= {(kind, at) for kind, at in over if kind.shows(before, at) < STILL_KNOWN}
        if not sent:
            self.been |= {self.at, *(at for _kind, at in self._is_at(looked, self.at))}
            self.leads_to.pop(self.at, None)
        elif self.at in self.leads_to:
            # Where she came out she has come to by herself before, and what lies there has done what it does.
            self.been |= {self.at, *(self.things[number][1] for number in self._on_the_way(looked, self.at, (0, 0))), *(
                at for _kind, at in self._is_at(looked, self.at))}
        feared = set(self.rules.deadly)
        if went == step:
            self.came_onto[self.at, key] = came = how_it_looks(shown, looked, self.at, self.counts)
            self.rules.went_by((looked, came, how_it_looks(shown, looked, was, self.counts)), key, True)
        elif (way := self.rules.slides.get(key)) is not None and goes(went, way):
            # She has been carried over every place on the way there.
            passed = was
            while passed != self.at:
                left = self.at[0] - passed[0], self.at[1] - passed[1]
                # The last of it may be less than a whole step, where something stopped her.
                passed = (passed[0] + way[0], passed[1] + way[1]) if abs(way[0]) <= abs(left[0]) and abs(way[1]) <= abs(left[1]) else self.at
                self.came_onto[passed, key] = how_it_looks(shown, looked, passed, self.counts)
                self.rules.deadly -= self._under_her(passed)
        if self.rules.bears.way is None and not through:
            self._how_it_slides(key, by_key)
        if key in self.rules.slides and self._under_her(self.at) <= self.rules.slick:
            self._stayed(key, self.body, self.at, self.rules.slides[key], change)
        for colour in self._into(looked, was, went):
            self.rules.let_in[colour] += 1
            # She is on it and the stage goes on: what was the end of her as she came to such a place before was something else.
            self.rules.deadly.discard(colour)
            if self.rules.kept_out[colour]:
                self.rules.opening.let_her_in(square_of(colour), self.rules.taken_now)
        self._is_a_thing_after_all(looked, was, went, before, after, change)
        lay, gone_before = list(self.things), len(self.rules.pushed)
        self._came_out_otherwise(looked, was, went, before, after)
        along = self._went_along(looked, was, went, before, after)
        if went == step and not along:
            self.rules.onto.setdefault((looked, self.came_onto[self.at, key]), True)
        self._what_came_with_her(looked, was, lay, along, after)
        self._what_she_leaves(was, before, after, lay)
        self._what_is_only_a_speck(was, self.still, after)
        shoved = step if step is not None and goes(went, step) else went
        fell_in = self._fell_in([number for number in self._on_the_way(looked, was, shoved) if number not in along], shoved, before, after)
        if fell_in:
            # She came over what was filled: that it did her no harm says nothing of what is not.
            self.rules.deadly |= feared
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
        if known and went != (0, 0):
            # Last of all: what she came onto by this act has not made her look so.
            self._wears_what_she_came_onto(was, before, after)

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
