"""What the end of a stage tells her, and what is begun again with the next: which way of going on brought it, what she came onto, what is over."""
from __future__ import annotations

import logging

import numpy as np

from core.agency.the_rules_of_a_waiting_world import Shape
from core.agency.what_a_key_does_to_her import LearnsWhatAKeyDoes
from core.agency.what_is_there import Act

logger = logging.getLogger("Aura.AWorldThatWaits")

__all__ = ["SERVING", "LearnsHowAStageEnds"]

#: The looks that serve an end, and are no finding out: what a stage ended by of these comes first in the next.
SERVING = frozenset({"_bring_like_parts_together", "_put_it_where_it_fits", "_turn_them", "_do_as_is_shown", "_press_it_there", "_make_one_like_another",
                     "_go_for_an_end", "_send_them_there", "_take_what_can_be_taken", "_put_with_what_it_goes_with", "_put_what_is_in_hand", "_do_there_what_ended_the_last",
                     "_do_beside_what_ended_the_last", "_set_each_place"})


class LearnsHowAStageEnds(LearnsWhatAKeyDoes):
    """One such world, and what the end of each of its stages has shown."""

    def _a_stage_ended(self, act: Act, before: np.ndarray) -> None:
        """Keep what ``act`` ended a stage by, and begin the next one."""
        logger.info("a stage ended after %s, going for %s", act, self.why)
        self.near.ended(self.state(before))
        self.near.begin()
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
        self.in_vain_by.clear()
        self.goes_in_vain.clear()
        self.went_to_try = self.this_go = 0
        self.goes_too.begin()
        self.led_to_fit.clear()
        self.leads_it = None
        self.trying = None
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
