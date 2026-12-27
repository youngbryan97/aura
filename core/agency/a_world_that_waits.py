"""Playing a drawn world that waits for her: nothing in it moves until she acts, and nobody has said what it is for.

She has a few keys, or a hand to press with, and a picture (core/perception/a_picture_that_waits.py). What each act does she
finds by doing it, and she keeps it as a rule of the world and no picture of it (core/agency/how_a_waiting_world_goes.py). What
is not known yet is taken to be possible, so the first thing her plan runs into is the next thing she learns (optimism where
nothing is known: R-max, Brafman and Tennenholtz, 2002). Every key is tried once on every kind of thing she meets. Then she goes
for what such a world is most likely for: a thing that can be moved, brought to a thing that cannot. Where a stage has ended
once, what she was bringing about when it ended is what she goes for in the next.

Every act is counted against her, so an act has to be for something: an end, or a thing not known yet.

Nothing here knows a game.
"""
from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

import numpy as np

from core.agency.leaving_one_in_her_place import LeavesOneInHerPlace
from core.agency.what_is_there import Act, End
from core.perception.a_picture_that_waits import Change

__all__ = ["FINDS_OUT", "Act", "End", "WorldThatWaits"]

logger = logging.getLogger(__name__)

#: How often she sets out from one and the same state to do the same acts before she tries another way. A chance that is not seen in the picture may
#: make a second go come out otherwise, and hardly a fourth.
OFTEN_ENOUGH = 3
#: How many acts an idea may come to nothing for on one stage before it has to wait its turn.
A_FEW = 12
#: The looks that only find something out, and go for no end she knows.
FINDS_OUT = frozenset({"_find_out_what_makes_the_part", "_press_what_is_new", "_go_to_each_thing", "_try_again_what_kept_her_out", "_go_everywhere", "_where_something_is_untried"})


def went_wrong(fault: Exception, where: str) -> None:
    """A part of hers that fails costs her what it would have told, and never the world she is in. Who plays the world may have it told elsewhere."""
    logger.warning("goes on without %s", where, exc_info=fault)


class WorldThatWaits(LeavesOneInHerPlace):
    """What she has found out of one such world, and what she does next in it."""

    #: Who is told of a part that failed.
    tells: Callable[[Exception, str], None] = staticmethod(went_wrong)

    def acted(self, act: Act, picture: np.ndarray, stage: int, over: bool = False) -> Change:
        """What came of an act. Where some part of taking that in fails, she looks at what is there now afresh and keeps what she knows."""
        try:
            return super().acted(act, picture, stage, over)
        except Exception as fault:  # noqa: BLE001 - a part that fails is told of, and never costs her the world she is in
            self.tells(fault, "what this act would have told")
            self.see(picture, stage)
            return Change()

    def _looked(self, look: Callable[[], Act | None]) -> Act | None:
        """What one look has her do; nothing where it fails, or asks for what she cannot do."""
        try:
            act = look()
            if act is not None and act.at is None and act.key != "restart" and act.key not in self.keys:
                raise ValueError(f"{act.key} is no key of hers")
            return act
        except Exception as fault:  # noqa: BLE001 - told of, and she goes on with the other looks
            self.tells(fault, look.__name__)
            self.plan.clear()
            return None

    def _with_enough_left(self, act: Act, look: Callable[[], Act | None]) -> Act:
        """The act she has chosen, or what she had better do first with an eye on how many acts are left. Where that fails, the act."""
        try:
            return self._fill_up_first(self._in_time(act, look), self.by)
        except Exception as fault:  # noqa: BLE001 - told of, and she does what she had chosen
            self.tells(fault, "_fill_up_first")
            return act

    def next(self) -> Act | None:
        """The act that serves an end she knows, or tells her most of what she does not, as her hand does it. Where weighing it up fails, the
        plan goes and she looks once more."""
        self.swung_to.clear()
        self.near.saw(self.state(self.picture), self.things if self.body is None else [*self.things, (self.hers, self.at)], self.picture)
        try:
            act = self._next()
        except Exception as fault:  # noqa: BLE001 - told of, and she chooses again without the plan it failed on
            self.tells(fault, "choosing what to do")
            self.plan.clear()
            act = self._next()
        return Act("press", self.where_pressed[act.key]) if act is not None and act.key in self.where_pressed else act

    @property
    def meant(self) -> tuple[Any, ...]:
        """What her last act was for, in every part of her that keeps it."""
        return self.by, self.going_for, self.copying.at, self.turning.going_for

    @meant.setter
    def meant(self, what: tuple[Any, ...]) -> None:
        self.by, self.going_for, self.copying.at, self.turning.going_for = what

    def _over_and_over(self, act: Act) -> bool:
        """Whether she has set out from this very state to do these same acts as often as may be, and is no further."""
        what = self.state(self.picture), self.as_kept(act, self.picture), *(then for then, _at in self.plan)
        self.often_from[what] += 1
        return act.key != "restart" and self.often_from[what] > OFTEN_ENOUGH

    def _has_had_its_share(self, look: Callable[[], Act | None]) -> bool:
        """Whether an idea has come to nothing for as many acts as it may, for now.

        Together they may cost her a few such acts, and after that no more than she has spent on trying what is untried: then those that
        have come to nothing here wait, and none she cannot be talked out of keeps her from finding out the rest. What a stage has ended by may
        cost her a few by itself. One long way that came to nothing is no proof against an idea: it waits only after a second."""
        if self.goes_in_vain[look.__name__] < 2:
            return False
        spent = self.in_vain_by[look.__name__]
        return spent > (A_FEW if look.__name__ in self.ended_by else 0) and sum(self.in_vain_by.values()) >= A_FEW + self.went_to_try

    def _next(self) -> Act | None:
        looks = (self._do_there_what_ended_the_last, self._do_beside_what_ended_the_last, self._set_as_those_that_are_done, self._set_it_as_shown, self._make_it_as_large_as_is_shown, self._leap_there, self._go_in_the_turn_shown, self._take_them_all_at_one_go, self._bring_what_comes_with_her, self._what_ended_the_last, self._let_the_others_do_it, self._lead_it_there, self._lead_it_where_it_fits, self._go_where_the_last_ended, self._go_and_see_what_changed, self._see_when_it_goes, self._do_what_swung_something,
                 self._put_one_on_each, self._try_it_where_it_is_untried, self._try_a_key_on_what_is_new,
                 self._take_what_can_be_taken, self._put_what_is_in_hand, self._put_with_what_it_goes_with, self._close_the_gap, self._fill_the_hollow, self._take_it_where_it_goes, self._try_a_key_in_another_look, self._find_out_whether_it_can_be_brought, self._meet_what_is_new, self._go_for_an_end, self._begin_again_for_an_end,
                 self._bring_like_parts_together, self._put_it_where_it_fits, self._make_one_like_another, self._press_where_two_parts_differ, self._paint_what_is_shown, self._join_what_is_alike, self._send_them_there, self._turn_them, self._bring_them_round, self._carry_it_round, self._clear_them_away, self._do_as_is_shown, self._press_it_there,
                 self._press_where_it_points, self._set_each_place, self._press_the_one_unlike_the_rest, self._press_what_is_new, self._cut_it_off, self._see_for_herself, self._push_it_into_what_is_there, self._cover_a_mark, self._look_as_it_lets_her_in, self._be_on_it_in_each_look, self._go_to_each_thing, self._walk_till_all_are_alike, self._look_as_she_has_not_there, self._try_it_from_another_side, self._lead_it_to_what_is_there, self._try_again_what_kept_her_out,
                 self._try_it_the_other_way, self._pass_one_that_goes_about, self._take_what_gives_her_more, self._begin_again_for_what_she_left_behind, self._walk_over_all_of_it, self._begin_again_with_what_got_stuck, self._try_what_is_only_likely, self._go_everywhere, self._pass_one_to_where_she_has_not_been, self._where_something_is_untried, self._meet_what_is_shut_for_now)
        # What a stage ended by is what the next is likeliest to end by.
        first = [look for name in self.ended_by for look in looks if look.__name__ == name]
        if self._do_there_what_ended_the_last in first[:1]:
            # Where what it takes is not all known, that is what is to be found out.
            first.insert(1, self._try_it_where_it_is_untried)
        if self.chosen and self._put_it_where_it_fits not in first:
            # Of several that can be hers each is likely to have a place of its own: what the last stage ended on, if this one can go there.
            first += [look for look in (self._go_where_the_last_ended, self._put_it_where_it_fits) if look not in first]
        if self.still_for:
            # A thing that goes about has crossed her way. There may be another way to what she was going for.
            first = [look for look in looks if look.__name__ == self.still_for] + first
            self.still_for = ""
        again, lost_by, ended = False, self._lost_by(), None
        go_on = (self._go_on, self._try_it_on_what_she_is_on)
        waits = {look for look in (*looks, self._try_a_key_in_this_look, self._put_them_together, self._make_way, self._leave_one_there) if look != self._where_something_is_untried
                 and self._has_had_its_share(look)}
        before = (self._try_it_on_what_she_is_on, self._go_on, self._go_on_where_she_ran_out, self._make_the_part_as_shown, self._find_out_what_makes_the_part, self._try_a_key_in_this_look, self._see_which_is_hers, self._try_each_key, self._lead_it_where_it_fits, self._put_them_together, self._make_way,
                  self._be_rid_of_what_undoes_it, self._leave_one_there, self._take_them_all_and_end)
        for look in (*before, *(look for look in first if look not in before), *(look for look in looks if look not in (*before, *first))):
            if look in waits:
                continue
            act = self._looked(look)
            if act is not None and act.at is None and (act.key in lost_by or (act.key == self.in_her_place.key and look != self._leave_one_there)):
                # Whatever it was to be for, from just here the stage has been lost by it, or it is known to set her back and call others away.
                ended = ended or act
                self.plan.clear()
                continue
            if act is not None and look not in (*go_on, self._where_something_is_untried) and self._over_and_over(act):
                # From here this has been chosen before, more than once, and has led back here. Something else, then.
                self.plan.clear()
                again = True
                continue
            if act is not None:
                if look not in go_on:
                    self.by = look.__name__ if look != self._go_on_where_she_ran_out else self.by
                    act = self._with_enough_left(act, look)
                self._acts_done.append(act)
                return act
        if waits:
            # Nothing is left to try but what has had its share.
            self.in_vain_by.clear()
            self.goes_in_vain.clear()
            return self._next()
        if again:
            # Nothing else is left. What she has done over and over may yet come out otherwise.
            self.often_from.clear()
            return self._next()
        return self._all_over_again() or ended

    def _all_over_again(self) -> Act | None:
        """Everything has been tried from everywhere, and the stage has not ended: something of it does not show. What she has done here may
        come out otherwise a second time, so she forgets that she has tried it, and nothing of what it taught her. From now on two moments
        that look alike and were come to from different ones count as two."""
        if self.forgot_at == len(self._acts_done):
            return None
        self.forgot_at = len(self._acts_done)
        logger.info("all of it has been tried here: all over again")
        for tried in (self.open, self.tried, self.stood_in, self.stopped, self.given_up, self.unanswered, self.been, self.asked_of):
            tried.clear()
        self.under_one_look.forget()
        self.under_one_look.hides = True
        self.open[self.state(self.picture)] = self._what_can_be_done(self.picture)
        return self._next()
