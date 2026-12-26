"""Moments that look alike and are told apart by what came before them."""
from __future__ import annotations

import pytest

from core.agency.a_world_seen_in_parts import WorldSeenInParts
from core.agency.a_world_that_waits import WorldThatWaits
from core.agency.several_under_one_look import SeveralUnderOneLook
from tests.fixtures.worlds_that_wait_the_twenty_fourth import TWENTY_FOURTH

DARK, FIRST, SECOND, DONE = b"dark", b"one ", b"two ", b"done"


class _Kept:
    """What a player keeps: where each act led, and what is left to do."""

    def __init__(self):
        self.one, self.tried, self.left = SeveralUnderOneLook(), {}, {DARK: self.to_do(DARK)}
        self.one.begin(DARK)

    @staticmethod
    def to_do(_look):
        return [(1, "show"), (1, "lamp")]

    def goes(self, was, act, now):
        name = self.one.came_to(was, act, now, self.tried, self.left, self.to_do)
        self.tried.setdefault(name, {})[act] = to = self.one.name(now)
        self.left.setdefault(to, self.to_do(now))
        return name, to


def _shown(kept):
    kept.goes(DARK, "show", FIRST)
    kept.goes(FIRST, "show", SECOND)
    return kept.goes(SECOND, "show", DARK)[1]


def test_one_look_is_one_moment_until_it_gives_two_answers():
    kept = _Kept()
    assert kept.goes(DARK, "lamp", DARK) == (DARK, DARK)
    assert _shown(kept) == DARK and not kept.one.hides
    # The same press on the same dark lamps now lights one.
    was, now = kept.goes(DARK, "lamp", DONE)
    assert now == DONE and was != DARK and was.startswith(DARK) and kept.one.hides
    # Where she began is not that moment, and nothing is known to have been tried there.
    kept.one.begin(DARK)
    assert kept.one.name(DARK) not in (was, DARK) and "lamp" not in kept.tried.get(kept.one.name(DARK), {})
    assert _shown(kept) == was and kept.tried[was]["lamp"] == DONE


def test_the_ways_that_led_to_the_look_lead_to_the_moments():
    kept = _Kept()
    kept.goes(DARK, "lamp", DARK)
    _shown(kept)
    was, _now = kept.goes(DARK, "lamp", DONE)
    assert kept.tried[SECOND]["show"] == was and kept.left[was] and DARK not in kept.left and DARK not in kept.tried


def test_an_act_that_shows_nothing_may_have_changed_what_does_not_show():
    kept = _Kept()
    kept.goes(DARK, "lamp", DARK)
    _shown(kept)
    kept.goes(DARK, "lamp", DONE)
    kept.one.begin(DARK)
    after = _shown(kept)
    was, now = kept.goes(DARK, "other lamp", DARK)
    assert was == after and now not in (after, DARK)


def test_once_something_was_hidden_a_second_way_to_a_look_is_another_moment_at_once():
    kept = _Kept()
    kept.one.hides = True
    assert _shown(kept) != DARK and DARK in kept.one.looks
    again = _Kept()
    assert _shown(again) == DARK


def test_a_new_stage_forgets_the_looks_and_not_that_something_is_hidden():
    kept = _Kept()
    kept.goes(DARK, "lamp", DARK)
    _shown(kept)
    kept.goes(DARK, "lamp", DONE)
    kept.one.forget()
    assert kept.one.name(DARK) == DARK and kept.one.hides


def test_where_all_has_been_tried_in_vain_something_is_hidden():
    world = TWENTY_FOURTH["relit"]()
    her = WorldThatWaits(keys=world.keys, presses=world.presses)
    her.see(world.draw(), 0)
    assert not her.under_one_look.hides
    assert her._all_over_again() is not None and her.under_one_look.hides


@pytest.mark.parametrize(("stages", "most"), [(2, 230)])
def test_lamps_that_are_to_be_pressed_in_the_order_they_were_lit(stages, most):
    """Before the lamps have been shown and after it looks the same. She ended no stage of this until she told the two apart."""
    world = TWENTY_FOURTH["relit"]()
    her = WorldSeenInParts(keys=world.keys, presses=world.presses)
    her.see(world.draw(), 0)
    while world.stage < stages and world.acts < most and (act := her.next()) is not None:
        world.act(act.key, act.at)
        her.acted(act, world.draw(), world.stage, world.over)
    assert world.stage == stages, f"at stage {world.stage + 1} after {world.acts} acts"
