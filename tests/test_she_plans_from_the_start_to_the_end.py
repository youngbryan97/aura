"""A plan she holds runs from where things start to what she is there to do: what she has to work with, what each does
and works with, and the steps that join them, each a use of one thing for another; followed, and why a try failed kept
for the next.

LIVE 2026-10-10 she clicked a device library's tabs and the shapes on its page about forty times and tested an empty
trap. The player in a video of the same game put a device at the end of the last one's arrow, turned it toward the
cage, added the next, tested the whole and mended the link that broke.

Her model made her plans until 1 December 2026; nothing of hers makes one now (core/cognition/a_plan_to_an_end.py).
These hold what a plan does once she has one.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from core.cognition.a_guide_to_a_place import SCREEN, THE_GUIDE, Guide
from core.cognition.a_plan_to_an_end import (
    Means,
    Plan,
    plan_again,
    plan_as_memory,
    plan_from_memory,
)
from core.cognition.reading_the_rules import Frame

pytestmark = pytest.mark.unit

STEPS = [Frame("Open the device library", act="click things", thing="DEVICE LIBRARY", for_what="to see what I can use"),
         Frame("Put a roller at the end of the mouse trap's arrow", act="carry", thing="a roller",
               where="the end of the arrow", for_what="to carry the action toward the cage"),
         Frame("Turn it toward the cage", act="click things", using="TURN", for_what="so it rolls on"),
         Frame("Test the trap", act="click things", thing="TEST TRAP", for_what="to see it work")]


def _guide() -> Guide:
    guide = Guide(place="a place of devices")
    guide.take_in(SCREEN, ["Tom needs your help to build a trap to the cage that will catch Jerry!"])
    guide.goals.append("build a trap to the cage")
    guide.plan = Plan(end="the cage drops on Jerry", start="the mouse trap",
                      means=[Means("a roller", "rolls the way its arrow points", "the end of the arrow"),
                             Means("a launcher", "throws what lands on it", on_its_own=False)])
    guide.plan.took(STEPS)
    return guide


def test_a_plan_says_each_step_as_a_use_and_is_part_of_what_she_reasons_with():
    guide = _guide()
    assert guide.plan.said().startswith("What I'm after: the cage drops on Jerry. It starts from the mouse trap. My plan: "
                                        "using DEVICE LIBRARY to see what I can use; then using a roller to carry the action")
    thinking = guide.for_thinking()
    assert "What I can use: a roller (rolls the way its arrow points; works with the end of the arrow)" in thinking
    assert "a launcher (throws what lands on it; not on its own)" in thinking
    assert "My plan, in order: → Open the device library" in thinking


def test_the_plans_next_step_leads_the_move_and_a_failed_try_is_kept_for_the_next():
    from core.skills.screen_pursuit_decision import _the_lesson_first

    guide = _guide()
    token = THE_GUIDE.set(guide)
    try:
        valued = _the_lesson_first({'click "DEVICE LIBRARY"': 0.3, 'click "the shape at 20% across, 40% down"': 0.9,
                                    'click "TEST TRAP"': 0.8})
    finally:
        THE_GUIDE.reset(token)
    assert max(valued, key=valued.get) == 'click "DEVICE LIBRARY"'
    guide.plan.tried('click "DEVICE LIBRARY"', changed=True)
    assert guide.plan.next_step().sentence == "Put a roller at the end of the mouse trap's arrow"
    plan_again(guide, "it ended on “EDIT THE TRAP START OVER” (lost)")
    assert guide.plan_again_because == "it ended on “EDIT THE TRAP START OVER” (lost)"


def test_a_plan_kept_between_sittings_comes_back_as_it_was_made():
    kept = plan_from_memory(plan_as_memory(_guide().plan))
    assert kept is not None and [f.sentence for f in kept.steps()] == [f.sentence for f in STEPS]
    assert [m.name for m in kept.means] == ["a roller", "a launcher"]


def test_what_she_has_built_is_what_her_guide_holds_of_it():
    from core.agency.what_i_can_do_here import WhatWorksHere
    from core.runtime.skill_contract import PredicateState
    from core.skills.screen_pursuit_looking import _what_she_has_built

    guide = _guide()
    here = WhatWorksHere()
    # The guide consumes current measured occupancy, not a screen-change flag.
    here.placement_receipts = {"placed": SimpleNamespace(effect_bbox=(0.62, 0.41, 0.04, 0.06))}
    here.placement_states = {"placed": PredicateState.SATISFIED}
    here.chain_ends_at = (0.62, 0.41)
    token = THE_GUIDE.set(guide)
    try:
        _what_she_has_built(here)
    finally:
        THE_GUIDE.reset(token)
    assert guide.built == "1 part put in place, the last at 62% across and 41% down"


def test_what_a_plan_is_after_is_left_unsaid_where_it_is_a_programs_names():
    """LIVE 2026-10-11 "What I'm after: level 3 boss (Boss 03) reaches ST_KILL ... Level 1 (SCR_LEVEL01)" was said to
    the person watching: where the end or the start is read out of a program, it is left unsaid, and the plan said."""
    plan = Plan(end="the boss reaches ST_KILL", start="Level 1 (SCR_LEVEL01)")
    plan.took(STEPS)
    assert plan.said().startswith("My plan: using DEVICE LIBRARY"), plan.said()


def test_her_model_is_asked_for_no_plan():
    import core.cognition.a_plan_to_an_end as plans

    assert not hasattr(plans, "ask_for_a_plan")
