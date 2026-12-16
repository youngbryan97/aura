"""A screen strategy depends on checked progress and present affordances."""

from core.agency.deliberate_action import ActionOption, Attempt, Verdict
from core.agency.standing_strategy import (
    RECONSIDER_AFTER,
    Strategy,
    observed_plan_still_holds,
    plan_from_observed_progress,
)


def _observed(name, progressed, *, measured=True, held=True):
    return Attempt(name, "measured effect", Verdict(held, True, measured=measured), progressed)


def test_no_evidence_no_preference():
    options = [ActionOption("seek"), ActionOption("wait")]
    assert plan_from_observed_progress(options, [], moves_made=0) is None
    assert plan_from_observed_progress(options, [
        _observed("seek", None), _observed("wait", True, measured=False),
    ], moves_made=2) is None
    assert plan_from_observed_progress(options, [
        _observed("seek", True), _observed("wait", True),
    ], moves_made=2) is None


def test_checked_progress_can_support_a_preference_across_moves():
    options = [ActionOption("seek"), ActionOption("wait")]
    history = [_observed("seek", True), _observed("seek", True), _observed("wait", True)]
    strategy = plan_from_observed_progress(options, history, moves_made=3)
    assert strategy.preferred_action == "seek"
    assert strategy.otherwise == ("wait",)
    assert observed_plan_still_holds(strategy, options, history, moves_made=4) == (True, "")
    holds, _ = observed_plan_still_holds(strategy, options, history, moves_made=3 + RECONSIDER_AFTER)
    assert not holds


def test_contradiction_unmeasured_effect_or_lost_authority_ends_the_preference():
    options = [ActionOption("seek"), ActionOption("wait")]
    history = [_observed("seek", True), _observed("wait", True), _observed("seek", True)]
    strategy = plan_from_observed_progress(options, history, moves_made=3)
    for outcome in (_observed("seek", False), _observed("seek", None, measured=False),
                    _observed("seek", True, held=False)):
        changed = [*history, outcome]
        assert not observed_plan_still_holds(strategy, options, changed, moves_made=4)[0]
        assert plan_from_observed_progress(options, changed, moves_made=4).preferred_action == "wait"
    unavailable = [ActionOption("seek", needs_words=True), ActionOption("wait")]
    assert not observed_plan_still_holds(strategy, unavailable, history, moves_made=4)[0]
    assert plan_from_observed_progress(unavailable, history, moves_made=4).preferred_action == "wait"


def test_old_text_cannot_supply_a_strategy_for_a_fresh_pursuit():
    restored = Strategy.from_memory({"approach": "Always press seek", "preferred_action": "seek"})
    options = [ActionOption("seek")]
    assert not observed_plan_still_holds(restored, options, [], moves_made=0)[0]
