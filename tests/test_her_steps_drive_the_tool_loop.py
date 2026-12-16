"""Which tool a loop calls next, and when the work is done, are hers; her model writes the one call's arguments.

Bryan, 24 November 2026: "the 27b is an organ. not the central hub. aura should be driving things. not her model."
Handed every tool a turn offered, her model chose which to call, with what, in what order, and when to stop.
"""
from __future__ import annotations


import pytest

from core.brain.llm.her_steps import UNWRITTEN_TRIES, HerSteps, came_back_done

pytestmark = pytest.mark.unit

TOOLS = {
    "find": {"description": "find where something is", "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}},
    "change": {"description": "change it", "parameters": {"type": "object", "properties": {"to": {"type": "string"}}}},
    "check": {"description": "check the change", "parameters": {"type": "object", "properties": {}}},
}


def test_her_steps_follow_her_order_and_what_each_waits_on() -> None:
    steps = HerSteps.for_loop(TOOLS, "make it right", order=["find", "change", "check"], needs={"check": "change"})
    assert steps.next() == "find"
    steps.called("find", True)
    assert steps.next() == "change"
    steps.called("change", False)
    assert steps.next() == "change"  # tried once more with what came back in view
    steps.called("change", False)
    # The change never came back done: the check that waits on it is let go, and her steps are done.
    assert steps.next() is None


def test_a_step_her_model_writes_no_call_for_is_let_go() -> None:
    steps = HerSteps.for_loop(TOOLS, "make it right")
    for _ in range(UNWRITTEN_TRIES):
        assert steps.next() == "find"
        steps.not_filled("find")
    assert steps.next() == "change"


def test_steps_already_taken_in_this_piece_of_work_are_not_taken_again() -> None:
    steps = HerSteps.for_loop(TOOLS, "make it right", already=[("find", True), ("change", True)])
    assert steps.next() == "check"


def test_a_choice_among_tools_is_her_reading_by_meaning(monkeypatch) -> None:
    import core.brain.requests_by_meaning as meaning

    asked: list[tuple[str, dict]] = []

    def nearest(text, described):
        asked.append((text, dict(described)))
        return sorted(described, key=lambda name: name != "check")

    monkeypatch.setattr(meaning, "nearest_by_meaning", nearest)
    steps = HerSteps.for_loop(TOOLS, "see whether it holds", choose_by_meaning=True)
    assert steps.next("it was changed") == "check"
    assert asked and "see whether it holds" in asked[0][0] and "it was changed" in asked[0][0]
    assert asked[0][1]["find"] == "find where something is"


def test_without_her_reading_a_choice_keeps_her_callers_order(monkeypatch) -> None:
    import core.brain.requests_by_meaning as meaning

    monkeypatch.setattr(meaning, "nearest_by_meaning", lambda text, described: [])
    assert HerSteps.for_loop(TOOLS, "anything", choose_by_meaning=True).next() == "find"


def test_what_came_back_says_whether_it_was_done() -> None:
    from core.runtime.skill_contract import SkillExecutionResult, SkillStatus

    assert came_back_done({"ok": True}) and not came_back_done({"ok": False})
    assert came_back_done({"status": "completed"}) and not came_back_done({"status": "error"})
    assert not came_back_done({"ok": "false"}) and not came_back_done("result without a receipt")
    assert not came_back_done({"ok": True, "status": "running"})
    assert not came_back_done({"ok": True, "manual_reconciliation_required": True})
    assert not came_back_done(SkillExecutionResult("test capability", SkillStatus.SUCCESS_UNVERIFIED))
    assert came_back_done(SkillExecutionResult("test capability", SkillStatus.SUCCESS_VERIFIED))


def test_a_call_with_an_unconfirmed_effect_cannot_be_repeated_or_unlock_dependents():
    steps = HerSteps.for_loop(TOOLS, needs={"change": "find"})
    assert steps.next() == "find"
    steps.called("find", False, may_retry=False)
    assert steps.next() == "check"
    assert set(steps.let_go()) == {"find", "change"}


def test_steps_let_go_in_this_piece_of_work_are_not_offered_again() -> None:
    steps = HerSteps.for_loop(TOOLS, "make it right", let_go=["find"])
    assert steps.next() == "change"
    steps.not_filled("change")
    assert steps.let_go() == ["find", "change"]


def test_a_tool_return_cannot_establish_an_effect_without_readback():
    from core.brain.llm.mlx_client import _tool_effect_observed, _tool_turn_outcome
    from core.runtime.durable_workflow import WorkflowStatus
    from core.runtime.skill_contract import SkillStatus

    assert _tool_turn_outcome({"ok": True}) == "ok"
    assert not _tool_effect_observed({"ok": True})
    assert _tool_effect_observed({"ok": True, "effect_verified": True})
    assert not _tool_effect_observed({"ok": True, "effect_verified": True, "status": WorkflowStatus.RUNNING})
    assert _tool_turn_outcome({"ok": True, "status": SkillStatus.SUCCESS_UNVERIFIED}) == "unknown:success_unverified"
    assert _tool_turn_outcome("received a result") == "unknown"


