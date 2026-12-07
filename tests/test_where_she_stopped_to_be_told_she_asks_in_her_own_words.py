"""A task she stopped for want of being told something is answered by her own turn on what she needs, not by the lane.

Bryan, 6 December 2026: where she is stuck she should ask direct, specific questions about where she is stuck and what
she needs to do, not give a blurb. A pursuit that ran out of ways on ended as "nothing on screen offered a move", and the
person was given the desktop lane's own sentence, "This did not complete: ... I am not claiming it was done." Her turn is
a stand-in here, so the test is of what reaches it and what goes out, not of her words.
"""
from __future__ import annotations

import pytest

from core.conversation.turn_evidence_custody import bind_turn_evidence_custody

NEED = "How do I choose Export in tide charts? It is step 2 of 3 of how to export a chart, as docs.example.org gives it"

STOPPED = {
    "ok": False,
    "status": "failed",
    "error": NEED,
    "steps_requested": 1,
    "steps_completed": 0,
    "receipts": [{"action": "pursue_on_screen", "ok": False,
                  "result": {"ok": False, "outcome": "needs_person", "needs_person": NEED}}],
    "failures": [{"action": "pursue_on_screen", "ok": False,
                  "result": {"ok": False, "outcome": "needs_person", "needs_person": NEED}}],
}


def _engine(result):
    class _Engine:
        async def execute(self, skill_name, params, context=None):
            assert skill_name == "desktop_task"
            return dict(result)

    return _Engine()


def test_what_she_needs_is_read_from_the_pursuit_that_stopped_and_from_nothing_else():
    from interface.routes import chat_desktop_objective as route

    assert route._what_she_needs_to_be_told(STOPPED) == NEED
    assert route._what_she_needs_to_be_told({"ok": False, "failures": [
        {"action": "pursue_on_screen", "result": {"outcome": "out_of_time", "needs_person": ""}}]}) == ""
    assert route._what_she_needs_to_be_told({"ok": False, "outcome": "needs_person", "needs_person": NEED}) == NEED


@pytest.mark.asyncio
async def test_a_task_stopped_to_be_told_something_is_answered_by_her_turn_on_what_she_needs(monkeypatch):
    from interface.routes import chat as chat_routes
    from interface.routes import chat_desktop_objective as route

    heard: list[tuple[str, str]] = []

    async def her_turn(request, observation, said, **_kw):
        heard.append((request, observation))
        return "Where is Export in tide charts? The guide's second step names it, and I cannot find it on the screen."

    async def as_it_is(objective, response, steps):
        return response

    monkeypatch.setattr("core.skills.watching_along.her_turn", her_turn)
    monkeypatch.setattr(route, "_what_her_steps_leave", as_it_is)
    monkeypatch.setattr(chat_routes.ServiceContainer, "get", staticmethod(
        lambda name, default=None: _engine(STOPPED) if name == "capability_engine" else default))
    # Which turns are desktop work is decided before this, and is not what is tested.
    monkeypatch.setattr(route._chat_preflight, "_looks_like_desktop_objective", lambda message: True)
    with bind_turn_evidence_custody(session_id="s", turn_id="t"):
        result = await chat_routes._execute_desktop_objective_from_chat("Export the tide chart for Tuesday",
                                                                        cognitive_reply="On it.", her_reply_first=True)
    assert result["status"] == "desktop_objective_needs_person" and result["ok"] is False
    assert result["response"].startswith("Where is Export in tide charts?")
    assert "I am not claiming" not in result["response"]
    assert heard and heard[0][0] == "Export the tide chart for Tuesday" and NEED in heard[0][1]


@pytest.mark.asyncio
async def test_where_her_turn_gives_nothing_the_lane_still_gives_its_account(monkeypatch):
    from interface.routes import chat as chat_routes
    from interface.routes import chat_desktop_objective as route

    async def silent(request, observation, said, **_kw):
        return ""

    monkeypatch.setattr("core.skills.watching_along.her_turn", silent)
    monkeypatch.setattr(chat_routes.ServiceContainer, "get", staticmethod(
        lambda name, default=None: _engine(STOPPED) if name == "capability_engine" else default))
    # Which turns are desktop work is decided before this, and is not what is tested.
    monkeypatch.setattr(route._chat_preflight, "_looks_like_desktop_objective", lambda message: True)
    with bind_turn_evidence_custody(session_id="s", turn_id="t"):
        result = await chat_routes._execute_desktop_objective_from_chat("Export the tide chart for Tuesday",
                                                                        cognitive_reply="On it.", her_reply_first=True)
    assert result["status"] == "desktop_objective_failed"
    assert route._what_she_needs_to_be_told(result["result"]) == NEED
