"""Browser completion requires an effect checked during this pursuit."""
from __future__ import annotations

import pytest

from test_every_decision_is_said_out_loud import _Page, _skill


@pytest.mark.asyncio
async def test_a_landed_navigation_and_model_done_leave_the_task_open(monkeypatch):
    skill = _skill(monkeypatch, {"actions": [{"type": "click", "index": 0}], "done": True}, [])

    async def interact(*_args, **_kwargs):
        return {"ok": True, "action_report": [{"ok": True}]}

    async def no_conclusion(*_args, **_kwargs):
        return ""

    monkeypatch.setattr(skill, "_make_each_move", interact)
    monkeypatch.setattr(skill, "_hold_the_outcome_against_what_she_said", no_conclusion)
    result = await skill._handle_pursue(_Page(), None, "find a video and watch it with me", 1)
    assert result["landed_total"] == 1
    assert result["completed"] is False


@pytest.mark.asyncio
@pytest.mark.parametrize(("handoff", "complete"), [
    ({"ok": True, "landed": 1, "beside": True}, True),
    ({"ok": False, "landed": 1, "beside": True}, False),
    ({"ok": True, "landed": 4, "completed": True}, True),
    ({"ok": True, "landed": 4, "completed": False, "stopped_because": "budget exhausted"}, False),
])
async def test_completion_tracks_the_current_handoff(monkeypatch, handoff, complete):
    from core.skills import sovereign_browser as module

    skill = _skill(monkeypatch, {}, [])
    monkeypatch.setattr(module.on_the_page, "watched_first", lambda *_args, **_kwargs: {
        "resolved_actions": [{"selector": "#next"}], "done": False,
    })

    async def perform(*_args, **_kwargs):
        return dict(handoff)

    async def no_conclusion(*_args, **_kwargs):
        return ""

    monkeypatch.setattr(module.on_the_page, "handed_over", lambda _moves: perform)
    monkeypatch.setattr(skill, "_hold_the_outcome_against_what_she_said", no_conclusion)
    result = await skill._handle_pursue(_Page(), None, "watch it with me", 1)
    assert result["completed"] is complete
    assert result["landed_total"] == handoff["landed"]
