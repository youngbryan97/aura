"""Tests for the desktop planner (goal → verified computer-use steps)."""
from __future__ import annotations

import pytest

from core.agency.desktop_planner import DesktopAdapter, DesktopPlanner, is_desktop_goal


class _RecorderAdapter(DesktopAdapter):
    def __init__(self):
        self.calls = []

    async def open_app(self, name):
        self.calls.append(("open_app", name))

    async def open_url(self, url, *, browser=""):
        self.calls.append(("open_url", url, browser))

    async def type_text(self, text):
        self.calls.append(("type_text", text))

    async def make_folder(self, path):
        self.calls.append(("make_folder", path))

    async def set_wallpaper(self, target):
        self.calls.append(("set_wallpaper", target))


# ── detection ─────────────────────────────────────────────────────────────

@pytest.mark.parametrize("g", [
    "open Notes",
    "make a folder called Journals on the desktop",
    "set the wallpaper to a mountain",
    "open https://docs.google.com in Chrome",
])
def test_recognizes_desktop_goals(g):
    assert is_desktop_goal(g)


def test_ignores_non_desktop():
    assert not is_desktop_goal("what is the meaning of life")


# ── planning: correct action + verifier predicate ─────────────────────────

@pytest.mark.asyncio
async def test_open_app_step_verified_with_app_frontmost():
    rec = _RecorderAdapter()
    steps = await DesktopPlanner(adapter=rec).plan("open Notes")
    assert len(steps) == 1
    s = steps[0]
    assert s.name == "open_app" and s.verify == "app_is_frontmost" and s.verify_args == {"name": "Notes"}
    await s.action()
    assert rec.calls == [("open_app", "Notes")]


@pytest.mark.asyncio
async def test_make_folder_step_verified_with_folder_exists():
    rec = _RecorderAdapter()
    steps = await DesktopPlanner(adapter=rec).plan("create a folder called Journals on the desktop")
    s = steps[0]
    assert s.name == "make_folder" and s.verify == "folder_exists"
    assert s.verify_args["path"].endswith("/Journals")
    await s.action()
    assert rec.calls[0][0] == "make_folder"


@pytest.mark.asyncio
async def test_open_url_step_defers_to_the_navigation_receipt():
    rec = _RecorderAdapter()
    steps = await DesktopPlanner(adapter=rec).plan("open https://docs.google.com in Chrome")
    s = steps[0]
    assert s.name == "open_url" and s.verify == "always_true" and s.verify_args == {}
    await s.action()
    assert rec.calls == [("open_url", "https://docs.google.com", "Google Chrome")]


@pytest.mark.asyncio
async def test_set_wallpaper_step():
    rec = _RecorderAdapter()
    steps = await DesktopPlanner(adapter=rec).plan("set the wallpaper to an eagle")
    assert steps[0].name == "set_wallpaper"
    await steps[0].action()
    assert rec.calls[0][0] == "set_wallpaper"


# ── runs through the executor with verification ───────────────────────────

@pytest.mark.asyncio
async def test_desktop_step_runs_through_fluid_executor():
    from core.skills.fluid_executor import FluidExecutor

    class _OkVerifier:
        async def verify(self, predicate, args=None):
            from types import SimpleNamespace

            return SimpleNamespace(success=True, detail=predicate)

    rec = _RecorderAdapter()
    steps = await DesktopPlanner(adapter=rec).plan("open Notes")
    ex = FluidExecutor(verifier=_OkVerifier())
    receipt = await ex.run("open notes", steps)
    assert receipt.completed and receipt.verified_progress == 1
    assert rec.calls == [("open_app", "Notes")]


# ── GoalPlanner routes desktop goals here ─────────────────────────────────

@pytest.mark.asyncio
async def test_goal_planner_routes_desktop_intent():
    from core.agency.goal_planner import GoalPlanner

    gp = GoalPlanner()
    assert gp.classify("open Notes") == "desktop"
    steps = await gp.plan("open Notes")
    assert steps and steps[0].name == "open_app"


@pytest.mark.asyncio
@pytest.mark.parametrize(("action", "value", "expected"), [
    ("open_app", "Notes", {"action": "open_app", "target": "Notes"}),
    ("open_url", "https://example.test/book", {"action": "open_url", "target": "https://example.test/book"}),
    ("type_text", "two words ", {"action": "type", "target": "two words "}),
    ("make_folder", "/tmp/example", {"action": "create_folder", "target": {"path": "/tmp/example"}}),
    ("set_wallpaper", "/tmp/picture.png",
     {"action": "system_control", "target": {"domain": "wallpaper", "value": "/tmp/picture.png"}}),
])
async def test_desktop_adapter_uses_the_registered_skill_inputs(monkeypatch, action, value, expected):
    import json
    from unittest.mock import AsyncMock

    from core.agency import desktop_planner

    execute = AsyncMock(return_value={"ok": True, "effect_verified": True})
    monkeypatch.setattr(desktop_planner, "get_runtime_service", lambda name, **kwargs:
                        type("Engine", (), {"execute": execute})() if name == "capability_engine" else None)

    result = await getattr(DesktopAdapter(), action)(value)
    skill, payload, context = execute.await_args.args
    assert skill == "computer_use"
    assert context == {"origin": "desktop_planner"}
    if isinstance(expected["target"], dict):
        payload["target"] = json.loads(payload["target"])
    assert payload == expected
    assert result.completed and result.assessment.conclusive_success


@pytest.mark.asyncio
@pytest.mark.parametrize(("reply", "outcome", "completed", "verified"), [
    ({"ok": False, "status": "blocked_by_policy", "input_dispatched": False},
     "blocked_by_governance", False, False),
    ({"ok": False, "manual_reconciliation_required": True, "transport_succeeded": True},
     "awaiting_reconciliation", False, False),
    ({"ok": False, "error": "connection ended after dispatch"},
     "awaiting_reconciliation", False, False),
    ({"ok": True, "effect_verified": False}, "", True, False),
    ({"ok": True, "effect_verified": True}, "", True, True),
])
async def test_navigation_receipt_controls_completion_and_retry(monkeypatch, reply, outcome, completed, verified):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from core.agency import desktop_planner
    from core.agency.goal_pursuit import GoalPursuitEngine
    from core.skills.fluid_executor import FluidExecutor

    execute = AsyncMock(return_value=reply)
    monkeypatch.setattr(desktop_planner, "get_runtime_service", lambda name, **kwargs:
                        SimpleNamespace(execute=execute) if name == "capability_engine" else None)
    plan = await DesktopPlanner().plan("open https://example.test/book")
    replan = AsyncMock(return_value=plan)
    executor = FluidExecutor(gateway=SimpleNamespace(approve=lambda name: True))
    pursued = await GoalPursuitEngine(executor=executor).pursue("open the exact book", plan, replan=replan)
    assert pursued.completed is completed
    assert pursued.verified is verified
    assert pursued.receipts[0].outcome == outcome
    execute.assert_awaited_once()
    replan.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("goal", [
    'I previously told you "open Notes".',
    "Could I open Notes myself?",
    "You can open Notes.",
    "Please do not open Notes.",
    "Open Notes when I arrive.",
    'Open Notes and type "two words".',
    'Could you tell me what happens if you type "hello"?',
    "I tried to create a folder called Drafts on the desktop.",
    "Should I set the wallpaper to an eagle?",
])
async def test_only_one_owned_desktop_instruction_can_form_a_step(goal):
    assert not is_desktop_goal(goal)
    assert await DesktopPlanner().plan(goal) == []
