"""What somebody asks done on the desktop is work somebody asked for while it runs, and a game of her own practice gives
way to it (interface/routes/chat_desktop_objective.py, core/skills/screen_pursuit.py).

LIVE 29 November 2026 a game asked for in En Croissant began while a practice game of hers was under way there, and both
pressed its window: only her workbench marked its work as asked for, and practice looked for that only before it began.
"""
from __future__ import annotations

import pytest

pytestmark = pytest.mark.unit


@pytest.mark.asyncio
async def test_a_desktop_request_is_work_somebody_asked_for_while_it_runs(monkeypatch):
    from core.runtime.work_somebody_asked_for import under_way
    from interface.routes import chat as chat_routes

    seen = []

    class _Engine:
        async def execute(self, skill_name, params, context=None):
            seen.append(under_way())
            return {"ok": False, "status": "failed", "error": "nothing here", "steps_requested": 1,
                    "steps_completed": 0}

    monkeypatch.setattr(chat_routes.ServiceContainer, "get", staticmethod(
        lambda name, default=None: _Engine() if name == "capability_engine" else default))
    assert not under_way()
    await chat_routes._execute_desktop_objective_from_chat("Open the calculator and add two and two.",
                                                           cognitive_reply="")
    assert seen == [True]
    assert not under_way()


def test_a_game_of_her_practice_gives_way_while_somebody_s_work_is_under_way() -> None:
    import core.runtime.work_somebody_asked_for as asked_for
    import core.skills.screen_pursuit as pursuit
    from core.skills.screen_pursuit_a_setting import FOR_HER_PRACTICE

    assert pursuit.her_practice_gives_way() is None
    asked_for.begun("someone's game")
    try:
        # Somebody's own pursuit does not give way to itself.
        assert pursuit.her_practice_gives_way() is None
        marked = FOR_HER_PRACTICE.set(True)
        try:
            assert pursuit.her_practice_gives_way()["ended"] == "somebody asked her for something"
        finally:
            FOR_HER_PRACTICE.reset(marked)
    finally:
        asked_for.ended("someone's game")
    marked = FOR_HER_PRACTICE.set(True)
    try:
        assert pursuit.her_practice_gives_way() is None
    finally:
        FOR_HER_PRACTICE.reset(marked)
