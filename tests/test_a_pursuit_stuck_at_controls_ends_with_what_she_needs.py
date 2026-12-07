"""A pursuit that runs out of ways on at an application's controls ends with what she needs to be told, where she has it.

LIVE 7 December 2026 ten pursuits ended "no_move_available" after no move, at screens of controls where she had read
and tried steps, and the person was told nothing they could answer. The looks are stand-ins here, so the test is of
what the run ends with, not of the reading.
"""
from __future__ import annotations

import pytest
from screen_pursuit_support import patch_pursuit

from core.skills import screen_pursuit as sp
from core.skills import screen_pursuit_a_way_on as way_on
from core.skills import screen_pursuit_board_of_pieces as board_of_pieces

NEED = "How do I choose Export in tide charts? It is step 2 of 3 of how to export a chart, as docs.example.org gives it"


class _Store:
    def record(self, episode):
        return "ep"

    def resolve(self, episode_id, outcome):
        return None

    def query_consequences(self, action, params=None):
        return []

    def record_outcome(self, action, context, outcome, success):
        return None


def _stuck_at_controls(monkeypatch, need: str) -> None:
    async def read(app_name="", over=None):
        return {"ok": True, "text": "File\nView\nHelp", "bounds": [], "scoped_to": "TideCharts",
                "in_front_then": "TideCharts", "her_window_showing": True,
                "layout": [{"text": label, "center_x": 0.1 * (i + 1), "center_y": 0.05}
                           for i, label in enumerate(("File", "View", "Help"))]}

    async def yes(*_a, **_k):
        return True

    async def in_front(*_a, **_k):
        return "TideCharts"

    async def identity():
        return {"url": "", "title": "", "error": ""}

    async def no_board(target_app, ends_at, keep, seen=None, finishes_at=0.0):
        return None

    async def nothing_leads_on(target_app, goal, keep, *, nothing_answered, seen=None):
        keep["surface_is_controls"], keep["way_on_found_nothing"] = True, True
        if need:
            keep["needs_to_be_told"] = need
        return False

    from core.security import screen_capture_policy as policy

    async def may_look(*_a, **_k):
        return policy.ScreenCaptureAdmission(allowed=True)

    monkeypatch.setattr(policy, "evaluate_screen_capture_admission_async", may_look)
    monkeypatch.setattr(policy, "evaluate_window_capture_admission_async", may_look)
    monkeypatch.setattr(board_of_pieces, "played_a_board_of_pieces", no_board)
    monkeypatch.setattr(way_on, "took_a_way_on", nothing_leads_on)
    patch_pursuit(monkeypatch, "read_screen", read)
    patch_pursuit(monkeypatch, "press", yes)
    patch_pursuit(monkeypatch, "_ensure_frontmost", yes)
    patch_pursuit(monkeypatch, "current_page_identity", identity)
    patch_pursuit(monkeypatch, "_frontmost", in_front)
    patch_pursuit(monkeypatch, "_bring_the_thing_back_to_the_front", yes, raising=False)
    patch_pursuit(monkeypatch, "_how_long_to_wait", lambda: 0.05, raising=False)


async def _run() -> dict:
    async def think(objective, evidence):
        return ""

    return await sp.pursue_on_screen(goal="export the chart in TideCharts", target_app="TideCharts",
                                     success_when="never happens", think=think, max_cycles=8, max_seconds=20.0,
                                     narrate=False, lived=False, spine=_Store(), graph=_Store())


@pytest.mark.asyncio
async def test_stuck_at_controls_with_something_to_ask_the_run_ends_with_it(monkeypatch):
    _stuck_at_controls(monkeypatch, NEED)
    result = await _run()
    assert not result.get("completed")
    assert result["outcome"] == "needs_person"
    assert result["needs_person"] == NEED


@pytest.mark.asyncio
async def test_stuck_at_controls_with_nothing_to_ask_the_run_ends_as_it_did(monkeypatch):
    _stuck_at_controls(monkeypatch, "")
    result = await _run()
    assert result["outcome"] != "needs_person"
    assert not result.get("needs_person")
