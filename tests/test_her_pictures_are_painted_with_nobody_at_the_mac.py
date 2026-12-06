"""A picture of a program she makes is painted with nobody at the Mac to confirm it (core/making/pictures.py ``by_her``).

LIVE 5 to 6 December 2026, 26 pictures were refused, "Requires user confirmation: Typed execution contract:
scope=read_write_artifacts, risk=high". A reading log, a plant keeper and a cycling log were made with none: what her painter
told her capability engine had lost what her permission model reads before any lease is asked for. Bryan, 30 November 2026:
"My yes should only be needed for a very select few things."
"""
from __future__ import annotations

import asyncio

from core.capabilities.permission_model import PermissionRiskModel
from core.making import pictures


def _what_her_painter_tells(monkeypatch) -> tuple[str, dict, dict]:
    told: list[tuple[str, dict, dict]] = []

    class _Engine:
        async def execute(self, skill, params, context=None):
            told.append((skill, dict(params), dict(context or {})))
            return {"ok": False, "error": "nothing is painted in a test"}

    monkeypatch.setattr("core.capability_engine.live_capability_engine", lambda: _Engine())
    asyncio.run(pictures.by_her("a fox, app icon", 256, 256, 7))
    return told[0]


def test_her_permission_model_lets_a_picture_be_painted_with_nobody_to_confirm_it(monkeypatch):
    skill, params, context = _what_her_painter_tells(monkeypatch)
    decided = PermissionRiskModel().check_permission(skill, str(params), {**context, "tool": skill, "authority_arguments": params},
                                                 effect_scope="read_write_artifacts", execution_risk="high")
    assert decided.approved, decided.reason


def test_a_call_that_says_nothing_of_it_is_still_asked_about(monkeypatch):
    """The permission model is as it was: a call of high risk that carries no word of a person's still waits for one."""
    skill, params, _context = _what_her_painter_tells(monkeypatch)
    decided = PermissionRiskModel().check_permission(skill, str(params), {"origin": "work_asked_for", "tool": skill, "authority_arguments": params},
                                                 effect_scope="read_write_artifacts", execution_risk="high")
    assert not decided.approved and "Requires user confirmation" in decided.reason, decided.reason
