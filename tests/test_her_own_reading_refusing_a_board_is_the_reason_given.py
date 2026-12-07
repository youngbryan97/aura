"""Where her own reading refused the board in front of her, that is the reason the run gives, and not the screen.

LIVE 5 December 2026, 01:50 local: her kept looks of En Croissant's pieces had been cut, the board's start read under
other names than the game she knows begins with, and she would not play it as that game. The run's account carried only
"nothing on screen offered a move", and her reply said En Croissant was not presenting an interactive board, with the
board in front of her.
"""
from __future__ import annotations

import json

import pytest

import core.skills.screen_pursuit as pursuit
from core.skills.computer_use import ComputerUseSkill
from core.skills.screen_pursuit_steps import _pursue_on_screen_part_5

REFUSED = "she saw a board of two sides at their start, but read its pieces under other names"


def _part_5(pending: dict, completed: bool) -> dict:
    result = {"completed": completed}
    _pursue_on_screen_part_5({"worth": None, "seen": 0}, None, [], False, pending,
                             {"changes": [], "held": None}, result, {"name": "already trying one"})
    return result


def test_the_run_carries_her_reading_refusing_what_she_saw() -> None:
    assert _part_5({"her_reading_refused": REFUSED}, completed=False)["her_reading_refused"] == REFUSED
    assert "her_reading_refused" not in _part_5({"her_reading_refused": REFUSED}, completed=True)
    assert "her_reading_refused" not in _part_5({}, completed=False)


@pytest.mark.asyncio
async def test_the_reason_she_is_given_is_her_reading_and_not_an_empty_screen(monkeypatch) -> None:
    async def pursued(**_kwargs):
        return {"completed": False, "outcome": "no_move_available", "moves": [], "attempts": [],
                "her_reading_refused": REFUSED}

    monkeypatch.setattr(pursuit, "pursue_on_screen", pursued)
    report = await ComputerUseSkill()._pursue_on_screen(json.dumps({"goal": "play a game", "success_when": "x"}))
    assert REFUSED in report["error"], report
    assert "nothing on screen offered a move" not in report["error"]


@pytest.mark.asyncio
async def test_a_coordinate_click_survives_an_unconfirmed_board_move(monkeypatch) -> None:
    from core.conversation.failure_context import bind_failure_ledger

    board_input = {"observed_board": True, "coordinate_source": "window_pixels", "input": "window_coordinate_click",
                   "attempts": 2, "posted": 1, "outcome": "not taking moves"}
    result = _part_5({"board_input": board_input}, completed=False)

    async def pursued(**_kwargs):
        return {**result, "outcome": "no_move_available", "moves": []}

    monkeypatch.setattr(pursuit, "pursue_on_screen", pursued)
    with bind_failure_ledger() as ledger:
        report = await ComputerUseSkill()._pursue_on_screen(json.dumps({"goal": "play a game"}))
        assert ledger.records[0].capability == "computer_use.pursue_on_screen"
        assert "posted 1" in ledger.records[0].detail
    assert report["board_input"] == board_input
    assert report["input_dispatched"] is True and report["retryable"] is False
    assert report["ok"] is False
    assert "1 posted" in report["said"]
    assert "nothing on screen offered a move" not in report["error"]
