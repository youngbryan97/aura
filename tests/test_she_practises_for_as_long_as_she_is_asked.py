"""Asked to practise at a board she keeps for a length of time, she practises there until it ends, before anything she
would choose; after it, practice is her choice again.

Bryan, 15 December 2026: "if we ask aura to practice for whatever duration, she should be able to do it. we dont have
to totally cut off that ability. just meant we should avoid permanent practice loops". Her practice had become one of
the things she chooses on her own time, and nothing carried a request for it. Every request here is invented.
"""
from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace

import pytest

import core.agency.practising_between_games as practice
from core.agency.what_she_does_next import Option, WhatSheDoesNext
from core.runtime import app_target_resolution as apps
from core.skills.practising_at_a_board import PractisingAtABoardSkill
from core.skills.sovereign_terminal import SovereignTerminalSkill

_BOARD = "quiet-squares-board-of-pieces"
_OTHER = "loud-squares-board-of-pieces"


@pytest.fixture
def kept(monkeypatch, tmp_path):
    monkeypatch.setattr(practice, "_asked_path", lambda: tmp_path / "asked_practice.json")
    monkeypatch.setattr(apps, "installed_app_inventory", lambda **_: (
        apps.InstalledApp("quiet-squares", "/mock/quiet-squares.app"), apps.InstalledApp("Safari", "/mock/Safari.app"),
    ))
    monkeypatch.setattr(practice, "the_boards_she_keeps", lambda: [(_BOARD, (2, 2)), (_OTHER, (1, 1))])
    monkeypatch.setattr(practice, "_why_not_now", lambda: "")
    monkeypatch.setattr(practice, "_where_it_pays", lambda name: SimpleNamespace(paying=lambda: 0.0, since_a_game=0.0))


def _catalog() -> dict:
    def registered(skill, scope):
        form = skill.input_model
        return SimpleNamespace(name=skill.name, enabled=True, effect_scope=scope, skill_class=skill, input_model=form,
                               schema_def=form.model_json_schema())

    return {PractisingAtABoardSkill.name: registered(PractisingAtABoardSkill, "read_write_artifacts"),
            SovereignTerminalSkill.name: registered(SovereignTerminalSkill, "privileged_mutation")}


def _read(said: str) -> list:
    from core.cognition.operation_requests import read_operations

    return read_operations(said, _catalog())


def test_the_board_and_how_long_are_read_from_what_was_asked(kept) -> None:
    for said, seconds in (("Practise Quiet Squares for two hours", 7200.0),
                          ("Please practise in Quiet Squares for 90 min", 5400.0),
                          ("Practice at Quiet Squares for 45 minutes", 2700.0),
                          ("Practise in Quiet Squares for an hour", 3600.0),
                          ("Practise 'Quiet Squares' for 30 minutes", 1800.0),
                          ("Practise Quiet Squares", None)):
        (reading,) = _read(said)
        assert reading.name == PractisingAtABoardSkill.name, said
        assert reading.arguments == {"action": "practise", "board": _BOARD, "for_s": seconds}, said


def test_what_does_not_ask_for_it_or_says_more_than_it_reads_binds_nothing(kept) -> None:
    for said in ("Don't practise in Quiet Squares for two hours", "Did you practise in Quiet Squares for an hour?",
                 "Practise in Quiet Squares with Safari for two hours",
                 "Practise in Quiet Squares for two hours and quit Safari",
                 "Practise in Quiet Squares for an hour and a half"):
        assert not any(reading.arguments is not None for reading in _read(said)), said
    # A board she does not keep is not one she can be held to, and one not named is asked for.
    (unknown,) = _read("Practise in Safari for two hours")
    assert unknown.arguments is None and "could not be verified" in unknown.gap
    (unnamed,) = _read("Practise for two hours")
    assert unnamed.arguments is None and unnamed.gap


def test_the_operations_that_read_a_named_resource_before_still_read_it_alone(kept) -> None:
    (closing,) = _read("Quit Safari")
    assert closing.arguments["action"] == "close_app" and closing.arguments["target"] == "Safari"
    assert not any(reading.arguments is not None for reading in _read("Quit Safari for two hours"))


def test_an_asked_stretch_stands_until_its_end_and_no_longer(kept) -> None:
    now = time.time()
    stretch = practice.asked_to_practise(_BOARD, 600.0, now=now)
    assert stretch is not None and stretch.until == now + 600.0
    assert practice.the_asked_stretch(now=now + 599.0) == stretch
    assert practice.the_asked_stretch(now=now + 600.0) is None
    assert practice.asked_to_practise("a-board-she-never-kept-board-of-pieces", 600.0) is None
    assert practice.asked_to_practise(_BOARD, 0.0) is None and practice.asked_to_practise(_BOARD, float("inf")) is None


def test_while_it_stands_practice_there_is_owed_and_comes_before_her_choices(kept) -> None:
    assert not any(option.owed for option in practice.practice_she_could_do()), "nobody has asked yet"
    practice.asked_to_practise(_BOARD, 600.0)
    offered = {option.id: option for option in practice.practice_she_could_do()}
    assert offered[f"practise:{_BOARD}"].owed and not offered[f"practise:{_OTHER}"].owed
    rather = Option("find_out:something", "find_out", "look something up she wants to know", known={"wanted": 1.0},
                    does=lambda: asyncio.sleep(0))
    chosen = WhatSheDoesNext().choose([rather, *offered.values()])
    assert chosen is not None and chosen[0].id == f"practise:{_BOARD}"


def test_after_it_ends_practice_is_her_choice_again(kept, monkeypatch) -> None:
    practice.asked_to_practise(_BOARD, 600.0, now=time.time() - 601.0)
    assert not any(option.owed for option in practice.practice_she_could_do())


def test_a_turn_taken_in_the_stretch_ends_with_it(kept, monkeypatch) -> None:
    from core.agency.what_she_could_do import GOING_ON_S

    practice.asked_to_practise(_BOARD, 0.2)
    rounds: list[str] = []

    async def a_round(board):
        rounds.append(board[0])
        await asyncio.sleep(0.05)
        return {"kept": True}

    monkeypatch.setattr(practice, "_practise", a_round)
    monkeypatch.setattr(practice, "_where_it_pays", lambda name: SimpleNamespace(since_a_game=0.0, waiting={}))
    began = time.monotonic()
    asyncio.run(practice.a_turn_of_practice(_BOARD))
    assert rounds and time.monotonic() - began < min(GOING_ON_S, 5.0), "the turn ended with the stretch"


def test_the_stretch_is_kept_only_for_arguments_the_request_bound(kept, monkeypatch) -> None:
    from core.runtime import turn_outcome
    from core.runtime.chat_delivery_journal import canonical_request_hash

    supplied = {"action": "practise", "board": "Quiet Squares", "for_s": 1800.0}
    monkeypatch.setattr(turn_outcome, "current_turn", lambda: SimpleNamespace(receipts=lambda: []))
    refused = asyncio.run(PractisingAtABoardSkill().execute(supplied, {}))
    assert not refused["ok"] and practice.the_asked_stretch() is None
    bound = {"kind": "operation_arguments_bound", "payload": {
        "capability": PractisingAtABoardSkill.name, "operation": "practise",
        "argument_digest": canonical_request_hash(supplied)}}
    monkeypatch.setattr(turn_outcome, "current_turn", lambda: SimpleNamespace(receipts=lambda: [bound]))
    done = asyncio.run(PractisingAtABoardSkill().execute(supplied, {}))
    assert done["ok"] and done["effect_verified"] and done["board"] == _BOARD
    stretch = practice.the_asked_stretch()
    assert stretch is not None and stretch.board == _BOARD and abs(stretch.until - time.time() - 1800.0) < 60.0


def test_asking_for_practice_is_rated_as_asking_for_a_reminder_is() -> None:
    from core.executive.execution_policy import classify_execution_risk

    assert classify_execution_risk("practise_at_a_board", {}, effect_scope="read_write_artifacts") == "low"
