"""What her records hold of an act a message speaks of reaches her turn before she answers.

LIVE 20 December 2026 a request for a game against Stockfish in En Croissant reached her as pasted words, which are not
taken up as the person's own. She answered that she could not play Stockfish, and then, asked again, offered the person
a move of a game nobody was playing. Her record held the games she had played there with her hands.
"""
from __future__ import annotations

from pathlib import Path

import pytest

import core.agency.intention_loop as intention_loop
from core.agency import her_acts_in_time
from core.agency.intention_loop import IntentionLoop
from core.brain.what_she_is_given import OF_THIS_TURN

ASKED = "Play a game of chess against Stockfish in En Croissant, as White."
DRAWN = {"ok": False, "input_dispatched": True, "error": "it was drawn (after 98 move(s))",
         "said": "Played a game: 98 move(s) of mine and 97 of theirs; it was drawn. I closed the application."}
APP = ("En Croissant", "/Applications/en-croissant.app", "org.encroissant.app")
PROGRAM = ("/opt/programs/org.encroissant.app/engines/stockfish/stockfish-macos-universal",
           "Stockfish 19 by the Stockfish developers (see AUTHORS file)")


def _record(tmp_path: Path, *steps: tuple[str, str, object]) -> IntentionLoop:
    loop = IntentionLoop(db_path=str(tmp_path / "intentions.db"))
    for asked, tool, result in steps:
        made = loop.intend(asked, drive="desktop_ui")
        loop.record_action(made, tool, {"objective": asked}, result, success=False, duration_ms=0.0)
    return loop


@pytest.fixture
def her_records(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> IntentionLoop:
    loop = _record(tmp_path, (ASKED, "computer_use", DRAWN), (ASKED, "computer_use", DRAWN),
                   ("Write a haiku to notes.txt on the Desktop.", "file_operation", {"ok": True}))
    monkeypatch.setattr(intention_loop, "_instance", loop)
    monkeypatch.setattr(her_acts_in_time, "_skills_now",
                        lambda: ({"computer_use", "file_operation"}, {"computer_use": "Directly control the computer."}))
    monkeypatch.setattr(her_acts_in_time, "_apps_named", lambda acts: [APP])
    monkeypatch.setattr(her_acts_in_time, "_programs_heard_from", lambda: [PROGRAM])
    return loop


def test_a_pasted_request_she_has_carried_out_is_read_with_what_she_did_and_why_it_is_not_taken_up(
    her_records: IntentionLoop,
) -> None:
    read = her_acts_in_time.reading(ASKED, typed="")
    assert read.startswith(her_acts_in_time.HEADER)
    assert f"“{ASKED}” I have carried this out 2 times" in read
    assert "with computer_use, which declares: “Directly control the computer.”" in read
    assert "What the last came to: Played a game: 98 move(s) of mine and 97 of theirs; it was drawn." in read
    assert "- En Croissant: an application on this Mac, at /Applications/en-croissant.app." in read
    assert "- Stockfish: a program that has run on this Mac" in read
    assert "kept in En Croissant's own folder" in read
    assert "- Now, at the screen: nothing I was asked to do is under way." in read
    assert "were pasted, not typed by the person" in read


def test_a_question_typed_about_an_act_on_record_is_read_with_it_and_nothing_said_of_pasting(
    her_records: IntentionLoop,
) -> None:
    said = "Have you ever played Stockfish?"
    read = her_acts_in_time.reading(said, typed=said, under_way=ASKED)
    assert f"“{ASKED}”" in read
    assert f"- Now, at the screen: {ASKED}." in read
    assert "pasted" not in read


@pytest.mark.parametrize("said", ["I had a rough day at work.", "Can you open Safari for me?", "Play some music."])
def test_a_message_that_speaks_of_nothing_she_has_carried_out_is_given_nothing(her_records: IntentionLoop, said: str) -> None:
    assert her_acts_in_time.reading(said, typed=said) == ""


def test_what_only_a_skill_she_no_longer_has_carried_out_is_not_on_record_as_hers_to_do(
    her_records: IntentionLoop, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(her_acts_in_time, "_skills_now", lambda: ({"file_operation"}, {}))
    assert her_acts_in_time.reading(ASKED, typed="") == ""


def test_the_reading_is_held_for_its_own_turn_and_is_among_what_her_turn_is_given(her_records: IntentionLoop) -> None:
    assert her_acts_in_time.held_for in OF_THIS_TURN
    her_acts_in_time.hold(ASKED, "the reading")
    assert her_acts_in_time.held_for(f"  {ASKED} ") == "the reading"
    assert her_acts_in_time.held_for("Something else entirely.") == ""
