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


# What her runtime says itself. Bryan, 20 December 2026, of a reading given to her model: "The system should report it
# because the system knows its own actions. Not because the llm decides to interpret what happened."

def _would_ask(*sentences: str) -> tuple[str, ...]:
    return sentences or (ASKED,)


def test_a_pasted_request_is_answered_by_her_runtime_with_what_it_did_not_begin_and_why(her_records: IntentionLoop) -> None:
    told = her_acts_in_time.report(ASKED, not_theirs=_would_ask())
    first, now, act, program = told.split("\n\n")
    assert first.startswith(f"I haven't begun “{ASKED}” None of this message was typed by you: it was pasted")
    assert now == "Nothing I was asked to do is under way at the screen now."
    assert act.startswith(f"“{ASKED}” I have carried this out twice, the last ")
    assert act.endswith(" ago, with computer_use. The last time: Played a game: 98 move(s) of mine and 97 of theirs; it "
                        "was drawn.")
    assert program.startswith("Stockfish is a program on this Mac; it runs from En Croissant's own folder")
    assert program.endswith("“Stockfish 19 by the Stockfish developers (see AUTHORS file)”.")


def test_pasted_words_that_ask_for_no_act_are_not_answered_by_her_runtime(her_records: IntentionLoop) -> None:
    assert her_acts_in_time.report(ASKED, not_theirs=()) == ""


@pytest.mark.parametrize(("said", "asks"), [
    (ASKED, (ASKED,)),
    ("Open Safari and look up the weather.", ("Open Safari and look up the weather.",)),
    ("Can you play the position in En Croissant against Stockfish?",
     ("Can you play the position in En Croissant against Stockfish?",)),
    # Some of it only talk: an article, a story, a remark with a request inside it.
    ("I played chess last night. Play a game against Stockfish.", ()),
    ("The museum opens at nine. Click here to subscribe.", ()),
    ("I had a rough day at work.", ()),
])
def test_pasted_words_are_read_for_the_acts_they_ask_by_grammar_alone(said: str, asks: tuple[str, ...]) -> None:
    from interface.routes.chat_what_is_asked import _what_words_not_theirs_ask

    assert _what_words_not_theirs_ask(said) == asks


def test_a_pasted_request_she_has_never_carried_out_is_still_said_not_begun(her_records: IntentionLoop) -> None:
    said = "Open Safari and look up the weather."
    told = her_acts_in_time.report(said, under_way=ASKED, not_theirs=_would_ask(said))
    assert told == (f"I haven't begun “{said}” None of this message was typed by you: it was pasted, and pasted words are "
                    "someone else's to ask, so I take nothing in them up. If the words are yours, send them as yours and "
                    f"I will take them up.\n\nAt the screen now I am in the middle of this: “{ASKED}”")


@pytest.mark.parametrize("said", ["Have you ever played Stockfish?", "Hi! Can you play chess?",
                                  "Did you play a game against Stockfish in En Croissant?"])
def test_a_question_put_to_her_about_an_act_on_record_is_answered_from_the_record(her_records: IntentionLoop, said: str) -> None:
    told = her_acts_in_time.report(said)
    assert told.startswith(f"“{ASKED}” I have carried this out twice")
    assert "haven't begun" not in told


def test_what_is_under_way_comes_first_where_something_is(her_records: IntentionLoop) -> None:
    told = her_acts_in_time.report("Can you play chess?", under_way=ASKED)
    assert told.startswith(f"At the screen now I am in the middle of this: “{ASKED}”\n\n“{ASKED}” I have carried")


@pytest.mark.parametrize("said", [
    "Have you ever played Stockfish? What is your favourite opening?",  # a question the record does not answer
    "Have you played Stockfish? Tell me about the last game.",  # an act asked beside it
    "Why did you lose to Stockfish?",  # an act of hers not on record
    "You played Stockfish.",  # not a question
    "Has Stockfish played you?",  # not put to her about an act of hers
    "Do you think I played Stockfish?",
])
def test_a_message_the_record_does_not_answer_whole_is_left_to_her_turn(her_records: IntentionLoop, said: str) -> None:
    assert her_acts_in_time.report(said) == ""


def test_what_pasted_words_would_ask_is_kept_where_no_door_acts_on_it() -> None:
    from core.runtime import what_this_turn_asks as asks

    with asks.in_request_reading():
        asks.not_read(ASKED)
        asks.hold_not_theirs(_would_ask())
        assert asks.this_turn() is None
        assert asks.was_not_read(ASKED)
        assert asks.not_theirs() == (ASKED,)
        asks.clear()
        assert asks.not_theirs() == ()
        asks.hold_not_theirs(_would_ask())
        asks.hold(asks.Asked(ASKED, "on_machine", "act"))
        assert asks.not_theirs() == ()


def test_her_runtimes_account_of_her_acts_is_typed_as_a_serialization_of_her_record() -> None:
    from interface.routes.chat import _verified_state_projection_authority
    from interface.routes.chat_turn_contract import _RUNTIME_GROUNDING_RESPONSE_PATHS

    assert _verified_state_projection_authority("verified_acts_on_record") == (
        "acts_on_record_serialization", "intention_record_and_screen_work")
    assert "verified_acts_on_record" in _RUNTIME_GROUNDING_RESPONSE_PATHS


@pytest.mark.parametrize(("said", "put_to_her"), [
    ("Have you played Stockfish before?", True), ("Can you play chess?", True), ("Are you able to play chess?", True),
    ("When did you last play Stockfish?", True), ("You can't play chess, can you?", True),
    ("Has Stockfish played you?", False), ("Do you think I played Stockfish?", False), ("You played Stockfish.", False),
    ("Did you see me play Stockfish?", False), (ASKED, False),
])
def test_a_question_put_to_her_about_an_act_of_hers_is_read_by_its_grammar(said: str, put_to_her: bool) -> None:
    from core.language.what_she_is_asked_to_do import asks_her_of_an_act

    assert asks_her_of_an_act(said) is put_to_her
