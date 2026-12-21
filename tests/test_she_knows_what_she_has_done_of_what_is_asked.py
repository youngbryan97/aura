"""What her runtime did and did not do of what a message asks or asks about is said by her runtime, from her record.

LIVE 20 December 2026 a request for a game against Stockfish in En Croissant reached her as pasted words, which are not
taken up as the person's own. She answered that she could not play Stockfish, and then, given her record as a reading,
that she would open En Croissant, and how a game nobody began went. Her record held the games she had played there with
her hands.
"""
from __future__ import annotations

from pathlib import Path

import pytest

import core.agency.intention_loop as intention_loop
from core.agency import her_acts_in_time
from core.agency.intention_loop import IntentionLoop

ASKED = "Play a game of chess against Stockfish in En Croissant, as White."
WROTE = "Write a haiku to notes.txt on the Desktop."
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
                   (WROTE, "file_operation", {"ok": True, "said": "Wrote a haiku of 3 lines to notes.txt."}),
                   ("Write my name in names.txt.", "file_operation", {"ok": True, "said": "Wrote Sam to names.txt."}))
    monkeypatch.setattr(intention_loop, "_instance", loop)
    monkeypatch.setattr(her_acts_in_time, "_skills_now", lambda: {"computer_use", "file_operation"})
    monkeypatch.setattr(her_acts_in_time, "_apps_named", lambda acts: [APP])
    monkeypatch.setattr(her_acts_in_time, "_programs_heard_from", lambda: [PROGRAM])
    return loop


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
                    f"I will take them up.\n\nAt the screen now I am in the middle of this: {ASKED}")


@pytest.mark.parametrize("said", ["Have you ever played Stockfish?", "Hi! Can you play chess?",
                                  "Did you play a game against Stockfish in En Croissant?"])
def test_a_question_put_to_her_about_an_act_on_record_is_answered_from_the_record(her_records: IntentionLoop, said: str) -> None:
    told = her_acts_in_time.report(said)
    assert told.startswith(f"“{ASKED}” I have carried this out twice")
    assert "haven't begun" not in told


def test_what_is_under_way_comes_first_where_something_is(her_records: IntentionLoop) -> None:
    told = her_acts_in_time.report("Can you play chess?", under_way=ASKED)
    assert told.startswith(f"At the screen now I am in the middle of this: {ASKED}\n\n“{ASKED}” I have carried")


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


@pytest.mark.parametrize("said", ["How did your last game against Stockfish go?", "Was your last game a draw?"])
def test_an_act_named_by_a_noun_she_possesses_is_answered_where_her_record_names_it_too(
    her_records: IntentionLoop, said: str,
) -> None:
    told = her_acts_in_time.report(said)
    assert told.startswith(f"“{ASKED}” The last time I carried this out, beginning on ")
    assert ": Played a game: 98 move(s) of mine and 97 of theirs; it was drawn." in told


@pytest.mark.parametrize("said", [
    "What is your name?",  # asked in the words of an act, and not named by what the act came to
    "What's your favourite opening?",
    "Did your mom call?",
])
def test_a_noun_she_possesses_that_no_act_of_hers_came_to_is_left_to_her_turn(her_records: IntentionLoop, said: str) -> None:
    assert her_acts_in_time.report(said) == ""


@pytest.mark.parametrize("said", ["Have you written a haiku to notes.txt?", "Where did your haiku go?"])
def test_an_act_of_any_kind_on_record_is_answered_the_same_way(her_records: IntentionLoop, said: str) -> None:
    told = her_acts_in_time.report(said)
    assert told.startswith(f"“{WROTE}” I have carried this out once")
    assert told.endswith("with file_operation. The last time: Wrote a haiku of 3 lines to notes.txt.")


def test_any_program_a_kept_conversation_holds_is_heard_from(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import json

    from core.agency import programs_heard_from as heard

    kept = tmp_path / "kept.jsonl"
    lines = [{"session": "1", "said": "began", "line": "/opt/tools/transcoder"},
             {"session": "1", "said": "to", "line": "--version"},
             {"session": "1", "said": "by", "line": "transcoder 7.1, built for this machine"},
             {"session": "1", "said": "by", "line": "ready"},
             {"session": "2", "said": "began", "line": "/opt/tools/indexer"},
             {"session": "2", "said": "by", "line": "indexer 2"}]
    kept.write_text("\n" + "\n".join(json.dumps(line) for line in lines) + "\n", encoding="utf-8")
    monkeypatch.setattr(heard, "where_kept", lambda: [kept, tmp_path / "never_written.jsonl"])
    assert heard.programs_heard_from() == [("/opt/tools/transcoder", "transcoder 7.1, built for this machine"),
                                           ("/opt/tools/indexer", "indexer 2")]


def test_her_model_is_given_no_reading_of_her_acts() -> None:
    from core.brain.what_she_is_given import OF_THIS_TURN

    assert not any(getattr(reading, "__module__", "") == her_acts_in_time.__name__ for reading in OF_THIS_TURN)


# What each kind of question asks for is answered by what her record holds of that kind, and by nothing else.
POEM = "Write a haiku about snow to haiku.txt."
POEM_SAID = ("Wrote a haiku of 3 lines to haiku.txt. The lines, in order: 1. Snow on the cedar 2. a crow shakes it loose "
             "3. the hush comes back. I saved the file.")
BEGAN, ENDED = 1_797_000_000.0, 1_797_000_000.0 + 1_000.0


@pytest.fixture
def a_poem_on_record(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> IntentionLoop:
    import json

    loop = _record(tmp_path, (POEM, "file_operation", {"ok": True, "said": POEM_SAID}))
    with loop._lock:
        actions = json.loads(loop._conn.execute("SELECT actions_json FROM intentions").fetchone()[0])
        for action in actions:
            action["executed_at"] = ENDED
        loop._conn.execute("UPDATE intentions SET intended_at = ?, actions_json = ?", (BEGAN, json.dumps(actions)))
        loop._conn.commit()
        loop._carried_out = None
    monkeypatch.setattr(intention_loop, "_instance", loop)
    monkeypatch.setattr(her_acts_in_time, "_skills_now", lambda: {"file_operation"})
    monkeypatch.setattr(her_acts_in_time, "_apps_named", lambda acts: [])
    monkeypatch.setattr(her_acts_in_time, "_programs_heard_from", lambda: [])
    return loop


@pytest.mark.parametrize(("said", "told"), [
    ("What was the second line of your haiku?", f"“{POEM}” The last time: The lines, in order: 2. a crow shakes it loose"),
    ("What was the last line of your haiku?", f"“{POEM}” The last time: The lines, in order: 3. the hush comes back"),
    ("How many lines did your haiku have?", f"“{POEM}” The last time: Wrote a haiku of 3 lines to haiku.txt."),
    ("How many times have you written a haiku about snow?", f"“{POEM}” I have carried this out once."),
    ("How long did your haiku about snow take you?",
     f"“{POEM}” The last time I carried this out, I began it on {her_acts_in_time._clock(BEGAN)}, and its last step was "
     f"recorded on {her_acts_in_time._clock(ENDED)}, 16 min later."),
])
def test_what_a_question_asks_for_is_answered_from_what_her_record_holds_of_it(
    a_poem_on_record: IntentionLoop, said: str, told: str,
) -> None:
    assert her_acts_in_time.report(said) == told


def test_an_item_ordinal_is_separate_from_the_ordinal_of_its_recorded_occasion(monkeypatch):
    from types import SimpleNamespace

    first = (
        "Wrote a haiku of 3 lines to haiku.txt. "
        "The lines, in order: 1. Moss grips the old stone 2. Morning creeps across the pond 3. The first light stays."
    )
    latest = "Wrote a haiku of 5 lines to haiku.txt."
    act = SimpleNamespace(
        asked=POEM, tools=("file_operation",), times=2, said=latest, last_at=BEGAN + 10_000,
        occasions=(
            SimpleNamespace(began_at=BEGAN + 10_000, ended_at=ENDED + 10_000, said=latest),
            SimpleNamespace(began_at=BEGAN, ended_at=ENDED, said=first),
        ),
    )
    record = SimpleNamespace(carried_out=lambda: (act,))
    monkeypatch.setattr(her_acts_in_time, "_what_it_names", lambda _: [])
    monkeypatch.setattr(her_acts_in_time, "_skills_now", lambda: {"file_operation"})
    assert her_acts_in_time.report("What was the second line of your first haiku?", record=record) == (
        f"“{POEM}” The first time: The lines, in order: 2. Morning creeps across the pond"
    )
    assert her_acts_in_time.report("How many lines did your first haiku have?", record=record) == (
        f"“{POEM}” The first time: Wrote a haiku of 3 lines to haiku.txt."
    )
    missing = her_acts_in_time.report("What was the second line of your last haiku?", record=record)
    assert "does not hold what this asks" in missing and "5 lines" in missing
    assert "Morning creeps" not in missing


def test_when_is_answered_by_when_she_began(a_poem_on_record: IntentionLoop) -> None:
    told = her_acts_in_time.report("When did you write your haiku about snow?", now=BEGAN + 7_200.0)
    assert told == f"“{POEM}” I last carried this out 2.0 h ago, beginning on {her_acts_in_time._clock(BEGAN)}."


@pytest.mark.parametrize("said", ["Why did you write your haiku about snow?", "How good was your haiku?"])
def test_what_her_record_does_not_hold_is_said_not_to_be_held(a_poem_on_record: IntentionLoop, said: str) -> None:
    assert her_acts_in_time.report(said) == (
        f"My record of “{POEM}” does not hold what this asks. Of the last time, beginning on "
        f"{her_acts_in_time._clock(BEGAN)}, it holds: Wrote a haiku of 3 lines to haiku.txt.")


@pytest.mark.parametrize("said", ["How did you feel about your haiku?", "Did you enjoy your haiku?",
                                  "What do you think of your haiku?"])
def test_a_question_about_something_else_of_hers_is_left_to_her_turn(a_poem_on_record: IntentionLoop, said: str) -> None:
    assert her_acts_in_time.report(said) == ""


@pytest.mark.parametrize(("said", "left"), [
    ("Which opening did you play against them?", "What did you play against them?"),
    ("How many times have you played them?", "have you played them?"),
    ("When did you play them?", "When did you play them?"),
])
def test_what_a_question_asks_for_is_left_out_of_the_act_it_asks_of(said: str, left: str) -> None:
    from core.language.what_a_question_asks import leaving_out_what_it_asks

    assert leaving_out_what_it_asks(said) == left


@pytest.mark.parametrize(("said", "kind", "measures"), [
    ("How long did it take?", "degree", "duration.n.03"),
    ("How many did you make?", "degree", "numerousness.n.01"),
    ("How often do you write?", "degree", "frequency.n.01"),
    ("When did you write it?", "when", None),
    ("Why did you write it?", "why", None),
    ("Did you write it?", "whether", None),
])
def test_what_a_question_asks_for_is_read_from_its_grammar(said: str, kind: str, measures: str | None) -> None:
    from core.language.what_a_question_asks import what_a_question_asks

    asked = what_a_question_asks(said)
    assert asked is not None and asked.kind == kind
    assert measures is None or measures in asked.measures
