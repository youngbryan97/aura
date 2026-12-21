"""A denial of an act is held to her record of what she has carried out, as well as to the registry.

LIVE 20 December 2026, asked in words she did not take up, she answered "I can't actually play a game against
Stockfish." The registry check found no skill named in the sentence: the skill that plays is computer_use, and the
request names none. Her record held games she had played against Stockfish in En Croissant, one drawn after 141 moves,
each recorded as failed because the game had not been won.
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

import core.agency.intention_loop as intention_loop
from core.agency.intention_loop import IntentionLoop
from core.conversation import capability_denial
from core.language.what_she_is_asked_to_do import act_named_in

ASKED = "Play a game of chess against Stockfish in En Croissant, as White."
DRAWN = {"ok": False, "input_dispatched": True, "error": "it was drawn (after 141 move(s))",
         "said": "Played a game: 141 move(s) of mine and 140 of theirs; it was drawn. I closed the application."}


@pytest.mark.parametrize(("clause", "named"), [
    ("I can't actually play a game against Stockfish.", True),
    ("I am unable to play chess against Stockfish.", True),
    ("I'm not able to play a game of chess.", True),
    ("I can't beat Stockfish.", False),
    ("I can't make validated moves in real time", False),
    ("I can't play music.", False),
    ("I can't do that.", False),
    ("I can't continue the current game.", False),
    ("If I can't play a game against Stockfish, say so.", False),
])
def test_an_act_is_named_in_a_request_only_where_its_verb_and_all_it_is_done_to_are(clause: str, named: bool) -> None:
    assert act_named_in(clause, ASKED) is named


def _loop(tmp_path: Path, *steps: tuple[str, str, object]) -> IntentionLoop:
    loop = IntentionLoop(db_path=str(tmp_path / "intentions.db"))
    for asked, tool, result in steps:
        made = loop.intend(asked, drive="desktop_ui")
        loop.record_action(made, tool, {"objective": asked}, result, success=False, duration_ms=0.0)
    return loop


def test_what_she_acted_on_is_carried_out_whatever_its_end_came_to(tmp_path: Path) -> None:
    loop = _loop(
        tmp_path,
        (ASKED, "computer_use", DRAWN),
        ("Open the spreadsheet on the desktop.", "computer_use", {"ok": False, "input_dispatched": False}),
        ("Write the report.", "file_operation", str({"ok": True, "path": "/tmp/report.md"})),
    )
    done = {item.asked: item for item in loop.carried_out()}
    assert set(done) == {ASKED, "Write the report."}, "a step whose input never left is not carried out"
    assert done[ASKED].tools == ("computer_use",)
    assert done[ASKED].said.startswith("Played a game: 141 move(s)")


def test_what_she_carried_out_is_read_again_once_something_new_is_written(tmp_path: Path) -> None:
    loop = _loop(tmp_path, (ASKED, "computer_use", DRAWN))
    assert len(loop.carried_out()) == 1
    made = loop.intend("Write the report.", drive="desktop_ui")
    loop.record_action(made, "file_operation", {}, {"ok": True}, success=True, duration_ms=0.0)
    assert len(loop.carried_out()) == 2


@pytest.fixture
def engine() -> SimpleNamespace:
    return SimpleNamespace(skills={name: SimpleNamespace(enabled=True) for name in ("computer_use", "desktop_task")},
                           iter_tool_catalog=lambda include_inactive=True: [])


def test_a_denial_of_what_she_has_done_is_contradicted_by_her_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, engine: SimpleNamespace,
) -> None:
    monkeypatch.setattr(intention_loop, "_instance", _loop(tmp_path, (ASKED, "computer_use", DRAWN)))
    reply = ("I appreciate the setup, but I have to be straight with you: I can't actually play a game against "
             "Stockfish. What I can do is walk through a game move by move.")
    denials = capability_denial.denied_registered_capabilities(reply, engine)
    assert len(denials) == 1
    assert denials[0].skills == ("computer_use",)
    assert denials[0].done == f"{ASKED} Played a game: 141 move(s) of mine and 140 of theirs; it was drawn."
    assert capability_denial.refuted_by_this_turn(denials, engine=engine) == denials


@pytest.mark.parametrize("reply", [
    "I can't beat Stockfish, though I have drawn it.",
    "I can't do that right now.",
    "I can't play music for you.",
])
def test_a_denial_her_record_does_not_contradict_stands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, engine: SimpleNamespace, reply: str,
) -> None:
    monkeypatch.setattr(intention_loop, "_instance", _loop(tmp_path, (ASKED, "computer_use", DRAWN)))
    assert capability_denial.denied_registered_capabilities(reply, engine) == ()


def test_what_was_done_by_a_skill_that_is_gone_now_does_not_contradict_a_denial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(intention_loop, "_instance", _loop(tmp_path, (ASKED, "computer_use", DRAWN)))
    without_it = SimpleNamespace(skills={"web_search": SimpleNamespace(enabled=True)},
                                 iter_tool_catalog=lambda include_inactive=True: [])
    assert capability_denial.denied_registered_capabilities(
        "I can't actually play a game against Stockfish.", without_it) == ()


def test_a_denial_the_registry_ties_by_one_word_is_held_to_her_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """LIVE 20 December 2026 the registry tied her denial to memory_ops by one word, too little to take it out, and the
    sentence was served."""
    monkeypatch.setattr(intention_loop, "_instance", _loop(tmp_path, (ASKED, "computer_use", DRAWN)))
    with_memory = SimpleNamespace(
        skills={name: SimpleNamespace(enabled=True) for name in ("computer_use", "memory_ops")},
        iter_tool_catalog=lambda include_inactive=True: [])
    monkeypatch.setattr(capability_denial, "_registry_mentions",
                        lambda _said, _engine: (SimpleNamespace(skill="memory_ops", matched=("have",)),))
    denials = capability_denial.denied_registered_capabilities(
        "I have to be straight with you: I can't actually play a game against Stockfish.", with_memory)
    assert [(denial.skills, bool(denial.done)) for denial in denials] == [(("computer_use",), True)]
    monkeypatch.setattr(intention_loop, "_instance", None)
    weak = capability_denial.denied_registered_capabilities(
        "I have to be straight with you: I can't actually play a game against Stockfish.", with_memory)
    assert [(denial.skills, denial.named_in_full) for denial in weak] == [(("memory_ops",), False)]


@pytest.mark.parametrize("surface", ["paired_device", "guest", "owner"])
def test_only_the_owner_can_read_local_action_history_during_claim_review(tmp_path, monkeypatch, engine, surface):
    from core.agency import her_acts_in_time
    from core.conversation.our_shared_past import SharedPastScope, bind_shared_past_scope

    record = _loop(tmp_path, (ASKED, "computer_use", DRAWN))
    accessed = []
    load = record.carried_out

    def read():
        accessed.append(True)
        return load()

    monkeypatch.setattr(record, "carried_out", read)
    monkeypatch.setattr(intention_loop, "_instance", record)
    with bind_shared_past_scope(SharedPastScope("conversation", "principal", surface)):
        acts = her_acts_in_time.acts_on_record("Have you played Stockfish?", record=record)
        denials = capability_denial.denied_registered_capabilities("I can't play a game against Stockfish.", engine)
    assert bool(acts) == bool(denials) == (surface == "owner")
    assert accessed == ([True, True] if surface == "owner" else [])
