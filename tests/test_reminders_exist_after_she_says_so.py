"""A reminder she says she set has to be there afterwards.

LIVE 2026-08-19: "remind me in 20 minutes to check the oven" was answered "I've
set a reminder for 20 minutes to check the oven." No tool ran and no reminder
existed. The person stops thinking about the oven, which is the whole cost of
the sentence.

Most of the parts were already here — an intention loop, a commitment engine, a
Scheduler holding one-shot timers in a list — and what was missing is what
makes a reminder a reminder: it survives a restart, and something reports it
when it comes due.

The failure branch is the one that matters. When the store cannot be written,
add_reminder returns None and the skill reports ok=False saying it is NOT set.
A receipt that lies is worse than no capability.
"""

from __future__ import annotations

import asyncio
import json

import pytest

from core.agency import reminders as module
from core.agency.reminders import (
    add_reminder,
    complete_reminder,
    due_reminders,
    pending_reminders,
    requested_reminder,
)
from core.skills.reminder import ReminderSkill


@pytest.fixture(autouse=True)
def store(tmp_path, monkeypatch):
    """A reminder file of this test's own, never the live one."""
    path = tmp_path / "reminders.json"
    monkeypatch.setattr(module, "reminders_path", lambda: path)
    return path


@pytest.mark.parametrize(
    ("message", "seconds", "text"),
    [
        ("remind me in 20 minutes to check the oven", 1200, "check the oven"),
        ("set a timer for 5 mins", 300, "set a timer"),
        ("remind me in an hour about the call", 3600, "the call"),
        ("nudge me in 30 seconds that the pasta is done", 30, "the pasta is done"),
        ("remind me after 45 minutes to stretch", 2700, "stretch"),
        ("set a timer for forty-five minutes", 2700, "set a timer"),
        ("set a timer for 30s", 30, "set a timer"),
        ("Give me a nudge in twenty minutes to take a break", 1200, "take a break"),
        ("Remind me in half an hour to check the oven.", 1800, "check the oven"),
    ],
)
def test_the_request_is_parsed_as_asked(message: str, seconds: int, text: str) -> None:
    asked = requested_reminder(message)

    assert asked is not None
    assert asked.delay_s == seconds
    assert asked.text == text


@pytest.mark.parametrize(
    "message",
    [
        "what is 2 + 2", "remind me to call mum", "how are you",
        "Do not remind me in 5 minutes to call mum.",
        "The words ‘remind me in 5 minutes to call mum’ are an example.",
        "Remind me in 5 minutes if the mail comes.",
        "Remind me in 5 minutes to call mum if I tell you again.",
        "Remind Taylor in 5 minutes to call mum.",
        "Remind me in 5 meters to call mum.",
        "Remind me in 5 minutes to call mum and start a second reminder.",
    ],
)
def test_a_request_without_a_time_is_not_invented(message: str) -> None:
    """Guessing a delay would be a different promise from the one made."""
    assert requested_reminder(message) is None


def test_a_stored_reminder_survives_a_fresh_read(store) -> None:
    stored = add_reminder("check the oven", 1200)

    assert stored is not None
    assert json.loads(store.read_text())["payload"][0]["text"] == "check the oven"
    assert [item.text for item in pending_reminders()] == ["check the oven"]


def test_a_reminder_becomes_due(store) -> None:
    add_reminder("already due", 0)

    assert [item.text for item in due_reminders()] == ["already due"]


def test_completing_one_removes_it_from_pending(store) -> None:
    stored = add_reminder("check the oven", 1200)

    assert complete_reminder(stored.id)
    assert pending_reminders() == []
    assert not complete_reminder(stored.id), "completing twice must not succeed"


def _run_bound_reminder(goal: dict, *, bound: dict | None = None) -> dict:
    from core.runtime.chat_delivery_journal import canonical_request_hash
    from core.runtime.turn_outcome import TurnOutcome, bind_turn

    turn = TurnOutcome("reminder-test", origin="desktop_ui")
    turn.record_receipt("operation_arguments_bound", {
        "capability": ReminderSkill.name, "operation": "remind",
        "argument_digest": canonical_request_hash(goal if bound is None else bound),
    })
    with bind_turn(turn):
        return asyncio.run(ReminderSkill().execute(goal, {}))


def test_the_skill_reports_the_stored_reminder(monkeypatch, store) -> None:
    monkeypatch.setattr("core.agency.reminders_delivered.ensure_reminders_are_delivered", lambda: None)
    result = _run_bound_reminder({"action": "remind", "delay": 1200.0, "message": "check the oven"})

    assert result["ok"] is True
    assert result["effect_verified"] is True
    assert result["reminder_id"] in result["effect_evidence"]
    assert pending_reminders()[0].id == result["reminder_id"]


def test_a_store_that_cannot_be_written_is_reported_as_not_set(monkeypatch) -> None:
    monkeypatch.setattr(module, "_save", lambda _reminders: False)
    result = _run_bound_reminder({"action": "remind", "delay": 1200.0, "message": "check the oven"})

    assert result["ok"] is False
    assert result["effect_verified"] is False
    assert "NOT set" in result["summary"]


def test_effect_requires_the_exact_native_arguments_even_when_an_objective_sounds_complete(store) -> None:
    generated = asyncio.run(ReminderSkill().execute({"objective": "Remind me in 20 minutes to check the oven."}, {}))
    assert generated["ok"] is False
    args = {"action": "remind", "delay": 1200.0, "message": "check the oven"}
    rejected = _run_bound_reminder(args, bound={**args, "message": "take a walk"})
    assert rejected["error"] == "reminder_inputs_unverified"
    assert pending_reminders() == []


def test_the_skill_is_discovered_without_being_wired() -> None:
    """A new capability has to arrive by existing, not by being listed."""
    from core.capability_engine import CapabilityEngine

    engine = CapabilityEngine()
    skills = getattr(engine, "skills", {}) or {}
    if not skills:
        pytest.skip("no capability registry in this process")

    assert "reminder" in skills
    assert engine._retrieved_tool_candidates(
        "remind me in 20 minutes to check the oven", 3
    )[0] == "reminder"


def test_legacy_reminders_are_kept_when_claimed(store):
    store.write_text(json.dumps([
        {"id": "existing", "text": "check the oven", "due_at": 0, "created_at": 0, "completed": False},
    ]))

    claimed = module.claim_due_reminder("existing")

    assert claimed is not None and claimed.delivery_attempt
    assert pending_reminders() == [claimed]
    assert module.claim_due_reminder("existing") is None


def test_unreadable_reminder_store_is_preserved(store):
    original = "[this could contain previously recorded reminders"
    store.write_text(original)
    assert add_reminder("buy milk", 0) is None
    assert store.read_text() == original
