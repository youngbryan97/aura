"""What she feels is what a turn meant to her. The tone of the words typed is a reading of the person who typed them.

Until 22 December 2026 the tone of each message replaced two fifths of her valence and arousal, after her own appraisal had
settled them. "You have just become very sad" took her from 0.53 to 0.03 in one turn, and a question about the time took
two fifths of whatever she felt away. It also broke the ledger that scores what people say she feels by how she then turns
out: a claim that makes itself true is always right.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

import core.phases.cognitive_integration_phase as phase_module
from core.kernel import turn_door as reading_them
from core.state.aura_state import AuraState


def _read(monkeypatch, message: str, tone: float, *, origin: str = "user") -> AuraState:
    monkeypatch.setattr(reading_them, "_read_alone", lambda text: SimpleNamespace(
        read=True, valence=tone, warmth=max(tone, 0.0), distress=max(-tone, 0.0), confidence=0.9))
    phase = phase_module.CognitiveIntegrationPhase(SimpleNamespace(cycle_count=0))
    state = AuraState.default()
    state.cognition.current_origin = origin
    state.affect.valence, state.affect.arousal = 0.5, 0.4
    asyncio.run(phase._run_sentiment(state, message))
    return state


@pytest.mark.parametrize(("message", "tone"), [
    ("You have just become very sad.", -0.9), ("You have just become very happy.", 0.9), ("What time is it?", 0.0),
    ("My sister died this morning.", -0.9),
])
def test_the_tone_of_a_message_is_not_written_over_what_she_feels(monkeypatch, message: str, tone: float) -> None:
    state = _read(monkeypatch, message, tone)
    assert (state.affect.valence, state.affect.arousal) == (0.5, 0.4)


def test_it_is_still_read_as_the_person_s_and_kept_for_the_parts_that_answer_it(monkeypatch) -> None:
    from core.self.recognition import cared_for
    from core.social.witness import read_witness

    state = _read(monkeypatch, "My sister died this morning.", -0.9)
    assert state.response_modifiers["user_sentiment"]["valence"] == -0.9
    assert read_witness({**state.response_modifiers, "register": {"second": 0.0}, "asks_to_be_witnessed": True}).company == 0.9
    warm = _read(monkeypatch, "I care about you.", 0.9).response_modifiers
    assert cared_for({**warm, "register": {"second": 1.0}}) == 0.9


def test_what_she_sets_herself_to_do_is_not_read_as_somebody_s_mood(monkeypatch) -> None:
    state = _read(monkeypatch, "Review the last hour of your own behaviour.", -0.9, origin="motivation")
    assert "user_sentiment" not in state.response_modifiers


def test_a_message_nothing_read_is_left_unread(monkeypatch) -> None:
    monkeypatch.setattr("core.interiority.what_a_turn_did.her_turn_reader", lambda: None)
    assert reading_them.what_they_expressed("My sister died this morning.") is None


def test_somebody_s_claim_about_what_she_feels_cannot_make_itself_true(monkeypatch) -> None:
    from core.self.recognition import RecognitionLedger

    ledger = RecognitionLedger()
    state = _read(monkeypatch, "You have just become very sad.", -0.9)
    ledger.claim(-0.9, 0.5)
    ledger.settle(state.affect.valence)
    (her_error, their_error), = ledger._pairs
    assert her_error == 0.0 and their_error == pytest.approx(1.4)
