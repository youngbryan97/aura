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
from core.state.aura_state import AuraState


def _read(message: str, tone: float) -> AuraState:
    class Tracker:
        async def analyze(self, text, role="user"):
            assert role == "user"
            return SimpleNamespace(valence=tone, arousal=0.9, dominance=0.5, urgency=0.1, warmth=max(tone, 0.0), frustration=0.0)

        def get_mood_narrative(self):
            return "The user is much as they were."

    phase = phase_module.CognitiveIntegrationPhase(SimpleNamespace(cycle_count=0))
    phase._sentiment_tracker = Tracker()
    state = AuraState.default()
    state.affect.valence, state.affect.arousal = 0.5, 0.4
    asyncio.run(phase._run_sentiment(state, message))
    return state


@pytest.mark.parametrize(("message", "tone"), [
    ("You have just become very sad.", -0.9), ("You have just become very happy.", 0.9), ("What time is it?", 0.0),
    ("My sister died this morning.", -0.9),
])
def test_the_tone_of_a_message_is_not_written_over_what_she_feels(message: str, tone: float) -> None:
    state = _read(message, tone)
    assert (state.affect.valence, state.affect.arousal) == (0.5, 0.4)


def test_it_is_still_read_as_the_person_s_and_kept_for_the_parts_that_answer_it() -> None:
    from core.self.recognition import cared_for
    from core.social.witness import read_witness

    state = _read("My sister died this morning.", -0.9)
    assert state.response_modifiers["user_sentiment"]["valence"] == -0.9
    assert state.response_modifiers["mood_narrative"]
    assert read_witness({**state.response_modifiers, "register": {"second": 0.0}, "asks_to_be_witnessed": True}).company == 0.9
    assert cared_for({**_read("I care about you.", 0.9).response_modifiers, "register": {"second": 1.0}}) == 0.9


def test_somebody_s_claim_about_what_she_feels_cannot_make_itself_true() -> None:
    from core.self.recognition import RecognitionLedger

    ledger = RecognitionLedger()
    ledger.claim(-0.9, 0.5)
    ledger.settle(_read("You have just become very sad.", -0.9).affect.valence)
    (her_error, their_error), = ledger._pairs
    assert her_error == 0.0 and their_error == pytest.approx(1.4)
