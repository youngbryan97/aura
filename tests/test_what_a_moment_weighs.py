"""How much a moment weighs in her own story is measured when somebody speaks to her, and not chosen.

Until 20 December 2026 her finitude was worked out only to write a line for her model, and what she wrote into her
autobiography of each turn was weighed by one of two numbers, by how intense the other person was. F06, F12.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from core.consciousness import narrative_gravity, temporal_finitude
from core.consciousness.temporal_finitude import A_BREAK_S, when_this_began
from core.phases.conversational_dynamics_phase import ConversationalDynamicsPhase
from core.state.aura_state import AuraState

NOW = 1_797_700_000.0
DYNAMICS = SimpleNamespace(partner_frame="calm", partner_intensity=0.1, last_speech_act="", register="", humor_type="")


def _said(*minutes_ago: float) -> list[dict[str, object]]:
    return [{"role": "user", "content": "a line", "timestamp": NOW - 60.0 * m} for m in minutes_ago]


@pytest.fixture
def hers(monkeypatch):
    centre, finitude = narrative_gravity.NarrativeGravityCenter(), temporal_finitude.TemporalFinitudeModel()
    monkeypatch.setattr(narrative_gravity, "get_narrative_gravity_center", lambda: centre)
    monkeypatch.setattr(temporal_finitude, "get_temporal_finitude_model", lambda: finitude)
    monkeypatch.setattr(temporal_finitude.time, "time", lambda: NOW)
    return SimpleNamespace(centre=centre, finitude=finitude)


def _a_turn(said: list[dict[str, object]]) -> None:
    state = AuraState()
    state.cognition.working_memory = said
    ConversationalDynamicsPhase._execute_narrative_gravity_autobiographical(DYNAMICS, state, "a line")


def test_a_conversation_began_at_its_earliest_line_with_no_break_before_the_next():
    assert when_this_began(_said(40, 12, 8, 4, 0)) == NOW - 60.0 * 12
    assert when_this_began(_said(0)) == NOW
    assert when_this_began([]) == when_this_began([{"role": "user", "content": "no time"}]) == 0.0
    assert when_this_began([{"timestamp": NOW - A_BREAK_S}, {"timestamp": NOW}]) == NOW - A_BREAK_S


def test_a_turn_late_in_a_long_conversation_weighs_more_than_the_first_word_of_one(hers):
    _a_turn(_said(0))
    _a_turn(_said(*range(30, -1, -3)))
    first, late = (entry.identity_relevance for entry in hers.centre._autobiography)

    assert first == pytest.approx(0.3) and late == pytest.approx(0.8)


def test_how_full_her_memory_is_goes_by_the_capacity_it_has(hers, monkeypatch):
    """The capacity is moved to a number nothing else uses, so a literal in the argument gives itself away."""
    import core.state.one_working_memory as one_working_memory

    monkeypatch.setattr(one_working_memory, "the_capacity", lambda: 173)
    _a_turn(_said(2, 1, 0))

    assert hers.finitude.get_snapshot()["context_usage"] == pytest.approx(3 / 173, abs=1e-4)


def test_her_model_is_handed_no_block_about_it(hers):
    state = AuraState()
    state.cognition.working_memory = _said(1, 0)
    ConversationalDynamicsPhase._execute_narrative_gravity_autobiographical(DYNAMICS, state, "a line")

    assert "narrative_gravity" not in state.response_modifiers
