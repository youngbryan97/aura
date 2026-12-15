from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from core.container import ServiceContainer
from core.phases.learning_phase import LearningPhase
from core.runtime.errors import get_degradation_tracker
from core.state.aura_state import AuraState


def _state_with_response() -> AuraState:
    state = AuraState()
    state.cognition.last_response = "This response is long enough to trigger learning."
    state.cognition.working_memory = [{"role": "user", "content": "that's wrong"}]
    return state


async def _passthrough(state: AuraState, objective: str) -> AuraState:
    return state


async def _noop(state: AuraState, objective: str) -> None:
    return None


@pytest.fixture(autouse=True)
def isolated_learning_state():
    ServiceContainer.clear()
    get_degradation_tracker().reset()
    yield
    ServiceContainer.clear()
    get_degradation_tracker().reset()


@pytest.mark.parametrize("follow_up", ["Can you show me how?", "That's wrong", "What does the word 'stop' mean?"])
def test_conversation_turns_do_not_fabricate_calibration_or_training_feedback(follow_up):
    def unearned_calibration(**_kwargs):
        pytest.fail("a conversational follow-up has no matching measured outcome")

    ServiceContainer.register_instance("metacognitive_calibrator", SimpleNamespace(record_prediction=unearned_calibration))
    phase = LearningPhase(SimpleNamespace())
    samples = []
    phase._learner = SimpleNamespace(record_tick=lambda **kwargs: samples.append(kwargs))
    phase._map_cross_domain = _passthrough
    phase._wire_conversation_learning = _noop

    state = _state_with_response()
    state.cognition.working_memory = [
        {"role": "user", "content": "What will happen?"},
        {"role": "assistant", "content": "The speed will increase."},
        {"role": "user", "content": follow_up},
    ]
    result = asyncio.run(phase.execute(state, objective=follow_up))

    assert result is state
    (sample,) = samples
    assert sample["user_input"] == follow_up
    assert "follow_up" not in sample and "confusion" not in sample


def test_learning_phase_preserves_state_when_standard_learning_fails():
    phase = LearningPhase(SimpleNamespace())

    async def fail_standard(state: AuraState, objective: str) -> AuraState:
        fail_standard.calls = getattr(fail_standard, "calls", 0) + 1
        raise RuntimeError("learner database locked")

    phase._perform_standard_learning = fail_standard
    phase._map_cross_domain = _passthrough
    phase._wire_conversation_learning = _noop
    state = _state_with_response()

    result = asyncio.run(phase.execute(state, objective="remember this"))

    assert result is state
    assert state.response_modifiers["learning_phase_degraded"] is True
    assert (
        state.response_modifiers["learning_phase"]["failures"][-1]["stage"] == "standard_learning"
    )


def test_cross_domain_mapping_fails_closed_when_background_gate_errors(monkeypatch):
    phase = LearningPhase(SimpleNamespace())
    state = _state_with_response()
    state.affect.curiosity = 0.95

    def broken_background_gate(*args, **kwargs):
        broken_background_gate.calls = getattr(broken_background_gate, "calls", 0) + 1
        raise RuntimeError("failure pressure unavailable")

    monkeypatch.setattr(
        "core.phases.learning_phase.background_activity_allowed",
        broken_background_gate,
    )

    result = asyncio.run(phase._map_cross_domain(state, objective="connect these ideas"))

    assert result is state
    assert state.cognition.pending_intents == []
    assert (
        state.response_modifiers["learning_phase"]["failures"][-1]["stage"]
        == "cross_domain_background_gate"
    )
