from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from core.kernel.upgrades_10x import EternalGrowthEngine, TrueEvolutionPhase
from core.self.growth import MIN_STEPS, get_growth_ledger, reset_for_test
from core.state.aura_state import AuraState


@pytest.fixture
def growth():
    reset_for_test()
    yield get_growth_ledger()
    reset_for_test()


@pytest.mark.asyncio
async def test_growth_reports_unmeasured_without_asking_a_model(growth):
    model = SimpleNamespace(get_instance=lambda: pytest.fail("growth asked for a model"))
    engine = EternalGrowthEngine(SimpleNamespace(organs={"llm": model}))
    state = AuraState()

    assert await engine.execute(state) is state
    assert state.response_modifiers["developmental_growth"]["measured"] is False
    assert growth.steps() == 0
    assert not state.cognition.pending_initiatives


@pytest.mark.asyncio
async def test_growth_phase_reads_existing_samples_without_counting_them_again(growth):
    readings = (0.5, 0.6, 0.8, 0.9, 0.7)
    for value in readings:
        growth.note(value)
    engine = EternalGrowthEngine(SimpleNamespace(organs={}))
    state = AuraState()

    for _ in range(3):
        await engine.execute(state)

    assert growth.steps() == len(readings)
    measured = state.response_modifiers["developmental_growth"]
    assert measured["measured"] is True
    assert measured["score"] == pytest.approx(sum(readings) / len(readings))


@pytest.mark.asyncio
@pytest.mark.parametrize(("samples", "movement", "score", "allowed", "expected"), [
    (0, 0.95, 0.95, True, False),
    (MIN_STEPS, 0.60, 0.95, True, False),
    (MIN_STEPS, 0.95, 0.65, True, False),
    (MIN_STEPS, 0.95, float("nan"), True, False),
    (MIN_STEPS, 0.95, 0.95, False, False),
    (MIN_STEPS, 0.95, 0.95, True, True),
])
async def test_evolution_requires_a_measurement_and_preserves_background_admission(
    growth, monkeypatch, samples, movement, score, allowed, expected,
):
    for _ in range(samples):
        growth.note(movement)
    state = AuraState()
    state.affect.curiosity = 1.0
    state.identity.evolution_score = score
    phase = TrueEvolutionPhase(SimpleNamespace(organs={}))
    phase._safe_self_modify = AsyncMock()
    monkeypatch.setattr("core.kernel.upgrades_10x.background_activity_allowed", lambda *_a, **_kw: allowed)
    monkeypatch.setattr("core.kernel.upgrades_10x.get_task_tracker",
                        lambda: pytest.fail("the evolution phase started separate background work"))
    monkeypatch.setattr("random.random", lambda: 0.0)

    await phase.execute(state)

    assert bool(phase._safe_self_modify.await_count) is expected
