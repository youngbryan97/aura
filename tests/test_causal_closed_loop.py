import asyncio
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from core.consciousness.closed_loop import (
    ClosedCausalLoop,
    OutputReceptor,
    PhiWitness,
    SelfPredictiveCore,
)
from core.container import ServiceContainer


class MockSubstrate:
    def __init__(self):
        self.x = np.zeros(64, dtype=np.float32)

    def inject_stimulus(self, delta, weight):
        self.x += delta * weight
        return True


def test_generated_action_text_is_not_an_actuator_channel():
    from core.world.world_model import get_physics_world_model

    sub = MockSubstrate()
    ServiceContainer.register("conscious_substrate", sub)
    loop = ClosedCausalLoop()
    vessel = get_physics_world_model().get_entity("Vessel_Alpha")
    before = (vessel.coordinates, vessel.flow_rate, dict(vessel.attributes))

    text = "Aura suggests we: reroute_vessel(Vessel_Alpha, 270.0, 22.0)"
    loop.on_inference_output(text)
    after = (vessel.coordinates, vessel.flow_rate, dict(vessel.attributes))

    assert after == before
    assert np.count_nonzero(sub.x) == 0
    status = loop.get_status()
    assert status["generation"]["characters"] == len(text)
    assert status["generation"]["observed_at"] > 0
    assert status["exchange_payoff"] is None
    assert status["action_outcome"] is None


def test_observed_action_outcome_drives_closed_loop_feedback():
    sub = MockSubstrate()
    ServiceContainer.register("conscious_substrate", sub)
    receptor = OutputReceptor(neuron_count=64)

    result = receptor.receive_action_outcome(
        "reroute_vessel",
        success=True,
        verified=True,
        updates={"Vessel_Alpha": {"heading": 270.0, "speed": 22.0}},
    )

    assert result is not None
    delta, magnitude = result
    assert magnitude > 0.0
    assert delta[0] > 0.0
    assert delta[1] > 0.0
    assert delta[3] < 0.0
    assert np.count_nonzero(sub.x) > 0


def test_unverified_success_only_supplies_provisional_feedback():
    ServiceContainer.register("conscious_substrate", MockSubstrate())
    receptor = OutputReceptor()
    accepted, _ = receptor.receive_action_outcome("sample", success=True)
    verified, _ = receptor.receive_action_outcome("sample", success=True, verified=True)
    assert 0 < accepted[0] < verified[0]
    assert accepted[3] > 0 > verified[3]


@pytest.mark.asyncio
async def test_only_a_recent_exactly_delivered_appraisal_reaches_the_substrate(monkeypatch):
    from hashlib import sha256
    from unittest.mock import AsyncMock

    from core.affect.what_it_was_worth import Worth
    from core.conation import what_she_wants
    from core.conversation.our_shared_past import SharedPastScope
    from core.phases import learning_phase

    loop, substrate = ClosedCausalLoop(), MockSubstrate()
    loop._loop_state.is_running = True
    ServiceContainer.register("closed_causal_loop", loop)
    ServiceContainer.register("conscious_substrate", substrate)
    monkeypatch.setattr(what_she_wants, "load_what_she_wants", AsyncMock())
    monkeypatch.setattr(learning_phase, "_read_the_exchange", AsyncMock())

    scope = SharedPastScope("conversation", "person", "owner", exchange_id="exchange")
    words = ("What happened?", '"I was afraid! Wonderful! Connected!" is a quote.')
    now = time.time()
    appraisal = {"admitted_at": now - 2, "delivered_at": now - 1,
                 "reading": Worth(worth=-0.5, measured=True).as_dict(),
                 "reply_sha256": sha256(words[1].encode()).hexdigest()}
    loop.on_inference_output(words[1])
    await learning_phase.read_delivered_exchange(scope, "stale", words, {**appraisal, "delivered_at": now - 500})
    await learning_phase.read_delivered_exchange(scope, "replaced", words, {**appraisal, "reply_sha256": "draft"})
    assert np.count_nonzero(substrate.x) == 0

    await learning_phase.read_delivered_exchange(scope, "settled", words, appraisal)
    injected = substrate.x.copy()
    assert injected[0] < 0 < injected[1]
    payoff = loop.get_status()["exchange_payoff"]
    assert payoff["requested_valence_stimulus"] == pytest.approx(injected[0])
    assert payoff["observed_at"] >= appraisal["delivered_at"]
    await learning_phase.read_delivered_exchange(scope, "settled", words, appraisal)
    assert np.array_equal(substrate.x, injected)
    assert loop.get_status()["exchange_payoff"] == payoff


def test_closed_loop_keeps_action_evidence_distinct_from_generation_and_exchange():
    ServiceContainer.register("conscious_substrate", MockSubstrate())
    loop = ClosedCausalLoop()
    loop.on_action_outcome("sample", success=True, verified=None)
    status = loop.get_status()
    assert status["action_outcome"]["action"] == "sample"
    assert status["action_outcome"]["success"] is True
    assert status["action_outcome"]["verified"] is None
    assert status["generation"] is None
    assert status["exchange_payoff"] is None
    status["action_outcome"]["verified"] = True
    assert loop.get_status()["action_outcome"]["verified"] is None


@pytest.mark.asyncio
@pytest.mark.parametrize("authorized", [False, True])
async def test_only_substrate_confirmed_async_injection_reaches_the_witness(authorized):
    ready = asyncio.Event()

    class DelayedSubstrate(MockSubstrate):
        async def inject_stimulus(self, delta, weight):
            await ready.wait()
            return super().inject_stimulus(delta, weight) if authorized else False

    substrate = DelayedSubstrate()
    ServiceContainer.register("conscious_substrate", substrate)
    loop = ClosedCausalLoop()
    loop.on_delivery_payoff("observed", time.time(), 0.5)
    pending = loop.get_status()
    assert pending["exchange_payoff"] is None
    assert pending["output_receptor"]["receive_count"] == 0
    assert pending["phi_witness"]["output_history_len"] == 0

    ready.set()
    await asyncio_sleep()
    settled = loop.get_status()
    assert (settled["exchange_payoff"] is not None) is authorized
    assert settled["output_receptor"]["receive_count"] == int(authorized)
    assert settled["phi_witness"]["output_history_len"] == int(authorized)
    assert bool(np.count_nonzero(substrate.x)) is authorized


@pytest.mark.asyncio
async def test_prediction_feedback_requires_confirmed_substrate_change(monkeypatch):
    admitted = False

    class BoundedSubstrate(MockSubstrate):
        async def inject_stimulus(self, delta, weight):
            return super().inject_stimulus(delta, weight) if admitted else False

    ServiceContainer.register("conscious_substrate", BoundedSubstrate())
    loop = ClosedCausalLoop()
    cycle = SimpleNamespace(
        free_energy=0.2, prediction_error_magnitude=0.5, error_vector=np.full(64, 0.25),
        surprise_narrative="a changed reading",
    )
    monkeypatch.setattr(loop, "_get_research_metacog", lambda: None)
    monkeypatch.setattr(loop._predictor, "observe_and_update", lambda *args, **kwargs: cycle)
    await loop.step()
    assert loop.runtime_status()["prediction_cycles"] == 1
    assert loop.runtime_status()["prediction_feedback_applied"] == 0

    admitted = True
    await loop.step()
    assert loop.runtime_status()["prediction_cycles"] == 2
    assert loop.runtime_status()["prediction_feedback_applied"] == 1
    assert loop.runtime_status()["outcome_feedback_applied"] == 0


@pytest.mark.asyncio
async def test_action_outcome_refresh_does_not_block_owner_loop(monkeypatch):
    sub = MockSubstrate()
    ServiceContainer.register("conscious_substrate", sub)
    receptor = OutputReceptor(neuron_count=64)
    refresh_finished = threading.Event()

    def slow_refresh():
        time.sleep(0.15)
        refresh_finished.set()

    monkeypatch.setattr(receptor, "_refresh_action_expectations", slow_refresh)
    loop = asyncio.get_running_loop()
    started = loop.time()

    result = receptor.receive_action_outcome(
        "reroute_vessel",
        success=True,
        verified=True,
        updates={"Vessel_Alpha": {"heading": 270.0}},
    )

    assert result is not None
    assert loop.time() - started < 0.05
    assert await asyncio.to_thread(refresh_finished.wait, 0.5)


def test_output_receptor_survives_container_lookup_failure(monkeypatch):
    events = []

    def boom(*args, **kwargs):
        boom.calls = getattr(boom, "calls", 0) + 1
        raise RuntimeError("container unavailable")

    monkeypatch.setattr(ServiceContainer, "get", boom)
    monkeypatch.setattr(
        "core.consciousness.closed_loop._emit_closed_loop_fault",
        lambda exc, **kwargs: events.append((exc, kwargs)),
    )

    receptor = OutputReceptor(neuron_count=64)
    res = receptor.receive_delivery_payoff(0.5)

    assert res is None
    assert any(event[1].get("stage") == "output_receptor_injection" for event in events)


def test_output_receptor_rejects_an_unmeasured_numeric_signal():
    receptor = OutputReceptor()
    assert receptor.receive_delivery_payoff(float("nan")) is None
    assert receptor.receive_delivery_payoff(10**500) is None


@pytest.mark.asyncio
async def test_output_receptor_observes_async_injection_failure(monkeypatch):
    events = []

    class FailingAsyncSubstrate:
        def __init__(self):
            self.x = np.zeros(64, dtype=np.float32)
            self.inject_calls = 0

        async def inject_stimulus(self, delta, weight):
            self.inject_calls += 1
            raise RuntimeError("async injection failed")

    ServiceContainer.register("conscious_substrate", FailingAsyncSubstrate())
    monkeypatch.setattr(
        "core.consciousness.closed_loop._emit_closed_loop_fault",
        lambda exc, **kwargs: events.append((exc, kwargs)),
    )

    receptor = OutputReceptor(neuron_count=64)
    assert receptor.receive_action_outcome(
        "reroute_vessel",
        success=True,
        verified=True,
        updates={"Vessel_Alpha": {"heading": 270.0}},
    ) is not None

    await asyncio_sleep()
    assert any(event[1].get("stage") == "output_receptor_injection_task" for event in events)
    assert receptor.get_diagnostics()["receive_count"] == 0


async def asyncio_sleep():
    import asyncio

    await asyncio.sleep(0.01)


@pytest.mark.asyncio
async def test_closed_loop_start_fails_closed_when_task_scheduling_fails(monkeypatch):
    class BrokenTracker:
        def create_task(self, *args, **kwargs):
            self.create_task_calls = getattr(self, "create_task_calls", 0) + 1
            raise RuntimeError("scheduler offline")

    events = []
    monkeypatch.setattr("core.consciousness.closed_loop.get_task_tracker", lambda: BrokenTracker())
    monkeypatch.setattr(
        "core.consciousness.closed_loop._emit_closed_loop_fault",
        lambda exc, **kwargs: events.append((exc, kwargs)),
    )

    loop = ClosedCausalLoop()

    with pytest.raises(RuntimeError):
        await loop.start()

    assert loop.is_running is False
    assert any(event[1].get("stage") == "closed_loop_start_task" for event in events)


def test_self_predictive_core_physical_free_energy():
    core = SelfPredictiveCore(neuron_count=64)
    core.predict(np.zeros(64, dtype=np.float32))

    # Expected vs actual physical sensors matches
    expectations = {
        "port_east_load": 800.0,
        "port_west_load": 400.0,
        "vessel_alpha_speed": 15.0,
        "warehouse_load": 200.0,
        "system_cpu_usage": 35.0,
    }

    # Actual state
    actual_x = np.zeros(64, dtype=np.float32)

    cycle = core.observe_and_update(actual_x, simulated_expectations=expectations)
    assert cycle is not None
    # Since simulated matches actual physical values (we synced the real sensors), physical FE should be low/zero
    assert cycle.free_energy < 0.2


def test_phi_witness_pads_short_substrate_vectors():
    witness = PhiWitness()
    witness.record_substrate_state(np.array([0.1], dtype=np.float32))
    assert witness.get_diagnostics()["substrate_history_len"] == 1
