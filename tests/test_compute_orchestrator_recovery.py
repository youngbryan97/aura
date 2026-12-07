import asyncio
import math
from types import SimpleNamespace

import pytest

from core.agency import compute_orchestrator as co


@pytest.mark.asyncio
async def test_resource_sampling_keeps_cpu_ram_when_thermal_sensor_is_unsupported(monkeypatch):
    recorded = []
    monkeypatch.setattr(
        co,
        "_record_compute_degradation",
        lambda error, **kwargs: recorded.append((error, kwargs)),
    )

    from core.runtime.resource_observation import get_resource_observer

    observer = get_resource_observer()
    observer.configure_compute(cpu_percent=87.5)
    observer.configure_memory(percent=91.0)
    monkeypatch.setattr(
        observer,
        "thermal",
        lambda: (_ for _ in ()).throw(NotImplementedError("thermal unavailable")),
    )

    orchestrator = co.ComputeOrchestrator()

    cpu, ram, temp = await orchestrator._sample_resources()

    assert cpu == 87.5
    assert ram == 91.0
    assert temp is None
    assert orchestrator._last_resource_sample_error is None
    assert recorded[0][1]["action"] == "continued resource allocation without thermal sensor data"
    assert recorded[0][1]["severity"] == "debug"


def test_hedonic_allocation_clamps_invalid_substrate_values(monkeypatch):
    recorded = []
    monkeypatch.setattr(
        co,
        "_record_compute_degradation",
        lambda error, **kwargs: recorded.append((error, kwargs)),
    )

    from core.consciousness import hedonic_gradient

    monkeypatch.setattr(
        hedonic_gradient,
        "get_hedonic_gradient",
        lambda: SimpleNamespace(
            score=2.5,
            allocation=SimpleNamespace(hedonic_score=-4.0, token_multiplier=math.nan),
        ),
    )

    orchestrator = co.ComputeOrchestrator()
    hedonic, token_multiplier = orchestrator._read_hedonic_allocation()

    assert hedonic == 1.0
    assert token_multiplier == 1.0
    assert recorded[-1][1]["action"] == (
        "replaced non-finite hedonic token multiplier with neutral default"
    )


@pytest.mark.asyncio
async def test_affect_anxiety_delivery_failures_are_owned_by_compute_orchestrator(monkeypatch):
    recorded = []
    monkeypatch.setattr(
        co,
        "_record_compute_degradation",
        lambda error, **kwargs: recorded.append((error, kwargs)),
    )

    class BrokenAffect:
        def __init__(self):
            self.apply_calls = 0

        async def apply_stimulus(self, _stimulus_type, _intensity):
            self.apply_calls += 1
            raise RuntimeError("affect loop unavailable")

    class CapturingTracker:
        def __init__(self):
            self.tasks = []

        def track(self, coro, name=None):
            task = asyncio.create_task(coro, name=name)
            self.tasks.append((task, name))
            return task

    tracker = CapturingTracker()
    affect = BrokenAffect()
    monkeypatch.setattr(co, "get_task_tracker", lambda: tracker)
    monkeypatch.setattr(
        "core.container.ServiceContainer.get",
        staticmethod(lambda name, default=None: affect if name == "affect_engine" else default),
    )

    orchestrator = co.ComputeOrchestrator()

    assert orchestrator._push_anxiety_to_affect(0.8) is True
    assert tracker.tasks[0][1] == "ComputeOrchestrator.affect_anxiety"
    await tracker.tasks[0][0]

    assert orchestrator._affect_delivery_failures == 1
    assert affect.apply_calls == 1
    assert orchestrator._last_affect_delivery_error == "RuntimeError: affect loop unavailable"
    assert recorded[0][1]["action"] == (
        "captured asynchronous affect anxiety delivery failure and left compute throttles active"
    )


def test_missing_affect_path_is_reported_without_crashing_compute(monkeypatch):
    recorded = []
    monkeypatch.setattr(
        co,
        "_record_compute_degradation",
        lambda error, **kwargs: recorded.append((error, kwargs)),
    )
    monkeypatch.setattr(
        "core.container.ServiceContainer.get",
        staticmethod(lambda _name, default=None: default),
    )

    orchestrator = co.ComputeOrchestrator()

    assert orchestrator._push_anxiety_to_affect(0.9) is False
    assert recorded[0][1]["action"] == (
        "kept compute throttles active without affect feedback because affect stimulus path is unavailable"
    )


@pytest.mark.asyncio
async def test_the_scheduled_hardware_reading_reaches_idle_practice(monkeypatch):
    from dataclasses import replace

    from core.learning.selfplay_flywheel import SelfPlayFlywheel
    from core.runtime import background_policy, service_access
    from core.runtime.resource_observation import HostResourceObserver, SimulatedResourceObserver

    simulated = SimulatedResourceObserver(scenario_id="allocation", memory_percent=45)
    simulated.configure_compute(cpu_percent=30)
    host = HostResourceObserver()
    monkeypatch.setattr(host, "compute", lambda: replace(simulated.compute(), provenance=host.provenance))
    monkeypatch.setattr(host, "memory", lambda: replace(simulated.memory(), provenance=host.provenance))
    thermal = simulated.thermal()
    level = 0
    monkeypatch.setattr(host, "thermal", lambda: replace(
        thermal, level=level, available=True, provenance=host.provenance,
    ))
    monkeypatch.setattr(co, "get_resource_observer", lambda: host)
    monkeypatch.setattr(co, "UPDATE_INTERVAL", 0.15)
    monkeypatch.setattr(background_policy, "background_activity_allowed", lambda *_args, **_kwargs: True)
    orchestrator = co.ComputeOrchestrator()
    monkeypatch.setattr(orchestrator, "_read_hedonic_allocation", lambda: (1.0, 1.5))
    monkeypatch.setattr(service_access, "optional_service", lambda _name, default=None: orchestrator)
    practice = SelfPlayFlywheel()

    assert orchestrator.observe_health().score is None
    assert not practice._still_allowed()
    await orchestrator.start()
    try:
        for _ in range(80):
            if orchestrator.last_sample_at() > 0:
                break
            await asyncio.sleep(0.01)
        assert orchestrator.observe_health().score == 1.0
        assert practice._still_allowed()
        allocated = orchestrator.current_state
        assert allocated.thermal_level == 0 and allocated.temp_c is None
        assert orchestrator.get_token_multiplier() == 1.5
        assert orchestrator.get_status()["allocation_current"] is True

        level = 3
        for _ in range(80):
            if orchestrator.current_state is not allocated:
                break
            await asyncio.sleep(0.01)
        assert orchestrator.current_state.thermal_ok is False
        assert not practice._still_allowed()
        assert orchestrator.get_token_multiplier() == 1.0
        assert orchestrator.get_context_depth() == co.CONSERVATION_CONTEXT_DEPTH
    finally:
        await orchestrator.stop()
    assert orchestrator.observe_health().score is None
    assert orchestrator.get_status()["allocation_current"] is False
    assert orchestrator.get_status()["health_score"] is None
    assert "Current hardware evidence is unavailable" in orchestrator.get_context_block()


@pytest.mark.asyncio
async def test_unavailable_sensors_cannot_activate_a_resource_mood(monkeypatch):
    from core.runtime.resource_observation import SimulatedResourceObserver

    simulated = SimulatedResourceObserver(scenario_id="allocation", memory_percent=99)
    monkeypatch.setattr(co, "get_resource_observer", lambda: simulated)
    orchestrator = co.ComputeOrchestrator()
    monkeypatch.setattr(orchestrator, "_read_hedonic_allocation", lambda: (1.0, 1.5))
    orchestrator._anxiety_ema = 0.8
    damages = []
    monkeypatch.setattr(orchestrator, "_push_anxiety_to_affect", damages.append)

    state = await orchestrator.update()

    assert state.is_critical
    assert state.token_multiplier == 1.0
    assert state.context_depth_factor == co.CONSERVATION_CONTEXT_DEPTH
    assert orchestrator.observe_health().score is None
    assert not orchestrator.can_run_background_task()
    assert damages == []
