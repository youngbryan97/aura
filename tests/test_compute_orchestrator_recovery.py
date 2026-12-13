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
async def test_the_scheduled_hardware_reading_reaches_idle_practice_and_somatic_affect(monkeypatch):
    from dataclasses import replace

    from core.affect.damasio_v2 import AffectEngineV2
    from core.container import ServiceContainer
    from core.learning.selfplay_flywheel import SelfPlayFlywheel
    from core.runtime import background_policy, service_access
    from core.runtime.resource_observation import HostResourceObserver, SimulatedResourceObserver

    simulated = SimulatedResourceObserver(scenario_id="allocation", memory_percent=45)
    simulated.configure_compute(cpu_percent=30)
    host = HostResourceObserver()
    monkeypatch.setattr(host, "compute", lambda: replace(simulated.compute(), provenance=host.provenance))
    monkeypatch.setattr(host, "memory", lambda **options: replace(simulated.memory(**options), provenance=host.provenance))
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
    affect = AffectEngineV2()
    monkeypatch.setattr(
        ServiceContainer, "get",
        staticmethod(lambda name, default=None: orchestrator if name == "compute_orchestrator" else default),
    )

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
        baseline = (await affect.pulse())["somatic_indices"]

        level = 3
        simulated.configure_memory(percent=98)
        for _ in range(80):
            if orchestrator.current_state is not allocated:
                break
            await asyncio.sleep(0.01)
        assert orchestrator.current_state.thermal_ok is False
        assert not practice._still_allowed()
        assert orchestrator.get_token_multiplier() == 1.0
        assert orchestrator.get_context_depth() == co.CONSERVATION_CONTEXT_DEPTH
        wheel = await affect.pulse()
        assert wheel["somatic_indices"]["stress"] > baseline["stress"]
        assert wheel["somatic_indices"]["mobilization"] == pytest.approx(0.5)
        repeated = (await affect.pulse())["somatic_indices"]
        assert repeated["stress"] == wheel["somatic_indices"]["stress"]
        assert repeated["mobilization"] == wheel["somatic_indices"]["mobilization"]
        assert affect.get_snapshot()["last_stimulus_receipt"] is None

        level = 0
        simulated.configure_memory(percent=45)
        stressed = orchestrator.current_state
        for _ in range(80):
            if orchestrator.current_state is not stressed:
                break
            await asyncio.sleep(0.01)
        recovered = (await affect.pulse())["somatic_indices"]
        assert recovered["stress"] == pytest.approx(baseline["stress"], abs=1e-3)
        assert recovered["mobilization"] < wheel["somatic_indices"]["mobilization"]
    finally:
        await orchestrator.stop()
    assert orchestrator.observe_health().score is None
    assert orchestrator.get_status()["allocation_current"] is False
    assert orchestrator.get_status()["health_score"] is None
    assert "Current hardware evidence is unavailable" in orchestrator.get_context_block()


@pytest.mark.asyncio
async def test_unavailable_sensors_cannot_supply_observed_pressure(monkeypatch):
    from core.runtime.resource_observation import SimulatedResourceObserver

    simulated = SimulatedResourceObserver(scenario_id="allocation", memory_percent=99)
    monkeypatch.setattr(co, "get_resource_observer", lambda: simulated)
    orchestrator = co.ComputeOrchestrator()
    monkeypatch.setattr(orchestrator, "_read_hedonic_allocation", lambda: (1.0, 1.5))

    state = await orchestrator.update()

    assert state.is_critical
    assert state.token_multiplier == 1.0
    assert state.context_depth_factor == co.CONSERVATION_CONTEXT_DEPTH
    assert orchestrator.observe_health().score is None
    assert not orchestrator.can_run_background_task()
    assert orchestrator.observed_pressure() is None
