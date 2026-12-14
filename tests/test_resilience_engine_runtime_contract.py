from __future__ import annotations

import asyncio
import threading
import time
from dataclasses import replace

import pytest

from core.soma import resilience_engine as resilience_module
from core.soma.resilience_engine import ResilienceEngine


def test_pulse_uses_attributable_resource_telemetry(resource_observer):
    resource_observer.configure_compute(cpu_percent=77.0)
    resource_observer.configure_memory(percent=82.0)
    resource_observer.configure_thermal(2, provider="simulated-hot")

    engine = ResilienceEngine()

    pulse = asyncio.run(engine.pulse())

    assert pulse["cpu_pressure"] == pytest.approx(0.77)
    assert pulse["ram_pressure"] == pytest.approx(0.82)
    assert pulse["thermal_load"] == pytest.approx(2.0 / 3.0)
    assert pulse["resource_anxiety"] == pytest.approx(0.82)
    assert all(0.0 <= value <= 1.0 for value in pulse.values())


def test_body_snapshot_exposes_resource_pressure(resource_observer):
    resource_observer.configure_compute(cpu_percent=40.0)
    resource_observer.configure_memory(percent=92.0)
    resource_observer.configure_thermal(0)

    engine = ResilienceEngine()

    snapshot = engine.get_body_snapshot()

    assert snapshot["soma"]["cpu_pressure"] == pytest.approx(0.4)
    assert snapshot["soma"]["ram_pressure"] == pytest.approx(0.92)
    assert snapshot["soma"]["resource_anxiety"] == pytest.approx(0.92)
    assert snapshot["energy"] < 1.0
    assert snapshot["vitality"] < 1.0


def test_unavailable_hardware_readings_do_not_contribute_pressure(resource_observer, monkeypatch):
    compute = resource_observer.compute()
    monkeypatch.setattr(
        resource_observer, "compute",
        lambda: replace(compute, cpu_percent=100.0, cpu_percent_measured=False),
    )
    resource_observer.configure_memory(percent=100.0, observation_available=False)
    resource_observer.configure_thermal(3, provider="blind")

    status = ResilienceEngine().get_status()

    assert status["soma"]["cpu_pressure"] == status["soma"]["ram_pressure"] == 0.0
    assert status["soma"]["resource_anxiety"] == 0.0
    assert status["host_observation"]["available"] == {"cpu": False, "memory": False, "thermal": False}


@pytest.mark.asyncio
async def test_body_read_never_waits_for_a_cold_host_and_pulse_joins_the_capture(resource_observer, monkeypatch):
    event_loop_thread = threading.get_ident()
    started = threading.Event()
    release = threading.Event()
    compute = resource_observer.compute()
    memory = resource_observer.memory
    calls = []

    def delayed_compute():
        calls.append(threading.get_ident())
        started.set()
        assert release.wait(2.0)
        return replace(compute, cpu_percent=80.0, cpu_percent_competing=5.0)

    def own_memory(*, include_process_tree):
        assert not include_process_tree
        assert threading.get_ident() != event_loop_thread
        return memory(include_process_tree=include_process_tree)

    monkeypatch.setattr(resource_observer, "compute", delayed_compute)
    monkeypatch.setattr(resource_observer, "memory", own_memory)
    resource_observer.configure_memory(percent=64.0)
    engine = ResilienceEngine()

    try:
        cold = engine.get_body_snapshot()
        assert cold["host_observation"]["refreshing"]
        assert cold["host_observation"]["available"] == {"cpu": False, "memory": False, "thermal": False}
        assert await asyncio.to_thread(started.wait, 2.0)

        pulse = asyncio.create_task(engine.pulse())
        await asyncio.sleep(0)
        assert not pulse.done()
        release.set()
        measured = await pulse
    finally:
        release.set()

    assert measured["cpu_pressure"] == pytest.approx(0.05)
    assert measured["ram_pressure"] == pytest.approx(0.64)
    assert len(calls) == 1 and calls[0] != event_loop_thread
    assert engine.get_status()["host_observation"]["source"] == "host_fallback"


@pytest.mark.asyncio
async def test_a_fresh_body_frame_replaces_a_running_stale_fallback(resource_observer, monkeypatch):
    started = threading.Event()
    release = threading.Event()
    compute = resource_observer.compute()

    def delayed_compute():
        started.set()
        assert release.wait(2.0)
        return replace(compute, cpu_percent=99.0)

    monkeypatch.setattr(resource_observer, "compute", delayed_compute)
    engine = ResilienceEngine()
    engine.observe_host(cpu_percent=30.0, ram_percent=60.0)
    _, pressure = engine._observed_host
    engine._observed_host = time.monotonic() - engine.HOST_OBSERVATION_TTL_S - 1.0, pressure

    try:
        assert engine.get_body_snapshot()["host_observation"]["source"] == "host_fallback"
        assert await asyncio.to_thread(started.wait, 2.0)

        engine.observe_host(cpu_percent=9.0, ram_percent=40.0, thermal_level=0)
        assert (await engine.pulse())["cpu_pressure"] == pytest.approx(0.09)
        release.set()
        await engine._host_fallback.wait_for_initial(timeout_s=2.0)
    finally:
        release.set()

    observed = engine.get_status()
    assert observed["host_observation"]["source"] == "proprioception"
    assert observed["host_observation"]["available"] == {"cpu": True, "memory": True, "thermal": True}
    assert observed["soma"]["ram_pressure"] == pytest.approx(0.4)


def test_resilience_inputs_are_bounded():
    engine = ResilienceEngine()

    assert engine._clamp01(float("nan")) == pytest.approx(0.0)
    assert engine._clamp01("not-a-number") == pytest.approx(0.0)

    engine.record_failure("planning", severity=-5.0, stakes=3.0)
    assert engine.profile.frustration == pytest.approx(0.0)
    assert engine.profile.depletion == pytest.approx(0.0)
    assert engine.profile.failure_history[-1].severity == pytest.approx(0.0)
    assert engine.profile.failure_history[-1].stakes == pytest.approx(1.0)

    engine.record_failure("planning", severity=4.0, stakes=4.0)
    assert engine.profile.frustration == pytest.approx(0.4)
    assert engine.profile.depletion == pytest.approx(0.15)
    assert engine.profile.failure_history[-1].severity == pytest.approx(1.0)
    assert engine.profile.failure_history[-1].stakes == pytest.approx(1.0)

    engine.profile.frustration = 0.4
    engine.record_success("planning", stakes=-2.0)
    assert engine.profile.frustration == pytest.approx(0.4)

    engine.profile.depletion = 0.25
    engine.record_rest(-120.0)
    assert engine.profile.depletion == pytest.approx(0.25)


def test_decay_loop_returns_when_shutdown_is_requested(monkeypatch):
    monkeypatch.setattr(resilience_module, "is_shutdown_requested", lambda: True)
    engine = ResilienceEngine()

    asyncio.run(asyncio.wait_for(engine._decay_loop(), timeout=0.1))
