from __future__ import annotations

import asyncio

import pytest

from core.cognitive.autopoiesis import (
    AutopoiesisEngine,
    ComponentSnapshot,
    RepairStrategy,
)
from core.runtime.component_health import ComponentHealth
from core.runtime.recovery_effect import RepairDisposition


@pytest.mark.asyncio
async def test_unobservable_components_clear_the_last_vitality_measurement():
    engine = AutopoiesisEngine()
    reading = ComponentHealth(0.8)
    engine.register_component("catalog", lambda: reading)
    await engine.tick()
    assert engine.get_vitality() is not None

    reading = ComponentHealth(None, "catalog measurement unavailable")
    await engine.tick()
    assert engine.get_vitality() is None
    assert engine.get_status()["vitality"] is None
    assert engine.get_status()["component_health_gaps"] == {"catalog": reading.reason}


@pytest.mark.asyncio
async def test_expired_component_sample_cannot_grade_health_or_repair(monkeypatch):
    from types import SimpleNamespace

    from core.cognitive import autopoiesis
    from core.runtime import component_health

    now = 100.0
    monkeypatch.setattr(component_health, "monotonic", lambda: now)
    monkeypatch.setattr(autopoiesis, "time", SimpleNamespace(monotonic=lambda: now, time=lambda: 1000 + now))
    engine = AutopoiesisEngine()
    reading = ComponentHealth(0.8, "scheduled check succeeded", sampled_at=100.0, valid_until=110.0)
    engine.register_component("checks", lambda: reading)
    engine.register_component("live", lambda: 0.6)
    await engine.tick()
    assert engine.get_vitality() is not None
    assert engine.get_status()["component_health_observations"]["checks"] == {
        "reason": "scheduled check succeeded", "age_s": 0.0,
    }

    now = 110.0
    assert engine.get_component_health("checks") is None
    assert engine.get_vitality() is None
    status = engine.get_status()
    assert status["components"] == {"checks": None, "live": 0.6}
    assert status["component_health_coverage"] == {"observed": 1, "registered": 2}
    assert "expired" in status["component_health_gaps"]["checks"]
    assert status["component_health_observations"]["checks"]["age_s"] == 10.0
    assert await engine._observe_repair_health(lambda: reading, "checks", RepairStrategy.HEAL) is None
    await engine.tick()
    assert engine.get_vitality() is not None

    now = 111.0
    reading = ComponentHealth(0.9, "new check succeeded", sampled_at=111.0, valid_until=121.0)
    await engine.tick()
    assert engine.get_component_health("checks") == 0.9
    assert not engine.get_status()["component_health_gaps"]


@pytest.mark.asyncio
async def test_a_slow_health_provider_does_not_starve_other_probes_or_restart_its_worker():
    from threading import Event

    loop = asyncio.get_running_loop()
    entered = asyncio.Event()
    release = Event()
    calls = 0

    def blocked():
        nonlocal calls
        calls += 1
        loop.call_soon_threadsafe(entered.set)
        release.wait(3.0)
        return 0.9

    engine = AutopoiesisEngine(tick_interval=0.1)
    engine.register_component("blocked", blocked)
    engine.register_component("working", lambda: 0.8)
    try:
        first = asyncio.create_task(engine.tick())
        await asyncio.wait_for(entered.wait(), timeout=1.0)
        await asyncio.wait_for(first, timeout=1.0)
        assert engine.get_component_health("working") == 0.8
        assert engine.get_component_health("blocked") is None
        assert "exceeded" in engine.get_status()["component_health_gaps"]["blocked"]
        await asyncio.wait_for(engine.tick(), timeout=1.0)
        assert calls == 1
        release.set()
        await asyncio.wait_for(engine.tick(), timeout=1.0)
        assert engine.get_component_health("blocked") == 0.9
    finally:
        release.set()


@pytest.mark.asyncio
async def test_large_health_registry_does_not_turn_into_a_task_per_probe():
    from threading import Event

    loop = asyncio.get_running_loop()
    engine = AutopoiesisEngine(tick_interval=0.2)
    release = Event()
    entered = [asyncio.Event() for _ in range(engine._PROBE_WORKERS)]

    def blocking_probe(observed):
        loop.call_soon_threadsafe(observed.set)
        release.wait(2.0)
        return 0.6

    for index, event in enumerate(entered):
        engine.register_component(f"blocked:{index}", lambda event=event: blocking_probe(event))
    for index in range(100):
        engine.register_component(f"healthy:{index}", lambda: 0.9)

    running_at_start = asyncio.all_tasks()
    first = asyncio.create_task(engine.tick())
    try:
        await asyncio.wait_for(asyncio.gather(*(event.wait() for event in entered)), timeout=1.0)
        pending = asyncio.all_tasks() - running_at_start
        assert sum(task.get_name() == "shared_read" for task in pending) == engine._PROBE_WORKERS
        assert len(pending) <= 2 * engine._PROBE_WORKERS + 3
        await asyncio.wait_for(first, timeout=1.0)
        assert engine.get_component_health("healthy:0") is None
        assert "before this probe could start" in engine.get_status()["component_health_gaps"]["healthy:0"]
        release.set()
        await asyncio.wait_for(engine.tick(), timeout=1.0)
        assert engine.get_component_health("healthy:0") == 0.9
    finally:
        release.set()
        await first


def test_governance_unavailable_denies_repair(monkeypatch):
    import core.will as will_module

    def unavailable_will():
        if will_module:
            raise RuntimeError("will offline")
        return None

    monkeypatch.setattr(will_module, "get_will", unavailable_will)

    engine = AutopoiesisEngine()

    assert engine._request_governance_approval("memory", RepairStrategy.HEAL) is False


@pytest.mark.asyncio
async def test_slow_authorization_runs_off_loop_and_remains_bound_to_its_handler(monkeypatch):
    import threading

    engine = AutopoiesisEngine()
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    release = threading.Event()
    ran = []
    loop_thread = threading.get_ident()

    def original():
        ran.append("original")

    def replacement():
        ran.append("replacement")

    def authorize(*_):
        assert threading.get_ident() != loop_thread
        loop.call_soon_threadsafe(started.set)
        assert release.wait(timeout=3)
        return True

    monkeypatch.setattr(engine, "_request_governance_approval", authorize)
    engine.register_repair_handler(RepairStrategy.HEAL, "memory", original)
    pending = asyncio.create_task(engine.request_repair("memory", RepairStrategy.HEAL))
    try:
        await asyncio.wait_for(started.wait(), timeout=1)
        engine.register_repair_handler(RepairStrategy.HEAL, "memory", replacement)
    finally:
        release.set()
        result = await asyncio.wait_for(pending, timeout=3)
    assert not ran and result.disposition is RepairDisposition.SUPERSEDED
    assert not engine.get_repair_history()


@pytest.mark.asyncio
async def test_repair_handler_failure_records_result_and_error(monkeypatch):
    import threading

    engine = AutopoiesisEngine()
    seen = []
    monkeypatch.setattr(engine, "_feed_adaptive_immunity",
                        lambda component, error: seen.append((component, error, threading.get_ident())))
    engine._request_governance_approval = lambda _component, _strategy: True
    engine.register_component("memory", lambda: 0.4)
    engine._component_snapshots["memory"].append(ComponentSnapshot("memory", 0.4, 0))

    def failing_handler():
        if engine:
            raise RuntimeError("repair failed")
        return True

    engine.register_repair_handler(RepairStrategy.HEAL, "memory", failing_handler)

    result = await engine.request_repair("memory", RepairStrategy.HEAL)

    assert result.success is False
    assert result.governance_approved is True
    assert "RuntimeError" in result.error_message
    assert engine._repair_attempts["memory"] == 1
    assert any(component == "memory" for component, _, _ in engine._error_buffer)
    assert len(seen) == 1 and seen[0][:2] == ("memory", "RuntimeError")
    assert seen[0][2] != threading.get_ident()


@pytest.mark.asyncio
async def test_a_repair_stays_owned_until_its_measured_result_is_available():
    engine = AutopoiesisEngine()
    engine._request_governance_approval = lambda _component, _strategy: True
    engine._REPAIR_HANDLER_TIMEOUT = 0.05
    health = 0.2
    engine.register_component("search", lambda: health)
    released = asyncio.Event()
    calls = 0

    async def slow_handler():
        nonlocal calls, health
        calls += 1
        await released.wait()
        health = 0.9
        return True

    engine.register_repair_handler(RepairStrategy.RESTART_COMPONENT, "search", slow_handler)
    engine.register_repair_handler(RepairStrategy.ISOLATE, "search", slow_handler)
    try:
        result = await engine.request_repair("search", RepairStrategy.RESTART_COMPONENT)
        assert result.disposition is RepairDisposition.IN_PROGRESS
        assert result.evidence_unavailable and not result.success
        assert engine.get_repair_history() == []
        assert engine.get_status()["repair_in_progress"] == {"component": "search", "strategy": "restart"}
        for strategy in (RepairStrategy.RESTART_COMPONENT, RepairStrategy.ISOLATE):
            waiting = await engine.request_repair("search", strategy)
            assert waiting.disposition is RepairDisposition.IN_PROGRESS
        assert calls == 1
    finally:
        released.set()
        await asyncio.wait_for(asyncio.shield(engine._repair_in_flight.task), timeout=3)

    result = await engine.request_repair("search", RepairStrategy.RESTART_COMPONENT)
    assert result.success
    assert result.health_before == 0.2 and result.health_after == 0.9
    assert engine.get_repair_history() == [result]
    assert engine.get_status()["repair_in_progress"] is None
    assert calls == 1


@pytest.mark.asyncio
async def test_a_sync_repair_runs_off_the_event_loop_and_retains_ownership():
    from threading import Event, get_ident

    engine = AutopoiesisEngine()
    engine._request_governance_approval = lambda _component, _strategy: True
    engine._REPAIR_HANDLER_TIMEOUT = 0.05
    loop_thread = get_ident()
    released = Event()
    called_on = []

    def repair():
        called_on.append(get_ident())
        if get_ident() != loop_thread:
            assert released.wait(timeout=3)
        return False

    engine.register_component("cache", lambda: 0.3)
    engine.register_repair_handler(RepairStrategy.CLEAR_CACHE, "cache", repair)
    try:
        result = await engine.request_repair("cache", RepairStrategy.CLEAR_CACHE)
        assert result.disposition is RepairDisposition.IN_PROGRESS
        assert called_on and called_on[0] != loop_thread
        waiting = await engine.request_repair("cache", RepairStrategy.CLEAR_CACHE)
        assert waiting.disposition is RepairDisposition.IN_PROGRESS
    finally:
        released.set()
        await asyncio.wait_for(asyncio.shield(engine._repair_in_flight.task), timeout=3)

    result = await engine.request_repair("cache", RepairStrategy.CLEAR_CACHE)
    assert result.disposition is RepairDisposition.EXECUTED
    assert not result.success and engine.get_repair_history() == [result]
    assert engine._repair_attempts["cache"] == 1
    assert len(called_on) == 1


@pytest.mark.asyncio
async def test_successful_repair_requires_actual_health_improvement():
    health = {"value": 0.2}
    engine = AutopoiesisEngine()
    engine._request_governance_approval = lambda _component, _strategy: True
    engine.register_component("memory", lambda: health["value"])
    engine._component_snapshots["memory"].append(ComponentSnapshot("memory", 0.2, 0))

    def heal_memory():
        health["value"] = 0.9
        return True

    engine.register_repair_handler(RepairStrategy.HEAL, "memory", heal_memory)

    result = await engine.request_repair("memory", RepairStrategy.HEAL)

    assert result.success is True
    assert result.health_before == 0.2
    assert result.health_after == 0.9
    assert engine._repair_attempts["memory"] == 0


@pytest.mark.asyncio
async def test_cached_measurement_cannot_enter_history_twice_or_grade_a_repair():
    engine = AutopoiesisEngine()
    engine._request_governance_approval = lambda _component, _strategy: True
    reading = ComponentHealth(0.4).at_sample()
    engine.register_component("memory", lambda: reading)
    engine.register_repair_handler(RepairStrategy.HEAL, "memory", lambda: True)

    assert engine._collect_snapshots()["memory"].health == 0.4
    assert engine._collect_snapshots() == {}
    result = await engine.request_repair("memory", RepairStrategy.HEAL)
    assert result.health_before == 0.4
    assert result.health_after is None
    assert result.error_message == "repair effect could not be measured"
    assert not engine._strategy_success[RepairStrategy.HEAL]
    assert engine._repair_attempts.get("memory", 0) == 0

    reading = ComponentHealth(0.8).at_sample()
    assert engine._collect_snapshots()["memory"].health == 0.8
    assert engine.get_component_health("memory") == 0.8


@pytest.mark.asyncio
async def test_a_tick_reads_component_health_off_her_event_loop():
    """LIVE 11 November 2026: lockdep measured this tick holding her event loop 19.6 s inside adaptive immunity's
    status and 2.7 s loading the capability catalog, both reached through health functions."""
    import threading

    loop_thread = threading.get_ident()
    read_on = []

    def health():
        read_on.append(threading.get_ident())
        return 0.8

    def broken():
        raise RuntimeError("its organ is down")

    engine = AutopoiesisEngine()
    engine.register_component("immunity", health)
    engine.register_component("catalog", broken)
    await engine._do_tick()
    assert read_on and read_on[0] != loop_thread
    assert engine._component_snapshots["immunity"][-1].health == 0.8
    assert engine.get_component_health("catalog") is None
    assert engine.get_status()["component_health_gaps"]["catalog"] == "health provider raised RuntimeError"
