"""Autopoiesis tries only a repair it has a handler for.

LIVE, day run 4 (9 November 2026): reduce_load/global had no handler and was tried 202 times in 35 minutes. Each try
was recorded as a failed repair, her resilience took every one as a new loss, and her depletion climbed from 0.42 to
0.63 in 25 minutes with frustration at 1.00.
"""
from __future__ import annotations

import pytest

from core.cognitive.autopoiesis import _ESCALATION_ORDER, AutopoiesisEngine, RepairStrategy


def test_a_strategy_with_no_handler_is_skipped_for_the_next_one_that_has_one():
    engine = AutopoiesisEngine()
    engine.register_repair_handler(RepairStrategy.RESTART_COMPONENT, "global", lambda: True)
    engine._repair_attempts["global"] = engine._ESCALATION_THRESHOLD * _ESCALATION_ORDER.index(RepairStrategy.REDUCE_LOAD)
    assert engine._choose_strategy("global") is RepairStrategy.RESTART_COMPONENT


def test_a_component_with_no_handler_at_all_is_not_repaired_but_escalated_once_in_a_while():
    engine = AutopoiesisEngine()
    escalated = []
    engine._escalate_to_human = escalated.append
    assert engine._choose_strategy("global") is None
    assert escalated == ["global"]


def test_the_gentlest_strategy_with_a_handler_comes_first():
    engine = AutopoiesisEngine()
    engine.register_repair_handler(RepairStrategy.HEAL, "memory", lambda: True)
    engine.register_repair_handler(RepairStrategy.CLEAR_CACHE, "memory", lambda: True)
    assert engine._choose_strategy("memory") is RepairStrategy.HEAL


def test_an_escalation_says_whether_it_had_any_repair_to_try(caplog):
    """LIVE 10 November 2026: 'autopoiesis', with no repair registered, "has exhausted all automated repair strategies"."""
    import logging

    engine = AutopoiesisEngine()
    engine.register_repair_handler(RepairStrategy.HEAL, "memory", lambda: True)
    with caplog.at_level(logging.CRITICAL, logger="Aura.Autopoiesis"):
        engine._escalate_to_human("autopoiesis")
        engine._escalate_to_human("memory")
    said = [r.getMessage() for r in caplog.records if "HUMAN ESCALATION" in r.getMessage()]
    assert "'autopoiesis' has no automated repair registered for it" in said[0]
    assert "'memory' has exhausted the repairs registered for it (heal)" in said[1]


def test_health_is_sampled_from_more_than_one_event_loop():
    """LIVE 4 December 2026: one semaphore made for every sample was bound to the first loop that waited on it, and each
    sample from another loop raised, 223 times in 30 minutes, each taken by her resilience as a failure of hers."""
    import asyncio
    import time

    from core.runtime.component_health import ComponentHealth

    engine = AutopoiesisEngine(tick_interval=5.0)

    def slow() -> float:
        time.sleep(0.02)
        return 1.0

    async def more_than_the_workers() -> list:
        return await asyncio.gather(*(engine._observe_component(f"part {i}", slow)
                                      for i in range(engine._PROBE_WORKERS * 2)))

    for _loop in range(2):
        readings = asyncio.run(more_than_the_workers())
        assert all(isinstance(reading, ComponentHealth) for reading in readings), readings


@pytest.mark.asyncio
async def test_a_successful_repair_is_reused_for_the_same_fault_and_owner(monkeypatch):
    import time
    from types import SimpleNamespace

    from core.cognitive import autopoiesis

    engine = AutopoiesisEngine()
    clock = time.time()
    monkeypatch.setattr(autopoiesis, "time", SimpleNamespace(time=lambda: clock, monotonic=time.monotonic))
    monkeypatch.setattr(engine, "_request_governance_approval", lambda *_: True)
    component = "store"
    readings = iter((0.2, 0.8))
    engine.register_component(component, lambda: next(readings))
    engine.register_repair_handler(RepairStrategy.HEAL, component, lambda: True)
    engine.register_repair_handler(RepairStrategy.RESTART_COMPONENT, component, lambda: True)
    engine._record_local_error(component, "OSError")
    assert (await engine.request_repair(component, RepairStrategy.RESTART_COMPONENT)).success
    engine._last_repair_time.clear()

    assert engine._choose_strategy(component) is RepairStrategy.HEAL
    engine._record_local_error(component, "ValueError")
    assert engine._choose_strategy(component) is RepairStrategy.HEAL
    clock += engine._tick_interval + 1
    engine._record_local_error(component, "OSError")
    assert engine._choose_strategy(component) is RepairStrategy.RESTART_COMPONENT
    engine._record_local_error(component, "ValueError")
    assert engine._choose_strategy(component) is RepairStrategy.HEAL
    clock += engine._tick_interval + 1
    engine._record_local_error(component, "OSError")
    assert engine._choose_strategy(component) is RepairStrategy.RESTART_COMPONENT
    engine.register_repair_handler(RepairStrategy.RESTART_COMPONENT, component, lambda: True)
    assert engine._choose_strategy(component) is RepairStrategy.HEAL


@pytest.mark.asyncio
async def test_health_improvement_does_not_resolve_a_fault_reported_during_the_repair(monkeypatch):
    engine = AutopoiesisEngine()
    monkeypatch.setattr(engine, "_request_governance_approval", lambda *_: True)
    readings = iter((0.2, 0.8))
    engine.register_component("store", lambda: next(readings))
    engine._record_local_error("store", "OSError")

    async def repair():
        engine._record_local_error("store", "OSError")
        return True

    engine.register_repair_handler(RepairStrategy.RESTART_COMPONENT, "store", repair)
    result = await engine.request_repair("store", RepairStrategy.RESTART_COMPONENT)
    assert result.success
    (signature,) = engine.get_immune_memory().values()
    assert not signature.resolved and signature.resolution_strategy is None and signature.occurrence_count == 2


@pytest.mark.asyncio
async def test_temporally_close_faults_remain_diagnostic_until_a_component_measures_degradation(monkeypatch):
    engine = AutopoiesisEngine()
    monkeypatch.setattr(engine, "_request_governance_approval", lambda *_: True)
    health = 0.8
    repaired = []

    def repair():
        nonlocal health
        repaired.append(True)
        health = 0.8
        return True

    engine.register_component("store", lambda: health)
    engine.register_repair_handler(RepairStrategy.RESTART_COMPONENT, "store", repair)
    engine._record_local_error("store", "OSError")
    engine._record_local_error("renderer", "ValueError")
    for _ in range(engine._DEGRADATION_TICKS):
        await engine.tick()
    assert engine.get_status()["recent_cascades"] and not repaired

    health = 0.1
    await engine.tick()
    assert repaired == [True]
