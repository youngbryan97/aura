"""Autopoiesis tries only a repair it has a handler for.

LIVE, day run 4 (9 November 2026): reduce_load/global had no handler and was tried 202 times in 35 minutes. Each try
was recorded as a failed repair, her resilience took every one as a new loss, and her depletion climbed from 0.42 to
0.63 in 25 minutes with frustration at 1.00.
"""
from __future__ import annotations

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


def test_a_historically_successful_repair_must_still_exist_and_can_be_replaced():
    engine = AutopoiesisEngine()
    component = "store"
    engine._record_local_error(component, "OSError")
    engine._mark_signatures_resolved(component, RepairStrategy.CLEAR_CACHE)

    def clear():
        return True

    engine.register_repair_handler(RepairStrategy.RESTART_COMPONENT, component, lambda: True)
    assert engine._choose_strategy(component) is RepairStrategy.RESTART_COMPONENT
    engine.register_repair_handler(RepairStrategy.CLEAR_CACHE, component, clear)
    assert engine._choose_strategy(component) is RepairStrategy.CLEAR_CACHE
    engine._repair_attempts[component] = engine._ESCALATION_THRESHOLD * _ESCALATION_ORDER.index(
        RepairStrategy.REDUCE_LOAD
    )
    assert engine._choose_strategy(component) is RepairStrategy.RESTART_COMPONENT
