"""A repair of her load is judged by the load, and one that did not help is not run again inside its cooldown (F16).

LIVE 21 November 2026, on her neural stream after a restart at 18:55: "Executing repair: reduce_load on global
(health_before=0.000)" then "Repair INEFFECTIVE: reduce_load on global (0.000 -> 0.000)", 438 times in 27 minutes. Her
immune system asked for it every few seconds while the host's memory was held, mostly by test runs of mine beside her.
"global" had a handler, her metabolism's reduce_load, and nothing measured it, so no run could ever be read as having
helped. And a requested repair ran each time it was asked, inside the cooldown the engine keeps for its own repairs.
"""
from __future__ import annotations

import asyncio

import pytest

from core.cognitive.autopoiesis import AutopoiesisEngine, RepairStrategy
from core.runtime.recovery_effect import RepairDisposition

pytestmark = pytest.mark.unit


def _engine(readings: list[float], runs: list[int]) -> AutopoiesisEngine:
    engine = AutopoiesisEngine()
    engine._request_governance_approval = lambda _component, _strategy: True

    def reduce_load() -> bool:
        runs.append(1)
        return True

    engine.register_repair_handler(RepairStrategy.REDUCE_LOAD, "global", reduce_load,
                                   measure=lambda: readings.pop(0) if len(readings) > 1 else readings[0])
    return engine


def test_a_repair_with_a_measure_is_judged_by_it_and_its_component_is_not_monitored():
    runs: list[int] = []
    engine = _engine([0.18, 0.31], runs)
    result = asyncio.run(engine.request_repair("global", RepairStrategy.REDUCE_LOAD))
    assert (result.health_before, result.health_after, result.success) == (0.18, 0.31, True)
    assert "global" not in engine._health_fns, "a measure is read for the repair only, never every tick"


def test_a_repair_that_did_not_help_is_not_run_again_inside_its_cooldown():
    runs: list[int] = []
    engine = _engine([0.18], runs)
    first = asyncio.run(engine.request_repair("global", RepairStrategy.REDUCE_LOAD))
    assert (first.health_before, first.health_after, first.success) == (0.18, 0.18, False)
    again = asyncio.run(engine.request_repair("global", RepairStrategy.REDUCE_LOAD))
    assert again.disposition is RepairDisposition.COOLDOWN
    assert again.finished_at_monotonic is None and again.health_delta is None
    assert runs == [1] and engine._repair_attempts["global"] == 1
    first.timestamp -= engine._REPAIR_COOLDOWN + 1  # the cooldown passes
    asyncio.run(engine.request_repair("global", RepairStrategy.REDUCE_LOAD))
    assert runs == [1, 1]


def test_a_repair_that_keeps_not_helping_waits_longer_each_time():
    runs: list[int] = []
    engine = _engine([0.18], runs)
    waits = []
    for _ in range(6):
        result = asyncio.run(engine.request_repair("global", RepairStrategy.REDUCE_LOAD))
        waits.append(engine._cooldown_of("global"))
        result.timestamp -= waits[-1] + 1  # the wait passes
    assert len(runs) == 6
    longest = engine._HEALTH_WINDOW * engine._TICK_INTERVAL
    assert waits == [min(engine._REPAIR_COOLDOWN * 2 ** n, longest) for n in range(6)]
    assert waits[-1] == longest, "never longer than the span her health is judged over"
    engine._repair_attempts["global"] = 100_000
    assert engine._cooldown_of("global") == longest


def test_a_repair_that_helped_may_be_asked_for_again():
    runs: list[int] = []
    engine = _engine([0.18, 0.31, 0.31, 0.40], runs)
    asyncio.run(engine.request_repair("global", RepairStrategy.REDUCE_LOAD))
    asyncio.run(engine.request_repair("global", RepairStrategy.REDUCE_LOAD))
    assert runs == [1, 1]


@pytest.mark.asyncio
@pytest.mark.parametrize("released", [None, 0, 4096])
async def test_action_owned_effect_is_independent_of_global_headroom(monkeypatch, released):
    from core.runtime.recovery_effect import RecoveryEffect

    engine = AutopoiesisEngine()
    monkeypatch.setattr(engine, "_request_governance_approval", lambda *_: True)
    effect = RecoveryEffect("owned cache", "bytes", released, "reclamation receipt")
    engine.register_repair_handler(RepairStrategy.REDUCE_LOAD, "global", lambda: effect, measure=lambda: 0.151)

    result = await engine.request_repair("global", RepairStrategy.REDUCE_LOAD)

    assert result.health_delta == 0.0
    assert result.effect is effect
    assert result.success is (released == 4096)
    assert engine._strategy_success[RepairStrategy.REDUCE_LOAD] == (
        [] if released is None else [released == 4096]
    )
    if released is None:
        deferred = await engine.request_repair("global", RepairStrategy.REDUCE_LOAD)
        assert deferred.disposition is RepairDisposition.COOLDOWN and deferred.effect is None


@pytest.mark.asyncio
@pytest.mark.parametrize("disposition", [
    RepairDisposition.NOT_NEEDED, RepairDisposition.COOLDOWN, RepairDisposition.DEFERRED,
])
async def test_owner_decision_without_execution_preserves_the_reason_and_skips_after_probe(monkeypatch, disposition):
    from core.runtime.recovery_effect import RecoveryEffect

    engine = AutopoiesisEngine()
    monkeypatch.setattr(engine, "_request_governance_approval", lambda *_: True)
    strategy = RepairStrategy.REDUCE_LOAD
    effect = RecoveryEffect("owned cache", "bytes", None, "The resource owner declined this pass", disposition)
    observations = iter([0.24])
    engine.register_repair_handler(strategy, "global", lambda: effect, measure=lambda: next(observations))

    result = await engine.request_repair("global", strategy)

    assert result.effect is effect and result.disposition is disposition
    assert (result.health_before, result.health_after) == (0.24, None)
    assert result.error_message == effect.detail and not result.success
    assert not engine._strategy_success[strategy]
    assert engine._repair_attempts.get("global", 0) == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("replacement", ["action", "probe"])
async def test_ineffective_repair_history_does_not_block_a_new_binding(replacement):
    runs = []
    engine = AutopoiesisEngine()
    engine._request_governance_approval = lambda *_: True
    strategy = RepairStrategy.REDUCE_LOAD

    def ineffective():
        runs.append("old")
        return True

    engine.register_component("part", lambda: 0.3)
    engine.register_repair_handler(strategy, "part", ineffective)
    first = await engine.request_repair("part", strategy)
    assert not first.success

    if replacement == "action":
        from core.runtime.recovery_effect import RecoveryEffect

        def repair():
            runs.append("new")
            return RecoveryEffect("owned allocation", "bytes", 2048, "released two allocations")

        engine.register_repair_handler(strategy, "part", repair)
    else:
        readings = iter([0.3, 0.5])
        engine.register_component("part", lambda: next(readings))

    new = await engine.request_repair("part", strategy)
    assert new is not first and new.success
    assert runs == (["old", "new"] if replacement == "action" else ["old", "old"])
    assert engine.get_repair_history() == [first, new]


@pytest.mark.asyncio
@pytest.mark.parametrize("reuse_handler", [False, True])
async def test_in_flight_result_cannot_back_off_a_replacement_repair(reuse_handler):
    engine = AutopoiesisEngine()
    engine._request_governance_approval = lambda *_: True
    strategy = RepairStrategy.CLEAR_CACHE
    entered = asyncio.Event()
    released = asyncio.Event()
    readings = iter([0.2, 0.2, 0.7])
    engine.register_component("part", lambda: next(readings))

    async def previous():
        entered.set()
        await released.wait()
        return True

    engine.register_repair_handler(strategy, "part", previous)
    attempt = asyncio.create_task(engine.request_repair("part", strategy))
    try:
        await asyncio.wait_for(entered.wait(), timeout=2)
        assert engine.remove_repair_handler(strategy, "part", expected=previous)
        engine.register_repair_handler(strategy, "part", previous if reuse_handler else lambda: True)
    finally:
        released.set()
    stale = await attempt
    fresh = await engine.request_repair("part", strategy)

    assert not stale.success and stale.health_after is None
    assert fresh.success
    assert engine.get_repair_history() == [stale, fresh]
    assert engine._strategy_success[strategy] == [True]
