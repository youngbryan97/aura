"""A service whose health cannot be read is a gap in what is observed, not a degradation of the running process.

LIVE 8 November 2026: "proof integrity degraded: autonomous_resilience: 163 degradations in the last 30m (latest:
RuntimeError: BicameralAdvisory: get_status exposes no recognised health field ...)", seventeen minutes into a process.
Each service the resilience probe could not read was recorded once, at debug, so none reached her log, and together
they kept proof integrity marked degraded.
"""
from __future__ import annotations

import asyncio
import threading

import pytest

import core.adaptation.autonomous_resilience as resilience
from core.adaptation.autonomous_resilience import IntegrationAuditor


class _Opaque:
    def get_status(self):
        return {"status": "active"}


@pytest.fixture(autouse=True)
def _fresh_gaps(monkeypatch):
    monkeypatch.setattr(resilience, "_reported_uninstrumented", {})


def test_a_service_with_no_health_of_its_own_is_kept_as_a_gap_and_not_recorded_as_a_degradation(monkeypatch):
    def _recorded(*_args, **_kwargs):
        raise AssertionError("a gap in observation is not a degradation")

    monkeypatch.setattr(resilience, "record_degradation", _recorded)
    probe = IntegrationAuditor._health_probe_for(_Opaque())
    assert probe().score is None
    assert resilience.uninstrumented_services() == {"_Opaque": "get_status exposes no recognised health field"}


def test_a_status_that_says_whether_it_is_healthy_is_read():
    class _Doctor:
        def __init__(self, healthy):
            self.healthy = healthy

        def get_status(self):
            return {"status": "healthy" if self.healthy else "unhealthy", "healthy": self.healthy}

    assert IntegrationAuditor._health_probe_for(_Doctor(True))() == 1.0
    assert IntegrationAuditor._health_probe_for(_Doctor(False))() == 0.35
    assert resilience.uninstrumented_services() == {}


def test_an_active_loop_does_not_count_as_component_health():
    class _Scheduler:
        def get_status(self):
            return {"running": True}

    assert IntegrationAuditor._health_probe_for(_Scheduler())().score is None


def test_one_missing_observation_neither_scores_a_component_nor_extends_its_trend():
    from core.cognitive.autopoiesis import AutopoiesisEngine
    from core.runtime.component_health import ComponentHealth

    engine = AutopoiesisEngine()
    engine.register_component("first", lambda: 0.9)
    engine.register_component("second", lambda: ComponentHealth(None, "status did not report health"))
    engine._collect_snapshots({"first": 0.9, "second": 0.9})
    engine._collect_snapshots({"first": 0.9, "second": 0.8})
    measured = engine._collect_snapshots()
    engine._recompute_vitality()
    status = engine.get_status()
    assert "second" not in measured
    assert status["components"] == {"first": 0.9, "second": None}
    assert status["component_health_coverage"] == {"observed": 1, "registered": 2}
    assert status["component_health_gaps"] == {"second": "status did not report health"}
    assert status["vitality"] == 0.94
    resumed = engine._collect_snapshots({"first": 0.9, "second": 0.7})
    assert engine._detect_degradation(resumed) == []
    assert engine.get_status()["component_health_gaps"] == {}


@pytest.mark.asyncio
async def test_a_probe_result_cannot_attach_to_a_replaced_registration():
    from core.cognitive.autopoiesis import AutopoiesisEngine

    engine = AutopoiesisEngine()
    loop = asyncio.get_running_loop()
    entered = asyncio.Event()
    release = threading.Event()

    def old_probe():
        loop.call_soon_threadsafe(entered.set)
        assert release.wait(timeout=2)
        return 0.98

    engine.register_component("part", old_probe)
    tick = asyncio.create_task(engine._do_tick())
    try:
        await asyncio.wait_for(entered.wait(), timeout=2)
        engine.register_component("part", lambda: 0.5)
    finally:
        release.set()
        await asyncio.wait_for(tick, timeout=2)

    assert engine.get_component_health("part") is None
    assert engine.get_status()["component_health_gaps"] == {"part": "awaiting the first health observation"}
    await engine._do_tick()
    assert engine.get_component_health("part") == 0.5


@pytest.mark.asyncio
async def test_a_repair_compares_its_own_measure_on_both_sides(monkeypatch):
    from core.cognitive.autopoiesis import AutopoiesisEngine, RepairStrategy

    engine = AutopoiesisEngine()
    engine.register_component("part", lambda: 0.9)
    engine._collect_snapshots()
    monkeypatch.setattr(engine, "_request_governance_approval", lambda *_: True)
    def register(strategy, readings):
        engine.register_repair_handler(strategy, "part", lambda: None, measure=lambda: next(readings))

    register(RepairStrategy.RESTART_COMPONENT, iter([0.2, 0.6]))
    register(RepairStrategy.CLEAR_CACHE, iter([0.3, 0.35]))
    restarted = await engine._execute_repair("part", RepairStrategy.RESTART_COMPONENT)
    cleared = await engine._execute_repair("part", RepairStrategy.CLEAR_CACHE)

    assert restarted.success and cleared.success
    assert (restarted.health_before, restarted.health_after) == (0.2, 0.6)
    assert (cleared.health_before, cleared.health_after) == (0.3, 0.35)


@pytest.mark.asyncio
async def test_repair_cannot_claim_improvement_from_a_replacement_probe(monkeypatch):
    from core.cognitive.autopoiesis import AutopoiesisEngine, RepairStrategy

    engine = AutopoiesisEngine()
    engine.register_component("part", lambda: 0.3)
    engine._collect_snapshots()
    monkeypatch.setattr(engine, "_request_governance_approval", lambda *_: True)
    strategy = RepairStrategy.RESTART_COMPONENT
    engine.register_repair_handler(strategy, "part", lambda: engine.register_component("part", lambda: 1.0))

    result = await engine._execute_repair("part", strategy)

    assert result.health_before == 0.3 and result.health_after is None
    assert result.health_delta is None and result.success is False
    assert result.error_message == "the health provider changed during the repair"
    assert not engine._strategy_success[strategy]


@pytest.mark.asyncio
async def test_a_repair_without_a_followup_measurement_supplies_no_training_label(monkeypatch):
    from core.cognitive.autopoiesis import AutopoiesisEngine, RepairStrategy
    from core.runtime.component_health import ComponentHealth

    engine = AutopoiesisEngine()
    readings = iter([0.4, ComponentHealth(None, "reading unavailable")])
    engine.register_component("part", lambda: next(readings))
    monkeypatch.setattr(engine, "_request_governance_approval", lambda *_: True)
    called = []
    strategy = RepairStrategy.RESTART_COMPONENT
    engine.register_repair_handler(strategy, "part", lambda: called.append("ran"))
    result = await engine._execute_repair("part", strategy)
    assert called == ["ran"]
    assert result.health_before == 0.4 and result.health_after is None and result.health_delta is None
    assert not engine._strategy_success[strategy]
    assert "part" not in engine._repair_attempts


def test_the_bicameral_advisory_reads_its_own_health_from_its_bookkeeping():
    from core.brain.bicameral_advisory import BicameralAdvisory

    advisory = BicameralAdvisory()
    probe = IntegrationAuditor._health_probe_for(advisory)
    assert probe() == 1.0
    assert advisory.get_status()["health_score"] == 1.0
    perspective = next(iter(advisory._reliability))
    advisory._reliability[perspective] = float("nan")
    assert probe() == 0.75
    assert resilience.uninstrumented_services() == {}


def test_instrumentation_gaps_belong_to_current_health_registrations(tmp_path):
    from core.adaptation.autonomous_resilience import AutonomousResilienceMesh
    from core.cognitive.autopoiesis import AutopoiesisEngine

    class Part:
        healthy = None

        def get_status(self):
            return {} if self.healthy is None else {"healthy": self.healthy}

    engine = AutopoiesisEngine()
    services = {"autopoiesis": engine, "first": Part(), "second": Part(), "undeclared": object()}

    class Container:
        _services = services
        @staticmethod
        def peek(name, default=None):
            return services.get(name, default)

    mesh = AutonomousResilienceMesh(base_dir=tmp_path, service_resolver=services.get, container_cls=Container)
    mesh.integration.auto_wire_autopoiesis()
    old = engine.component_health_provider("first")
    assert old().score is None
    assert engine.component_health_provider("second")().score is None
    assert mesh.get_status()["uninstrumented_services"] == {
        "first": "get_status exposes no recognised health field",
        "second": "get_status exposes no recognised health field",
        "undeclared": "the service declares no component health probe",
    }

    services["second"].healthy = True
    assert engine.component_health_provider("second")() == 1.0
    assert set(mesh.get_status()["uninstrumented_services"]) == {"first", "undeclared"}

    services["first"] = Part()
    services["first"].healthy = False
    assert old().score is None
    assert set(mesh.get_status()["uninstrumented_services"]) == {"undeclared"}
    mesh.integration.auto_wire_autopoiesis()
    assert engine.component_health_provider("first")() == 0.35
    assert set(mesh.get_status()["uninstrumented_services"]) == {"undeclared"}
