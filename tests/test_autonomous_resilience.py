from __future__ import annotations

from types import SimpleNamespace

import pytest

from core.adaptation.autonomous_resilience import (
    IntegrationAuditor,
    RuntimeWatchdogAuditor,
    StaticFaultAuditor,
    VerifierGuidedRepairPipeline,
)
from core.runtime.recovery_effect import RecoveryAction, RecoveryEffect, RepairStrategy


class _AutopoiesisStub:
    def __init__(self):
        self._health_fns = {}
        self.handlers = {}
        self.measures = {}

    def register_component(self, name, health_fn):
        self._health_fns[name] = health_fn

    def component_health_provider(self, name):
        return self._health_fns.get(name)

    def register_repair_handler(self, strategy, component, handler, *, measure=None):
        self.handlers[(strategy.value, component)] = handler
        if measure is not None:
            self.measures[component] = measure

    def repair_handler(self, strategy, component):
        return self.handlers.get((strategy.value, component))


class _ServiceStub:
    def __init__(self):
        self.cache_cleared = False
        self.restarted = False

    def get_status(self):
        return {"overall_healthy": True}

    def recovery_actions(self):
        return (
            RecoveryAction(RepairStrategy.CLEAR_CACHE, self.clear_cache),
            RecoveryAction(RepairStrategy.RESTART_COMPONENT, self.restart),
        )

    async def clear_cache(self):
        self.cache_cleared = True
        return RecoveryEffect("cache", "entries", 1, "owner counted entries removed")

    async def restart(self):
        self.restarted = True
        return RecoveryEffect("process", "running generations", 1, "owner observed a new running process")


class _ContainerStub:
    _aliases = {}
    _services = {
        "demo_service": SimpleNamespace(dependencies=["missing_dep"]),
    }


def test_static_fault_auditor_detects_zero_division_and_async_blocking(tmp_path):
    source = tmp_path / "core" / "demo_async.py"
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_text(
        "import time\n\n"
        "def ratio(total):\n"
        "    return total / 0\n\n"
        "async def runner():\n"
        "    while True:\n"
        "        time.sleep(1)\n",
        encoding="utf-8",
    )

    auditor = StaticFaultAuditor(tmp_path)
    findings = auditor.audit_file(source)
    kinds = {finding.kind for finding in findings}

    assert "definite_zero_division" in kinds
    assert "async_blocking_time_sleep" in kinds
    assert "async_busy_loop" in kinds


def test_integration_auditor_finds_dependency_gaps_and_auto_wires():
    autopoiesis = _AutopoiesisStub()
    service = _ServiceStub()

    def resolver(name: str):
        if name == "autopoiesis":
            return autopoiesis
        if name == "demo_service":
            return service
        return None

    auditor = IntegrationAuditor(
        service_resolver=resolver,
        container_cls=_ContainerStub,
    )

    service_report = auditor.audit_service_graph()
    assert service_report["finding_count"] == 1
    assert service_report["dependency_gaps"][0]["metadata"]["dependency"] == "missing_dep"

    wire_report = auditor.auto_wire_autopoiesis()
    assert "demo_service" in wire_report["health_probes_added"]
    assert autopoiesis._health_fns["demo_service"]() == 1.0
    assert ("clear_cache", "demo_service") in autopoiesis.handlers
    assert ("restart", "demo_service") in autopoiesis.handlers


def test_runtime_watchdog_marks_missing_stability_guardian_unhealthy():
    auditor = RuntimeWatchdogAuditor(service_resolver=lambda _name: None)

    snapshot = auditor._stability_snapshot()

    assert snapshot["healthy"] is False
    assert snapshot["status"] == "unavailable"
    assert snapshot["required_probe_missing"] is True


def test_runtime_watchdog_marks_stability_guardian_without_report_unhealthy():
    guardian = SimpleNamespace(
        _report_history=[],
        get_health_summary=lambda: {
            "status": "initializing",
            "healthy": True,
            "message": "legacy optimistic startup",
        },
    )
    auditor = RuntimeWatchdogAuditor(
        service_resolver=lambda name: guardian if name == "stability_guardian" else None
    )

    snapshot = auditor._stability_snapshot()

    assert snapshot["healthy"] is False
    assert snapshot["status"] == "initializing"
    assert snapshot["required_probe_missing"] is True


def test_runtime_watchdog_marks_malformed_stability_report_unhealthy():
    guardian = SimpleNamespace(
        _report_history=[
            SimpleNamespace(
                checks=[
                    SimpleNamespace(name="kernel", healthy=True, message="ok"),
                ]
            )
        ],
    )
    auditor = RuntimeWatchdogAuditor(
        service_resolver=lambda name: guardian if name == "stability_guardian" else None
    )

    snapshot = auditor._stability_snapshot()

    assert snapshot["healthy"] is False
    assert snapshot["status"] == "malformed_report"
    assert snapshot["required_probe_missing"] is True


class _CodeRepairStub:
    def __init__(self):
        self.calls = []

    async def repair_bug(self, file_path, line_number, diagnosis):
        self.calls.append((file_path, line_number, diagnosis))
        fix = SimpleNamespace(confidence="high")
        return True, fix, {"success": True}


class _SelfModifierStub:
    def __init__(self):
        self.code_repair = _CodeRepairStub()
        self.applied = []

    async def apply_fix(self, proposal, force=False, test_results=None):
        self.applied.append((proposal, force, test_results))
        return True


def test_verifier_guided_patch_pipeline_uses_self_modifier(tmp_path):
    target = tmp_path / "core" / "module.py"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("value = 1\n", encoding="utf-8")

    modifier = _SelfModifierStub()
    pipeline = VerifierGuidedRepairPipeline(
        base_dir=tmp_path,
        service_resolver=lambda name: modifier if name == "self_modification_engine" else None,
    )

    result = __import__("asyncio").run(
        pipeline.attempt_repair(
            error_signature="ZeroDivisionError",
            stack_trace=f'Traceback\n  File "{target}", line 1, in demo\n',
            context={"message": "division exploded"},
        )
    )

    assert result["attempted"] is True
    assert result["applied"] is True
    assert modifier.code_repair.calls[0][0] == "core/module.py"
    assert modifier.code_repair.calls[0][1] == 1
    assert modifier.code_repair.calls[0][2]["observed_fault"]["statement_kind"] == "Assign"
    assert modifier.applied


# ── CP126 remediation regressions ───────────────────────────────────────────


def test_static_auditor_refuses_paths_outside_the_repository(tmp_path):
    """An absolute path used to be returned as-is, letting the auditor scan —
    and mint repair candidates for — files outside the repo entirely."""
    import pytest

    repo = tmp_path / "repo"
    (repo / "core").mkdir(parents=True)
    outside = tmp_path / "outside" / "secret.py"
    outside.parent.mkdir(parents=True)
    outside.write_text("x = 1\n", encoding="utf-8")

    auditor = StaticFaultAuditor(repo)

    with pytest.raises(ValueError, match="escapes the repository"):
        auditor._resolve_path(outside)
    with pytest.raises(ValueError, match="escapes the repository"):
        auditor._resolve_path("../outside/secret.py")
    # A legitimate in-repo path still resolves.
    assert auditor._resolve_path("core/thing.py") == (repo / "core" / "thing.py").resolve()


def test_repair_target_from_context_is_confined_to_the_repository(tmp_path):
    """A caller-supplied '../../' target was inserted with no containment check
    at all, and an absolute outside path raised an uncaught ValueError."""
    repo = tmp_path / "repo"
    repo.mkdir()
    pipeline = VerifierGuidedRepairPipeline(
        base_dir=repo, service_resolver=lambda name: None
    )

    escaped = pipeline._locate_target(
        "", context={"file_path": "../../etc/passwd", "line_number": 3}
    )
    assert escaped is None

    absolute = pipeline._locate_target(
        "", context={"file_path": str(tmp_path / "outside.py"), "line_number": 3}
    )
    assert absolute is None

    module = repo / "core" / "mod.py"
    module.parent.mkdir()
    module.write_text("\n" * 6 + "answer = 42\n", encoding="utf-8")
    inside = pipeline._locate_target(
        "", context={"file_path": "core/mod.py", "line_number": 7}
    )
    assert inside == ("core/mod.py", 7)


def test_repair_uses_the_innermost_recorded_source_before_wrapper_or_context(tmp_path):
    for module in ("wrapper", "fault", "fallback"):
        (tmp_path / f"{module}.py").write_text("result = 1\n", encoding="utf-8")
    pipeline = VerifierGuidedRepairPipeline(base_dir=tmp_path, service_resolver=lambda name: None)
    context = {"file_path": "fallback.py", "line_number": 1}
    trace = '  File "wrapper.py", line 1, in wrap\n  File "fault.py", line 1, in call'
    assert pipeline._locate_target(trace, context=context) == ("fault.py", 1)
    assert pipeline._locate_target(trace.replace('"fault.py", line 1', '"fault.py", line 2'), context=context) is None


def test_unavailable_watchdog_telemetry_reports_unknown_not_zero_risk():
    """Zero counts from unreadable instrumentation suppressed every finding, so
    the mesh reported a clean bill of health exactly when it had gone blind."""

    def _resolver(name):
        raise RuntimeError(f"{name} unavailable")

    auditor = RuntimeWatchdogAuditor(service_resolver=_resolver)
    snapshot = auditor._lock_watchdog_snapshot()

    assert snapshot["observed"] is False
    assert snapshot["active_count"] == 0   # still zero...
    # ...but the audit now says so out loud instead of staying silent.
    report = auditor.audit()
    kinds = {finding["kind"] for finding in report["findings"]}
    assert "telemetry_unavailable" in kinds
    assert report["threat_score"] > 0.0


def test_uninstrumented_service_is_not_scored_as_healthy():
    """0.55 sat in the healthy band, so a service exposing no health field was
    indistinguishable from a working one."""
    import core.adaptation.autonomous_resilience as module

    class _Opaque:
        def get_status(self):
            return {"some_unrelated_field": 1}

    module._reported_uninstrumented.clear()
    probe = IntegrationAuditor._health_probe_for(_Opaque())

    assert probe is not None
    assert probe().score is None
    # The gap was surfaced rather than silently absorbed.
    assert "_Opaque" in module._reported_uninstrumented


def test_component_health_takes_its_reading_from_a_zero_argument_owner_probe():
    class Component:
        def get_status(self):
            pytest.fail("general status must not stand in for the owner's health predicate")

        def is_healthy(self):
            return False

    probe = IntegrationAuditor._health_probe_for(Component())
    assert probe is not None and probe() == 0.30

    class PerEndpointComponent:
        def is_healthy(self, endpoint):
            pytest.fail("a per-endpoint predicate cannot be called as component health")

        def get_status(self):
            return {"health": 0.8}

    probe = IntegrationAuditor._health_probe_for(PerEndpointComponent())
    assert probe is not None and probe() == 0.8


def test_a_legacy_probe_preserves_a_measurement_expiry_and_source():
    from core.runtime.component_health import ComponentHealth

    measured = ComponentHealth(0.8, sampled_at=10.0, valid_until=20.0, measurement_source="observed work")

    class Component:
        def health_score(self):
            return measured

    probe = IntegrationAuditor._health_probe_for(Component())
    assert probe is not None and probe() is measured
    assert probe().current(now=20.0).score is None


@pytest.mark.parametrize("value", [-1, 1.01, float("inf"), 10**1000])
def test_health_outside_the_declared_scale_stays_unavailable(value):
    from core.runtime.component_health import ComponentHealth

    assert ComponentHealth.from_score(value).score is None
    with pytest.raises(ValueError, match="finite score"):
        ComponentHealth(value)


def test_a_future_health_sample_cannot_replace_fresh_measurement_history():
    import time

    from core.cognitive.autopoiesis import AutopoiesisEngine
    from core.runtime.component_health import ComponentHealth

    engine = AutopoiesisEngine()
    engine.register_component("clocked", lambda: None)
    now = time.monotonic()
    future = ComponentHealth(1.0, sampled_at=now + 3_600, valid_until=now + 7_200)
    assert not engine._collect_snapshots({"clocked": future})
    assert engine._component_observations["clocked"].sampled_at is None
    actual = ComponentHealth(0.7, sampled_at=now)
    assert engine._collect_snapshots({"clocked": actual})["clocked"].health == 0.7


def test_auto_wiring_never_builds_a_service_on_her_loop():
    """It runs every tick on her event loop. Live, 13 November 2026, resolving every registered name built the semantic
    runtime there; it wires only what is already built, and a service built later on the tick after."""
    autopoiesis = _AutopoiesisStub()
    built = {"demo_service": None}
    asked_to_build = []

    class _Container(_ContainerStub):
        @staticmethod
        def peek(name, default=None):
            return built.get(name) or default

    def resolver(name: str):
        if name == "autopoiesis":
            return autopoiesis
        asked_to_build.append(name)
        return _ServiceStub()

    auditor = IntegrationAuditor(service_resolver=resolver, container_cls=_Container)
    assert "demo_service" not in auditor.auto_wire_autopoiesis()["health_probes_added"]
    assert asked_to_build == []

    built["demo_service"] = _ServiceStub()
    assert "demo_service" in auditor.auto_wire_autopoiesis()["health_probes_added"]


def test_autopoiesis_does_not_watch_itself_as_one_of_its_own_parts():
    """LIVE 16 November 2026, 07:31 and 08:17 local: "HUMAN ESCALATION REQUIRED: component 'autopoiesis' has no
    automated repair registered for it". Wired in as its own part, its health was its vitality, the average of every
    part it watches, so any part's dip read as its own decline."""

    class _AutopoiesisWithVitality(_AutopoiesisStub):
        def get_vitality(self):
            return 0.79

    autopoiesis = _AutopoiesisWithVitality()
    service = _ServiceStub()

    class _Container:
        _aliases = {}
        _services = {"autopoiesis": SimpleNamespace(dependencies=[]),
                     "demo_service": SimpleNamespace(dependencies=[])}

    auditor = IntegrationAuditor(
        service_resolver=lambda name: {"autopoiesis": autopoiesis, "demo_service": service}.get(name),
        container_cls=_Container,
    )

    report = auditor.auto_wire_autopoiesis()

    assert "demo_service" in report["health_probes_added"]
    assert "autopoiesis" not in autopoiesis._health_fns
    assert not any(component == "autopoiesis" for _strategy, component in autopoiesis.handlers)


@pytest.mark.asyncio
async def test_load_asked_of_the_whole_of_her_is_shed_by_her_metabolism(monkeypatch):
    from core.ops.metabolic_monitor import MetabolicMonitor

    autopoiesis = _AutopoiesisStub()
    metabolism = MetabolicMonitor.__new__(MetabolicMonitor)
    shed = RecoveryEffect("owned cache", "bytes", 4096, "measured reclamation")
    monkeypatch.setattr(metabolism, "_measure_reclamation", lambda: shed)
    services = {"autopoiesis": autopoiesis, "metabolic_monitor": metabolism}

    class Container:
        _services = services

        @staticmethod
        def peek(name, default=None):
            return services.get(name, default)

    auditor = IntegrationAuditor(service_resolver=services.get, container_cls=Container)
    report = auditor.auto_wire_autopoiesis()
    assert report["repair_handlers_added"] == ["global:reduce_load"]
    assert await autopoiesis.handlers[("reduce_load", "global")]() is shed
    assert "global" not in autopoiesis._health_fns
    assert not auditor.auto_wire_autopoiesis()["repair_handlers_added"]


@pytest.mark.asyncio
async def test_a_declared_planner_repair_measures_the_actual_work_and_rejects_two_owners(monkeypatch):
    from core.cognitive.autopoiesis import AutopoiesisEngine
    from core.planning.planner import PlanCache

    class _HoldsPlans:
        """A service that declares a repair of the plans it caches, as the planner did until 15 December 2026."""

        def __init__(self):
            self.plan_cache = PlanCache()

        def recovery_actions(self):
            return (RecoveryAction(RepairStrategy.CLEAR_CACHE, self._recover_plan_cache),)

        async def _recover_plan_cache(self):
            before = len(self.plan_cache.cache)
            self.plan_cache.clear()
            return RecoveryEffect("planner cache", "entries", before - len(self.plan_cache.cache),
                                  "counted cache entries before and after clearing")

    engine = AutopoiesisEngine()
    monkeypatch.setattr(engine, "_request_governance_approval", lambda *_: True)
    planner = _HoldsPlans()
    planner.plan_cache.put("one", object())
    planner.plan_cache.put("two", object())
    services = {"autopoiesis": engine, "planner": planner}

    class Container:
        _services = services

        @staticmethod
        def peek(name, default=None):
            return services.get(name, default)

    auditor = IntegrationAuditor(service_resolver=services.get, container_cls=Container)
    assert auditor.auto_wire_autopoiesis()["repair_handlers_added"] == ["planner:clear_cache"]
    result = await engine.request_repair("planner", RepairStrategy.CLEAR_CACHE)
    assert result.success and result.effect.change == 2 and result.effect.unit == "entries"
    assert not planner.plan_cache.cache

    services["other"] = SimpleNamespace(recovery_actions=lambda: (
        RecoveryAction(RepairStrategy.CLEAR_CACHE, planner._recover_plan_cache, target="planner"),
    ))
    assert auditor.auto_wire_autopoiesis()["notes"] == ["planner:clear_cache has multiple declaring owners"]
    assert engine.repair_handler(RepairStrategy.CLEAR_CACHE, "planner") is None
    del services["other"]
    assert auditor.auto_wire_autopoiesis()["repair_handlers_added"] == ["planner:clear_cache"]


def test_her_metabolism_sheds_through_its_own_controls(monkeypatch):
    from core.ops.metabolic_monitor import MetabolicMonitor
    from core.runtime.recovery_effect import RecoveryEffect

    monitor = MetabolicMonitor.__new__(MetabolicMonitor)
    samples = []
    controls = []

    def sample(*, apply_pressure):
        samples.append(apply_pressure)
        return "now"

    def reclaim(snapshot):
        controls.append(snapshot)
        return RecoveryEffect("cache", "bytes", 4096, "one cache receipt")

    monkeypatch.setattr(monitor, "_sample_now", sample)
    monkeypatch.setattr(monitor, "_apply_pressure_controls", reclaim)
    assert monitor.reduce_load()
    assert samples == [False]
    assert controls == ["now"]


@pytest.mark.asyncio
async def test_rewire_stops_reading_and_repairing_the_replaced_service():
    from core.cognitive.autopoiesis import AutopoiesisEngine, RepairStrategy

    engine = AutopoiesisEngine()
    old = _ServiceStub()
    new = _ServiceStub()
    new.get_status = lambda: {"overall_healthy": False}
    services = {"autopoiesis": engine, "part": old}

    class Container:
        _services = services

        @staticmethod
        def peek(name, default=None):
            return services.get(name, default)

    auditor = IntegrationAuditor(service_resolver=services.get, container_cls=Container)
    auditor.auto_wire_autopoiesis()
    probe = engine.component_health_provider("part")
    repair = engine.repair_handler(RepairStrategy.CLEAR_CACHE, "part")
    assert probe() == 1.0
    engine._collect_snapshots()
    assert engine.get_component_health("part") == 1.0

    services["part"] = new
    assert probe().score is None
    with pytest.raises(RuntimeError, match="registration changed"):
        await repair()
    assert not old.cache_cleared

    report = auditor.auto_wire_autopoiesis()
    assert report["health_probes_added"] == ["part"]
    assert engine.get_component_health("part") is None
    engine._collect_snapshots()
    assert engine.get_component_health("part") == 0.35
    await engine.repair_handler(RepairStrategy.CLEAR_CACHE, "part")()
    assert new.cache_cleared and not old.cache_cleared


def test_rewire_only_removes_its_own_handlers_and_binds_a_new_monitor():
    from core.cognitive.autopoiesis import AutopoiesisEngine, RepairStrategy

    old_monitor = AutopoiesisEngine()
    new_monitor = AutopoiesisEngine()
    services = {"autopoiesis": old_monitor, "part": _ServiceStub()}

    class Container:
        _services = services

        @staticmethod
        def peek(name, default=None):
            return services.get(name, default)

    auditor = IntegrationAuditor(service_resolver=services.get, container_cls=Container)
    auditor.auto_wire_autopoiesis()

    def own_probe():
        return 0.9

    def own_repair():
        return True

    old_monitor.register_component("part", own_probe)
    old_monitor.register_repair_handler(RepairStrategy.CLEAR_CACHE, "part", own_repair)
    services["autopoiesis"] = new_monitor
    auditor.auto_wire_autopoiesis()
    assert old_monitor.component_health_provider("part") is own_probe
    assert old_monitor.repair_handler(RepairStrategy.CLEAR_CACHE, "part") is own_repair
    assert old_monitor.repair_handler(RepairStrategy.RESTART_COMPONENT, "part") is None
    assert new_monitor.component_health_provider("part")() == 1.0
    assert new_monitor.repair_handler(RepairStrategy.RESTART_COMPONENT, "part") is not None

    del services["part"]
    auditor.auto_wire_autopoiesis()
    assert new_monitor.component_health_provider("part") is None
    assert new_monitor.repair_handler(RepairStrategy.RESTART_COMPONENT, "part") is None


def test_metabolism_health_uses_only_a_current_successful_sample():
    import threading
    import time

    from core.ops.metabolic_monitor import MetabolicMonitor, MetabolismSnapshot

    monitor = MetabolicMonitor.__new__(MetabolicMonitor)
    monitor._lock = threading.Lock()
    monitor._interval = 5.0
    monitor._last_snapshot = None
    assert monitor.observe_health().score is None

    now = time.monotonic()
    monitor._last_snapshot = MetabolismSnapshot(16, 500, 51, 48, 0.3, 0.84, sampled_monotonic=now)
    fresh = monitor.observe_health()
    assert fresh.score == 0.84 and fresh.sampled_at == now and fresh.valid_until == now + 10
    monitor._last_snapshot.sampled_monotonic -= 20
    assert monitor.observe_health().score is None
    monitor._last_snapshot.fault = "sampling did not complete"
    monitor._last_snapshot.sample_valid = False
    assert monitor.observe_health().reason == "sampling did not complete"


@pytest.mark.asyncio
async def test_a_wired_memory_repair_observes_headroom_separately_from_reclaimed_bytes(monkeypatch, tmp_path):
    from core.adaptation.adaptive_immunity import AdaptiveImmuneSystem
    from core.cognitive.autopoiesis import AutopoiesisEngine
    from core.ops.metabolic_monitor import MetabolicMonitor
    from core.runtime.resource_observation import SimulatedResourceObserver

    memory = SimulatedResourceObserver(total_memory_bytes=1024**3, available_memory_bytes=128 * 1024**2)
    monkeypatch.setattr("core.runtime.resource_observation.get_resource_observer", lambda: memory)
    engine = AutopoiesisEngine()
    monkeypatch.setattr(engine, "_request_governance_approval", lambda *_: True)
    monitor = MetabolicMonitor.__new__(MetabolicMonitor)

    def reclaim():
        memory.configure_memory(available_bytes=256 * 1024**2)
        return RecoveryEffect("owned allocation", "bytes", 128 * 1024**2, "Reclaimed allocation.")

    monkeypatch.setattr(monitor, "_measure_reclamation", reclaim)
    services = {"autopoiesis": engine, "metabolic_monitor": monitor}

    class Container:
        _services = services
        @staticmethod
        def peek(name, default=None):
            return services.get(name, default)

    auditor = IntegrationAuditor(service_resolver=services.get, container_cls=Container)
    assert auditor.auto_wire_autopoiesis()["repair_handlers_added"] == ["global:reduce_load"]
    assert engine.component_health_provider("global") is None

    repair = await engine.request_repair("global", RepairStrategy.REDUCE_LOAD)
    assert repair.success and repair.effect.change == 128 * 1024**2
    assert (repair.health_before, repair.health_after) == (0.125, 0.25)
    held = await engine.observe_recovery_health(repair)
    assert held is not None and held.score == 0.25 and held.sampled_at > repair.finished_at_monotonic

    immune = AdaptiveImmuneSystem(state_dir=tmp_path)
    readings = await immune._sample_recovery_health(engine, repair)
    assert immune._verify_repair_success(
        raw_success=repair.success, health_before=repair.health_before, health_after=repair.health_after,
        health_samples=readings,
    )

    memory.configure_memory(observation_available=False)
    assert await engine.observe_recovery_health(repair) is None
