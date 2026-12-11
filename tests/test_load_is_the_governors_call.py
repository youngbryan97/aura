"""Repair selection and eviction share the memory owner's pressure decision."""
from __future__ import annotations

import time
from types import SimpleNamespace

import numpy as np
import pytest

from core.adaptation.adaptive_immunity import (
    AdaptiveImmuneConfig,
    AdaptiveImmuneSystem,
    Antigen,
    CellKind,
    EffectorKind,
    ImmuneCell,
)
from core.ops.metabolic_monitor import MetabolicMonitor, MetabolismSnapshot
from core.resource import resource_governor
from core.runtime import oom_policy


def _loaded_antigen() -> Antigen:
    return Antigen(antigen_id="ag_load", subsystem="runtime_engine", vector=np.zeros(16, dtype=np.float32),
                   danger=0.3, subsystem_need=0.5, threat_probability=0.5, resource_pressure=0.82, error_load=0.1,
                   health_pressure=0.1, temporal_pressure=0.1, recurrence_pressure=0.1, error_signature="pressure")


def _chosen(tmp_path, monkeypatch, monitor, *, best_effector=None):
    immune = AdaptiveImmuneSystem(config=AdaptiveImmuneConfig(population_size=1, max_population=4,
                                                              dream_every_observations=100),
                                  state_dir=tmp_path, rng_seed=7)
    monkeypatch.setattr(immune, "_get_service", lambda name: monitor if name == "metabolic_monitor" else None)
    antigen = _loaded_antigen()
    cell = ImmuneCell(cell_id="b", lineage_id="b_lineage", kind=CellKind.B, receptor=antigen.vector.copy(),
                      subsystem_scope="runtime_engine", persistence=0.8, fitness=0.4, best_effector=best_effector)
    return immune._emit_artifact(cell, antigen, affinity=1.0, activation=0.9)


def _reading(ram_percent: float, *, sampled_monotonic: float | None = None) -> MetabolismSnapshot:
    return MetabolismSnapshot(
        cpu_percent=90.0, ram_rss_mb=10_000.0, ram_percent=ram_percent, disk_usage_percent=98.0,
        llm_latency_avg=1.0, health_score=0.18, pressure_state="critical",
        sampled_monotonic=time.monotonic() if sampled_monotonic is None else sampled_monotonic,
    )


@pytest.mark.parametrize("source", ["absent", "stale", "healthy_memory"])
def test_prior_load_success_does_not_authorize_a_new_repair(tmp_path, monkeypatch, source):
    monitor = MetabolicMonitor(ram_threshold_mb=40_000)
    if source == "stale":
        monitor._last_snapshot = _reading(97.0, sampled_monotonic=time.monotonic() - 60.0)
    elif source == "healthy_memory":
        monitor._last_snapshot = _reading(82.0)
    assert _chosen(tmp_path, monkeypatch, monitor, best_effector=EffectorKind.REDUCE_LOAD) is None


def test_measured_load_targets_the_registered_global_repair(tmp_path, monkeypatch):
    monitor = MetabolicMonitor(ram_threshold_mb=40_000)
    monitor._last_snapshot = _reading(90.0)
    artifact = _chosen(tmp_path, monkeypatch, monitor)

    assert artifact.kind is EffectorKind.REDUCE_LOAD
    assert artifact.component == "global"


@pytest.mark.asyncio
async def test_memory_repair_uses_fresh_memory_tier_and_measures_its_effect(monkeypatch):
    monitor = MetabolicMonitor(ram_threshold_mb=40_000)
    monitor._last_snapshot = _reading(97.0)
    assert monitor.observe_memory_reclamation_tier() is resource_governor.EvictionTier.AGGRESSIVE

    actions = []

    def reclaim(tier):
        actions.append(tier)
        receipt = oom_policy.ShedEvent(time.time(), "owned cache", 1, 8192, "simulated pressure")
        return resource_governor.EvictionOutcome(0, (receipt,))

    monkeypatch.setattr(resource_governor, "get_resource_governor", lambda: SimpleNamespace(reclaim=reclaim))
    monkeypatch.setattr(monitor, "_sample_now", lambda *, apply_pressure: _reading(90.0))
    assert (await monitor.recover_memory_pressure()).change == 8192
    assert actions == [resource_governor.EvictionTier.MODERATE]

    monkeypatch.setattr(monitor, "_sample_now", lambda *, apply_pressure: _reading(82.0))
    assert (await monitor.recover_memory_pressure()).change is None
    assert actions == [resource_governor.EvictionTier.MODERATE]


@pytest.mark.asyncio
async def test_unreadable_host_memory_cannot_authorize_a_pressure_repair(monkeypatch):
    from core.runtime.resource_observation import SimulatedResourceObserver, resource_observer_scope

    observer = SimulatedResourceObserver(total_memory_bytes=2**36, available_memory_bytes=2**32)
    monitor = MetabolicMonitor(ram_threshold_mb=40_000)
    monitor._last_snapshot = _reading(97.0)
    monkeypatch.setattr(monitor, "_sync_registry", lambda _: None)
    calls = []
    governor = SimpleNamespace(reclaim=calls.append)
    monkeypatch.setattr(resource_governor, "get_resource_governor", lambda: governor)

    observer.configure_memory(observation_available=False)
    with resource_observer_scope(observer):
        result = await monitor.recover_memory_pressure()

    assert not calls
    assert result.change is None and "unavailable" in result.detail
    assert monitor.observe_health().score is None
    assert monitor.observe_memory_reclamation_tier() is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("footprint_after", "reported_release", "expected_release"),
    [(None, 0, None), ("failed", 0, None), (4096, 0, 0), (0, 0, 4096), (None, 1024, 1024)],
)
async def test_repair_credit_keeps_missing_organ_measurements_distinct(
    monkeypatch, footprint_after, reported_release, expected_release,
):
    from core.cognitive.autopoiesis import AutopoiesisEngine
    from core.runtime.resource_observation import SimulatedResourceObserver
    from core.runtime.taint import TaintFlag

    memory = SimulatedResourceObserver(total_memory_bytes=2**30, available_memory_bytes=2**26)
    monkeypatch.setattr("core.runtime.resource_observation.get_resource_observer", lambda: memory)
    governor = resource_governor.ResourceGovernor(observer=memory)
    monkeypatch.setattr(resource_governor, "get_resource_governor", lambda: governor)
    policy = oom_policy.OomPolicy()
    monkeypatch.setattr(oom_policy, "get_oom_policy", lambda: policy)
    monkeypatch.setattr(oom_policy, "_append_shed_log", lambda _event: None)
    flags = []
    monkeypatch.setattr(oom_policy, "taint", lambda flag, *_args, **_kwargs: flags.append(flag))
    attempted = False

    def footprint():
        if not attempted:
            return 4096
        if footprint_after == "failed":
            raise OSError("allocation observer lost")
        return footprint_after

    def shed():
        nonlocal attempted
        if attempted:
            return 0
        attempted = True
        return reported_release

    policy.register("owned cache", footprint=footprint, shed=shed)
    monitor = MetabolicMonitor(ram_threshold_mb=40_000)
    monkeypatch.setattr(monitor, "_sample_now", lambda *, apply_pressure: _reading(90.0))
    engine = AutopoiesisEngine()
    monkeypatch.setattr(engine, "_request_governance_approval", lambda *_args: True)
    (action,) = monitor.recovery_actions()
    engine.register_repair_handler(action.strategy, action.target, action.perform, measure=action.measure)

    repair = await engine.request_repair(action.target, action.strategy)

    receipt, *follow_ups = policy.events()
    improved = expected_release is not None and expected_release > 0
    assert receipt.to_dict()["freed_bytes"] == expected_release
    assert receipt.reclaimed is improved
    assert not any(event.reclaimed for event in follow_ups)
    assert flags == ([TaintFlag.OOM_SHED] if improved else [])
    assert repair.effect is not None and repair.effect.change == expected_release
    assert repair.success is improved
    assert repair.evidence_unavailable is (expected_release is None)
    assert engine._strategy_success[action.strategy] == ([] if expected_release is None else [improved])


@pytest.mark.parametrize(
    ("after_percent", "freed_bytes", "after_at", "event_at", "expected"),
    [(85.0, 8192, 12.0, 11.0, True), (91.0, None, 12.0, 11.0, False),
     (95.0, 8192, 12.0, 11.0, False), (85.0, 8192, 10.0, 11.0, False),
     (85.0, 8192, 12.0, 9.0, False), (85.0, 8192, 12.0, 13.0, False)],
)
def test_allostasis_receives_only_observed_reclamation(
    monkeypatch, after_percent, freed_bytes, after_at, event_at, expected,
):
    from core.container import ServiceContainer
    from core.runtime.resource_observation import ObservationProvenance, ObservationSource

    def reading(percent, at):
        return SimpleNamespace(
            percent=percent, available=True, total_bytes=2**36, available_bytes=2**32,
            provenance=ObservationProvenance(ObservationSource.HOST, "", captured_at=at),
        )

    values = iter((reading(95.0, 10.0), reading(after_percent, after_at)))
    record = []

    def observe_measured_relief(**evidence):
        if evidence["after"] < evidence["before"]:
            record.append(evidence)

    monkeypatch.setattr(ServiceContainer, "peek", lambda name, default=None: (
        SimpleNamespace(observe_measured_relief=observe_measured_relief) if name == "allostasis_engine" else default
    ))
    shed = oom_policy.ShedEvent(event_at, "owned cache", 1, freed_bytes, "pressure")
    monkeypatch.setattr(oom_policy, "get_oom_policy", lambda: SimpleNamespace(shed_until=lambda **_: [shed]))
    governor = resource_governor.ResourceGovernor(observer=SimpleNamespace(memory=lambda: next(values)))
    assert governor._shed_the_order(resource_governor.EvictionTier.SOFT) == (shed,)
    assert bool(record) is expected
    if record:
        assert record == [{
            "vital": "memory_pct", "before": 95.0, "after": 85.0,
            "started_at": 10.0, "observed_at": 12.0, "action": "memory reclamation",
        }]
