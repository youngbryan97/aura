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
        return SimpleNamespace(attempts=("organ receipt",), reclaimed_bytes=8192)

    monkeypatch.setattr(resource_governor, "get_resource_governor", lambda: SimpleNamespace(reclaim=reclaim))
    monkeypatch.setattr(monitor, "_sample_now", lambda *, apply_pressure: _reading(90.0))
    assert (await monitor.recover_memory_pressure()).change == 8192
    assert actions == [resource_governor.EvictionTier.MODERATE]

    monkeypatch.setattr(monitor, "_sample_now", lambda *, apply_pressure: _reading(82.0))
    assert (await monitor.recover_memory_pressure()).change is None
    assert actions == [resource_governor.EvictionTier.MODERATE]
