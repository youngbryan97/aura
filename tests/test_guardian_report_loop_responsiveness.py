"""A slow report sink must leave the runtime event loop available."""

import asyncio
import threading
from collections import deque
from dataclasses import replace

import pytest

from core.resilience import stability_guardian
from core.resilience.stability_guardian import StabilityGuardian, SystemHealthReport


def test_report_sink_runs_off_loop_and_is_awaited():
    async def exercise():
        entered = asyncio.Event()
        loop = asyncio.get_running_loop()
        release = threading.Event()
        observed = []
        loop_thread = threading.get_ident()
        report = SystemHealthReport(0, True, [], 0, 0, 0, 0, 0)

        class Guardian(StabilityGuardian):
            CHECK_INTERVAL_S = 0

            async def run_checks(self):
                self._running = False
                return report

            def _persist_report(self, value):
                observed.append((threading.get_ident(), value))
                loop.call_soon_threadsafe(entered.set)
                assert release.wait(2), "report sink blocked the event loop"

        guardian = Guardian.__new__(Guardian)
        guardian._running = True
        guardian._loop_lag_samples = deque()
        guardian._report_history = deque()
        task = asyncio.create_task(guardian._loop())
        try:
            await asyncio.wait_for(entered.wait(), 1)
            assert not task.done(), "persistence must be awaited"
            assert observed == [(observed[0][0], report)]
            assert observed[0][0] != loop_thread
        finally:
            release.set()
            await asyncio.wait_for(task, 3)
        assert list(guardian._report_history) == [report]

    asyncio.run(exercise())


@pytest.mark.asyncio
@pytest.mark.parametrize("observed", [True, False])
async def test_pressure_report_uses_one_worker_observation_without_mutating_memory(monkeypatch, observed):
    from core.runtime.resource_observation import (
        ComputeObservation,
        MemoryObservation,
        ObservationProvenance,
        ObservationSource,
    )

    provenance = ObservationProvenance(ObservationSource.SIMULATED, "guardian-pressure")
    total = 64 * 1024 ** 3
    memory = MemoryObservation(provenance, total, total // 20, total * 19 // 20, total // 20, 0, 95, 0, 0)
    cpu = ComputeObservation(provenance, cpu_percent=0, cpu_count=4, load_1m=0, cpu_percent_measured=False)
    memory = replace(memory, available=observed)
    loop_thread = threading.get_ident()
    readings = []

    def observe():
        readings.append(threading.get_ident())
        return memory, cpu

    guardian = StabilityGuardian.__new__(StabilityGuardian)
    guardian._extra_checks = []
    guardian._recent_tick_samples = lambda *_: []
    for method in (
        "_check_asyncio_tasks", "_check_lock_watchdog", "_check_tick_rate", "_check_state_integrity",
        "_check_state_repository_pressure", "_check_llm_circuit", "_check_db_connections",
        "_check_backup_maintenance", "_check_runtime_hygiene", "_check_background_tasks",
    ):
        monkeypatch.setattr(guardian, method, lambda: None)
    monkeypatch.setattr(stability_guardian, "_observe_host_load", observe)

    report = await guardian.run_checks()

    assert len(readings) == 1 and readings[0] != loop_thread
    assert not report.overall_healthy
    [check] = report.checks
    assert check.name == "memory" and not check.healthy
    assert check.severity == ("critical" if observed else "error")
    assert check.action_taken is None
    assert report.to_dict()["memory_pct"] == (95 if observed else None)
    assert report.to_dict()["cpu_pct"] is None


def test_guardian_health_requires_a_recent_report_from_the_running_task(monkeypatch):
    from types import SimpleNamespace

    guardian = StabilityGuardian.__new__(StabilityGuardian)
    guardian._running = True
    guardian._task = SimpleNamespace(done=lambda: False)
    guardian._report_history = deque()
    assert guardian.get_health_summary()["healthy"] is None

    now = 1000.0
    monkeypatch.setattr(stability_guardian.time, "monotonic", lambda: now)
    guardian._report_history.append(
        SystemHealthReport(1, True, [], 25, 1, 25, 0.1, 15, observed_monotonic=now),
    )
    assert guardian.get_health_summary()["healthy"] is True
    assert guardian.get_latest_report()["overall_healthy"] is True

    now += 2 * guardian.CHECK_INTERVAL_S + 1
    assert guardian.get_latest_report() is None
    assert guardian.get_health_summary()["status"] == "unknown"
    assert guardian.get_health_summary()["healthy"] is None

    guardian._report_history.append(
        SystemHealthReport(2, True, [], 25, 1, 25, 0.1, 15, observed_monotonic=now),
    )
    guardian._task.done = lambda: True
    assert guardian.get_latest_report() is None
    assert guardian.get_health_summary()["healthy"] is None
