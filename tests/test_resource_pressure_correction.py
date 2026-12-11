from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest

from core.resilience.memory_governor import MemoryGovernor, ProcessMemorySample


class _Process:
    def __init__(self, pid: int, cmdline: list[str] | None = None, rss_mb: float = 64.0):
        self.pid = pid
        self._cmdline = cmdline or [
            "python",
            "-c",
            "from multiprocessing.spawn import spawn_main",
        ]
        self._rss = int(rss_mb * 1024 * 1024)

    def is_alive(self) -> bool:
        return True

    def as_dict(self, attrs=None):
        return {
            "pid": self.pid,
            "name": "python",
            "cmdline": self._cmdline,
            "memory_info": SimpleNamespace(rss=self._rss),
        }


def _client(process: _Process, state: str = "ready", initialized: bool = True):
    return SimpleNamespace(
        _process=process,
        _lane_state=state,
        _init_done=initialized,
        _warmup_in_flight=state == "warming",
    )


def test_registered_spawn_main_worker_is_counted_exactly_once(monkeypatch):
    governor = MemoryGovernor(SimpleNamespace())
    worker = _Process(111)
    unrelated = _Process(222)
    governor._proc = SimpleNamespace(children=lambda recursive=True: [worker, worker, unrelated])
    # Mirror the real module's surface: the governor reads the registry
    # through clients_snapshot(), which exists because iterating _CLIENTS
    # directly raised "dictionary changed size during iteration" live. A fake
    # exposing only _CLIENTS reads as an EMPTY registry, so the governor
    # correctly finds no worker to protect and this test failed against a
    # double that no longer resembles what it stands in for.
    _fake_client = _client(worker)
    fake_module = SimpleNamespace(
        _CLIENTS={"/models/32b": _fake_client},
        clients_snapshot=lambda: [("/models/32b", _fake_client)],
    )
    monkeypatch.setitem(sys.modules, "core.brain.llm.mlx_client", fake_module)

    managed = list(governor._iter_managed_runtime_processes())

    assert [process.info["pid"] for process in managed] == [111]


def test_process_tree_reports_missing_members_and_keeps_its_measured_lower_bound(monkeypatch):
    from core.resilience import memory_governor

    governor = MemoryGovernor(SimpleNamespace())
    children = [_Process(42), _Process(1), _Process(1), _Process(2)]
    governor._proc = SimpleNamespace(pid=42, children=lambda recursive: children)
    calls = []
    readings = {42: 2, 1: 11, 2: 9}

    def measure(pid):
        calls.append(pid)
        if pid not in readings:
            raise PermissionError("process sampling denied")
        return readings[pid] * 1024**3

    monkeypatch.setattr(memory_governor, "process_memory_bytes", measure)
    sample = governor._sample_rss_sync()
    assert calls == [42, 1, 2]
    assert sample == ProcessMemorySample(2048.0, 20 * 1024.0, 22 * 1024.0, frozenset())
    assert sample.complete

    del readings[2]
    partial = governor._sample_rss_sync()
    assert not partial.complete
    assert partial == ProcessMemorySample(2048.0, None, 13 * 1024.0, frozenset())


def test_unavailable_process_inventory_preserves_last_observed_worker_set(monkeypatch):
    from core.resilience import memory_governor

    governor = MemoryGovernor(SimpleNamespace())
    worker = _Process(1)
    inventory = [worker]

    def children(recursive):
        if inventory is None:
            raise PermissionError("process inventory denied")
        return inventory

    governor._proc = SimpleNamespace(pid=42, children=children)
    governor._worker_pids_in_the_tree = lambda children: frozenset(p.pid for p in children)
    monkeypatch.setattr(memory_governor, "process_memory_bytes", lambda pid: 2**30)
    sample = governor._sample_rss_sync()
    assert sample.complete and sample.worker_pids == {worker.pid}
    assert governor._sampled_worker_pids == set()
    governor._update_runaway_lifecycle(1.0, worker_pids=sample.worker_pids)

    inventory = None
    missing = governor._sample_rss_sync()
    assert not missing.complete and missing.worker_pids is None
    governor._update_runaway_lifecycle(2.0, worker_pids=missing.worker_pids)
    assert governor._sampled_worker_pids == {worker.pid}

    inventory = []
    empty = governor._sample_rss_sync()
    assert empty.complete and empty.worker_pids == set()
    assert governor._sampled_worker_pids == {worker.pid}
    governor._update_runaway_lifecycle(3.0, worker_pids=empty.worker_pids)
    assert governor._sampled_worker_pids == set()


def test_a_worker_missing_during_the_sample_contributes_no_allocation():
    from core.resilience import memory_governor

    governor = MemoryGovernor(SimpleNamespace())
    worker = _Process(81)
    governor._proc = SimpleNamespace(pid=42, children=lambda **_: [worker])
    governor._worker_pids_in_the_tree = lambda _: frozenset({81})

    def measure(pid):
        if pid == worker.pid:
            raise memory_governor.psutil.NoSuchProcess(pid)
        return 2**30

    from unittest.mock import patch

    with patch.object(memory_governor, "process_memory_bytes", measure):
        sample = governor._sample_rss_sync()
    assert sample == ProcessMemorySample(1024.0, 0.0, 1024.0, frozenset())


@pytest.mark.asyncio
async def test_missing_sensors_cannot_create_pressure_or_a_trend_but_lower_bound_can(monkeypatch):
    from unittest.mock import AsyncMock

    from core.resilience import memory_governor

    governor = MemoryGovernor(SimpleNamespace())
    governor._model_lifecycle_snapshot = lambda: {"state": "steady", "allocation_identity": ()}
    governor._sample_rss_sync = lambda: ProcessMemorySample(None, None, 0.0)
    governor._shed_idle_worker_owner = AsyncMock(return_value=False)
    governor._critical_cleanup = AsyncMock()
    unavailable = SimpleNamespace(available=False)
    monkeypatch.setattr(memory_governor, "get_resource_observer",
                        lambda: SimpleNamespace(memory=lambda **_: unavailable))
    await governor._enforce_policy()

    assert governor._last_policy_sample["system_percent"] is None
    assert governor._last_policy_sample["managed_rss_mb"] is None
    assert governor._last_policy_sample["runaway"]["state"] == "unknown"
    assert governor._runaway.assess().samples == 0
    governor._critical_cleanup.assert_not_awaited()

    measured = governor.threshold_critical + 1.0
    governor._sample_rss_sync = lambda: ProcessMemorySample(measured, None, measured)
    governor._last_critical_action_time = -governor.critical_cooldown_s
    await governor._enforce_policy()
    assert governor._last_policy_sample["managed_rss_lower_bound_mb"] == measured
    assert governor._last_policy_sample["runaway"]["state"] == "unknown"
    governor._critical_cleanup.assert_awaited_once()


def test_model_lifecycle_resets_and_settles_before_new_trend_epoch(monkeypatch):
    governor = MemoryGovernor(SimpleNamespace())
    governor._model_settling_s = 120.0
    snapshots = iter(
        [
            {
                "state": "model_loading",
                "allocation_identity": (("/models/32b", 111, "warming", False),),
            },
            {
                "state": "steady",
                "allocation_identity": (("/models/32b", 111, "ready", True),),
            },
            {
                "state": "steady",
                "allocation_identity": (("/models/32b", 111, "ready", True),),
            },
        ]
    )
    monkeypatch.setattr(governor, "_model_lifecycle_snapshot", lambda: next(snapshots))
    governor._runaway.observe(10_000.0, now=1.0)

    assert governor._update_runaway_lifecycle(10.0) == ("model_loading", True)
    during_load = governor._runaway.assess(now=10.0)
    assert during_load.samples == 0 and during_load.state == "provisional"
    assert "model_loading" in during_load.reason
    assert governor._update_runaway_lifecycle(20.0) == ("settling", True)
    after_load = governor._runaway.assess(now=20.0)
    assert after_load.samples == 0 and after_load.state == "provisional"
    assert "steady" in after_load.reason
    assert governor._update_runaway_lifecycle(141.0) == ("steady", False)


@pytest.mark.asyncio
async def test_absolute_critical_cleanup_remains_active_during_model_load(monkeypatch):
    governor = MemoryGovernor(SimpleNamespace())
    measured = governor.threshold_critical + 1.0
    governor._sample_rss_sync = lambda: ProcessMemorySample(1000.0, measured - 1000.0, measured)
    governor._model_lifecycle_snapshot = lambda: {
        "state": "model_loading",
        "allocation_identity": (("/models/32b", 111, "warming", False),),
    }
    governor._iter_managed_runtime_processes = lambda: iter(())
    calls: list[str] = []

    async def _cleanup(reason="memory_pressure"):
        calls.append(reason)

    governor._critical_cleanup = _cleanup
    governor._system_pressure_percent = lambda: 50.0

    await governor._enforce_policy()

    assert calls
    assert governor._last_policy_sample["trend_provisional"] is True
    assert governor._last_policy_sample["runaway"]["state"] == "provisional"


@pytest.mark.asyncio
async def test_only_cleanup_that_ran_is_counted_by_the_governor(monkeypatch):
    from unittest.mock import Mock

    from core.resilience import memory_governor

    monkeypatch.setattr(memory_governor, "record_degradation", Mock())
    governor = MemoryGovernor(SimpleNamespace())
    observer = Mock()
    monkeypatch.setattr(governor, "_runaway", observer)
    await governor._prune_memory()
    governor._record_degradation(RuntimeError("inventory unavailable"), action="skipped inventory")
    observer.record_mitigation.assert_not_called()

    prune = Mock(return_value=0)
    governor.orchestrator.memory_manager = SimpleNamespace(vector=SimpleNamespace(prune_low_salience=prune))
    await governor._prune_memory()
    prune.assert_called_once()
    observer.record_mitigation.assert_called_once()
    assert governor._cleanup_events[-1]["performed_cleanup"]


@pytest.mark.asyncio
async def test_critical_pressure_uses_idle_ownership_and_rechecks_after_release(monkeypatch):
    from unittest.mock import AsyncMock, Mock

    from core.resilience import memory_governor

    def worker(pid, *, busy=False):
        process = SimpleNamespace(pid=pid, is_alive=Mock(return_value=True), kill=Mock())

        async def unload(_reason, *, expected_process):
            assert expected_process is process
            if busy:
                return False
            process._closed = True
            process.is_alive.reset_mock()
            process.is_alive.side_effect = ValueError("process object is closed")
            return True

        return SimpleNamespace(_process=process, unload_idle_worker=AsyncMock(side_effect=unload))

    primary, ladder, active, idle, second_idle = (
        worker(10), worker(20), worker(30, busy=True), worker(40), worker(50),
    )
    module = SimpleNamespace(clients_snapshot=lambda: [
        ("primary", primary), ("fallback", ladder), ("active", active), ("idle", idle), ("second", second_idle),
    ])
    monkeypatch.setitem(sys.modules, "core.brain.llm.mlx_client", module)
    gate = SimpleNamespace(_mlx_client=primary, _fallback_ladder_paths=lambda: frozenset({"fallback"}))
    monkeypatch.setattr(memory_governor, "resolve_inference_gate", lambda **_: gate)
    governor = MemoryGovernor(SimpleNamespace())
    measured = governor.threshold_critical + 1.0
    governor._sample_rss_sync = lambda: ProcessMemorySample(1000.0, measured - 1000.0, measured)
    governor._system_pressure_percent = lambda: 88.0
    governor._last_critical_action_time = -governor.critical_cooldown_s
    governor._her_own_model_pids = lambda: {10}
    governor._critical_cleanup = AsyncMock()
    governor._still_critical = AsyncMock(return_value=(False, 80.0, 1000.0))
    await governor._enforce_policy()

    active.unload_idle_worker.assert_awaited_once()
    idle.unload_idle_worker.assert_awaited_once()
    assert idle._process._closed
    idle._process.is_alive.assert_not_called()
    governor._still_critical.assert_awaited_once()
    governor._critical_cleanup.assert_not_awaited()
    for protected in (primary, ladder, second_idle):
        protected.unload_idle_worker.assert_not_awaited()
    for client in (primary, ladder, idle, active, second_idle):
        client._process.kill.assert_not_called()


@pytest.mark.asyncio
async def test_critical_pressure_reclaims_cache_without_killing_an_unowned_worker(monkeypatch):
    from unittest.mock import AsyncMock, Mock

    from core.container import ServiceContainer
    from core.resilience import memory_governor

    root = SimpleNamespace(force_compiler_wake=Mock())
    monkeypatch.setattr(ServiceContainer, "get", lambda name, default=None: root
                        if name == "platform_root" else default)
    following = Mock(return_value=SimpleNamespace(
        observation_available=True, critical=True, level="critical", process_rss_gb=52.2,
    ))
    monkeypatch.setattr(memory_governor, "get_memory_pressure_snapshot", following)
    router = SimpleNamespace(unload_models=AsyncMock())
    nucleus = SimpleNamespace(unload_models=AsyncMock())
    governor = MemoryGovernor(SimpleNamespace(llm_router=router, cognitive_engine=SimpleNamespace(nucleus=nucleus)))
    worker = SimpleNamespace(kill=Mock())
    governor._iter_managed_runtime_processes = lambda: iter((worker,))
    governor._prune_memory = AsyncMock(return_value={})
    gate = SimpleNamespace(
        _shed_background_workers_for_memory_pressure=AsyncMock(),
        last_shed_receipt=Mock(side_effect=[{}, {"reason": "protected_foreground_shed", "shed": 1}]),
    )
    reclaim = Mock(return_value=True)
    monkeypatch.setattr("core.runtime.mlx_memory_guard.reclaim_resident_mlx_cache", reclaim)
    monkeypatch.setattr(memory_governor, "resolve_inference_gate", lambda **_: gate)
    await governor._critical_cleanup()
    worker.kill.assert_not_called()
    router.unload_models.assert_not_awaited()
    nucleus.unload_models.assert_not_awaited()
    reclaim.assert_called_once()
    governor._prune_memory.assert_awaited_once()
    gate._shed_background_workers_for_memory_pressure.assert_awaited_once_with(reason="protected_foreground_shed")
    outcome = governor._cleanup_events[-1]
    assert "'background_workers_shed': 1" in outcome["detail"]
    assert outcome["status"] == "still_critical"
    assert "52.20 GB" in outcome["detail"]
    following.assert_called_once_with(force_refresh=True)
    root.force_compiler_wake.assert_not_called()

    await governor._critical_cleanup(reason="shutdown")
    worker.kill.assert_called_once()
    following.assert_called_once()
    root.force_compiler_wake.assert_not_called()


@pytest.mark.asyncio
async def test_a_runaway_says_which_part_grew_and_what_each_worker_holds(monkeypatch, caplog):
    """LIVE 16 November 2026, 07:23 local: "RUNAWAY [managed_rss_mb]: growing 26559.4/h now ... projected to breach
    ceiling 49152 in 15min" refused her consequential work, settled four minutes later, and nothing said what had grown."""
    from core.resilience import memory_governor

    governor = MemoryGovernor(SimpleNamespace())
    governor._reset_trend()
    worker = _Process(111)
    clock = [1_800_000_000.0]
    monkeypatch.setattr(memory_governor, "time", SimpleNamespace(
        time=lambda: clock[0], monotonic=lambda: clock[0], monotonic_ns=lambda: int(clock[0] * 10**9),
    ))
    monkeypatch.setitem(sys.modules, "core.brain.llm.mlx_client", SimpleNamespace(
        _CLIENTS={}, clients_snapshot=lambda: [("/models/Aura-Qwen3.8-27B", _client(worker))]))
    workers_mb = [38_000.0]
    monkeypatch.setattr(governor, "_iter_managed_runtime_processes",
                        lambda: iter([SimpleNamespace(info={"pid": 111})]))
    monkeypatch.setattr(memory_governor, "process_memory_bytes", lambda pid: int(workers_mb[0] * 1024 * 1024))
    governor._runaway.policy.ceiling = 49_152.0

    verdicts = []
    with caplog.at_level("CRITICAL", logger=memory_governor.logger.name):
        for minute in range(30):
            if minute >= 20:
                workers_mb[0] += 500.0  # 30 GB an hour, in her workers; her own process holds still
            verdicts.append(await governor._observe_trend(2_000.0, workers_mb[0]))
            clock[0] += 60.0

    assert any(verdict.is_runaway() for verdict in verdicts)
    said = [record.getMessage() for record in caplog.records if "what grew" in record.getMessage()]
    assert len(said) == 1, "said once, when the runaway is first called"
    assert "her own process +0 MB" in said[0] and "Aura-Qwen3.8-27B" in said[0]
    assert "her workers and other children +" in said[0] and "her workers and other children +0 MB" not in said[0]
    governor._reset_trend()


def test_lane_recovery_and_dead_warmup_do_not_reset_resident_rss_history(monkeypatch):
    governor = MemoryGovernor(SimpleNamespace())
    governor._model_settling_s = 120.0
    resident = _client(_Process(111))
    dead = _client(SimpleNamespace(pid=222, is_alive=lambda: False), "warming", False)
    fake_module = SimpleNamespace(clients_snapshot=lambda: [
        ("/models/resident", resident), ("/models/exited", dead),
    ])
    monkeypatch.setitem(sys.modules, "core.brain.llm.mlx_client", fake_module)
    governor._update_runaway_lifecycle(10.0)
    assert governor._update_runaway_lifecycle(140.0) == ("steady", False)
    governor._runaway.observe(20_000.0, now=140.0)
    resident._lane_state = "recovering"
    resident._warmup_in_flight = True
    assert governor._update_runaway_lifecycle(180.0) == ("steady", False)
    assert governor._runaway.assess(now=180.0).samples == 1
    resident._process = _Process(333)
    resident._init_done = False
    assert governor._update_runaway_lifecycle(200.0) == ("model_loading", True)
    assert governor._runaway.assess(now=200.0).samples == 0
    governor._reset_trend()


def test_a_worker_her_registry_does_not_hold_is_a_load_and_not_a_runaway(monkeypatch):
    """LIVE 27 November 2026 her brainstem's worker, started by a client her registry does not hold, loaded 12.9 GB
    with no lifecycle boundary in the governor, and its load was called a runaway 16 times that day."""
    governor = MemoryGovernor(SimpleNamespace())
    governor._model_settling_s = 120.0
    steady = {"state": "steady", "allocation_identity": (("/models/cortex", 111, "ready", True),)}
    monkeypatch.setattr(governor, "_model_lifecycle_snapshot", lambda: dict(steady))
    governor._sampled_worker_pids = frozenset({111})
    governor._update_runaway_lifecycle(1.0)
    governor._update_runaway_lifecycle(200.0)
    governor._runaway.observe(20_000.0, now=200.0)
    assert governor._update_runaway_lifecycle(300.0) == ("steady", False)
    governor._sampled_worker_pids = frozenset({111, 222})  # her brainstem's worker, which her registry does not hold
    assert governor._update_runaway_lifecycle(310.0) == ("settling", True)
    assert governor._runaway.assess(now=310.0).samples == 0, "its load starts a new trend"


def test_only_declared_model_workers_restart_the_allocation_baseline(monkeypatch):
    from core.runtime import subprocess_gateway
    from core.runtime.process_privilege import ProcessRole

    governor = MemoryGovernor(SimpleNamespace())
    model = SimpleNamespace(pid=222, role=ProcessRole.MODEL_WORKER)
    coordinator = SimpleNamespace(pid=333, role=ProcessRole.UNTRUSTED_CODE)
    unrelated = SimpleNamespace(pid=444)
    monkeypatch.setattr(subprocess_gateway.mp, "active_children", lambda: [model, coordinator])
    monkeypatch.setattr(subprocess_gateway, "python_process_role", lambda process: process.role)
    monkeypatch.setattr(governor, "_registered_mlx_worker_pids", set)

    assert governor._worker_pids_in_the_tree([model, coordinator, unrelated]) == frozenset({222})


def test_unavailable_model_lifecycle_preserves_the_last_observed_baseline(monkeypatch):
    governor = MemoryGovernor(SimpleNamespace())
    governor._model_settling_s = 0.0
    available = {"state": "steady", "allocation_identity": (("model", 111),)}
    readings = iter((available, {}, available))
    monkeypatch.setattr(governor, "_model_lifecycle_snapshot", lambda: next(readings))
    governor._reset_trend()
    assert governor._update_runaway_lifecycle(1.0) == ("steady", False)
    governor._runaway.observe(20_000.0, now=1.0)

    assert governor._update_runaway_lifecycle(2.0) == ("unavailable", True)
    assert governor._update_runaway_lifecycle(3.0) == ("steady", False)
    assert governor._runaway.assess(now=3.0).samples == 1
