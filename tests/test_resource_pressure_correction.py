from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest

from core.resilience.memory_governor import MemoryGovernor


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


def test_canonical_process_tree_includes_root_exactly_once(monkeypatch):
    governor = MemoryGovernor(SimpleNamespace())
    governor._proc = SimpleNamespace(pid=42)
    monkeypatch.setattr(
        "core.resilience.memory_governor.process_memory_bytes",
        lambda _pid: 2 * 1024**3,
    )
    monkeypatch.setattr(
        "core.resilience.memory_governor.get_memory_pressure_snapshot",
        lambda force_refresh=True: SimpleNamespace(process_rss_gb=22.0),
    )

    core_mb, runtime_mb = governor._sample_rss_sync()

    assert core_mb == 2048.0
    assert runtime_mb == 20 * 1024.0
    assert core_mb + runtime_mb == 22 * 1024.0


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
    assert governor._runaway.assess(now=10.0).samples == 0
    assert governor._update_runaway_lifecycle(20.0) == ("settling", True)
    assert governor._runaway.assess(now=20.0).samples == 0
    assert governor._update_runaway_lifecycle(141.0) == ("steady", False)


@pytest.mark.asyncio
async def test_absolute_critical_cleanup_remains_active_during_model_load(monkeypatch):
    governor = MemoryGovernor(SimpleNamespace())
    governor._sample_rss_sync = lambda: (1000.0, governor.threshold_critical + 1.0)
    governor._model_lifecycle_snapshot = lambda: {
        "state": "model_loading",
        "allocation_identity": (("/models/32b", 111, "warming", False),),
    }
    governor._iter_managed_runtime_processes = lambda: iter(())
    calls: list[str] = []

    async def _cleanup(reason="memory_pressure"):
        calls.append(reason)

    governor._critical_cleanup = _cleanup
    monkeypatch.setattr(
        "core.utils.memory_monitor.AppleSiliconMemoryMonitor._get_pressure_sysctl",
        lambda _self: 50.0,
    )

    await governor._enforce_policy()

    assert calls
    assert governor._last_policy_sample["trend_provisional"] is True
    assert governor._last_policy_sample["runaway"]["state"] == "provisional"


class _Worker:
    """A managed MLX worker as the governor's sweep sees one: idle, and killed only if chosen."""

    def __init__(self, pid: int, killed: list[int]):
        self.info = {"pid": pid, "name": "python", "cmdline": ["python", "mlx_worker.py"]}
        self._killed = killed

    def cpu_percent(self, interval=None):
        return 0.0

    def kill(self):
        self._killed.append(self.info["pid"])


@pytest.mark.asyncio
async def test_the_idle_sweep_sheds_the_others_and_keeps_her_own_model(monkeypatch):
    """LIVE 2026-10-21: memory went critical while she watched a video with Bryan; the idle sweep killed her model
    (0% CPU between two remarks) and the full cleanup ran without looking again, so the watching had nothing to speak
    with. The brainstem goes; hers stays when that was enough."""
    killed: list[int] = []
    governor = MemoryGovernor(SimpleNamespace())
    governor._sample_rss_sync = lambda: (1000.0, governor.threshold_critical + 1.0)
    governor._iter_managed_runtime_processes = lambda: iter([_Worker(10, killed), _Worker(20, killed)])
    governor._her_own_model_pids = lambda: {10}
    cleanups: list[str] = []

    async def _cleanup(reason="pressure"):
        cleanups.append(reason)

    async def _enough_shed():
        return False, 80.0, 1000.0

    governor._critical_cleanup = _cleanup
    governor._still_critical = _enough_shed
    monkeypatch.setattr("core.utils.memory_monitor.AppleSiliconMemoryMonitor._get_pressure_sysctl", lambda _s: 88.0)

    await governor._enforce_policy()

    assert killed == [20]
    assert cleanups == []


@pytest.mark.asyncio
async def test_the_full_cleanup_takes_her_own_model_last_and_only_if_still_critical(monkeypatch):
    killed: list[int] = []
    governor = MemoryGovernor(SimpleNamespace())
    governor._iter_managed_runtime_processes = lambda: iter([_Worker(10, killed), _Worker(20, killed)])
    governor._her_own_model_pids = lambda: {10}

    async def _nothing(*_a, **_k):
        return {}

    governor._unload_models = _nothing
    governor._prune_memory = _nothing
    looks = iter([(False, 80.0, 1000.0)])

    async def _looked_again():
        return next(looks)

    governor._still_critical = _looked_again
    await governor._critical_cleanup()
    assert killed == [20]

    killed.clear()
    governor._iter_managed_runtime_processes = lambda: iter([_Worker(10, killed), _Worker(20, killed)])
    looks = iter([(True, 97.0, 60000.0)])
    await governor._critical_cleanup()
    assert killed == [20, 10]


@pytest.mark.asyncio
async def test_a_runaway_says_which_part_grew_and_what_each_worker_holds(monkeypatch, caplog):
    """LIVE 16 November 2026, 07:23 local: "RUNAWAY [managed_rss_mb]: growing 26559.4/h now ... projected to breach
    ceiling 49152 in 15min" refused her consequential work, settled four minutes later, and nothing said what had grown."""
    from core.resilience import memory_governor

    governor = MemoryGovernor(SimpleNamespace())
    governor._reset_trend()
    worker = _Process(111)
    clock = [1_800_000_000.0]
    monkeypatch.setattr(memory_governor, "time", SimpleNamespace(time=lambda: clock[0], monotonic=lambda: clock[0]))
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


def test_a_worker_started_by_spawn_is_counted_among_her_workers(monkeypatch):
    """LIVE 27 November 2026, 19:5x: her brainstem's worker runs as "spawn_main(...)", not her worker's file, and her
    registry does not hold it, so its arrival was missed and its load was called a runaway again."""
    governor = MemoryGovernor(SimpleNamespace())

    class Child:
        def __init__(self, pid, cmdline):
            self.pid, self._cmdline = pid, cmdline

        def cmdline(self):
            return self._cmdline

    children = [Child(222, ["python", "-B", "-c", "from multiprocessing.spawn import spawn_main; spawn_main(tracker_fd=11)"]),
                Child(333, ["git", "-c", "core.fsmonitor=false", "status"])]
    monkeypatch.setattr(governor, "_iter_managed_runtime_processes", lambda: iter(()))
    monkeypatch.setattr(governor._proc, "children", lambda recursive=True: children)
    assert governor._worker_pids_in_the_tree() == frozenset({222})
