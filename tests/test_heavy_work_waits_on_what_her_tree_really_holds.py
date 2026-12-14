"""Heavy work waits on what her process tree really holds, and only that.

Until 14 December 2026 allostasis held practice off whenever the RSS of her
process tree passed 38 GB. RSS counts a page shared by the ~64 processes of a
testing round once per process and misses what her models hold on the graphics
chip: over 40 minutes on 13 December it read 6-47 GB while she held 23-45 GB.
Each false trip cost about 15 minutes of practice.

Her tree is now read by physical footprint, and the red line is where her
memory watchdog starts freeing memory (46.7 GB on a 64 GB host). Bryan agreed
to it that day. The watchdog's hard and lethal ceilings are not touched.
"""

from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest

from core.autonomic import allostasis
from core.autonomic.allostasis import AllostasisEngine, AllostasisTier, default_vital_specs
from core.runtime import resource_observation as ro
from core.runtime.desktop_boot_safety import compute_desktop_memory_envelope

GIB = 1024**3
HOST = 64 * GIB
#: What her launcher sets for memory, read from her process on 14 December 2026.
HER_LAUNCHER = {
    "AURA_DESKTOP_RESOURCE_GUARD": "1",
    "AURA_DESKTOP_PROCESS_RSS_RATIO": "0.81",
    "AURA_DESKTOP_PROCESS_RSS_CAP_GB": "56",
    "AURA_DESKTOP_PROCESS_RSS_FLOOR_GB": "24",
    "AURA_DESKTOP_HOST_RESERVE_RATIO": "0.18",
    "AURA_DESKTOP_HOST_RESERVE_FLOOR_GB": "8",
    "AURA_PROCESS_RSS_LIMIT_GB": "auto",
}


@pytest.fixture
def a_64_gb_host(monkeypatch):
    import psutil

    real = psutil.virtual_memory()
    monkeypatch.setattr(psutil, "virtual_memory", lambda: SimpleNamespace(**{**real._asdict(), "total": HOST}))
    for name in ("AURA_MEMWATCH_SOFT_MB", "AURA_ALLOSTASIS_TREE_FOOTPRINT_RED_MB",
                 "AURA_ALLOSTASIS_TREE_FOOTPRINT_AMBER_MB"):
        monkeypatch.delenv(name, raising=False)
    for name, value in HER_LAUNCHER.items():
        monkeypatch.setenv(name, value)


def _tree(specs=None):
    return next(spec for spec in (specs or default_vital_specs()) if spec.key == "process_tree_footprint_mb")


def test_her_tree_is_read_by_footprint_and_turns_red_where_the_watchdog_starts_freeing(a_64_gb_host):
    from core.resilience.memory_watchdog import _Thresholds

    keys = {spec.key for spec in default_vital_specs()}
    assert "process_tree_footprint_mb" in keys
    assert "process_tree_rss_mb" not in keys
    tree = _tree()
    assert tree.red == pytest.approx(46_714.0, abs=1.0)
    assert tree.red == pytest.approx(compute_desktop_memory_envelope(HOST).watchdog_soft_mb)
    assert tree.red == pytest.approx(_Thresholds.from_environment(64.0).soft_mb)
    # Her watchdog's other ceilings sit above the line and are not moved by it.
    assert tree.red < _Thresholds.from_environment(64.0).hard_mb < _Thresholds.from_environment(64.0).lethal_mb


def test_auto_from_her_launcher_means_work_it_out_and_warns_of_nothing(a_64_gb_host, monkeypatch, caplog):
    monkeypatch.setenv("AURA_MEMWATCH_SOFT_MB", "auto")
    with caplog.at_level(logging.WARNING, logger="Aura.Allostasis"):
        tree = _tree()
    assert tree.red == pytest.approx(compute_desktop_memory_envelope(HOST).watchdog_soft_mb)
    assert not [record for record in caplog.records if "AURA_MEMWATCH_SOFT_MB" in record.getMessage()]


def test_a_ceiling_set_for_the_watchdog_is_the_line_heavy_work_stops_at(a_64_gb_host, monkeypatch):
    monkeypatch.setenv("AURA_MEMWATCH_SOFT_MB", "40000")
    assert _tree().red == pytest.approx(40_000.0)


def test_a_host_whose_ceiling_cannot_be_worked_out_keeps_the_old_line(a_64_gb_host, monkeypatch):
    import core.runtime.desktop_boot_safety as boot

    def refuses(_total):
        raise ValueError("no envelope")

    monkeypatch.setattr(boot, "compute_desktop_memory_envelope", refuses)
    assert _tree().red == pytest.approx(allostasis._TREE_RED_BEFORE_MB)


def _engine(tmp_path, clock):
    return AllostasisEngine(specs=(_tree(),), now_fn=lambda: clock[0], data_dir=tmp_path / "allostasis",
                            min_trend_samples=8, release_hysteresis_s=300.0)


def test_shared_pages_counted_many_times_no_longer_hold_her_work_off(a_64_gb_host, tmp_path):
    clock = [1_000_000.0]
    engine = _engine(tmp_path, clock)
    for _ in range(6):
        # The old count is well past its 38 GB line; what she holds is her ordinary 39 GB.
        engine.ingest({"process_tree_rss_mb": 47_000.0, "process_tree_footprint_mb": 39_000.0}, at=clock[0])
        clock[0] += 60.0
    defer, reason = engine.should_defer_heavy_work()
    assert not defer, reason
    assert engine.status()["tier"] in {"settled", "vigilant"}


def test_what_she_really_holds_past_the_line_holds_heavy_work_off(a_64_gb_host, tmp_path):
    clock = [1_000_000.0]
    engine = _engine(tmp_path, clock)
    red = _tree().red
    engine.ingest({"process_tree_rss_mb": 30_000.0, "process_tree_footprint_mb": red + 500.0}, at=clock[0])
    defer, reason = engine.should_defer_heavy_work()
    assert defer
    assert "process_tree_footprint_mb" in reason
    assert engine.status()["tier"] == AllostasisTier.PROTECTING.name.lower()


class _Child:
    def __init__(self, pid, rss):
        self.pid = pid
        self._rss = rss

    def memory_info(self):
        return SimpleNamespace(rss=self._rss)


class _Root:
    def __init__(self, children):
        self._children = children

    def children(self, recursive=True):
        return list(self._children)


def test_the_walk_over_her_children_counts_each_ones_footprint(monkeypatch):
    held = {11: 20 * GIB, 12: 1 * GIB, 13: 0}
    monkeypatch.setattr(ro, "darwin_phys_footprint_bytes", lambda pid: held.get(pid, 0))
    observer = ro.HostResourceObserver()
    # Each child maps the same 6 GB of shared weights; RSS counts them three times.
    rss = observer._walk_children_rss(_Root([_Child(11, 6 * GIB), _Child(12, 6 * GIB), _Child(13, 6 * GIB)]), 4242)
    assert rss == 18 * GIB
    # Footprint where it can be read, RSS for the child whose footprint reads nothing.
    assert observer._tree_children_footprint[4242] == 20 * GIB + 1 * GIB + 6 * GIB


def test_the_pressure_snapshot_carries_what_her_tree_holds():
    from core.runtime.runtime_pressure import get_unified_runtime_pressure

    memory = ro.HostResourceObserver().memory()
    assert memory.process_tree_footprint_bytes > 0
    snapshot = get_unified_runtime_pressure().runtime_pressure_snapshot()
    assert snapshot["process_tree_footprint_mb"] > 0.0
    assert "process_tree_rss_mb" in snapshot
