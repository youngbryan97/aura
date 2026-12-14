"""Welfare holds optional work back on what her tree really holds, where the watchdog starts freeing.

On 14 December 2026, 05:30 to 07:40, her practice waited on
welfare_memory_integrity_0.15-0.20. Welfare read each process at the larger of
RSS and footprint, which counts a page shared by many processes once per
process, and held work back at 80 % of the lethal ceiling (45.7 GB of 57.2).
Allostasis was moved that morning to physical footprint with its red line at
the watchdog's soft ceiling (46.7 GB); Bryan asked for welfare to follow, so
the two guards measure one thing and stop at one place. The watchdog's own
hard and lethal ceilings, and what it measures them by, are not touched.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from core.organism import welfare as welfare_mod
from core.resilience import memory_watchdog as mw
from core.runtime.resource_observation import HostResourceObserver

SOFT_MB = 46_714.0
LETHAL_MB = 57_180.0


def _watchdog(monkeypatch, *, footprint_mb: float, managed_mb: float) -> None:
    sample = mw.MemorySample(
        core_rss_mb=managed_mb * 0.2, child_rss_mb=managed_mb * 0.8, swap_used_gb=4.0,
        system_percent=70.0, total_ram_gb=64.0, sampled_at=0.0, footprint_mb=footprint_mb,
    )
    dog = SimpleNamespace(last_sample=sample, thresholds=SimpleNamespace(soft_mb=SOFT_MB, lethal_mb=LETHAL_MB))
    monkeypatch.setattr(mw, "get_memory_watchdog", lambda: dog)


def _memory(monkeypatch, **held):
    _watchdog(monkeypatch, **held)
    return welfare_mod.WelfareModel()._memory_integrity()


def _blocks(reading) -> bool:
    snapshot = welfare_mod.WelfareSnapshot(overall=0.5, readings=(reading,), most_pressing=reading, sampled_at=0.0)
    return snapshot.vital_deficit is not None


def test_pages_shared_by_many_processes_no_longer_hold_her_work_back(monkeypatch):
    # The larger-of-both count is past the old line; what she holds is her ordinary 40 GB.
    reading = _memory(monkeypatch, footprint_mb=40_000.0, managed_mb=50_000.0)
    assert reading.satisfaction == pytest.approx(1.0 - 40_000.0 / LETHAL_MB)
    assert not _blocks(reading)


def test_work_is_held_back_where_the_watchdog_starts_freeing_and_not_before(monkeypatch):
    # Between 80 % of lethal (45.7 GB) and the soft ceiling (46.7 GB): the old line held work back here.
    below = _memory(monkeypatch, footprint_mb=46_200.0, managed_mb=46_200.0)
    assert below.satisfaction < 0.2
    assert not _blocks(below)
    past = _memory(monkeypatch, footprint_mb=SOFT_MB + 300.0, managed_mb=SOFT_MB + 300.0)
    assert past.blocks_below == pytest.approx(1.0 - SOFT_MB / LETHAL_MB)
    assert _blocks(past)


def test_the_gate_names_memory_when_her_tree_is_past_the_line(monkeypatch):
    _watchdog(monkeypatch, footprint_mb=48_000.0, managed_mb=48_000.0)
    model = welfare_mod.WelfareModel()
    monkeypatch.setattr(welfare_mod, "get_welfare_model", lambda: model)
    assert welfare_mod.welfare_block_reason().startswith("welfare_memory_integrity_")


def test_a_sample_without_a_footprint_is_read_as_the_watchdog_reads_it(monkeypatch):
    reading = _memory(monkeypatch, footprint_mb=0.0, managed_mb=50_000.0)
    assert reading.satisfaction == pytest.approx(1.0 - 50_000.0 / LETHAL_MB)
    assert _blocks(reading)


def test_other_vital_interests_keep_their_one_line():
    reading = welfare_mod.InterestReading("repair_capacity", 0.19, "failure pressure")
    assert reading.blocks_below == pytest.approx(0.2)
    assert _blocks(reading)


class _Child:
    def __init__(self, pid: int, rss_mb: float) -> None:
        self.pid = pid
        self._rss = int(rss_mb * 1024 * 1024)

    def memory_info(self):
        return SimpleNamespace(rss=self._rss)


def test_the_watchdog_sample_counts_each_childs_footprint_once(monkeypatch):
    mb = 1024 * 1024
    held = {901: 20_000 * mb, 902: 1_000 * mb, 903: 0}
    monkeypatch.setattr(mw, "_child_processes", lambda root, recursive=True: [
        _Child(901, 6_000.0), _Child(902, 6_000.0), _Child(903, 6_000.0)])
    real = mw.darwin_phys_footprint_bytes
    monkeypatch.setattr(mw, "darwin_phys_footprint_bytes", lambda pid: held[pid] if pid in held else real(pid))
    monkeypatch.setattr(mw, "_phys_footprint_mb", lambda pid: max(6_000.0, held.get(pid, 0) / mb))
    sample = mw.default_sampler(observer=HostResourceObserver())
    children_held = 20_000.0 + 1_000.0 + 6_000.0
    assert sample.footprint_mb > children_held
    # The watchdog's own measure is unchanged: the larger of the two, per process.
    assert sample.child_rss_mb == pytest.approx(20_000.0 + 6_000.0 + 6_000.0)
