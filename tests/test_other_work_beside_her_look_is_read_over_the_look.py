"""What else kept the machine's cores busy through a look of hers is read over the look itself
(core/agency/searching_by_kind._used_so_far, core/agency/playing_pieces_by_kind._cores_kept_busy_by_others).

LIVE 15 December 2026 a figure read off a sampler's last reading said 0.0 of 18 cores were kept busy by other work
through turns where another run took a third of the machine."""
from __future__ import annotations

import math
from types import SimpleNamespace

from core.agency import searching_by_kind
from core.agency.playing_pieces_by_kind import _cores_kept_busy_by_others
from core.runtime import resource_psutil


def test_a_look_reads_the_machines_busy_time_beside_its_own(monkeypatch):
    clock = iter([(100.0, 20.0), (1500.0, 60.0)])

    def machine():
        user, system = next(clock)
        return SimpleNamespace(user=user, system=system, idle=0.0, provenance="", observation_available=True)

    monkeypatch.setattr(resource_psutil, "cpu_times", machine)
    before, after = searching_by_kind._used_so_far(), searching_by_kind._used_so_far()
    assert after["machine_busy_s"] - before["machine_busy_s"] == 1440.0


def test_other_work_is_what_the_machine_did_less_her_own_over_the_look():
    took = {"ms": 80_000, "own_s": 480.0, "system_s": 20.0, "machine_busy_s": 1_300.0}
    assert _cores_kept_busy_by_others(took) == 10.0


def test_nothing_else_is_nothing_however_her_own_is_counted():
    took = {"ms": 10_000, "own_s": 120.0, "system_s": 2.0, "machine_busy_s": 121.0}
    assert _cores_kept_busy_by_others(took) == 0.0


def test_a_machine_that_could_not_be_read_says_so():
    took = {"ms": 10_000, "own_s": 120.0, "system_s": 2.0, "machine_busy_s": math.nan}
    assert _cores_kept_busy_by_others(took) is None
    assert _cores_kept_busy_by_others({"ms": 10_000, "own_s": 1.0, "system_s": 0.0}) is None
