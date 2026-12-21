"""The processor time that work somebody asked for takes is not read as something wrong with the machine
(core/runtime/cpu_sampler.py, core/runtime/work_somebody_asked_for.py).

LIVE 21 December 2026, asked to play Stockfish, her own search was flagged to her immune system every 15 s as "resource
strain: cpu at 96%" and put her in minimal mode at the third turn; her viability went to degraded; and three minutes in
the same figure was told her as something noticed about her host, for which her model wrote her a move nobody had made.
"""
from __future__ import annotations

import os
from contextlib import nullcontext
from types import SimpleNamespace

import psutil
import pytest

import core.runtime.resource_observation as ro
from core.runtime import cpu_sampler, work_somebody_asked_for
from core.security.enforcement import ResourceMonitor

pytestmark = pytest.mark.unit

HERS, MINE = os.getpid(), os.getpriority(os.PRIO_PROCESS, 0)


class _Process:
    """A process as the sampler reads one, its processor time what ``spent`` holds for it."""

    def __init__(self, pid: int, ppid: int, name: str, spent: dict[int, float], *, nice: int = MINE,
                 began: float = 1.0):
        self.pid, self._ppid, self._name, self._spent, self._nice, self._began = pid, ppid, name, spent, nice, began

    def oneshot(self):
        return nullcontext()

    def name(self):
        return self._name

    def ppid(self):
        return self._ppid

    def nice(self):
        return self._nice

    def create_time(self):
        return self._began

    def cpu_times(self):
        return SimpleNamespace(user=self._spent[self.pid], system=0.0)


@pytest.fixture
def running(monkeypatch):
    """Her process and one it began, a game's application whose engine is begun by a helper of its own, one of the
    application's at a lower priority, and a program nobody asked for."""
    began, game, helper, engine, indexer, stranger = (HERS + n for n in range(1, 7))
    spent = dict.fromkeys((HERS, began, game, helper, engine, indexer, stranger), 0.0)
    processes = [_Process(HERS, 1, "Python", spent), _Process(began, HERS, "worker", spent),
                 _Process(game, 1, "Some-Game", spent), _Process(helper, game, "helper", spent),
                 _Process(engine, helper, "engine", spent), _Process(indexer, game, "indexer", spent, nice=MINE + 1),
                 _Process(stranger, 1, "stranger", spent)]
    monkeypatch.setattr(cpu_sampler, "psutil", SimpleNamespace(process_iter=lambda: iter(processes), Error=psutil.Error))
    monkeypatch.setattr(cpu_sampler, "_ASKED_SEEN", {})
    monkeypatch.setattr(cpu_sampler, "_ASKED_SCANNED_AT", 0.0)
    monkeypatch.setattr(work_somebody_asked_for, "_UNDER_WAY", set())
    monkeypatch.setattr(work_somebody_asked_for, "_IN", type(work_somebody_asked_for._IN)())

    def spend(seconds: float) -> float:
        for pid in spent:
            spent[pid] += seconds
        return cpu_sampler._asked_seconds_since_last_scan()

    return spend


def test_what_the_work_takes_is_hers_and_the_applications_it_goes_on_in(running) -> None:
    assert running(1.0) == 0.0, "nobody asked for anything"
    work_somebody_asked_for.begun("a game")
    assert running(1.0) == 0.0, "what was spent before it began was not spent on it"
    assert running(1.0) == 2.0, "her process and the one it began"
    with work_somebody_asked_for.goes_on_in("some-game"):
        running(1.0)
        assert running(1.0) == 5.0, "and the application, its helper and the other side; not what yields, nor a stranger"
    running(1.0)
    assert running(1.0) == 2.0
    work_somebody_asked_for.ended("a game")
    assert running(1.0) == 0.0


def test_two_pieces_of_work_in_one_application_end_apart(running) -> None:
    work_somebody_asked_for.begun("a game")
    with work_somebody_asked_for.goes_on_in("Some-Game"):
        with work_somebody_asked_for.goes_on_in("some-game "):
            pass
        assert work_somebody_asked_for.the_applications_it_goes_on_in() == {"some-game"}
    assert not work_somebody_asked_for.the_applications_it_goes_on_in()


@pytest.mark.parametrize("asked, flagged", [(250.0, False), (0.0, True), (10.0, True)])
def test_the_monitor_flags_what_other_work_takes_and_not_what_she_was_asked(monkeypatch, asked, flagged) -> None:
    # 18 cores for 15 s is 270 processor seconds, 265 of them busy.
    readings = iter([(1000.0, 5000.0, 40.0), (1265.0, 5005.0, 40.0 + asked)])

    def compute():
        busy, idle, work = next(readings)
        return ro.ComputeObservation(
            provenance=ro.ObservationProvenance(source=ro.ObservationSource.HOST, scenario_id="host"),
            cpu_percent=98.0, cpu_count=18, load_1m=17.0, cpu_user_seconds=busy, cpu_idle_seconds=idle,
            cpu_asked_work_seconds=work)

    monkeypatch.setattr(ro.get_resource_observer(), "compute", compute)
    monitor = ResourceMonitor()
    monitor.sample()
    assert (monitor.sample()["cpu"] >= monitor._cpu_high) is flagged


def test_her_host_notice_and_her_viability_read_what_is_not_the_work(monkeypatch) -> None:
    from core.fictional import jarvis
    from core.organism import viability

    seen = ro.ComputeObservation(
        provenance=ro.ObservationProvenance(source=ro.ObservationSource.HOST, scenario_id="host"),
        cpu_percent=99.0, cpu_count=18, load_1m=17.0, cpu_percent_competing=99.0, cpu_percent_straining=4.0)
    monkeypatch.setattr(ro.get_resource_observer(), "compute", lambda: seen)
    assert jarvis._a_cpu_reading() == 4.0
    assert viability._sample_from_container().cpu_pct == 4.0
    assert seen.competing_cpu_percent == 99.0 and seen.cpu_percent == 99.0, "what the machine is doing is said as it is"


def test_where_the_work_was_not_read_apart_all_that_competes_strains() -> None:
    seen = ro.ComputeObservation(
        provenance=ro.ObservationProvenance(source=ro.ObservationSource.HOST, scenario_id="host"),
        cpu_percent=99.0, cpu_count=18, load_1m=17.0, cpu_percent_competing=70.0)
    assert seen.straining_cpu_percent == 70.0
