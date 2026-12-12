"""A strain on her host is read over the period that judges it, and is answered by a remedy for what is strained.

LIVE 17 to 19 November 2026, her neural stream. Her immune system's resource monitor flagged "resource strain: cpu at
100%" at severity 0.9 some 20 times, every one exactly 100%, mostly while a lint or compile pass held every core for a
moment. At 16:36 on 19 November the host measured 20% busy over the seconds around it. The monitor samples every 15 s
and took the figure some other thread had last measured over half a second. It now reads the processor's counters
across its own period.

The same stream logged "Metabolic pressure mitigation executed: state=stressed tier=moderate" every 30 s, 7,419 times
from 16 to 19 November. Her data volume was at 94%, and each time she ran a full garbage collection and the memory shed
order, none of which frees a byte of disk. Memory eviction now answers memory pressure only.
"""
from __future__ import annotations

import pytest

import core.runtime.resource_observation as ro
from core.ops.metabolic_monitor import MetabolicMonitor, MetabolismSnapshot
from core.security.enforcement import ResourceMonitor

pytestmark = pytest.mark.unit


def _the_host(monkeypatch, counters):
    """Her resource observer, reading cumulative processor seconds (busy, idle) in turn, and claiming 100% busy over the
    last half second each time, as the shared sampler did."""
    readings = iter(counters)
    observer = ro.get_resource_observer()

    def compute():
        busy, idle = next(readings)
        return ro.ComputeObservation(
            provenance=ro.ObservationProvenance(source=ro.ObservationSource.HOST, scenario_id="host"),
            cpu_percent=100.0, cpu_percent_measured=True, cpu_count=18, load_1m=5.3,
            cpu_user_seconds=busy, cpu_system_seconds=0.0, cpu_idle_seconds=idle)

    monkeypatch.setattr(observer, "compute", compute)
    monkeypatch.setattr(ro, "get_resource_observer", lambda: observer)


def test_a_moment_of_every_core_busy_is_not_a_strain_over_the_period(monkeypatch):
    # 18 cores for 15 s is 270 processor-seconds; 54 of them busy is the 20% the host measured at 16:36.
    _the_host(monkeypatch, [(1000.0, 5000.0), (1054.0, 5216.0)])
    monitor = ResourceMonitor()
    assert "cpu" not in monitor.sample(), "the first sample has no period behind it"
    assert monitor.sample()["cpu"] == pytest.approx(20.0)


def test_a_strain_held_over_the_period_is_still_read(monkeypatch):
    _the_host(monkeypatch, [(1000.0, 5000.0), (1265.0, 5005.0)])
    monitor = ResourceMonitor()
    monitor.sample()
    assert monitor.sample()["cpu"] == pytest.approx(100.0 * 265.0 / 270.0)


def test_counters_that_did_not_move_or_went_back_give_no_reading(monkeypatch):
    _the_host(monkeypatch, [(1000.0, 5000.0), (1000.0, 5000.0), (900.0, 5100.0)])
    monitor = ResourceMonitor()
    monitor.sample()
    assert "cpu" not in monitor.sample()
    assert "cpu" not in monitor.sample()


def _snapshot(**values):
    readings = {"cpu_percent": 20.0, "ram_rss_mb": 5009.0, "ram_percent": 73.0, "disk_usage_percent": 94.2,
                "llm_latency_avg": 0.0, "health_score": 0.8, "pressure_state": "stressed", **values}
    return MetabolismSnapshot(**readings)


@pytest.mark.parametrize(("values", "evicts"), [
    ({}, False),                                   # 19 November: the disk at 94%, memory at 73%, her RSS at 5 GB
    ({"ram_percent": 90.0}, True),
    ({"disk_usage_percent": 99.0}, False),
])
def test_memory_eviction_answers_memory_pressure_only(values, evicts):
    monitor = MetabolicMonitor.__new__(MetabolicMonitor)
    monitor.ram_threshold_mb = 54_000
    monitor.disk_threshold = 92.0
    snapshot = _snapshot(**values)
    assert monitor._eviction_pressure_present(snapshot) is evicts
    if not evicts:
        assert monitor._eviction_pressure_present(_snapshot(**values, ram_rss_mb=60_000.0))


def test_what_runs_at_a_lower_priority_than_hers_is_no_strain_on_her():
    """Work that yields the processors to her takes nothing she could have had (Bryan, 10 December 2026): a test run at
    nice 19 beside her read as a strained machine and put her in minimal mode. Only what competes with her is read."""
    import subprocess
    import sys
    import time

    from core.runtime import cpu_sampler

    spin = "import time\nend = time.time() + 4\nwhile time.time() < end: pass"
    busy = [subprocess.Popen(["nice", "-n", "19", sys.executable, "-c", spin]) for _ in range(2)]
    try:
        time.sleep(0.8)
        cpu_sampler.measured_cpu_percent()
        yielded_before = cpu_sampler.yielding_cpu_seconds()
        time.sleep(1.5)
        host = cpu_sampler.measured_cpu_percent()
        competing = cpu_sampler.measured_competing_cpu_percent()
        yielded = cpu_sampler.yielding_cpu_seconds() - yielded_before
    finally:
        for b in busy:
            b.wait()
    assert yielded > 1.0, "two processes spinning at a lower priority for 1.5 s took well over a second between them"
    assert host is not None and competing is not None and competing < host


def _sampled(monkeypatch, cores_yielding, read, *, busy_percent: float = 60.0, every_s: float = 5.0) -> list[float]:
    """What ``read`` of the sampler gives after each sample, where work at a lower priority kept so many cores busy
    between one sample and the next."""
    from types import SimpleNamespace

    from core.runtime import cpu_sampler

    clock = {"now": 1_000.0}
    # Each put back as it was afterwards: the sampler is one for the whole run.
    for name in ("_YIELDING_LOAD", "_YIELDING_SECONDS", "_CPU_LAST_VALUE", "_CPU_COMPETING_LAST_VALUE"):
        monkeypatch.setattr(cpu_sampler, name, 0.0)
    monkeypatch.setattr(cpu_sampler, "_CPU_EVER_MEASURED", False)
    monkeypatch.setattr(cpu_sampler, "_COMPETING_CORES", None)
    monkeypatch.setattr(cpu_sampler.os, "cpu_count", lambda: 18)
    monkeypatch.setattr(cpu_sampler, "_CPU_SAMPLED_AT", clock["now"])
    passing = {"idle": 0.0}

    def counters():
        passing["idle"] += 18 * every_s
        return (passing["idle"],)

    monkeypatch.setattr(cpu_sampler, "psutil", SimpleNamespace(cpu_times=counters))
    monkeypatch.setattr(cpu_sampler, "_CPU_TIMES_AT", counters())
    monkeypatch.setattr(cpu_sampler, "time", SimpleNamespace(monotonic=lambda: clock["now"], sleep=lambda _s: None))
    monkeypatch.setattr(cpu_sampler, "_busy_percent", lambda _before, _after: busy_percent)
    seen = []
    for cores in cores_yielding:
        clock["now"] += every_s
        monkeypatch.setattr(cpu_sampler, "_yielding_seconds_since_last_scan", lambda cores=cores: cores * every_s)
        seen.append(getattr(cpu_sampler, read)())
    return seen


def test_what_yields_is_averaged_as_the_machine_averages_its_load(monkeypatch):
    """Eight processes of hers gathering a lesson for two minutes, then nothing: in the one-minute load, what they left
    is there a minute later too, and it is taken out of it for as long."""
    import math

    load, loads = 0.0, []
    for cores in [8.0] * 24 + [0.0] * 24:
        load = load * math.exp(-5.0 / 60.0) + cores * (1.0 - math.exp(-5.0 / 60.0))
        loads.append(load)
    assert _sampled(monkeypatch, [8.0] * 24 + [0.0] * 24, "measured_yielding_load") == pytest.approx(loads)
    assert loads[23] > 6.5 and 2.0 < loads[35] < 3.0


def test_the_cores_that_compete_with_her_are_what_is_busy_less_what_yields(monkeypatch):
    """Eighteen cores half busy, four of the nine with work that yields to her: five compete, from the first reading on.
    A lesson of hers beside them, on eight more that yield, changes nothing."""
    assert _sampled(monkeypatch, [4.0] * 12, "measured_competing_cores", busy_percent=50.0) == pytest.approx([5.0] * 12)
    assert _sampled(monkeypatch, [12.0] * 12, "measured_competing_cores", busy_percent=100.0 * 17 / 18) == pytest.approx(
        [5.0] * 12)


@pytest.mark.parametrize(("yields", "held_up"), [(0.0, True), (12.0, False), (30.0, False)])
def test_work_that_yields_does_not_put_off_her_own(monkeypatch, yields, held_up):
    """LIVE 12 December 2026 tests run at nice 19 beside her put off her practice as load_pressure_1.29."""
    import core.runtime.background_policy as policy

    monkeypatch.setenv("AURA_BACKGROUND_HEAT_GUARD", "1")
    observer = ro.SimulatedResourceObserver(load_1m=23.0, cpu_count=18)
    monkeypatch.setattr(observer, "_compute", ro.replace(observer.compute(), load_1m_yielding=yields))
    monkeypatch.setattr(policy, "get_resource_observer", lambda: observer)
    reason = policy._read_compute_pressure_reason()
    assert reason.startswith("load_pressure_1.28") if held_up else "load_pressure" not in reason
    assert observer.compute().load_1m == 23.0, "what the machine is doing is told as it is"
