"""Asked how hard the machine is working, she has the number.

LIVE, 2026-08-25, typed into the window: "How hard is the machine you run on
working right now? Give me a number you can stand behind." The reply was "I
have 19 stored turns of recent conversation I can read back. So I can't give
you a defensible number for the machine right now — any specific figure would
be invented, and I'm not going to do that."

An unrelated count, then a refusal, while /api/health reported 24% processor
and 57% memory in the same second. Two faults behind it: the health channel
reported status, failing jobs and degradations and never load, so the question
reached no measured channel and something else filled the gap — and the reading
underneath it was fabricated anyway, because psutil's first non-blocking call
in a process returns exactly 0.0.
"""

from __future__ import annotations

import time


def test_the_health_channel_reports_processor_and_memory() -> None:
    from core.introspection.self_evidence import (
        render_self_health_answer,
        resolve_self_health,
    )

    bundle = resolve_self_health()
    load = {reading.channel: reading for reading in bundle.readings}.get("host_load")
    assert load is not None, "the health channel has no load reading at all"
    assert load.present, f"load was not readable: {load.detail}"
    values = dict(load.value or {})
    assert 0.0 <= values["processor_percent"] <= 100.0
    assert 0.0 < values["memory_percent"] <= 100.0, "a host using no memory is not a reading"
    told = render_self_health_answer(bundle)
    assert "Processor" in told and "memory" in told


def test_the_first_processor_reading_is_measured_not_zero() -> None:
    """psutil diffs two samples; the first non-blocking call has nothing to diff.

    Every caller in the tree reads through here, so that zero was reaching the
    window as a measurement. The baseline is seeded at import, which costs
    nothing, and a caller who asks sooner than the counters can answer gets a
    blocking sample rather than a zero meaning "I did not look".
    """
    from core.runtime.cpu_sampler import _CPU_MINIMUM_WINDOW_S
    from core.runtime.cpu_sampler import measured_cpu_percent as _measured_cpu_percent

    # Burn a core for the length of the window, so a reading that looks at the
    # counters cannot come back zero. `0.0 <= x <= 100.0` would pass on the
    # fabricated zero, which is the whole thing being guarded against.
    deadline = time.monotonic() + _CPU_MINIMUM_WINDOW_S + 0.2
    while time.monotonic() < deadline:
        pass
    first = _measured_cpu_percent()
    assert first > 0.0, "a busy host read as 0.0% — the counter had no baseline"
    assert first <= 100.0
    # Asked again immediately it repeats the last reading rather than waiting.
    #
    # It blocked for the rest of the window instead, and this function is on
    # the resource path boot polls continuously: half a second per call took
    # the runtime past the launcher's boot deadline and put it in a restart
    # loop. Measuring honestly must not cost the thing being measured.
    started = time.monotonic()
    again = _measured_cpu_percent()
    assert time.monotonic() - started < 0.05, "a repeat read blocked"
    assert again == first

    # A hot loop stays cheap.
    started = time.monotonic()
    for _ in range(200):
        _measured_cpu_percent()
    assert time.monotonic() - started < 1.0, "200 reads took longer than a second"


def test_a_reading_that_was_never_taken_says_so() -> None:
    """The absence has to stay distinguishable from a real zero."""
    from core.introspection.self_evidence import ReadingState, _load_readings

    readings = _load_readings()
    assert readings
    for reading in readings:
        if not reading.present:
            assert reading.state is not ReadingState.READ
            assert reading.detail, "an absence with no reason is indistinguishable from a value"


import pytest


@pytest.mark.parametrize(
    "asked",
    [
        "How hard is the machine you run on working right now? "
        "Give me a number you can stand behind.",
        "how much memory are you using?",
        "how much of the CPU are you eating?",
        "what kind of load is your host under?",
    ],
)
def test_a_question_about_her_host_reaches_the_measured_channel(asked: str) -> None:
    """The machine under her is her subject, whether or not "your" appears.

    "How hard is the machine you run on working right now" named no subject the
    gate recognised, so it reached no measured channel at all.
    """
    from core.introspection.self_evidence import asks_about_own_operational_state

    assert asks_about_own_operational_state(asked) is True


@pytest.mark.parametrize(
    "asked",
    [
        "my deploy is failing",
        "how hard is this problem?",
        "how much memory does a transformer need?",
        "the build machine has been red since Tuesday",
        "one thing you demonstrably do that off-the-shelf assistants can't",
        "what is the capital of Peru",
    ],
)
def test_somebody_elses_machine_is_not_hers(asked: str) -> None:
    """A false positive answers a question nobody asked with a wall of telemetry."""
    from core.introspection.self_evidence import asks_about_own_operational_state

    assert asks_about_own_operational_state(asked) is False


def test_a_clause_about_the_shape_of_the_answer_is_not_a_second_question() -> None:
    """"Give me a number you can stand behind" constrains; it does not ask.

    LIVE, 2026-08-25: counted as a request the reading did not cover, so the
    measured line was joined to "I'd rather not guess at that" — a number and
    a refusal to give one, in that order.
    """
    from core.conversation.composed_answer import coverage_of, shapes_the_answer

    assert shapes_the_answer("Give me a number you can stand behind.")
    assert shapes_the_answer("keep it short")
    assert shapes_the_answer("in one sentence")
    assert shapes_the_answer("no fluff")
    assert not shapes_the_answer("what have you got going on today?")
    assert not shapes_the_answer("how much memory are you using?")

    from core.introspection.self_evidence import asks_about_own_operational_state

    covered, uncovered = coverage_of(
        "How hard is the machine you run on working right now? "
        "Give me a number you can stand behind.",
        asks_about_own_operational_state,
    )
    assert covered, "the load question was not recognised as covered"
    assert not uncovered, f"nothing should be left over, got {uncovered}"


def test_the_reading_lands_in_the_reply_not_in_place_of_it() -> None:
    """A two-part question keeps the half the reading does not answer."""
    from core.conversation.composed_answer import compose_measured
    from core.introspection.self_evidence import asks_about_own_operational_state

    composed = compose_measured(
        "How hard is your machine working, and what are you doing later?",
        "Later I am consolidating memory.",
        "The machine is at 12.0% processor and 60.0% memory right now.",
        asks_about_own_operational_state,
    )
    assert composed.startswith("The machine is at 12.0%")
    assert "consolidating memory" in composed


class _NeverTaken:
    def __enter__(self):
        raise AssertionError("her event loop took the CPU sampler's lock")

    def __exit__(self, *_exc):
        return False


def test_her_loop_reads_the_published_reading_and_never_takes_the_lock(monkeypatch) -> None:
    """Lockdep, 12-14 November 2026: 18 holds of the sampler's lock on her loop, the longest 239 ms."""
    import asyncio

    import core.runtime.cpu_sampler as ro

    queued: list[object] = []
    monkeypatch.setattr(ro, "_CPU_SAMPLE_LOCK", _NeverTaken())
    monkeypatch.setattr(ro, "done_by_the_walker", queued.append)
    monkeypatch.setattr(ro, "_CPU_EVER_MEASURED", True)
    monkeypatch.setattr(ro, "_CPU_LAST_VALUE", 37.5)
    monkeypatch.setattr(ro, "_CPU_REFRESH_QUEUED", False)

    async def on_the_loop():
        monkeypatch.setattr(ro, "_CPU_SAMPLED_AT", time.monotonic())
        fresh = ro.measured_cpu_percent()
        fresh_queued = len(queued)
        monkeypatch.setattr(ro, "_CPU_SAMPLED_AT", time.monotonic() - 5.0)
        due = ro.measured_cpu_percent()
        again = ro.measured_cpu_percent()
        return fresh, fresh_queued, due, again

    fresh, fresh_queued, due, again = asyncio.run(on_the_loop())

    assert (fresh, due, again) == (37.5, 37.5, 37.5)
    assert fresh_queued == 0, "a fresh reading queued a refresh"
    assert len(queued) == 1, "a due reading queued no refresh, or queued one per call"


def test_a_locked_subsystem_only_reads_the_published_cpu_sample(monkeypatch) -> None:
    import asyncio

    from core.runtime import cpu_sampler
    from core.runtime.lockdep import LockRank, checked_lock

    queued: list[object] = []
    monkeypatch.setattr(cpu_sampler, "_CPU_SAMPLE_LOCK", _NeverTaken())
    monkeypatch.setattr(cpu_sampler, "done_by_the_walker", queued.append)
    monkeypatch.setattr(cpu_sampler, "_CPU_SAMPLED_AT", 0.0)
    monkeypatch.setattr(cpu_sampler, "_CPU_REFRESH_QUEUED", False)
    monkeypatch.setattr(cpu_sampler, "_CPU_EVER_MEASURED", True)
    monkeypatch.setattr(cpu_sampler, "_CPU_LAST_VALUE", 37.5)
    lock = checked_lock("test.locked_resource_read", rank=LockRank.LEAF)

    def read_locked():
        with lock:
            return cpu_sampler.measured_cpu_percent()

    async def read_on_loop():
        return read_locked()

    assert read_locked() == 37.5
    assert asyncio.run(read_on_loop()) == 37.5
    assert queued == []
    monkeypatch.setattr(cpu_sampler, "_CPU_EVER_MEASURED", False)
    assert read_locked() is None


def test_a_reading_never_taken_is_not_served_as_idle(monkeypatch) -> None:
    import asyncio

    import core.runtime.cpu_sampler as ro
    from core.runtime import resource_psutil
    from core.runtime.resource_observation import HostResourceObserver

    monkeypatch.setattr(ro, "_CPU_SAMPLE_LOCK", _NeverTaken())
    monkeypatch.setattr(ro, "done_by_the_walker", lambda _work: None)
    monkeypatch.setattr(ro, "_CPU_EVER_MEASURED", False)
    monkeypatch.setattr(ro, "_CPU_REFRESH_QUEUED", False)
    monkeypatch.setattr(resource_psutil, "get_resource_observer", HostResourceObserver)

    async def on_the_loop():
        return HostResourceObserver().compute(), resource_psutil.cpu_percent()

    compute, served = asyncio.run(on_the_loop())

    assert compute.cpu_percent_measured is False and not compute.cpu_percent_readable
    assert served == 100.0, "an unread processor was reported as idle"


def test_a_reading_taken_in_a_new_thread_is_a_reading(monkeypatch) -> None:
    """psutil 7 keeps cpu_percent's baseline per thread, so a thread's first reading had nothing to subtract: her
    health pulse read "CPU 0.0%" every few samples on 13 and 14 November, between readings such as 31.9% and 47.7%."""
    import threading

    import psutil

    import core.runtime.cpu_sampler as ro

    # Measured before, in another thread; the window has passed, and the counters have moved, by the time a new
    # thread asks. On this host they move in steps of about a second: of twenty 0.7 s windows on 15 November five saw
    # no change at all, and the reading then is the last one, rightly, which here is the 0.0 set below.
    snapshot = psutil.cpu_times()
    monkeypatch.setattr(ro, "_CPU_TIMES_AT", snapshot)
    monkeypatch.setattr(ro, "_CPU_SAMPLED_AT", time.monotonic())
    monkeypatch.setattr(ro, "_CPU_EVER_MEASURED", True)
    monkeypatch.setattr(ro, "_CPU_LAST_VALUE", 0.0)
    deadline = time.monotonic() + ro._CPU_MINIMUM_WINDOW_S + 0.2
    gives_up = time.monotonic() + 5.0
    while time.monotonic() < deadline or (sum(psutil.cpu_times()) == sum(snapshot) and time.monotonic() < gives_up):
        pass

    readings: list[float | None] = []
    fresh = threading.Thread(target=lambda: readings.append(ro.measured_cpu_percent()))
    fresh.start()
    fresh.join()

    assert readings[0] is not None and readings[0] > 0.0, readings


def _an_unread_compute(monkeypatch):
    import core.runtime.resource_observation as ro

    unread = ro.ComputeObservation(
        provenance=ro.ObservationProvenance(source=ro.ObservationSource.HOST, scenario_id="unread"),
        cpu_percent=0.0, cpu_count=8, load_1m=1.0, cpu_percent_measured=False,
    )
    observer = ro.get_resource_observer()
    monkeypatch.setattr(observer, "compute", lambda: unread)
    monkeypatch.setattr(ro, "get_resource_observer", lambda: observer)


def test_an_unread_cpu_figure_raises_no_strain(monkeypatch):
    """17 false "resource strain: cpu at 100%" flags to her immune system, 14 and 15 November 2026."""
    from core.security.enforcement import ResourceMonitor

    _an_unread_compute(monkeypatch)
    monitor = ResourceMonitor()
    reading = monitor.sample()

    assert "cpu" not in reading
    assert reading.get("mem") is not None


def test_an_unread_cpu_figure_is_no_spike_in_her_voice(monkeypatch):
    """LIVE 15 November 2026, 16:11: "CPU usage is at 100%" in her conversation, her pulse at 17.6%."""
    from core.fictional import jarvis

    _an_unread_compute(monkeypatch)
    assert jarvis._a_cpu_reading() is None
