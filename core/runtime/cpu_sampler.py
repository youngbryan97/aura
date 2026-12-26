"""Processor use, read so that a zero means idle and never "not looked yet".

Moved out of ``core/runtime/resource_observation.py`` on 14 November 2026, when
her event loop stopped taking this sampler's lock.
"""

from __future__ import annotations

import asyncio
import logging
import math
import os
import time
from typing import Any

import psutil

from core.runtime import work_somebody_asked_for
from core.runtime.lockdep import LockRank, checked_lock, get_validator
from core.runtime.walks_on_one_thread import done_by_the_walker
from core.runtime.when_a_process_began import when_it_began

logger = logging.getLogger("Runtime.ResourceObservation")

#: Processor use is the difference between two samples of the kernel's
#: counters, so a reading with nothing to subtract is exactly 0.0 and looks
#: like a measurement.
#:
#: LIVE, 2026-08-25: "How hard is the machine you run on working right now?
#: Give me a number you can stand behind." The freshly taken sample said 0.0%
#: on a host sitting at 24%.
#:
#: The sampler keeps its own snapshot of the counters rather than psutil's.
#: psutil 7 keeps the baseline for cpu_percent(interval=None) per THREAD, so
#: the seed taken at import served only the importing thread, and every other
#: thread's first reading had nothing to subtract: her health pulse read "CPU
#: 0.0%" every few samples on 13 and 14 November, between readings such as 31.9% and 47.7%.
_CPU_SAMPLED_AT = 0.0
_CPU_TIMES_AT: Any = None

#: Under this many seconds of separation the counters may not have moved, and
#: a zero would mean "too soon to tell" rather than "idle".
_CPU_MINIMUM_WINDOW_S = 0.5


def _seed_cpu_counter() -> None:
    """Give the counter a baseline, without blocking anything."""
    global _CPU_SAMPLED_AT, _CPU_TIMES_AT
    try:
        _CPU_TIMES_AT = psutil.cpu_times()
    except (psutil.Error, OSError, RuntimeError, ValueError) as exc:
        logger.debug("CPU counter not seeded: %s", exc)
        return
    _CPU_SAMPLED_AT = time.monotonic()
    _yielding_seconds_since_last_scan()


#: What runs at a lower priority than this process yields the processors to it whenever both want them, so it takes
#: nothing she could have had. Bryan, 10 December 2026, of host CPU read as her strain: only work that competes with her
#: counts. Before, a test run at nice 19 beside her read as a machine at 90%, put her in minimal mode, was felt as damage
#: and capped what she thought in the background at 128 tokens. macOS counts niced time as user time (its host counters
#: give nice as 0), so what yields is read process by process: about a millisecond for 466 processes on this Mac.
_YIELDING_SECONDS = 0.0
_YIELDING_SEEN: dict[tuple[int, float], float] = {}
_YIELDING_SCANNED_AT = 0.0
_CPU_COMPETING_LAST_VALUE = 0.0

#: The span the machine's load is averaged over, in seconds: its one-minute load average, which forgets what it counted
#: by the same share each second. What yields is averaged as it is, to be taken out of it.
LOAD_SPAN_S = 60.0
_YIELDING_LOAD = 0.0
#: The cores that work competing with this process keeps busy, its own among it, averaged over the same span: none
#: until a reading has been taken, and the first is where the average begins.
_COMPETING_CORES: float | None = None


#: What work somebody asked her for takes of the processors: her own process, the application that work goes on in, and
#: what either began. She is thinking, or the other side of a game is, because she was asked to play it. LIVE 21
#: December 2026, asked for a game, her search was flagged every 15 s as an attack on the machine and put her in
#: minimal mode; it had her read as failing; and it was told her as something noticed, for which her model wrote an
#: opening move nobody had made. Only the readers that ask what strains her take it out: how many cores her search may
#: have (``measured_competing_cores``) counts her own among what is busy, as before.
_ASKED_SECONDS = 0.0
_ASKED_SEEN: dict[tuple[int, float], float] = {}
_ASKED_SCANNED_AT = 0.0
_CPU_STRAINING_LAST_VALUE = 0.0


def _asked_seconds_since_last_scan() -> float:
    """The processor seconds that work somebody asked for took since the last scan, by processes at this one's priority
    or above it: those below are counted as yielding. 0.0 where none is under way, and on the first scan of one, for
    what was spent before it began was not spent on it."""
    global _ASKED_SEEN, _ASKED_SCANNED_AT
    if not work_somebody_asked_for.under_way():
        _ASKED_SEEN, _ASKED_SCANNED_AT = {}, 0.0
        return 0.0
    applications = work_somebody_asked_for.the_applications_it_goes_on_in()
    since, first, me = _ASKED_SCANNED_AT, not _ASKED_SCANNED_AT, os.getpid()
    began: dict[int, list[psutil.Process]] = {}
    of_it: list[psutil.Process] = []
    try:
        mine = os.getpriority(os.PRIO_PROCESS, 0)
        for process in psutil.process_iter():
            try:
                with process.oneshot():
                    if process.pid == me or (applications and process.name().casefold() in applications):
                        of_it.append(process)
                    else:
                        began.setdefault(process.ppid(), []).append(process)
            # not a failure: a process that has ended, or that this user may not read, is none of hers.
            except (psutil.Error, OSError):
                continue
    except (AttributeError, OSError, psutil.Error) as exc:
        logger.debug("The processes could not be read, so nothing is taken as work she was asked for: %s", exc)
        return 0.0
    seen: dict[tuple[int, float], float] = {}
    added = 0.0
    while of_it:
        process = of_it.pop()
        of_it.extend(began.pop(process.pid, ()))
        try:
            with process.oneshot():
                if process.nice() > mine:
                    continue
                key, spent = (process.pid, when_it_began(process)), process.cpu_times()
        # not a failure: as above, and what it began is still looked at.
        except (psutil.Error, OSError):
            continue
        seen[key] = float(spent.user) + float(spent.system)
        before = _ASKED_SEEN.get(key)
        if before is not None:
            added += max(0.0, seen[key] - before)
        elif not first and key[1] >= since:
            added += seen[key]
    _ASKED_SEEN, _ASKED_SCANNED_AT = seen, time.time()
    return added


def _yielding_seconds_since_last_scan() -> float:
    """The processor seconds that processes running at a lower priority than this one took since the last scan. A
    process first seen running lower is counted from when it began only if it began since then: one turned down since
    is counted from the next scan, so what competes is never read as less than it was. 0.0 on the first scan."""
    global _YIELDING_SEEN, _YIELDING_SCANNED_AT
    try:
        mine = os.getpriority(os.PRIO_PROCESS, 0)
    except (AttributeError, OSError) as exc:
        logger.debug("This process's priority could not be read, so nothing is taken as yielding to it: %s", exc)
        return 0.0
    since, first = _YIELDING_SCANNED_AT, not _YIELDING_SCANNED_AT
    seen: dict[tuple[int, float], float] = {}
    added = 0.0
    for process in psutil.process_iter():
        try:
            with process.oneshot():
                if process.nice() <= mine:
                    continue
                key = (process.pid, when_it_began(process))
                spent = process.cpu_times()
        # not a failure: a process that has ended, or that this user may not read, is one whose share stays competing.
        except (psutil.Error, OSError):
            continue
        seen[key] = float(spent.user) + float(spent.system)
        before = _YIELDING_SEEN.get(key)
        if before is not None:
            added += max(0.0, seen[key] - before)
        elif not first and key[1] >= since:
            added += seen[key]
    _YIELDING_SEEN, _YIELDING_SCANNED_AT = seen, time.time()
    return added


def _busy_percent(before: Any, after: Any) -> float | None:
    """The share of processor time spent busy between two cpu_times() snapshots, as psutil counts it.

    None when the counters have not moved, which is "too soon to tell", not idle.
    """

    def total(times: Any) -> float:
        # Guest time is already counted in user time on Linux; psutil leaves it out once.
        return float(sum(times)) - float(getattr(times, "guest", 0.0)) - float(getattr(times, "guest_nice", 0.0))

    def busy(times: Any) -> float:
        return total(times) - float(times.idle) - float(getattr(times, "iowait", 0.0))

    elapsed = total(after) - total(before)
    if elapsed <= 0.0:
        return None
    return max(0.0, min(100.0, 100.0 * (busy(after) - busy(before)) / elapsed))


#: The last real reading, served to anyone who asks again before the counters
#: can have moved.
_CPU_LAST_VALUE = 0.0
_CPU_EVER_MEASURED = False
_CPU_SAMPLE_LOCK = checked_lock("resource_observation.cpu_sampler", rank=LockRank.LEAF)


def _read_against_the_snapshot(now: float) -> float | None:
    """A reading over the time since the last snapshot, which then moves here. Called holding the lock."""
    global _CPU_SAMPLED_AT, _CPU_TIMES_AT, _CPU_LAST_VALUE, _CPU_EVER_MEASURED, _CPU_COMPETING_LAST_VALUE
    global _COMPETING_CORES, _YIELDING_SECONDS, _YIELDING_LOAD, _ASKED_SECONDS, _CPU_STRAINING_LAST_VALUE
    times = psutil.cpu_times()
    before = _CPU_TIMES_AT
    reading = _busy_percent(before, times) if before is not None else None
    if reading is None:
        if _CPU_TIMES_AT is None:
            _CPU_TIMES_AT, _CPU_SAMPLED_AT = times, now
        return None
    yielded = _yielding_seconds_since_last_scan()
    _YIELDING_SECONDS += yielded
    asked = _asked_seconds_since_last_scan()
    _ASKED_SECONDS += asked
    passed = now - _CPU_SAMPLED_AT
    elapsed = float(sum(times)) - float(sum(before))
    _CPU_TIMES_AT, _CPU_SAMPLED_AT = times, now
    _CPU_LAST_VALUE, _CPU_EVER_MEASURED = reading, True
    _CPU_COMPETING_LAST_VALUE = max(0.0, reading - (100.0 * yielded / elapsed if elapsed > 0.0 else 0.0))
    _CPU_STRAINING_LAST_VALUE = max(0.0, _CPU_COMPETING_LAST_VALUE - (100.0 * asked / elapsed if elapsed > 0.0 else 0.0))
    if passed > 0.0:
        kept = math.exp(-passed / LOAD_SPAN_S)
        _YIELDING_LOAD = _YIELDING_LOAD * kept + yielded / passed * (1.0 - kept)
        competing = _CPU_COMPETING_LAST_VALUE / 100.0 * (os.cpu_count() or 1)
        _COMPETING_CORES = (competing if _COMPETING_CORES is None
                            else _COMPETING_CORES * kept + competing * (1.0 - kept))
    return reading


def measured_competing_cpu_percent() -> float | None:
    """Processor use by work that competes with this process: all of it but what runs at a lower priority and so
    yields to it. Read over the same window as ``measured_cpu_percent``, and on her event loop just as that is. None
    means no reading has been taken yet."""
    return None if measured_cpu_percent() is None else _CPU_COMPETING_LAST_VALUE


def measured_straining_cpu_percent() -> float | None:
    """Processor use by work that competes with this process and is not what somebody asked her for: what may be wrong
    with the machine, rather than what she is doing with it. None where no reading has been taken yet."""
    return None if measured_cpu_percent() is None else _CPU_STRAINING_LAST_VALUE


def measured_yielding_load() -> float:
    """How much of the machine's one-minute load average is work running at a lower priority than this process: the
    cores it kept busy, averaged as the load is. Less than the whole where such work waited for a core, for waiting
    counts in the load too, so what competes is never read as less than it was."""
    measured_cpu_percent()
    return _YIELDING_LOAD


def measured_competing_cores() -> float | None:
    """How many of the machine's cores are kept busy by work that competes with this process, its own among it, over the
    last minute or so. None where no reading has been taken yet.

    Read off what the processors did. The load average counts whoever is ready to run at the moment it looks, every five
    seconds, and a machine with many small things to do has more of those than it has work: MEASURED 12 December 2026
    over two minutes, the load 22.1 and 15.5 where 14.0 and 9.4 of 18 cores were busy, 5.6 and 5.5 of them with work
    that yields."""
    measured_cpu_percent()
    return _COMPETING_CORES


def yielding_cpu_seconds() -> float:
    """The processor seconds taken, since this process began reading them, by processes running at a lower priority
    than it: what a reader of the host's own counters takes out of their busy time over a period of its own."""
    return _YIELDING_SECONDS


def asked_work_cpu_seconds() -> float:
    """The processor seconds that work somebody asked for has taken, since this process began reading them: taken out
    of busy time as ``yielding_cpu_seconds`` is."""
    return _ASKED_SECONDS


def measured_cpu_percent() -> float | None:
    """Processor use over a window long enough for the counters to have moved.

    Never blocks twice. Asked again inside the window, it repeats the last real
    reading rather than waiting for a new one: this function is on the resource
    path that boot polls continuously, and a half-second wait per call took the
    runtime past the launcher's boot deadline and put it in a restart loop.

    The event loop can queue a refresh, and code holding a checked lock can
    read the published measurement. Neither waits for the sampler.
    None means no reading has been taken yet.
    """
    if get_validator().held_names():
        # Observation can be requested from a subsystem already in a
        # critical section. Refreshing here would acquire another leaf lock
        # and may scan processes or sleep while that subsystem is locked.
        return _CPU_LAST_VALUE if _CPU_EVER_MEASURED else None
    if _on_her_event_loop():
        return _cpu_percent_without_waiting()
    # One sampler, and one snapshot for every thread that asks.
    with _CPU_SAMPLE_LOCK:
        now = time.monotonic()
        if _CPU_TIMES_AT is not None and (now - _CPU_SAMPLED_AT) >= _CPU_MINIMUM_WINDOW_S:
            reading = _read_against_the_snapshot(now)
            if reading is not None:
                return reading
        if _CPU_EVER_MEASURED:
            return _CPU_LAST_VALUE
        # Nothing has ever been measured and the snapshot is too fresh to diff
        # against. One bounded wait, once per process and never on her loop, so
        # the first answer is a reading.
        if _CPU_TIMES_AT is None:
            _read_against_the_snapshot(now)
        time.sleep(max(0.0, _CPU_MINIMUM_WINDOW_S - (time.monotonic() - _CPU_SAMPLED_AT)))
        return _read_against_the_snapshot(time.monotonic())


def _on_her_event_loop() -> bool:
    try:
        asyncio.get_running_loop()
    # not a failure: no running loop in this thread is the answer: it is not her event loop.
    except RuntimeError:
        return False
    return True


#: One refresh waits on the walker at a time; set on the loop, cleared by the walker.
_CPU_REFRESH_QUEUED = False


def _cpu_percent_without_waiting() -> float | None:
    """The reading her event loop gets: the last one taken, never a wait for the next.

    Between 12 and 14 November 2026 lockdep caught her loop holding the
    sampler's lock past its 50 ms limit 18 times, the longest 239 ms, from the
    cognitive loop's free-energy tick and the subconscious loop. The work under the lock is one counter read; the
    time was the loop thread off the CPU while it held a lock that other
    threads wait on. The loop now reads the published reading, and the walker
    thread takes the next one, including the first, bounded wait.
    """
    global _CPU_REFRESH_QUEUED
    due = time.monotonic() - _CPU_SAMPLED_AT >= _CPU_MINIMUM_WINDOW_S
    if (due or not _CPU_EVER_MEASURED) and not _CPU_REFRESH_QUEUED:
        _CPU_REFRESH_QUEUED = True
        done_by_the_walker(_refresh_the_cpu_reading)
    return _CPU_LAST_VALUE if _CPU_EVER_MEASURED else None


def _refresh_the_cpu_reading() -> None:
    global _CPU_REFRESH_QUEUED
    try:
        measured_cpu_percent()
    finally:
        _CPU_REFRESH_QUEUED = False


_seed_cpu_counter()
