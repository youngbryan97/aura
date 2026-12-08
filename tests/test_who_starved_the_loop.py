"""The event loop reports the CPU observations collected during a late sample."""
from __future__ import annotations

from core.runtime.resource_observation import SimulatedResourceObserver, resource_observer_scope
from core.utils import concurrency


def test_host_and_process_cpu_observations_preserve_their_windows():
    with resource_observer_scope(SimulatedResourceObserver(load_1m=34.0, cpu_count=18)):
        said = concurrency._starvation_evidence(1.3)
    assert said == (
        "The cause of the wait is undetermined. Other threads in this process used 1.30 cores during the sample. "
        "One-minute host load averaged 1.89 per core."
    )


def test_missing_cpu_observations_do_not_imply_an_idle_system():
    class NoLoad(SimulatedResourceObserver):
        def host_load_per_core(self) -> None:
            return None

    with resource_observer_scope(NoLoad()):
        said = concurrency._starvation_evidence(None)
    assert said == "The cause of the wait is undetermined."


def test_the_threads_that_ran_while_she_waited_are_named():
    """14 November 2026: 10.49 s of lag on 7% of a core while her other threads used 1.13 cores, and nothing said
    which thread. The CPU each thread spent over the window says it, where a stack taken afterwards may not."""
    import sys
    import threading
    import time

    from core.runtime.thread_cpu import every_thread_cpu, who_ran_meanwhile

    if sys.platform not in ("darwin", "linux"):
        return
    stop = time.monotonic() + 0.8

    def holds_the_interpreter():
        while time.monotonic() < stop:
            sum(range(1000))

    before = every_thread_cpu()
    began = time.monotonic()
    busy = threading.Thread(target=holds_the_interpreter, name="a busy worker")
    busy.start()
    time.sleep(0.4)
    said = who_ran_meanwhile(before, time.monotonic() - began, leave_out=threading.get_ident())
    busy.join()

    assert said.startswith("Ran meanwhile: a busy worker "), said
    assert "holds_the_interpreter" in said


def test_the_names_reach_the_starvation_line():
    said = concurrency._starvation_evidence(1.3, "Ran meanwhile: mlx-reader 96% of a core.")
    assert said.endswith("Ran meanwhile: mlx-reader 96% of a core.")
