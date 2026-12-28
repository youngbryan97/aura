"""What a run waits for before it moves her clock (core/subject/in_flight.py)."""

from __future__ import annotations

import asyncio
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from core.subject.clock import ExperimentClock
from core.subject.in_flight import InFlight


@pytest.fixture
def started():
    work: list[InFlight] = []

    def begin(patience: float) -> InFlight:
        work.append(InFlight(patience))
        work[-1].install()
        return work[-1]

    yield begin
    for one in work:
        one.uninstall()


@pytest.mark.asyncio
async def test_a_task_a_pooled_call_and_a_thread_have_all_ended(started):
    work = started(10.0)
    landed: list[str] = []

    async def beside() -> None:
        await asyncio.sleep(0.03)
        landed.append("task")

    def pooled() -> None:
        time.sleep(0.06)
        landed.append("call")

    def alone() -> None:
        time.sleep(0.09)
        landed.append("thread")

    async def gave_up() -> None:
        # Whoever asked stops waiting, and the call goes on without them.
        try:
            await asyncio.wait_for(asyncio.to_thread(pooled), timeout=0.01)
        except TimeoutError:
            landed.append("gave up")

    kept = [asyncio.create_task(beside()), asyncio.create_task(gave_up())]
    threading.Thread(target=alone, daemon=True).start()
    await work.settle()

    assert sorted(landed) == ["call", "gave up", "task", "thread"]
    assert all(task.done() for task in kept)
    assert not work.unfinished() and not work.overstayed
    assert work.waits == 1


@pytest.mark.asyncio
async def test_work_that_starts_more_work_is_followed_to_the_end(started):
    work = started(10.0)
    landed: list[int] = []

    async def chain(left: int) -> None:
        await asyncio.sleep(0.005)
        landed.append(left)
        if left:
            kept.append(asyncio.create_task(chain(left - 1)))

    kept = [asyncio.create_task(chain(4))]
    await work.settle()

    assert landed == [4, 3, 2, 1, 0]


@pytest.mark.asyncio
async def test_a_loop_already_running_is_left_alone_and_one_that_never_ends_is_named_once(started):
    async def forever() -> None:
        while True:
            await asyncio.sleep(0.01)

    before = asyncio.create_task(forever(), name="a-loop-from-before")
    await asyncio.sleep(0)
    work = started(0.05)

    await work.settle()
    assert work.waits == 0

    async def late() -> None:
        await forever()

    first = asyncio.create_task(late(), name="late-1")
    await work.settle()
    assert list(work.overstayed.values()) == [1]
    assert "late" in next(iter(work.overstayed))

    second = asyncio.create_task(late(), name="late-2")
    began = time.monotonic()
    await work.settle()
    assert time.monotonic() - began < 0.05
    assert work.summary()["waits"] == 1

    for task in (before, first, second):
        task.cancel()


def test_it_comes_off_with_the_clock():
    async def run() -> None:
        clock = ExperimentClock(0.03)
        clock.work = InFlight(1.0)
        clock.work.install()
        clock.install()
        assert ThreadPoolExecutor.submit is not real
        clock.uninstall()

    real = ThreadPoolExecutor.submit
    asyncio.run(run())
    assert ThreadPoolExecutor.submit is real
