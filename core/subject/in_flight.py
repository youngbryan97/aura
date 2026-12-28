"""What a step starts is finished before her clock moves on.

Her code hands work to tasks and threads and carries on without it. Live, that
work lands when the machine gets to it. In a run it then landed in this step
of the experiment's clock or in the next, by how busy the Mac was, and a thread
still going at a restore finished inside the next copy. Two copies of one saved
moment, with nothing done to either, came apart that way on 28 December 2026.

So a run waits, once before the clock moves and once before a reading, for
whatever has been started since the run was put on its clock. Everything
already running by then is standing work, a loop or a dispatcher that never
ends, and is left alone. So is anything that outlasts `patience` real seconds,
the time a phase is given: it is named in `overstayed`, and its kind is not
waited for again.
"""

from __future__ import annotations

import asyncio
import re
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import thread as pool_workers
from typing import Any
from weakref import WeakSet

from core.runtime.wall_clock import monotonic_time

__all__ = ["InFlight"]

#: How long the loop is given between looks at a thread. The run only waits
#: here, so this sets how soon it carries on and changes nothing it reads.
_LOOK_EVERY_S = 0.0005


def _kind(name: str) -> str:
    """A name without its running number: `Task-41` and `Task-97` are one kind."""
    return re.sub(r"[\d_-]+$", "", name)


def _task_kind(task: asyncio.Task[Any]) -> str:
    made_of = getattr(task.get_coro(), "__qualname__", "") or type(task.get_coro()).__name__
    return f"task {_kind(task.get_name())}:{made_of}"


class InFlight:
    """The tasks, pooled calls and threads a run has started and not yet finished."""

    def __init__(self, patience: float) -> None:
        self.patience = float(patience)
        #: Kinds of work that outlasted the wait, with how often each was met.
        self.overstayed: dict[str, int] = {}
        #: How many times a step had something to wait for, and the longest wait.
        self.waits = 0
        self.longest_wait_s = 0.0
        self._standing: WeakSet[Any] = WeakSet()
        self._calls: dict[Future[Any], str] = {}
        self._submit: Any = None

    # ── from when on ─────────────────────────────────────────────────────

    def install(self) -> None:
        """Count what is running now as standing, and note each pooled call from here on."""
        if self._submit is not None:
            return
        self._standing.update(asyncio.all_tasks())
        self._standing.update(threading.enumerate())
        real = self._submit = ThreadPoolExecutor.submit
        calls = self._calls

        def submit(pool: ThreadPoolExecutor, fn: Any, /, *args: Any, **kwargs: Any) -> Future[Any]:
            future = real(pool, fn, *args, **kwargs)
            called = args[0] if args and getattr(fn, "__name__", "") == "run" else fn
            called = getattr(called, "func", called)
            calls[future] = f"call {getattr(called, '__qualname__', type(called).__name__)}"
            future.add_done_callback(lambda done: calls.pop(done, None))
            return future

        ThreadPoolExecutor.submit = submit  # type: ignore[method-assign]

    def uninstall(self) -> None:
        if self._submit is not None:
            ThreadPoolExecutor.submit = self._submit  # type: ignore[method-assign]
            self._submit = None
            self._calls.clear()

    # ── what is still going ──────────────────────────────────────────────

    def unfinished(self) -> dict[Any, str]:
        """Each piece of work a step started that has not ended, with its kind."""
        current = asyncio.current_task()
        workers = getattr(pool_workers, "_threads_queues", {})
        found: dict[Any, str] = {
            task: _task_kind(task)
            for task in asyncio.all_tasks()
            if task is not current and not task.done()
        }
        found.update((future, kind) for future, kind in list(self._calls.items()) if not future.done())
        found.update(
            (thread, f"thread {_kind(thread.name)}")
            for thread in threading.enumerate()
            if thread is not threading.current_thread() and thread not in workers
        )
        return {
            work: kind
            for work, kind in found.items()
            if work not in self._standing and kind not in self.overstayed
        }

    async def settle(self) -> None:
        """Wait until nothing a step started is still going."""
        left = self.unfinished()
        if not left:
            return
        began = monotonic_time()
        while left:
            if monotonic_time() - began > self.patience:
                for work, kind in left.items():
                    self._standing.add(work)
                    self.overstayed[kind] = self.overstayed.get(kind, 0) + 1
                break
            await asyncio.sleep(_LOOK_EVERY_S)
            left = self.unfinished()
        self.waits += 1
        self.longest_wait_s = max(self.longest_wait_s, monotonic_time() - began)

    def summary(self) -> dict[str, Any]:
        return {
            "waits": self.waits,
            "longest_wait_s": round(self.longest_wait_s, 3),
            "overstayed": dict(sorted(self.overstayed.items())),
        }
