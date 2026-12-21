"""A lock or a permit taken on a worker thread for a coroutine, and given back where the coroutine is gone.

``await asyncio.to_thread(lock.acquire, True, 2.0)`` leaks. Where the waiting task is cancelled, the thread goes on
waiting, takes the lock after nobody is there for it, and it is never released. LIVE 21 December 2026 a chat turn was
cancelled as it let go of the foreground lane, the lane's lock was left taken, and the next thing to ask what state the
lane was in was her event loop. She answered nothing for half an hour and could not be stopped cleanly.

Here the thread hands the lock over only to a waiter that is still there. One cancelled before the lock was taken has it
given back by the thread; one cancelled after it was handed over, and before it was told, gives it back itself."""
from __future__ import annotations

import asyncio
from collections.abc import Callable

from core.runtime.lockdep import checked_lock

__all__ = ["taken_off_the_loop"]

#: Held only while a lock's handing over is marked, by the thread that took it or the waiter that left.
_HANDING = checked_lock("runtime.taken_off_the_loop.handing")


async def taken_off_the_loop(take: Callable[[], bool], give_back: Callable[[], object]) -> bool:
    """Whether ``take``, run on a worker thread, took the lock for this coroutine. Cancelled, the lock is not kept."""
    gone = handed = False

    def for_the_waiter() -> bool:
        nonlocal handed
        if not take():
            return False
        with _HANDING:
            if not gone:
                handed = True
                return True
        give_back()
        return False

    try:
        return await asyncio.to_thread(for_the_waiter)
    except asyncio.CancelledError:
        with _HANDING:
            gone, kept = True, handed
        if kept:
            give_back()
        raise
