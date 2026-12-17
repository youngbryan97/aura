"""Her turns at a board run in threads of the game's own: what the rest of her mind queues does not hold her move up.

LIVE 17 December 2026 her turns went to the sixteen threads every part of her mind shares. Turn 76 thought for 85.8 s,
and its search had a few thousandths of a second of it; turn 77 thought for eight minutes without a move. Timed on a
copy of the game, every step of both took under a second.
"""

from __future__ import annotations

import asyncio
import contextvars
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from core.agency import playing_pieces_by_kind as P

_SEEN = contextvars.ContextVar("seen_in_her_turn", default="")


async def _with_the_shared_threads_held(work):
    """``work`` run while the loop's shared threads, one of them, are held by a job that waits on a release."""
    loop = asyncio.get_running_loop()
    shared = ThreadPoolExecutor(max_workers=1)
    loop.set_default_executor(shared)
    release = threading.Event()
    holding = loop.run_in_executor(None, release.wait)
    queued = loop.run_in_executor(None, time.sleep, 0)
    try:
        return await work()
    finally:
        release.set()
        await holding
        await queued
        shared.shutdown(wait=True)


def test_a_step_of_her_turn_does_not_wait_for_the_shared_threads():
    async def main():
        games_threads = ThreadPoolExecutor(max_workers=2, thread_name_prefix="her-turn")
        mark = P._HER_GAMES_THREADS.set((games_threads, []))
        _SEEN.set("her game")
        try:
            async def work():
                queued = P._shared_threads_queued()
                began = time.monotonic()
                said = await asyncio.wait_for(P._in_her_games_thread(lambda: _SEEN.get()), timeout=5.0)
                return queued, said, time.monotonic() - began, list(P._HER_GAMES_THREADS.get()[1])

            return await _with_the_shared_threads_held(work)
        finally:
            P._HER_GAMES_THREADS.reset(mark)
            games_threads.shutdown(wait=True)

    queued, said, took, waited = asyncio.run(main())
    assert queued == 1
    assert said == "her game"
    assert took < 1.0
    assert len(waited) == 1 and waited[0] < 1.0


def test_with_no_game_of_her_own_a_step_goes_to_the_shared_threads():
    async def main():
        async def work():
            return await asyncio.wait_for(P._in_her_games_thread(lambda: "done"), timeout=0.5)

        try:
            return await _with_the_shared_threads_held(work)
        except TimeoutError:
            return "waited for the shared threads"

    assert P._HER_GAMES_THREADS.get() is None
    assert asyncio.run(main()) == "waited for the shared threads"


def test_every_step_her_game_waits_on_goes_through_the_games_own_threads():
    import ast
    import inspect

    tree = ast.parse(inspect.getsource(P))
    awaited_in = []
    for function in ast.walk(tree):
        if not isinstance(function, ast.AsyncFunctionDef):
            continue
        for node in ast.walk(function):
            if (isinstance(node, ast.Await) and isinstance(node.value, ast.Call)
                    and isinstance(node.value.func, ast.Attribute) and node.value.func.attr == "to_thread"):
                awaited_in.append(function.name)
    assert awaited_in == ["_in_her_games_thread"]
