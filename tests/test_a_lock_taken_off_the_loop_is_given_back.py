"""A lock taken on a worker thread for a coroutine is given back where the coroutine is gone
(core/runtime/taken_off_the_loop.py).

LIVE 21 December 2026 a chat turn was cancelled as it let go of the foreground lane. The thread waiting on the lane's
lock for it took the lock with nobody there, her event loop asked what state the lane was in, and she answered nothing
for half an hour.
"""
from __future__ import annotations

import ast
import asyncio
import threading
import time
from pathlib import Path

import pytest

from core.runtime.taken_off_the_loop import taken_off_the_loop

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[1]


def _free(lock: threading.Lock, within_s: float = 2.0) -> bool:
    """Whether the lock can be had, given the time a thread needs to give it back."""
    if had := lock.acquire(timeout=within_s):
        lock.release()
    return had


def _keep_the_loop_busy_until_taken(lock: threading.Lock, within_s: float = 2.0) -> None:
    """Hold the thread the loop runs on, as a long step on it does, until another thread has the lock."""
    until = time.monotonic() + within_s
    while not lock.locked() and time.monotonic() < until:
        time.sleep(0.001)
    time.sleep(0.02)


async def _waiting(lock: threading.Lock) -> asyncio.Task:
    task = asyncio.create_task(taken_off_the_loop(lambda: lock.acquire(True, 2.0), lock.release))
    await asyncio.sleep(0.05)
    return task


@pytest.mark.asyncio
async def test_it_is_taken_for_a_waiter_that_is_there() -> None:
    lock = threading.Lock()
    assert await taken_off_the_loop(lambda: lock.acquire(True, 0.5), lock.release) is True
    assert lock.locked()
    assert await taken_off_the_loop(lambda: lock.acquire(True, 0.01), lock.release) is False
    lock.release()


@pytest.mark.asyncio
async def test_a_waiter_cancelled_before_it_is_taken_leaves_it_free() -> None:
    lock = threading.Lock()
    lock.acquire()
    task = await _waiting(lock)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    lock.release()
    await asyncio.sleep(0.05)   # the thread left behind takes it now, with nobody there
    assert await asyncio.to_thread(_free, lock)


@pytest.mark.asyncio
async def test_a_waiter_cancelled_after_it_is_taken_and_before_it_is_told_leaves_it_free() -> None:
    lock = threading.Lock()
    task = asyncio.create_task(taken_off_the_loop(lambda: lock.acquire(True, 2.0), lock.release))
    await asyncio.sleep(0)
    _keep_the_loop_busy_until_taken(lock)    # the thread has it, and the waiter has not heard
    assert lock.locked()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert await asyncio.to_thread(_free, lock)


@pytest.mark.asyncio
async def test_a_turn_cancelled_as_it_lets_go_of_the_lane_leaves_the_lane_free(monkeypatch) -> None:
    from core.brain.llm import mlx_client as mlx

    lock = threading.Lock()
    monkeypatch.setattr(mlx, "_FOREGROUND_OWNER_LOCK", lock)
    monkeypatch.setattr(mlx, "_FOREGROUND_OWNER_NAME", None)
    done = asyncio.Event()

    async def turn() -> None:
        async with mlx._foreground_owner_context("a turn", foreground_request=True):
            await done.wait()

    task = asyncio.create_task(turn())
    await asyncio.sleep(0.05)
    assert mlx._FOREGROUND_OWNER_NAME == "a turn"
    lock.acquire()              # something else reads the lane as the turn ends
    done.set()
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    lock.release()
    await asyncio.sleep(0.05)
    assert await asyncio.to_thread(_free, lock)
    assert mlx._FOREGROUND_OWNER_NAME is None, "and the lane is nobody's"


def test_what_state_the_lane_is_in_is_told_while_its_lock_is_held(monkeypatch) -> None:
    from core.brain.llm import mlx_client as mlx
    from tests.test_mlx_client_resilience import TEST_MODEL

    lock = threading.Lock()
    monkeypatch.setattr(mlx, "_FOREGROUND_OWNER_LOCK", lock)
    client = mlx.MLXLocalClient(model_path=TEST_MODEL)
    told: list[dict] = []
    with lock:
        asking = threading.Thread(target=lambda: told.append(client.get_lane_status()), daemon=True)
        asking.start()
        asking.join(5.0)
        assert told, "asking waited on the lane's lock"


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["RobustLock", "RobustSemaphore"])
async def test_her_own_locks_are_not_stranded_by_a_waiter_that_left(kind) -> None:
    from core.utils import concurrency

    lock = getattr(concurrency, kind)(name=f"a {kind} for this test")
    assert await lock.acquire()
    waiter = asyncio.create_task(lock.acquire())
    await asyncio.sleep(0.05)
    waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter
    lock.release()
    await asyncio.sleep(0.05)
    assert await asyncio.wait_for(lock.acquire(), 3.0)
    lock.release()


def _handed_to_a_thread(tree: ast.AST) -> list[int]:
    """The lines where a lock's own ``acquire`` is given to a worker thread to run for a coroutine."""
    found = []
    for call in ast.walk(tree):
        if isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute) and call.args and \
                call.func.attr in ("to_thread", "run_in_executor"):
            for given in call.args[:2]:
                if isinstance(given, ast.Attribute) and given.attr == "acquire" and any(
                        kind in ast.unparse(given.value).lower() for kind in ("lock", "sem", "gate", "mutex")):
                    found.append(call.lineno)
    return found


def test_no_lock_is_given_to_a_thread_without_somebody_to_give_it_back() -> None:
    assert _handed_to_a_thread(ast.parse("await asyncio.to_thread(self._lock.acquire, True, 2.0)")) == [1]
    leaks = {}
    for part in ("core", "interface", "skills", "infrastructure", "llm", "executors", "security"):
        for path in (ROOT / part).rglob("*.py"):
            text = path.read_text(encoding="utf-8")
            if ".acquire" in text and (lines := _handed_to_a_thread(ast.parse(text))):
                leaks[str(path.relative_to(ROOT))] = lines
    assert not leaks, "core.runtime.taken_off_the_loop.taken_off_the_loop gives it back where the waiter is gone"
