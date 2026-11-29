"""What she keeps of a world is changed off her event loop where she is on it (core/runtime/what_she_learned.change).

LIVE 29 November 2026 lockdep reported an fsync on her event loop from what_she_learned.remember, reached from the end
of a game: her whole mind's record of what came of a decision was written there. An fsync on the loop once froze it
for twenty minutes.
"""
from __future__ import annotations

import asyncio
import threading

import pytest

from core.runtime import what_she_learned
from core.runtime.what_she_learned import change, recall, remember

pytestmark = pytest.mark.unit

WORLD = "a-record-changed-off-the-loop"


def _counted(record: dict) -> dict:
    record["n"] = int(record.get("n", 0)) + 1
    return record


def test_off_any_loop_the_change_is_made_where_it_is_asked() -> None:
    remember(WORLD, {"n": 1})
    change(WORLD, _counted)
    assert recall(WORLD)["n"] == 2


def test_on_her_loop_the_change_is_made_in_a_thread_and_none_is_lost(monkeypatch) -> None:
    remember(WORLD, {"n": 0})
    loop_thread: list[int] = []
    written_in: list[int] = []
    kept = what_she_learned.remember

    def remembered(*args, **kwargs):
        written_in.append(threading.get_ident())
        return kept(*args, **kwargs)

    monkeypatch.setattr(what_she_learned, "remember", remembered)

    async def at_the_end_of_games() -> None:
        loop_thread.append(threading.get_ident())
        for _ in range(20):
            change(WORLD, _counted)

    asyncio.run(at_the_end_of_games())
    assert recall(WORLD)["n"] == 20
    assert written_in and loop_thread[0] not in written_in


def test_a_change_that_leaves_it_writes_nothing_and_one_that_fails_is_reported_not_raised(monkeypatch) -> None:
    remember(WORLD, {"n": 5})
    change(WORLD, lambda record: None)
    assert recall(WORLD)["n"] == 5

    def broken(record: dict) -> dict:
        raise ValueError("it broke")

    change(WORLD, broken)
    assert recall(WORLD)["n"] == 5
