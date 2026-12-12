"""A change to a record she keeps is read, changed and written under one lock, and that is its commit, not a taint.

`what_she_learned.change` holds the lock on her records, a file's, across one read, change and write of a world's
record, so two changes made at once, in this process or another, cannot each read the record without the other and
keep the second over the first. The write fsyncs. LIVE 29 November to 2 December 2026, when the lock was one lockdep
wraps, it reported that as a blocking operation under a lock at the end of 14 games, and each report tainted her
runtime. The hold is the commit step and is never on her event loop.
"""
from __future__ import annotations

import asyncio

from core.runtime import lockdep, what_she_learned


def _splats() -> list[str]:
    return [str(splat) for splat in lockdep.get_validator().splats() if "what_she_learned" in str(splat)]


def test_a_change_written_under_its_lock_takes_no_blocking_splat(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(what_she_learned, "_KEPT_IN", tmp_path)
    before = _splats()
    what_she_learned.change("a test world", lambda held: {**held, "seen": int(held.get("seen", 0)) + 1})
    assert what_she_learned.recall("a test world")["seen"] == 1
    assert _splats() == before


def test_called_on_her_loop_the_change_is_made_off_it(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(what_she_learned, "_KEPT_IN", tmp_path)
    where: list[bool] = []

    def how(held: dict) -> dict:
        try:
            asyncio.get_running_loop()
            where.append(True)
        except RuntimeError:
            where.append(False)
        return {**held, "seen": 1}

    async def on_the_loop() -> None:
        what_she_learned.change("a test world", how)
        for _ in range(200):
            if where:
                break
            await asyncio.sleep(0.01)

    asyncio.run(on_the_loop())
    assert where == [False]
