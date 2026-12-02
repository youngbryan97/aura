"""A change to a record she keeps is read, changed and written under one lock, and that is its commit, not a taint.

`what_she_learned.change` holds `what_she_learned.changing` across one read, change and write of a world's record, so
two changes made at once cannot each read the record without the other and keep the second over the first. The write
fsyncs. LIVE 29 November to 2 December 2026 lockdep reported it as a blocking operation under a lock at the end of 14
games, and each report tainted her runtime. The hold is the commit step, never on her event loop, and is sanctioned
with its reason as the other commit-step locks are; a hold on the loop is still caught by the loop-blocking check.
"""
from __future__ import annotations

import asyncio

from core.runtime import lockdep, what_she_learned


def _splats() -> list[str]:
    return [str(splat) for splat in lockdep.get_validator().splats() if "what_she_learned.changing" in str(splat)]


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


def test_the_sanction_says_why_the_hold_is_the_commit() -> None:
    reason = lockdep.SANCTIONED_BLOCKING_LOCKS["what_she_learned.changing"]
    assert "commit step" in reason and "event loop" in reason
