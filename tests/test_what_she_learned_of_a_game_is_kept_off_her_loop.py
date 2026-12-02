"""What she learned of a game is kept in one thread of its own where the keep is asked for on her event loop.

Her play keeps what she learned of a game from three coroutines (core/skills/screen_pursuit_as_it_happens.py), and the
write fsyncs: LIVE 1 and 2 December 2026 every task of hers waited on the disk at the end of a game. The record is
read from what her play holds at once, and written in a thread; one thread, so each keep lands after the one before.
"""
from __future__ import annotations

import asyncio
import threading
from types import SimpleNamespace


def test_a_keep_asked_for_on_the_loop_is_written_off_it_and_in_order(monkeypatch) -> None:
    import core.runtime.what_she_learned as learned
    import core.skills.games_on_her_record as record

    written: list[tuple[str, bool]] = []
    monkeypatch.setattr(learned, "remember", lambda world, what: written.append(
        (what["n"], threading.current_thread() is threading.main_thread())) or True)
    monkeypatch.setattr("core.agency.what_she_keeps_of_a_game.to_keep", lambda keep: {"n": keep["n"]})
    monkeypatch.setattr(record, "_this_game", lambda page: "a game")
    monkeypatch.setattr(record, "ended_play", lambda page: None)
    monkeypatch.setattr("core.cognition.when_more_thought_changes_the_answer.settled", lambda what: {})

    async def three_keeps() -> None:
        for n in ("first", "second", "third"):
            record._keep_what_she_learned(SimpleNamespace(), {"n": n})
        for _ in range(200):
            if len(written) == 3:
                return
            await asyncio.sleep(0.01)

    asyncio.run(three_keeps())
    assert written == [("first", False), ("second", False), ("third", False)]
    # Off any loop it is kept where it is asked for.
    record._keep_what_she_learned(SimpleNamespace(), {"n": "fourth"})
    assert written[-1] == ("fourth", True)
