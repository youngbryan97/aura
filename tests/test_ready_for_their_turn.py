"""What she gets ready on someone's time stands in only for what their own turn could not get, and never costs it time.

After she answers somebody the turn is theirs, and while they read and write she recalls what bears on the exchange as
it stands (core/cognition/ready_for_their_turn.py). Their words decide what is recalled for their turn; what she got
ready stands in where that comes back empty (suggestions of 23 November 2026, item 21).
"""
from __future__ import annotations

import asyncio

from core.cognition.ready_for_their_turn import ReadyForTheirTurn


def test_what_was_got_ready_is_there_when_their_turn_comes_once() -> None:
    async def run():
        ready = ReadyForTheirTurn()

        async def recall():
            return "what bears on it"

        ready.get_ready("Bryan", recall)
        await asyncio.sleep(0.01)
        ready.their_turn_came("Bryan")
        return ready.take("Bryan"), ready.take("Bryan")

    assert asyncio.run(run()) == ("what bears on it", None)


def test_their_turn_coming_stops_work_still_under_way_for_it() -> None:
    async def run():
        ready, stopped = ReadyForTheirTurn(), []

        async def slow():
            try:
                await asyncio.sleep(10)
            except asyncio.CancelledError:
                stopped.append(True)
                raise
            return "too late"

        ready.get_ready("Bryan", slow)
        await asyncio.sleep(0.01)
        ready.their_turn_came("Bryan")
        await asyncio.sleep(0.01)
        return ready.take("Bryan"), stopped

    assert asyncio.run(run()) == (None, [True])


def test_what_was_got_ready_before_the_sitting_began_is_not_used() -> None:
    async def run():
        ready = ReadyForTheirTurn()

        async def recall():
            return "from before"

        ready.get_ready("Bryan", recall)
        await asyncio.sleep(0.01)
        return ready.take("Bryan", since=10 ** 12)

    assert asyncio.run(run()) is None


def test_a_turns_recall_that_comes_back_empty_is_stood_in_for_and_one_that_does_not_is_not(monkeypatch) -> None:
    from datetime import datetime, timezone
    from time import time

    import core.memory.rag_bridge as rag_bridge
    import interface.routes.chat_lane_bookkeeping as bookkeeping
    from core.conversation.our_shared_past import SharedPastScope, bind_shared_past_scope

    monkeypatch.setattr(bookkeeping, "_READY", {})
    monkeypatch.setattr(bookkeeping._chat_memory_state, "_chat_memory_identity", lambda: ("bryan", "owner"))
    now = datetime.fromtimestamp(time() - 5, timezone.utc).isoformat()
    exchange = {"id": "delivered", "user": "first user", "aura": "first answer", "status": "complete",
                "principal_id": "bryan", "principal_surface": "owner", "session_id": "first",
                "aura_sha256": "original", "timestamp": now, "completed_at": now}
    other = {**exchange, "session_id": "second", "user": "second user", "aura": "second answer"}
    monkeypatch.setattr(bookkeeping._chat_memory_state, "_conversation_log", [exchange, other])

    async def no_earlier(_message, _began):
        return None

    monkeypatch.setattr(bookkeeping, "_her_earlier_answers_to", no_earlier)
    live = {"recalled": ""}
    current = "and what about the second one?"

    async def fetch(query, **_how):
        return live["recalled"]

    async def prepare(query, **_how):
        return rag_bridge.RecallCandidates(({"text": "prepared for " + query},))

    monkeypatch.setattr(rag_bridge, "fetch_deep_context", fetch)
    monkeypatch.setattr(rag_bridge, "retrieve_candidates", prepare)
    from core.memory import bears_on_it

    monkeypatch.setattr(bears_on_it, "bear_on",
                        lambda request, texts, **_how: [request == current] * len(texts))

    async def run():
        first = SharedPastScope("first", "bryan", "owner")
        second = SharedPastScope("second", "bryan", "owner")
        with bind_shared_past_scope(first):
            bookkeeping._prepare_recall_after_delivery(first, exchange)
            await asyncio.sleep(0.01)
        with bind_shared_past_scope(second):
            assert await bookkeeping._fetch_deep_memory_context(current) == ""
            bookkeeping._prepare_recall_after_delivery(second, other)
            await asyncio.sleep(0.01)
            other["aura_sha256"] = "revised"
            assert await bookkeeping._fetch_deep_memory_context(current) == ""
        with bind_shared_past_scope(first):
            assert "prepared for first user first answer" in await bookkeeping._fetch_deep_memory_context(current)
            assert await bookkeeping._fetch_deep_memory_context(current) == ""
            bookkeeping._prepare_recall_after_delivery(first, exchange)
            await asyncio.sleep(0.01)
            live["recalled"] = "recalled for their words"
            assert await bookkeeping._fetch_deep_memory_context(current) == "recalled for their words"
            live["recalled"] = ""
            assert await bookkeeping._fetch_deep_memory_context(current) == ""
            bookkeeping._prepare_recall_after_delivery(first, exchange)
            await asyncio.sleep(0.01)
            assert await bookkeeping._fetch_deep_memory_context("What is the weather?") == ""

    asyncio.run(run())


def test_running_out_of_time_is_said_as_that_and_leaves_nothing_ready(caplog) -> None:
    async def run():
        ready = ReadyForTheirTurn()

        async def recall():
            async with asyncio.timeout(0.01):
                await asyncio.sleep(5)

        ready.get_ready("somebody", recall)
        await asyncio.sleep(0.05)
        return ready.take("somebody")

    with caplog.at_level("INFO", logger="Aura.ReadyForTheirTurn"):
        assert asyncio.run(run()) is None
    assert "in the time it had" in caplog.text and "failed" not in caplog.text
