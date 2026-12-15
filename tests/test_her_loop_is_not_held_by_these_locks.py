"""Three locks lockdep caught holding her event loop live on 13 November 2026, each moved off it.

- conation.what_she_wants, 225 ms: her learning phase read the turn into her record of what she wants on the loop.
- influence_campaign.persist, 52 ms: a threading lock held across the awaits of an async write.
- the semantic runtime, built on the loop by autonomous resilience resolving every registered service to wire it
  (tests/test_autonomous_resilience.py holds that one).
"""
from __future__ import annotations

import asyncio
import threading
from types import SimpleNamespace

from core.verify import influence_campaign


def test_her_learning_phase_reads_the_turn_off_the_loop(monkeypatch):
    from core.affect import what_it_was_worth
    from core.conation import what_she_wants
    from core.phases import learning_phase
    from core.phases import memory_retrieval

    loop_thread = threading.get_ident()
    observed = []
    reading = SimpleNamespace(measured=False, as_dict=dict)

    async def load_record():
        return object()

    def learn(*_args, **_kwargs):
        observed.append(threading.get_ident())

    monkeypatch.setattr(what_it_was_worth, "disabled", lambda: False)
    monkeypatch.setattr(what_it_was_worth, "read_turn", lambda _state: reading)
    monkeypatch.setattr(what_it_was_worth, "broadcast", lambda _reading: "none")
    monkeypatch.setattr(what_it_was_worth, "teach_connections", lambda _reading: {})
    monkeypatch.setattr(memory_retrieval, "settle_on_what_it_was_worth", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(what_she_wants, "load_what_she_wants", load_record)
    monkeypatch.setattr(what_she_wants, "read_turn", learn)
    monkeypatch.setattr(learning_phase, "_recall_her_talk", lambda: 0)
    asyncio.run(learning_phase.read_what_the_turn_was_worth(SimpleNamespace(), exchange=("An exchange.",)))
    assert len(observed) == 1 and observed[0] != loop_thread


def test_the_influence_ledger_is_written_under_an_async_lock():
    assert hasattr(influence_campaign._PERSIST_LOCK, "__aenter__")

    async def two_writers_on_one_loop() -> None:
        async with influence_campaign._PERSIST_LOCK:
            pass
        async with influence_campaign._PERSIST_LOCK:
            pass

    asyncio.run(two_writers_on_one_loop())
