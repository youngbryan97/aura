"""Each undertaking of hers keeps its own record of what it read.

LIVE 6 December 2026: one background web search left every later desktop
action of hers refused, because a record opened at boot was shared by
everything started after it. A chat request, a practice game and a curiosity
exploration each begin from what the person or her own records gave them, so
each opens its own record, and a page read inside one still refuses that one.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from core.security.content_provenance import (
    ProvenanceClass,
    current_provenance,
    describe_untrusted_context,
    record_ingest,
    turn_scope,
)


@pytest.fixture(autouse=True)
def _nothing_read_before():
    """A test run before these in the same process leaves what it read in the record they would begin from."""
    with turn_scope():
        yield


def test_her_practice_opens_its_own_record(monkeypatch):
    from core.agency import practising_between_games as practice

    seen = {}

    async def in_turn(board):
        seen["before"] = describe_untrusted_context()
        record_ingest(ProvenanceClass.WEB, "a page the practice read")
        seen["after"] = describe_untrusted_context()

    monkeypatch.setattr(practice, "_practise_in_turn", in_turn)

    async def run():
        record_ingest(ProvenanceClass.WEB, "a page read by her curiosity")
        await practice._practise(("board", (0, 0)))
        return len(current_provenance().ingests)

    assert asyncio.run(run()) == 1
    assert seen["before"] == ""
    assert seen["after"]


def test_her_curiosity_keeps_what_it_read_to_itself(monkeypatch):
    from core.curiosity_engine import CuriosityEngine

    seen = {}

    async def in_turn(self, topic):
        record_ingest(ProvenanceClass.WEB, "a page")
        seen["inside"] = describe_untrusted_context()

    monkeypatch.setattr(CuriosityEngine, "_explore_in_turn", in_turn)

    async def run():
        current_provenance()
        engine = CuriosityEngine.__new__(CuriosityEngine)
        await engine._explore(object())
        return describe_untrusted_context()

    assert asyncio.run(run()) == ""
    assert seen["inside"]


def test_what_an_exploration_reads_in_its_subtasks_counts_against_it(monkeypatch):
    from core.curiosity_engine import CuriosityEngine

    seen = {}

    async def in_turn(self, topic):
        async def read():
            record_ingest(ProvenanceClass.WEB, "a page")

        await asyncio.gather(read())
        await asyncio.to_thread(record_ingest, ProvenanceClass.WEB, "another page")
        seen["ingests"] = len(current_provenance().ingests)

    monkeypatch.setattr(CuriosityEngine, "_explore_in_turn", in_turn)
    asyncio.run(CuriosityEngine.__new__(CuriosityEngine)._explore(object()))
    assert seen["ingests"] == 2


@pytest.mark.asyncio
async def test_a_chat_request_keeps_its_own_record(monkeypatch):
    from interface import server as server_module

    seen = {}

    def inspect(*_args, **_kwargs):
        seen["inherited"] = describe_untrusted_context()
        record_ingest(ProvenanceClass.WEB, "a page the request read")
        seen["own"] = describe_untrusted_context()
        raise RuntimeError("the request ends here")

    monkeypatch.setattr("core.security.defensive_runtime.inspect_chat_ingress", inspect)
    monkeypatch.setattr(
        "core.conversation.surface_delivery.note_route_delivered", lambda *_a, **_k: None
    )
    record_ingest(ProvenanceClass.WEB, "a page read before the request")

    await server_module.api_chat(
        server_module.ChatRequest(message="Hello, Aura."),
        SimpleNamespace(headers={}, client=SimpleNamespace(host="test")),
        None,
        None,
    )

    assert seen["inherited"] == ""
    assert seen["own"]
    assert [detail for _origin, detail in current_provenance().ingests] == [
        "a page read before the request"
    ]


@pytest.mark.parametrize("which", ["one", "the other"])
def test_what_one_test_read_is_not_what_the_next_one_read(which) -> None:
    """Whichever runs second fails where a test leaves what it read behind (tests/conftest.py)."""
    from core.security.content_provenance import ProvenanceClass, current_provenance, record_ingest

    assert not current_provenance().untrusted
    record_ingest(ProvenanceClass.EXTERNAL_DOCUMENT, which)
