"""A turn of a game she is playing reaches her model as what came back from her call to play it, not as the person's
words (core/together/as_it_goes.composed_after).

LIVE 5 December 2026, 16:26 UTC, playing Stockfish in En Croissant for Bryan, her remark on her own move was "I'm
seeing you mid-game ... You moved your queen from a4 to d1". The turn had gone into her conversation as the person's
turn, under a heading: the fault her look at the screen had on 17 November, mended there by giving the reading as the
reply to her own call to read the screen.
"""
from __future__ import annotations

import asyncio
import time

import pytest

from core.together import as_it_goes

pytestmark = pytest.mark.unit

CALL = ("computer_use", {"action": "pursue_on_screen", "target": {"goal": "Play Stockfish in En Croissant"}})
READING = "What you did: my piece that runs any way from a4 to d1.\nThey answered: their pawn from h7 to h5."


@pytest.fixture
def asked(monkeypatch) -> list[list[dict]]:
    seen: list[list[dict]] = []

    async def cortex(messages, **_kwargs):
        seen.append(messages)
        return "I pulled her back home; h5 is theirs to explain."

    monkeypatch.setattr("core.brain.her_unprompted_turn.on_her_cortex", cortex)
    return seen


def test_a_turn_is_what_her_call_brought(monkeypatch, asked) -> None:
    monkeypatch.setattr("core.together.remarks.said_since", lambda _began: [])
    said = asyncio.run(as_it_goes.composed_after(CALL)(as_it_goes.HEADING, READING))
    assert said.startswith("I pulled her back home")
    messages = asked[-1]
    assert [m["role"] for m in messages] == ["user", "assistant", "tool"]
    assert messages[0] == {"role": "user", "content": ""}, "the person is there and has said nothing"
    assert messages[1]["tool_calls"][0]["function"] == {"name": CALL[0], "arguments": CALL[1]}
    assert messages[2]["content"] == READING
    assert not any(m["role"] == "user" and "a4 to d1" in str(m["content"]) for m in messages)


def test_with_his_words_waiting_the_turn_stands_beside_them(monkeypatch, asked) -> None:
    monkeypatch.setattr("core.together.remarks.said_since",
                        lambda _began: [(time.time() - 5.0, "user", "How is it going?")])
    asyncio.run(as_it_goes.composed_after(CALL)(as_it_goes.HEADING, READING))
    messages = asked[-1]
    assert messages[-2] == {"role": "user", "content": "How is it going?"}
    assert messages[-1]["role"] != "user" and "a4 to d1" in messages[-1]["content"]

