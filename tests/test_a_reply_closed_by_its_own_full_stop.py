"""Asked to go on with a reply that was whole, she writes the full stop, and that finishes it.

23 December 2026, 19962b52f, an instruction question: her model ended a sentence of eight words itself. The word it ended
on made it read as cut, so she was asked to go on. She wrote ".", the router threw that away as punctuation only, the
runtime put a full stop there itself, and the reply was withheld because the runtime had written part of it.
"""
from __future__ import annotations

import pytest

from core.brain.llm_health_router import HealthAwareLLMRouter
from core.conversation.how_a_reply_ended import only_closes_it
from tests.test_a_long_reply_is_written_to_its_end import _asked, _Writes

ENDS_ON_A_SMALL_WORD = "Nobody in the village knew how old the bridge was"


@pytest.mark.parametrize("mark", [".", "!", "?", ".”", '."', "”", ".)", ".**", " .\n"])
def test_a_closing_mark_closes(mark):
    assert only_closes_it(mark)


@pytest.mark.parametrize("more", ["", None, "   ", "---", "...", "???", "42.", "- ", "…", ",", ":", "(", "I", "| |"])
def test_anything_else_does_not(more):
    assert not only_closes_it(more)


class _Client:
    def __init__(self, text: str):
        self.text = text

    async def generate_text_async(self, prompt, **_kwargs):
        return self.text


async def _sent(text: str, **kwargs):
    router = HealthAwareLLMRouter()
    router.register(name="one", url="internal", model="one", is_local=True, tier="primary", client=_Client(text))
    endpoint = next(iter(router.endpoints.values()))
    return await router._call_endpoint(endpoint, "go on", None, 5.0, **kwargs)


@pytest.mark.asyncio
async def test_the_router_lets_the_mark_through_only_where_she_goes_on_with_a_reply():
    going_on = await _sent(".", user_surface_continuation_contract=True)
    assert going_on["ok"] is True and going_on["text"] == "."
    assert (await _sent("."))["error"] == "invalid_response:punctuation_only"
    assert (await _sent("---", user_surface_continuation_contract=True))["ok"] is False


@pytest.mark.asyncio
async def test_the_reply_is_served_with_the_mark_she_put_there(monkeypatch):
    engine = _Writes([ENDS_ON_A_SMALL_WORD, "."], ["eos", "eos"])
    reply, trace = await _asked(monkeypatch, engine)
    assert reply == ENDS_ON_A_SMALL_WORD + "."
    assert len(engine.contexts) == 2 and trace["authored_answer_completion_proven"] is True
    assert not trace.get("completion_retry_exhausted")


@pytest.mark.asyncio
async def test_a_sentence_that_hung_gets_its_ending(monkeypatch):
    reply, _trace = await _asked(monkeypatch, _Writes(["The total cost of the tickets is", " forty pounds."], ["eos", "eos"]))
    assert reply == "The total cost of the tickets is forty pounds."
