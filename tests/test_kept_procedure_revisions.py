"""A revision uses the previously delivered computation and its exact inputs."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from tests.test_kept_procedure_goal import CHARGE, DUE, LENGTH, RIVAL


@pytest.mark.asyncio
async def test_owner_route_revises_several_saved_inputs_without_replacing_the_plan(tmp_path, monkeypatch):
    from core.ethics.conscience import Verdict
    from core.security.defensive_runtime import IngressDecision
    from interface.routes import chat, chat_floor_analysis
    from tests.test_chat_observed_procedure import scoped_turn

    monkeypatch.setenv("AURA_STATE_ROOT", str(tmp_path))
    monkeypatch.setattr(chat, "read_what_this_turn_asks", AsyncMock(side_effect=AssertionError("generation")))
    monkeypatch.setattr("core.security.defensive_runtime.inspect_chat_ingress",
                        lambda *_args, **_kwargs: IngressDecision(allowed=True))
    monkeypatch.setattr("core.ethics.conscience.get_conscience",
                        lambda: SimpleNamespace(evaluate=lambda **_: SimpleNamespace(verdict=Verdict.APPROVE)))
    session = "kept-revisions-" + uuid4().hex

    async def ask(words, *, exchange=session):
        request = SimpleNamespace(headers={"X-Idempotency-Key": uuid4().hex}, client=SimpleNamespace(host="test"))
        message = chat.ChatRequest(message=words, session_id=exchange)
        reply = json.loads((await chat.api_chat(message, request, None, None)).body)
        assert reply["status"] == "native_problem_checked", reply
        assert reply["live_turn_contract"]["model_generation_used"] is False
        return reply["response"]

    for block in (DUE, LENGTH, CHARGE):
        await ask("Learn and keep a procedure from these observations:\n" + block)
    question = "What would the balance be if items are [12, 3, 3, 2], rate is six, and allowance is five?"
    assert "**balance** = 19" in await ask(question)
    await ask("Learn and keep a procedure from these observations:\n" + RIVAL, exchange=session + "-new-rule")
    assert "**balance** = 11" in await ask("What if the rate were four?")
    response = await ask("Same with items=[12, 3] and allowance=2.")
    assert "**balance** = 6" in response and "**count** = 2" in response
    renamed = await ask("What if the items were [reed, oak, reed]?")
    assert "**balance** = 10" in renamed and "**count** = 3" in renamed
    with scoped_turn("other-principal", session):
        assert await chat_floor_analysis.run_explicit_native_problem("What if the rate were eight?") is None
