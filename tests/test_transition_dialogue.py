"""The checked finite policy reaches chat without asking a generator."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from core.cognition.native_problem import native_directive_input
from tests.test_transition_account import ACCOUNT


def test_the_registered_reader_preserves_the_entire_problem():
    assert json.loads(native_directive_input(ACCOUNT))["inputs"] == {"text": ACCOUNT}


@pytest.mark.asyncio
async def test_a_plain_chat_request_returns_policy_and_open_observations(tmp_path, monkeypatch):
    from core.ethics.conscience import Verdict
    from core.security.defensive_runtime import IngressDecision
    from interface.routes import chat

    monkeypatch.setenv("AURA_STATE_ROOT", str(tmp_path))
    monkeypatch.setattr(chat, "read_what_this_turn_asks", AsyncMock(side_effect=AssertionError("generation")))
    monkeypatch.setattr("core.security.defensive_runtime.inspect_chat_ingress",
                        lambda *args, **kwargs: IngressDecision(allowed=True))
    monkeypatch.setattr("core.ethics.conscience.get_conscience",
                        lambda: SimpleNamespace(evaluate=lambda **_: SimpleNamespace(verdict=Verdict.APPROVE)))

    async def ask(text):
        request = SimpleNamespace(headers={"X-Idempotency-Key": uuid4().hex}, client=SimpleNamespace(host="test"))
        response = await chat.api_chat(chat.ChatRequest(message=text, session_id=uuid4().hex), request, None, None)
        reply = json.loads(response.body)
        assert reply["live_turn_contract"]["model_generation_used"] is False, reply
        return reply

    checked = await ask(ACCOUNT)
    assert checked["status"] == "native_problem_checked", checked
    assert 'An optimal first action is "inspect".' in checked["response"]
    assert "```aura-policy" in checked["response"]
    open_result = await ask(ACCOUNT.replace("At “ready” I tried “file” and got to “archived”. ", ""))
    assert open_result["status"] == "native_problem_unresolved", open_result
    assert "unobserved choice is 'file' at 'ready'" in open_result["response"]
