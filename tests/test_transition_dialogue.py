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

    async def ask(text, session=None):
        request = SimpleNamespace(headers={"X-Idempotency-Key": uuid4().hex}, client=SimpleNamespace(host="test"))
        response = await chat.api_chat(chat.ChatRequest(message=text, session_id=session or uuid4().hex), request, None, None)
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
    assert open_result["response"].endswith("Which state did you reach when you tried 'file' at 'ready'?")

    from copy import deepcopy

    from interface.routes import chat_floor_analysis as route

    assess = route._continued_trials
    seen = []

    def verify(history, words, session):
        result = assess(history, words, session)
        if result:
            for index in range(len(history)):
                for key, value in (
                    ("measurement_problem_sha256", "a" * 64), ("answer_provenance", {}),
                    ("session_id", "elsewhere"), ("principal_id", "somebody else"),
                    ("work_notices", ["another action"]), ("dialogue_binding", "a" * 64),
                    ("aura", "Which state?"), ("user", "I reached “other”."),
                ):
                    tampered = deepcopy(history)
                    tampered[index][key] = value
                    assert assess(tampered, words, session) is None
            if len(history) == 2:
                assert assess(history[1:], words, session) is None
                assert assess(history[::-1], words, session) is None
            seen.append(len(history))
        return result

    monkeypatch.setattr(route, "_continued_trials", verify)
    session = uuid4().hex
    partial = ACCOUNT.replace("At “ready” I could only “file”. ", "").replace(
        "At “ready” I tried “file” and got to “archived”. ", "",
    )
    missing = await ask(partial, session)
    assert missing["status"] == "native_problem_unresolved" and "Which controls" in missing["response"]
    trial = await ask("Only “file”.", session)
    assert trial["status"] == "native_problem_unresolved" and "Which state" in trial["response"]
    result = await ask("I got to “archived”.", session)
    assert result["status"] == "native_problem_checked" and "```aura-policy" in result["response"]
    assert seen == [1, 2]

    from tests.test_paired_wording import NOTES

    learned = await ask(NOTES)
    assert learned["status"] == "native_problem_checked", learned
    assert "after, before, action" in learned["response"] and "```aura-policy" in learned["response"]
    assert 'An optimal first action is "review".' in learned["response"]
