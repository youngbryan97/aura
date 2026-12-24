"""Owner chat can learn, retain and replay a typed procedure without a file."""

import json
import re
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from core.conversation.our_shared_past import SharedPastScope, bind_shared_past_scope
from core.conversation.turn_evidence_custody import bind_turn_evidence_custody
from interface.routes import chat, chat_floor_analysis, chat_observed_procedure, chat_preflight

OBSERVATIONS = (
    "When the hinge load is 9 and the shore offset is 3, the marker shift is 6.\n"
    "The marker shift was -3 when the shore offset was 5 and the hinge load was 2.\n"
    "When the hinge load is 11 and the shore offset is -2, the marker shift is 13.\n"
    "The marker shift was 1 when the hinge load was -3 and the shore offset was -4."
)
LEARN = "Learn and keep a procedure from these observations:\n" + OBSERVATIONS
INPUTS = "The shore offset is 4 and the hinge load is 17."


@contextmanager
def scoped_turn(principal, session, surface="owner"):
    with (
        bind_shared_past_scope(SharedPastScope(session, principal, surface)),
        bind_turn_evidence_custody(session_id=session, turn_id=uuid4().hex),
    ):
        yield


@pytest.mark.asyncio
async def test_chat_learns_and_applies_a_procedure_without_repeating_the_source(tmp_path, monkeypatch):
    from core.ethics.conscience import Verdict
    from core.security.defensive_runtime import IngressDecision

    monkeypatch.setenv("AURA_STATE_ROOT", str(tmp_path))
    monkeypatch.setattr(chat, "read_what_this_turn_asks", AsyncMock(side_effect=AssertionError("reached generation")))
    monkeypatch.setattr("core.security.defensive_runtime.inspect_chat_ingress",
                        lambda *args, **kwargs: IngressDecision(allowed=True))
    monkeypatch.setattr("core.ethics.conscience.get_conscience",
                        lambda: SimpleNamespace(evaluate=lambda **_: SimpleNamespace(verdict=Verdict.APPROVE)))

    async def ask(words):
        request = SimpleNamespace(headers={"X-Idempotency-Key": f"kept-{uuid4().hex}"},
                                  client=SimpleNamespace(host="test"))
        res = await chat.api_chat(chat.ChatRequest(message=words), request, None, None)
        reply = json.loads(res.body)
        assert reply["live_turn_contract"]["model_generation_used"] is False, reply
        return reply

    learned = await ask(LEARN)
    assert learned["status"] == "native_problem_checked", learned
    ref = re.search(r"\b[0-9a-f]{64}\b", learned["response"]).group()
    assert "all 2 distinct check cases" in learned["response"]

    # Another specialist invocation and a fresh store handle. No program,
    # observations, or conversation reference are supplied by the caller.
    applied = await ask(f"Apply procedure {ref} to {INPUTS}")
    assert applied["status"] == "native_problem_checked", applied
    assert "computes 13" in applied["response"] and "outcome hasn't been observed" in applied["response"]
    omitted = await ask(f"Apply procedure {ref} to The shore offset is 4.")
    assert omitted["status"] == "native_problem_unresolved"
    assert "account for each retained input name" in omitted["response"]
    assert "“hinge load” (whole number)" in omitted["response"]


@pytest.mark.asyncio
async def test_kept_procedures_are_scoped_and_admission_is_required(tmp_path, monkeypatch):
    monkeypatch.setenv("AURA_STATE_ROOT", str(tmp_path))
    monkeypatch.setattr(chat_preflight, "_log_exchange", AsyncMock())
    with scoped_turn("owner-one", "first"):
        assert await chat_floor_analysis.run_explicit_native_problem(LEARN, allow_named=False) is None
        result = await chat_observed_procedure.run_chat_procedure(LEARN)
    learned = json.loads(result.body)
    assert learned["status"] == "native_problem_checked", learned
    ref = re.search(r"\b[0-9a-f]{64}\b", learned["response"]).group()
    command = f"Apply procedure {ref} to {INPUTS}"
    with scoped_turn("owner-two", "second"):
        denied = await chat_observed_procedure.run_chat_procedure(command)
        assert json.loads(denied.body)["status"] == "native_problem_unresolved"
        assert "couldn't find" in json.loads(denied.body)["response"]
    with scoped_turn("owner-one", "guest", "guest"):
        assert await chat_observed_procedure.run_chat_procedure(command) is None
    with scoped_turn("owner-one", "new session"):
        replay = await chat_observed_procedure.run_chat_procedure(command)
    assert "computes 13" in json.loads(replay.body)["response"]


@pytest.mark.asyncio
async def test_an_observed_counterexample_leaves_no_kept_procedure(tmp_path, monkeypatch):
    monkeypatch.setenv("AURA_STATE_ROOT", str(tmp_path))
    monkeypatch.setattr(chat_preflight, "_log_exchange", AsyncMock())
    with scoped_turn("owner-one", "first"):
        reply = await chat_observed_procedure.run_chat_procedure(
            LEARN.replace("the marker shift is 13", "the marker shift is 14"),
        )
    content = json.loads(reply.body)
    assert content["status"] == "native_problem_unresolved"
    assert "refutes the frozen procedure" in content["response"]
    assert not (tmp_path / "data" / "owner_observed_procedures.sqlite3").exists()


def test_procedure_request_does_not_read_a_mention_or_an_unbalanced_reference():
    read = chat_observed_procedure.read_procedure_request
    ref = "a" * 64
    assert read(f'I saw "Apply procedure {ref} to {INPUTS}"') is None
    assert read(f"Apply procedure `{ref} to {INPUTS}") is None
    assert read(f"Apply procedure `{ref}` to {INPUTS}").source == INPUTS
