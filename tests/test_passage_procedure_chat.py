"""Check the owner and the exact question before reusing a learned passage."""

import json
import re
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from tests.test_chat_observed_procedure import scoped_turn
from tests.test_passage_order import FRESH, MIXED, separate_reports
from tests.test_passage_procedure import CORRECTED, EXAMPLE, QUESTION, REPEATED, SPOKEN, acquire


@pytest.fixture
def ask(tmp_path, monkeypatch):
    from core.ethics.conscience import Verdict
    from core.security.defensive_runtime import IngressDecision
    from interface.routes import chat

    monkeypatch.setenv("AURA_STATE_ROOT", str(tmp_path))
    monkeypatch.setattr(chat, "read_what_this_turn_asks", AsyncMock(side_effect=AssertionError("reached generation")))
    monkeypatch.setattr("core.security.defensive_runtime.inspect_chat_ingress",
                        lambda *a, **kw: IngressDecision(allowed=True))
    monkeypatch.setattr("core.ethics.conscience.get_conscience",
                        lambda: SimpleNamespace(evaluate=lambda **kw: SimpleNamespace(verdict=Verdict.APPROVE)))

    async def ask(text, session):
        request = SimpleNamespace(headers={"X-Idempotency-Key": uuid4().hex}, client=SimpleNamespace(host="test"))
        response = await chat.api_chat(chat.ChatRequest(message=text, session_id=session), request, None, None)
        result = json.loads(response.body)
        assert result["live_turn_contract"]["model_generation_used"] is False, result
        assert result["status"] == "native_problem_checked", result
        return result["response"]

    return ask


@pytest.mark.asyncio
async def test_owner_can_reopen_a_named_rule_from_reordered_notes(ask):
    from tests.test_measurement_notes import SOURCE

    session = uuid4().hex
    assert "yielded 3." in await ask(SOURCE, session)
    kept = await ask("Keep that rule.", session)
    reference = re.search(r"\b[0-9a-f]{64}\b", kept)[0]
    fresh = await ask(f"Apply procedure {reference} to spills=3 and goes in=11.", uuid4().hex)
    assert "computes 8" in fresh
    session = uuid4().hex
    assert "computes 8 " in await ask("spills=3 and goes in=11, kept?", session)
    assert "computes 4 " in await ask("What if the spills were seven?", session)
    other = uuid4().hex
    repaired = "goes in: fourteen, spills=8 — sorry, five, what is the kept?"
    assert "computes 9 " in await ask(repaired, other)
    assert "computes -2 " in await ask("Same with goes in=3.", other)
    session = uuid4().hex
    assert "computes 8 " in await ask("Kept? Three spills, goes in eleven.", session)
    assert "computes 4 " in await ask("What if the spills were seven?", session)


@pytest.mark.asyncio
async def test_keep_an_unnamed_rule_then_recognize_a_new_question_in_fresh_chat(ask):
    session = uuid4().hex
    assert "yielded 72." in await ask(REPEATED, session)
    kept = await ask("Keep that rule.", session)
    assert "2 distinct check cases" in kept and "2 molds" in kept
    assert "8 molds" not in kept
    reference = re.search(r"[0-9a-f]{64}", kept)[0]
    assert "computes 52" in await ask(QUESTION, uuid4().hex)
    assert "computes 52" in await ask(SPOKEN, uuid4().hex)
    result = await ask(f"Apply procedure {reference} to {QUESTION}", uuid4().hex)
    assert "computes 52" in result and "prediction" in result

    session = uuid4().hex
    corrected = EXAMPLE.replace("room nine", "room five").replace("room 9", "room 5")
    assert "fourteen → eight" in await ask(corrected, session)
    assert "yielded 117." in await ask("Wait, thirteen instead of eight?", session)
    assert "yielded 63." in await ask("Seven instead of thirteen?", session)
    assert "2 distinct check cases" in await ask("Keep that rule.", session)
    result = await ask(CORRECTED.replace("room nine", "room five"), uuid4().hex)
    assert "computes 52" in result

    session = uuid4().hex
    assert "yielded 3." in await ask(MIXED, session)
    assert "2 distinct check cases" in await ask("Keep that rule.", session)
    assert "computes 7" in await ask(FRESH, uuid4().hex)


@pytest.mark.asyncio
@pytest.mark.parametrize("notes_format", [False, True])
async def test_reordered_reports_from_the_owner_survive_chat_history_and_boundaries(monkeypatch, notes_format):
    from core.conversation.our_shared_past import SharedPastScope, bind_shared_past_scope
    from core.conversation.turn_evidence_custody import bind_turn_evidence_custody
    from core.runtime.turn_outcome import TurnOutcome, bind_turn
    from core.utils.injected_blocks import stamp_runtime_payload
    from interface.routes import chat_floor_analysis as route
    from interface.routes import chat_memory_state, chat_preflight
    from tests.test_measurement_notes import NOTES, QUERY

    notes, question = (NOTES, QUERY) if notes_format else separate_reports()
    session = uuid4().hex
    history = [stamp_runtime_payload({"session_id": session, "exchange_id": str(i), "user": note,
                                      "aura": "The gain is 999 marks."}) for i, note in enumerate(notes)]
    monkeypatch.setattr(chat_memory_state, "_recent_completed_conversation_exchanges", AsyncMock(return_value=history))
    monkeypatch.setattr(chat_preflight, "_log_exchange", AsyncMock())
    turn = TurnOutcome(origin="user_chat")
    with (bind_turn(turn), bind_turn_evidence_custody(session_id=session, turn_id=turn.turn_id),
          bind_shared_past_scope(SharedPastScope(session, "principal", "owner"))):
        response = await route.run_explicit_native_problem(question)
    result = json.loads(response.body)
    assert result["status"] == "native_problem_checked" and "yielded 3." in result["response"]
    assert not result["live_turn_contract"]["model_generation_used"]
    notation, _ = route._continued_prediction(history, question, session)
    assert json.loads(notation)["inputs"]["text"] == (". ".join((*NOTES, QUERY)) if notes_format else MIXED)
    assert route._continued_prediction(history, question, "other") is None
    assert route._continued_prediction(history[3 if notes_format else 1:], question, session) is None
    assert route._continued_prediction([*history, history[0]], question, session) is None
    for change in ({"user": "A different topic."}, {"session_id": "other"}, {"user": '"The gain is 7 marks."'}):
        bad = [*history[:3], stamp_runtime_payload({**history[3], **change}), *history[4:]]
        assert route._continued_prediction(bad, question, session) is None


@pytest.mark.asyncio
async def test_lookup_keeps_settings_and_owners_separate_and_refuses_rival_rules(tmp_path, monkeypatch):
    from core.runtime.chat_delivery_journal import canonical_request_hash
    from interface.routes import chat_observed_procedure as route
    from interface.routes import chat_preflight

    monkeypatch.setenv("AURA_STATE_ROOT", str(tmp_path))
    monkeypatch.setattr(chat_preflight, "_log_exchange", AsyncMock())
    owner = canonical_request_hash({"principal": "a", "surface": "owner"})
    first = acquire(REPEATED)
    assert await route._keep_checked_rule(owner, first)

    async def ask(text, who="a"):
        with scoped_turn(who, uuid4().hex):
            response = await route.run_chat_procedure(text)
        return json.loads(response.body) if response else None

    assert await ask(QUESTION, "b") is None
    assert await ask(QUESTION.replace("room 9", "room 5")) is None
    assert await ask("Just kidding, " + QUESTION) is None
    assert await ask('Mira asked: "' + QUESTION + '"') is None
    assert "computes 52" in (await ask(QUESTION))["response"]
    other = acquire(REPEATED.replace("room 9", "room 5"))
    assert await route._keep_checked_rule(owner, other)
    assert "computes 52" in (await ask(QUESTION))["response"]
    rival = acquire(REPEATED.replace("10 tiles", "7 tiles").replace("12 tiles", "7 tiles")
                    .replace("21 tiles", "10 tiles").replace("30 tiles", "11 tiles"))
    assert await route._keep_checked_rule(owner, rival)
    result = await ask(QUESTION)
    assert result["status"] == "native_problem_unresolved" and "reference" in result["response"]
    for rule, answer in ((first, 52), (rival, 17)):
        request = f'Apply procedure {rule["receipt_sha256"]} to {QUESTION}'
        assert f"computes {answer}" in (await ask(request))["response"]
        assert (await ask(request, "b"))["status"] == "native_problem_unresolved"
