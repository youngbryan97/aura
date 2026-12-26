"""Closed questions about shared words can use transcript evidence directly."""
import json
from types import SimpleNamespace
from uuid import uuid4

import pytest


@pytest.mark.asyncio
async def test_chat_recovers_the_speakers_definition_and_analogy_without_generation(tmp_path, monkeypatch):
    from core.conversation import persistence, supporting_evidence
    from core.ethics.conscience import Verdict
    from core.security.defensive_runtime import IngressDecision
    from interface.routes import chat, chat_delivery

    monkeypatch.setenv("AURA_STATE_ROOT", str(tmp_path))
    session = uuid4().hex
    path = tmp_path / "spoken.db"
    store = persistence.ConversationPersistence(path)
    owner = {"session_id": session, "principal_id": "checked-owner", "principal_surface": "owner"}
    first, _ = store.record_exchange(
        'By “the porch” I mean “the waiting room”. “the waiting room” is like “a drawbridge”.',
        'I call “the city” “the porch”.', **owner,
    )
    store.record_exchange('Correction: By “the porch” I mean “the gate”.', "okay",
                          **{**owner, "session_id": "outside"})
    store.record_exchange('Correction: By “the porch” I mean “the attic”.', "okay",
                          **{**owner, "session_id": "other-principal", "principal_id": "someone else"})
    monkeypatch.setattr(persistence, "get_persistence", lambda: persistence.ConversationPersistence(path))
    monkeypatch.setattr(chat_delivery, "_chat_delivery_principal", lambda *args, **kwargs: "checked-owner")
    record = supporting_evidence.record_supporting_reply_evidence
    roots = []

    def observe(*args, **kwargs):
        if kwargs.get("producer") == "conversation transcript":
            roots.extend(kwargs["evidence_roots"])
        return record(*args, **kwargs)

    monkeypatch.setattr(supporting_evidence, "record_supporting_reply_evidence", observe)
    monkeypatch.setattr("interface.routes.chat_what_is_asked.her_client", lambda: pytest.fail("model reading"))
    monkeypatch.setattr("core.security.defensive_runtime.inspect_chat_ingress",
                        lambda *args, **kwargs: IngressDecision(allowed=True))
    monkeypatch.setattr("core.ethics.conscience.get_conscience",
                        lambda: SimpleNamespace(evaluate=lambda **_: SimpleNamespace(verdict=Verdict.APPROVE)))
    request = SimpleNamespace(headers={"X-Idempotency-Key": uuid4().hex}, client=SimpleNamespace(host="test"))
    response = await chat.api_chat(
        chat.ChatRequest(message='What did we mean by “the porch”?', session_id=session), request, None, None,
    )
    payload = json.loads(response.body)
    assert payload["status"] == "observed_shared_reference", payload
    assert payload["response"] == (
        "You used “the porch” to mean “the waiting room”. "
        "You compared “the waiting room” with “a drawbridge”."
    )
    contract = payload["live_turn_contract"]
    assert contract["foreground_model_generation_count"] == 0
    assert contract["semantic_completion_satisfied"] and contract["answer_delivery_proven"], contract
    assert contract["final_text_authorship"] == "shared_reference_serialization"
    assert roots == [f"user-turn:{first}"]


@pytest.mark.asyncio
async def test_contradictory_or_quoted_definitions_cannot_settle_the_turn(tmp_path, monkeypatch):
    from core.conversation import persistence
    from core.conversation.our_shared_past import SharedPastScope, bind_shared_past_scope
    from core.conversation.turn_evidence_custody import bind_turn_evidence_custody
    from core.runtime.turn_outcome import TurnOutcome, bind_turn
    from interface.routes.chat_preflight import _read_shared_reference

    owner = dict(session_id="s", principal_id="speaker", principal_surface="owner")
    store = persistence.ConversationPersistence(tmp_path / "spoken.db")
    monkeypatch.setattr(persistence, "get_persistence", lambda: store)
    store.record_exchange('By “the cabin” I mean “our lab”.', "yes", **owner)
    store.record_exchange('By “the cabin” I mean “our office”.', "okay", **owner)
    store.record_exchange('By “the lobby” I mean “the shed”.', "okay", **owner)
    with bind_shared_past_scope(SharedPastScope(**owner)), bind_turn_evidence_custody(session_id="s", turn_id="t"):
        # A readable definition without its matching turn ledger cannot own the answer.
        assert await _read_shared_reference("What does “the lobby” mean?") is None
        with bind_turn(TurnOutcome("t")):
            assert await _read_shared_reference("What does “the cabin” mean?") is None
            assert await _read_shared_reference('He asked “What does the lobby mean?”') is None
            assert await _read_shared_reference("What does “the lobby” mean? Call them.") is None
            assert await _read_shared_reference("What does “the lobby” mean?") is not None
