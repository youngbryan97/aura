"""A read can supply evidence, but cannot assign its own delivery status."""
from __future__ import annotations

import json
from hashlib import sha256
from unittest.mock import AsyncMock

import pytest

from core.conversation.inquiry_delivery import OBSERVED, PARTIAL
from core.conversation.supporting_evidence import delivered_inquiry, fenced_specialist_findings, source_findings_for_delivery
from core.runtime.turn_outcome import TurnOutcome, bind_turn
from core.skills.web_search import EnhancedWebSearchSkill
from core.utils.injected_blocks import stamp_runtime_payload
from interface.routes import chat_capability_inventory, chat_inquiry_clarification, chat_memory_state, chat_preflight
from interface.routes import chat_registered_binding as route
from tests.test_chat_binding_clarification import _owned_turn, _registration, _registry

pytestmark = pytest.mark.usefixtures("grammars_loaded")

BAD = "Spurious result from the adapter."
REQUEST = "Search the web for polar ice. Search the web for tidal energy."
SUCCESS = {"ok": True, "results": [
    {"title": "Observed reading", "url": "https://example.org/reading", "snippet": "Measured."},
]}


def _install(monkeypatch, replies):
    _registry(monkeypatch, _registration(EnhancedWebSearchSkill))
    execute = AsyncMock(side_effect=replies)
    monkeypatch.setattr(chat_capability_inventory, "_execute_governed_live_skill", execute)
    log = AsyncMock()
    monkeypatch.setattr(chat_preflight, "_log_exchange", log)
    return execute, log


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [OBSERVED, PARTIAL, BAD, "failed", "denied", "approval_required"])
async def test_failed_read_cannot_supply_either_a_receipt_or_a_reading(monkeypatch, status):
    execute, log = _install(monkeypatch, [{"ok": False, "status": status, "error": BAD}])
    with _owned_turn(), bind_turn(TurnOutcome("original")):
        result = await chat_inquiry_clarification.run_bound_inquiry("Search the web for polar ice.")
    assert execute.await_count == 1
    assert BAD not in str(result.body) and BAD not in str(log.await_args_list)
    assert json.loads(result.body)["status"] == ("approval_required" if status == "approval_required" else "inquiry_unverified")
    assert all("inquiry_binding" not in str(call.kwargs) for call in log.await_args_list)


@pytest.mark.asyncio
@pytest.mark.parametrize("mixed", [True, False])
@pytest.mark.parametrize("failed", [0, 1])
@pytest.mark.parametrize("failure", [
    {"ok": False, "error": BAD, "status": OBSERVED},
    {"ok": False, "message": BAD, "status": PARTIAL},
    {"ok": False, "message": BAD, "status": BAD},
    {**SUCCESS, "status": "failed", "error": BAD},
    {**SUCCESS, "success": False, "error": BAD},
    {"ok": True, "offline_fallback": True, "error": BAD},
])
async def test_one_failed_read_leaves_the_other_visible_and_replayable(monkeypatch, mixed, failed, failure):
    answers = [SUCCESS, SUCCESS]
    answers[failed] = failure
    execute, log = _install(monkeypatch, answers)
    asked = REQUEST + (" What makes these subjects different?" if mixed else "")
    with _owned_turn(), bind_turn(TurnOutcome("original")):
        result = await route.run_registered_binding(asked)
        assert execute.await_count == 2
        if mixed:
            assert result is None
            evidence = fenced_specialist_findings(asked)
            assert "Observed reading" in evidence and BAD not in evidence
            text, _ = source_findings_for_delivery(asked, "This is a separate explanation.")
            binding = delivered_inquiry(asked, text)
        else:
            text = json.loads(result.body)["response"]
            binding = log.await_args.kwargs["exchange_metadata"]["inquiry_binding"]
        assert text.count("Observed reading") == 1 and BAD not in text
        delivery = binding["observation_delivery"]
        assert delivery["status"] == PARTIAL
        statuses = delivery["member_statuses"]
        assert statuses[1 - failed] == OBSERVED
        assert statuses[failed] in {"inquiry_unverified", "inquiry_source_unverified"}

    prior = stamp_runtime_payload(dict(session_id="session", exchange_id="e", delivery_turn_id="original",
                                       inquiry_binding=binding, user=asked, aura=text,
                                       delivered_response_sha256=sha256(text.encode()).hexdigest()))
    monkeypatch.setattr(chat_memory_state, "_recent_completed_conversation_exchanges", AsyncMock(return_value=[prior]))
    with _owned_turn("second"), bind_turn(TurnOutcome("second")):
        follow = await route.run_registered_binding("What did you find?")
    body = json.loads(follow.body)
    assert body["status"] == "bound_inquiry_delivery_replayed"
    assert "Observed reading" in body["response"] and "separate explanation" not in body["response"]
    assert not body["live_turn_contract"]["semantic_completion_satisfied"]
    assert execute.await_count == 2
    for key, value in (("status", OBSERVED), ("requested", 3), ("member_statuses", [BAD, OBSERVED])):
        changed = {**prior, "inquiry_binding": {"observation_delivery": {**delivery, key: value}}}
        assert chat_inquiry_clarification._previous_inquiry_delivery(changed, "session") is None


@pytest.mark.asyncio
@pytest.mark.parametrize("question", ["What did you find about the bridge?", "What did the report show?"])
async def test_a_new_named_subject_cannot_replay_an_entire_unrelated_delivery(monkeypatch, question):
    execute, log = _install(monkeypatch, [SUCCESS, SUCCESS])
    with _owned_turn(), bind_turn(TurnOutcome("original")):
        result = await route.run_registered_binding(REQUEST)
        text = json.loads(result.body)["response"]
    prior = stamp_runtime_payload(dict(log.await_args.kwargs["exchange_metadata"], session_id="session",
                                       exchange_id="e", delivery_turn_id="original", user=REQUEST,
                                       aura=text, delivered_response_sha256=sha256(text.encode()).hexdigest()))
    monkeypatch.setattr(chat_memory_state, "_recent_completed_conversation_exchanges", AsyncMock(return_value=[prior]))
    with _owned_turn("second"), bind_turn(TurnOutcome("second")):
        assert await chat_inquiry_clarification.run_bound_inquiry(question, bound=[]) is None
    assert execute.await_count == 2 and log.await_count == 1
