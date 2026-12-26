"""Prove that source-discovered calculations compose on their first chat call."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from core.capability_engine import CapabilityEngine
from core.container import ServiceContainer
from core.executive import action_confirmation
from core.runtime import runtime_settings
from core.runtime.turn_outcome import TurnOutcome, bind_turn
from interface.routes import chat_preflight, chat_registered_binding
from tests.test_chat_binding_clarification import _owned_turn


@pytest.fixture
def discovered_engine(monkeypatch, tmp_path):
    monkeypatch.setenv("AURA_STATE_ROOT", str(tmp_path))
    monkeypatch.setattr(action_confirmation, "_REGISTRY", action_confirmation.ActionConfirmationRegistry())
    monkeypatch.setattr(runtime_settings, "runtime_approval_mode", lambda: "destructive")
    engine = CapabilityEngine()
    get, peek = ServiceContainer.get, ServiceContainer.peek
    monkeypatch.setattr(ServiceContainer, "get", lambda name, *args, **kwargs:
                        engine if name == "capability_engine" else get(name, *args, **kwargs))
    monkeypatch.setattr(ServiceContainer, "peek", lambda name, *args, **kwargs:
                        engine if name == "capability_engine" else peek(name, *args, **kwargs))
    monkeypatch.setattr(chat_preflight, "_log_exchange", AsyncMock())
    return engine


@pytest.mark.asyncio
@pytest.mark.usefixtures("grammars_loaded")
async def test_discovered_integer_calculations_in_chat(discovered_engine):
    engine = discovered_engine
    catalog = engine.discoverable_skills()
    names = ["consecutive_differences", "cumulative_totals", "weighted_sum"]
    assert all(name in catalog and catalog[name].skill_class is None for name in names)
    asked = (
        "Compute consecutive differences using readings [10, 15, 11, 20]. "
        "Then compute cumulative totals using the previous result as the readings. "
        "Then compute a weighted sum using the previous result as the readings and weights [2, -3, 4]."
    )
    turn = TurnOutcome()
    with _owned_turn(turn.turn_id), bind_turn(turn):
        response = await chat_registered_binding.run_registered_binding(asked)
    assert response is not None
    result = json.loads(response.body)
    assert result["status"] == "bound_operation_group_observed", result
    assert result["response"].endswith("47"), result
    assert result["live_turn_contract"]["model_generation_used"] is False
    assert all(name in engine.instances for name in names)
    members = [item["payload"] for item in turn.receipts() if item["kind"] == "operation_group_member"]
    assert len(members) == 3 and all(item["computation_evidence"] for item in members)


@pytest.mark.asyncio
@pytest.mark.usefixtures("grammars_loaded")
async def test_discovered_calculation_delivers_its_value_after_two_clarifications(discovered_engine, monkeypatch):
    from core.ethics.conscience import Verdict
    from core.security.defensive_runtime import IngressDecision
    from interface.routes import chat

    monkeypatch.setattr("core.security.defensive_runtime.inspect_chat_ingress",
                        lambda *_args, **_kwargs: IngressDecision(allowed=True))
    monkeypatch.setattr("core.ethics.conscience.get_conscience", lambda: SimpleNamespace(
        evaluate=lambda **_: SimpleNamespace(verdict=Verdict.APPROVE),
    ))
    session = f"calculation-{uuid4().hex}"

    async def submit(text, key, reply_to=None):
        body = chat.ChatRequest(message=text, session_id=session, binding_reply_to=reply_to)
        request = SimpleNamespace(headers={"X-Idempotency-Key": f"{session}:{key}"},
                                  client=SimpleNamespace(host="test"))
        return json.loads((await chat.api_chat(body, request, None, None)).body)

    initial = await submit("Compute a weighted sum.", "initial")
    assert initial["status"] == "operation_arguments_open", initial
    assert initial["binding_missing"] == ["readings", "weights"]
    partial = await submit("Readings [5, 1, 10].", "readings", f"{session}:initial")
    assert partial["binding_missing"] == ["weights"], partial
    assert "weighted_sum" not in discovered_engine.instances
    result = await submit("[2, -3, 4]", "weights", f"{session}:readings")
    assert result["status"] == "bound_operation_observed", result
    assert result["response"] == "47"
    assert result["live_turn_contract"]["model_generation_used"] is False
    replay = await submit("[2, -3, 4]", "weights", f"{session}:readings")
    assert replay["turn_id"] == result["turn_id"] and replay["response"] == "47"
