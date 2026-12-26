"""Prove that source-discovered calculations compose on their first chat call."""

import json
from unittest.mock import AsyncMock

import pytest

from core.capability_engine import CapabilityEngine
from core.container import ServiceContainer
from core.executive import action_confirmation
from core.runtime import runtime_settings
from core.runtime.turn_outcome import TurnOutcome, bind_turn
from interface.routes import chat_preflight, chat_registered_binding
from tests.test_chat_binding_clarification import _owned_turn


@pytest.mark.asyncio
@pytest.mark.usefixtures("grammars_loaded")
async def test_discovered_integer_calculations_in_chat(monkeypatch, tmp_path):
    monkeypatch.setenv("AURA_STATE_ROOT", str(tmp_path))
    monkeypatch.setattr(action_confirmation, "_REGISTRY", action_confirmation.ActionConfirmationRegistry())
    monkeypatch.setattr(runtime_settings, "runtime_approval_mode", lambda: "destructive")
    engine = CapabilityEngine()
    catalog = engine.discoverable_skills()
    names = ["consecutive_differences", "cumulative_totals", "weighted_sum"]
    assert all(name in catalog and catalog[name].skill_class is None for name in names)
    get, peek = ServiceContainer.get, ServiceContainer.peek
    monkeypatch.setattr(ServiceContainer, "get", lambda name, *args, **kwargs:
                        engine if name == "capability_engine" else get(name, *args, **kwargs))
    monkeypatch.setattr(ServiceContainer, "peek", lambda name, *args, **kwargs:
                        engine if name == "capability_engine" else peek(name, *args, **kwargs))
    monkeypatch.setattr(chat_preflight, "_log_exchange", AsyncMock())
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
