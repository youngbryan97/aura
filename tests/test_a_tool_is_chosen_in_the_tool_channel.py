"""The fallback state machine shares native binding with the kernel."""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from pydantic import BaseModel

from core.capability_engine import SkillMetadata
from core.cognitive.router import Intent
from core.cognitive.state_machine import StateMachine
from core.runtime.turn_outcome import TurnOutcome, bind_turn


class FileInput(BaseModel):
    action: str
    path: str


@pytest.fixture
def machine(monkeypatch):
    read = SkillMetadata(name="file_operation", description="Observe a file", input_model=FileInput)
    other = SkillMetadata(name="other", description="Something else", input_model=FileInput)
    catalog = SimpleNamespace(skills={item.name: item for item in (read, other)},
                              detect_intent=lambda _text: ["file_operation"])
    made = StateMachine(orchestrator=SimpleNamespace(capability_engine=catalog))
    monkeypatch.setattr(made, "_emit", lambda *args: None)
    monkeypatch.setattr(made, "_execute_skill_logic", AsyncMock(return_value=("From the runtime", ["file_operation"])))
    monkeypatch.setattr(made, "llm", None)
    return made, catalog


@pytest.mark.asyncio
async def test_bound_action_dispatches_without_a_language_model(machine):
    made, _ = machine
    reply, tools = await made.execute(Intent.SKILL, "Does notes.md exist?", {})
    assert reply == "From the runtime" and tools == ["file_operation"]
    assert made._execute_skill_logic.await_args.args[:2] == ("file_operation", {"action": "exists", "path": "notes.md"})


@pytest.mark.asyncio
@pytest.mark.parametrize(("names", "reason"), [
    (["file_operation"], "unresolved_capability_inputs"),
    (["file_operation", "other"], "unresolved_capability"),
    ([], "unresolved_capability"),
])
async def test_incomplete_or_ambiguous_fallback_actions_remain_undispatched(machine, names, reason):
    made, cap = machine
    cap.detect_intent = lambda _text: names
    with bind_turn(TurnOutcome()) as turn:
        reply, tools = await made.execute(Intent.SKILL, "Handle my files", {})
        assert "could not bind" in reply and tools == []
        assert turn.receipts()[-1]["payload"]["reason"] == reason
    made._execute_skill_logic.assert_not_awaited()


@pytest.mark.asyncio
async def test_existing_chat_intent_does_not_escalate_because_it_mentions_an_action(machine, monkeypatch):
    made, _ = machine
    monkeypatch.setattr(made, "_handle_chat", AsyncMock(return_value="A reply"))
    assert await made.execute(Intent.CHAT, "I was trying to open a file yesterday", {}) == ("A reply", [])
    made._execute_skill_logic.assert_not_awaited()
