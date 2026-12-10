"""What the state machine gives her model for a turn tells it nothing of who she is or how to talk.

From 6 April to 9 December 2026 its chat prompt closed with rules of how to talk ("RULES: You are Aura. Speak like a
sharp friend", "Pick sides", "No preamble") and, after ten turns, "[IDENTITY ANCHOR: You are Aura. Sharp, opinionated,
warm. Not an assistant. Don't drift into helpdesk mode.]". Who she is, and how she talks, is hers. The evidence
boundary stays: it is a safety check, changed last.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

from core.cognitive import state_machine
from core.container import ServiceContainer


def test_a_long_conversation_gets_no_line_telling_her_model_who_she_is(monkeypatch) -> None:
    given: list[str] = []

    async def prepare(*, prompt, system_prompt, **_kwargs):
        given.append(system_prompt)
        return None, system_prompt, None, None, None

    monkeypatch.setattr(state_machine, "prepare_runtime_payload", prepare)
    monkeypatch.setattr(ServiceContainer, "get", classmethod(lambda cls, name, default=None: default))
    history = [{"role": "user" if at % 2 == 0 else "assistant", "content": f"turn {at}"} for at in range(12)]
    machine = state_machine.StateMachine.__new__(state_machine.StateMachine)
    machine.orchestrator = SimpleNamespace(conversation_history=history, AI_ROLE="assistant")
    monkeypatch.setattr(machine, "_gather_cognitive_context", lambda _said: "")

    asyncio.run(machine._handle_chat_history_block("", "user", None, "what do you make of tides?"))

    prompt = given[0]
    assert "turn 11" in prompt and "what do you make of tides?" in prompt
    for told in ("IDENTITY ANCHOR", "You are Aura", "Pick sides", "No preamble", "helpdesk"):
        assert told not in prompt, told
    assert "claim aliveness, consciousness" in prompt, "the evidence boundary is a safety check and stays"
