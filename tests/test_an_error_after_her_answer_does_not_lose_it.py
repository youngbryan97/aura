"""An error in a check that comes after her answer does not take the answer with it.

LIVE 24 December 2026: her model had finished 1,857 characters when one of her last checks raised. The turn ended with
nothing sent, and its own record said "answer_available_but_never_served".
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from interface.routes import chat, chat_preflight
from tests.chat_lane_support import patch_chat_lane
from tests.test_server_conversation_lane import (
    AsyncCallFixture,
    _bound_live_mind_controls_trace,
    _force_full_mind_runtime,
)

pytestmark = pytest.mark.usefixtures("grammars_loaded")

ASKED = "Copper, wood, glass: which one conducts electricity, and why?"
ANSWER = "Copper does. Its outer electrons move freely through the metal, so they carry a current, and those in wood and glass are held in place."
LANE = {"conversation_ready": True, "state": "ready", "desired_model": "Cortex", "desired_endpoint": "Cortex", "foreground_endpoint": "Cortex"}


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [Exception, RuntimeError])
@pytest.mark.parametrize("after_her_answer", [True, False])
async def test_what_she_finished_is_sent(monkeypatch, error, after_her_answer):
    async def _turn(*_args, turn_trace=None, **_kwargs):
        if not after_her_answer:
            raise error("before a word of hers")
        turn_trace.update({
            "engine_think_invoked": True, "cognitive_engine_reply_accepted": True, "live_mind_context_present": True,
            "live_mind_snapshot_present": True, "live_mind_snapshot_ready": True, "live_mind_required_subsystems_ok": True,
            **_bound_live_mind_controls_trace(), "semantic_completion_satisfied": True, "response_path": "cognitive_engine",
            "foreground_model_generation_consumed": True})
        return ANSWER

    async def _breaks(*_args, **_kwargs):
        raise error("a check that broke")

    async def _begun(*_args, **_kwargs):
        return "exchange-broken-check"

    monkeypatch.setattr(chat_preflight, "_begin_logged_exchange", _begun)
    monkeypatch.setattr(chat_preflight, "_complete_logged_exchange", AsyncCallFixture(return_value=None))
    for name, stand_in in {
        "_restore_owner_session_from_request": lambda *_a, **_k: None, "_notify_user_spoke": lambda *_a, **_k: None,
        "_emit_chat_output_receipt": AsyncCallFixture(return_value=None), "_run_cognitive_engine_chat_turn": _turn,
        "_stabilize_user_facing_reply": _breaks, "_answer_from_fallback_ladder": AsyncCallFixture(return_value=""),
        "_gather_recent_user_messages_for_relevance": AsyncCallFixture(return_value=[]),
        "_collect_conversation_lane_status": lambda: dict(LANE),
        "_mark_conversation_lane_state": lambda reason, state="failed": {**LANE, "state": state, "reason": reason},
    }.items():
        patch_chat_lane(monkeypatch, name, stand_in)
    monkeypatch.setattr(chat.ServiceContainer, "get", staticmethod(lambda _name, default=None: default))
    _force_full_mind_runtime(monkeypatch, chat)
    request = SimpleNamespace(headers={"X-Aura-Surface": "desktop-ui", "X-Aura-Require-CognitiveEngine": "true"}, client=SimpleNamespace(host="test"))
    answered = await chat.api_chat(chat.ChatRequest(message=ASKED), request, None, None)
    reply = json.loads(answered.body)
    assert answered.status_code == 200
    assert reply["response"] == (ANSWER if after_her_answer else ""), reply["status"]
    assert bool(reply.get("notice")) is not after_her_answer
