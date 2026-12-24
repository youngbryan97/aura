"""At the last exit a short answer her model ended itself is served, full stop or not. Nothing better comes after it: a smaller model answers next."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from core.conversation.how_a_reply_ended import the_turn_ended_it
from interface.routes import chat, chat_preflight
from tests.chat_lane_support import patch_chat_lane
from tests.test_server_conversation_lane import (
    AsyncCallFixture,
    _bound_live_mind_controls_trace,
    _force_full_mind_runtime,
)

pytestmark = pytest.mark.usefixtures("grammars_loaded")

ASKED = "Copper, wood, glass: which one conducts electricity?"
LANE = {"conversation_ready": True, "state": "ready", "desired_model": "Cortex", "desired_endpoint": "Cortex", "foreground_endpoint": "Cortex"}


@pytest.mark.parametrize(("trace", "ended"), [
    ({"live_mind_surface_control_receipt": {"generation_stop_reason": "eos"}}, True),
    ({"live_mind_surface_control_receipt": {"generation_stop_reason": "eos"}, "reply_generation_incomplete": True}, False),
    ({"live_mind_surface_control_receipt": {"generation_stop_reason": "max_tokens"}}, False),
    ({"live_mind_surface_control_receipt": None}, False),
    ({}, False),
    (None, False),
])
def test_the_trace_says_how_it_ended(trace, ended):
    assert the_turn_ended_it(trace) is ended


@pytest.mark.asyncio
@pytest.mark.parametrize(("stopped", "served"), [("eos", True), ("max_tokens", False)])
async def test_a_doubted_short_answer_is_served_where_she_ended_it(monkeypatch, stopped, served):
    """LIVE 24 December 2026, 03:48: four right words, ended by her, were dropped for having no full stop, and another model's were sent."""
    asked_another = []

    async def _turn(*_args, turn_trace=None, **_kwargs):
        bound = _bound_live_mind_controls_trace()
        bound["live_mind_surface_control_receipt"]["generation_stop_reason"] = stopped
        turn_trace.update({
            "engine_think_invoked": True, "cognitive_engine_reply_accepted": True, "live_mind_context_present": True,
            "live_mind_snapshot_present": True, "live_mind_snapshot_ready": True, "live_mind_required_subsystems_ok": True, **bound,
            "semantic_completion_satisfied": True, "response_path": "cognitive_engine"})
        return "Copper"

    async def _as_it_is(_message, reply, **_kwargs):
        return reply

    async def _no_repair(_message, reply, **_kwargs):
        return reply, False, False, False, "", False

    async def _another_model(*_args, **_kwargs):
        asked_another.append(True)
        return "Copper does, said the smaller one."

    async def _begun(*_args, **_kwargs):
        return "exchange-short"

    monkeypatch.setattr(chat_preflight, "_begin_logged_exchange", _begun)
    monkeypatch.setattr(chat_preflight, "_complete_logged_exchange", AsyncCallFixture(return_value=None))
    for name, stand_in in {
        "_restore_owner_session_from_request": lambda *_a, **_k: None, "_notify_user_spoke": lambda *_a, **_k: None,
        "_emit_chat_output_receipt": AsyncCallFixture(return_value=None), "_run_cognitive_engine_chat_turn": _turn,
        "_stabilize_user_facing_reply": _as_it_is, "_repair_final_degraded_reply": _no_repair, "_answer_from_fallback_ladder": _another_model,
        "_gather_recent_user_messages_for_relevance": AsyncCallFixture(return_value=[]),
        "_collect_conversation_lane_status": lambda: dict(LANE),
        "_mark_conversation_lane_state": lambda reason, state="failed": {**LANE, "state": state, "reason": reason},
    }.items():
        patch_chat_lane(monkeypatch, name, stand_in)
    monkeypatch.setattr(chat.ServiceContainer, "get", staticmethod(lambda _name, default=None: default))
    _force_full_mind_runtime(monkeypatch, chat)
    request = SimpleNamespace(headers={"X-Aura-Surface": "desktop-ui", "X-Aura-Require-CognitiveEngine": "true"}, client=SimpleNamespace(host="test"))
    reply = json.loads((await chat.api_chat(chat.ChatRequest(message=ASKED), request, None, None)).body)
    assert (reply["response"].rstrip(".") == "Copper") is served, reply["status"]
    assert bool(asked_another) is not served
