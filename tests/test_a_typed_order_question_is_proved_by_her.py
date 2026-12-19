"""F23 point 23 and F25: a typed question that states an order by comparisons is put to her proof of it before her model,
and what her two parses do not read alike is left to the rest of the turn."""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest

from tests.chat_lane_support import patch_chat_lane


def _full_mind(monkeypatch) -> None:
    for name in ("_runtime_kernel_available", "_runtime_cognitive_engine_available", "_runtime_memory_available",
                 "_runtime_tool_governance_available", "_runtime_substrate_voice_available"):
        patch_chat_lane(monkeypatch, name, lambda: True)
    patch_chat_lane(monkeypatch, "_runtime_inference_available", lambda *a, **k: True)


async def _asked(monkeypatch, question: str) -> dict:
    from interface import server as server_module

    async def no_generation(*_args, **_kwargs):
        pytest.fail("An order her proof settles should never need her model.")

    patch_chat_lane(monkeypatch, "_run_cognitive_engine_chat_turn", no_generation)
    patch_chat_lane(monkeypatch, "_answer_from_fallback_ladder", no_generation)
    patch_chat_lane(monkeypatch, "_collect_conversation_lane_status", lambda: {
        "conversation_ready": True, "state": "ready", "desired_model": "Cortex",
        "desired_endpoint": "Cortex", "foreground_endpoint": "Cortex",
    })
    _full_mind(monkeypatch)
    response = await server_module.api_chat(
        server_module.ChatRequest(message=question, session_id="an-order-asked"),
        SimpleNamespace(headers={"X-Aura-Surface": "desktop-ui", "X-Aura-Require-CognitiveEngine": "true"},
                        client=SimpleNamespace(host="test")),
        None, None,
    )
    return json.loads(response.body)


@pytest.mark.asyncio
@pytest.mark.parametrize(("question", "status", "finding"), [
    ("Fen is older than Dita, and Dita is younger than Gia. Who is the youngest of the three?",
     "native_problem_checked", "from Fen > Dita, Gia > Dita (old)"),
    ("Mara runs faster than Juno. Ivo runs faster than Juno. Who runs fastest?", "native_problem_unresolved", "2"),
])
async def test_a_typed_order_question_is_answered_by_her_proof(monkeypatch, question, status, finding):
    payload = await _asked(monkeypatch, question)
    print(payload["status"], repr(payload["response"]))
    assert payload["status"] == status, payload
    assert finding in payload["response"]
    assert not payload["live_turn_contract"]["model_generation_used"]


@pytest.mark.asyncio
async def test_an_order_question_is_read_off_the_loop_and_never_on_it():
    from core.cognition.native_problem import read_native_request

    said = "Fen is older than Dita. Dita is older than Gia. Who is oldest?"
    assert read_native_request(said) is None
    routed = await asyncio.to_thread(read_native_request, said)
    assert routed is not None and json.loads(routed)["backend"] == "strict comparison order"
    assert await asyncio.to_thread(read_native_request, "Fen is not older than Dita. Who is oldest?") is None
