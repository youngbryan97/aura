"""A person's turn waiting for her model is counted, so what she does in the background gives it up to them.

LIVE 11 November 2026, 01:16 to 01:17: Bryan spoke to her three times in voice mode while a goal pass of hers read her
source. The pass held one generation lease for the whole of it, up to ten minutes and twelve generations. Each of his
turns waited at the gate; the router's soft cancel stopped the generation running, and the pass began the next one on
the same lease. Every turn ended "without establishing what happened", and the voice lane covered the silence with
"hmm" and "give me a moment". A pass at a goal holds no model from 30 November 2026. What else of hers does in the
background still goes by this count.
"""
from __future__ import annotations

import asyncio

def test_the_router_counts_a_person_only_while_their_turn_waits():
    from core.brain.llm_health_router import _a_person_waits, a_person_is_waiting_for_her_model

    assert a_person_is_waiting_for_her_model() is False
    with _a_person_waits():
        assert a_person_is_waiting_for_her_model() is True
        with _a_person_waits():
            assert a_person_is_waiting_for_her_model() is True
        assert a_person_is_waiting_for_her_model() is True
    assert a_person_is_waiting_for_her_model() is False


def test_a_person_s_turn_is_counted_while_it_waits_at_the_gate(monkeypatch):
    """Through the router itself: the foreground ladder's wait is the one counted."""
    import threading

    from core.brain import llm_health_router as router_module
    from core.brain.llm_health_router import HealthAwareLLMRouter

    monkeypatch.setattr(router_module, "_GENERATION_GATE", threading.BoundedSemaphore(1))
    monkeypatch.setattr(router_module, "_GENERATION_GATE_ACTIVE_LEASES", {})
    monkeypatch.setattr(router_module, "_GENERATION_GATE_LEASE_DEADLINES", {})
    monkeypatch.setattr(router_module, "_GENERATION_GATE_FORCED_LEASES", set())
    monkeypatch.setattr(router_module, "_GENERATION_GATE_FOREGROUND_LEASES", set())
    seen = []

    async def watching(wait_s):
        seen.append(router_module.a_person_is_waiting_for_her_model())
        return True

    router = HealthAwareLLMRouter()

    async def gated(*_a, **_k):
        return {"ok": True, "text": "reply", "endpoint": "local", "tokens": 1}

    monkeypatch.setattr(router, "_generate_with_metadata_gated", gated)
    monkeypatch.setattr(router, "_background_suppression_result", lambda **_kw: None)
    monkeypatch.setattr(router_module, "_acquire_generation_gate_slot", watching)
    result = asyncio.run(router.generate_with_metadata(
        "hello", origin="user", purpose="response_generation_user", foreground_request=True))
    assert result["ok"] is True
    assert seen == [True], "counted while it waited"
    assert router_module.a_person_is_waiting_for_her_model() is False, "and not after"
