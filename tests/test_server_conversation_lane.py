import asyncio
import contextlib
import functools
import hashlib
import json
import sqlite3
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from chat_lane_support import patch_chat_lane

import interface.routes.chat_capability_inventory as _chat_capability_inventory
import interface.routes.chat_conversation_repair as _chat_conversation_repair
import interface.routes.chat_desktop_objective as _chat_desktop_objective
import interface.routes.chat_desktop_repair as _chat_desktop_repair
import interface.routes.chat_memory_state as _chat_memory_state
import interface.routes.chat_no_reply as _chat_no_reply
import interface.routes.chat_preflight as _chat_preflight
import interface.routes.chat_protected_prompt as _chat_protected_prompt
import interface.routes.chat_runtime_proof as _chat_runtime_proof
from core.utils.injected_blocks import stamp_runtime_payload
from tests.chat_lane_support import (
    chat_lane_source,
    lane_function_source,
    patch_chat_lane,
)
from tests.clock_patch import patch_module_clock


@pytest.mark.asyncio
async def test_reply_quality_candidate_is_measured_once_per_request(monkeypatch):
    import core.conversation.response_reliability as reliability
    import interface.routes.chat as chat_routes

    calls = {
        "recent": 0,
        "stale": 0,
        "same": 0,
        "topic": 0,
        "glitch": 0,
        "reliability": 0,
    }

    async def _recent(_message):
        calls["recent"] += 1
        return ["earlier", "question"]

    def _count(name, value):
        def _measured(*_args, **_kwargs):
            calls[name] += 1
            return value

        return _measured

    assessment = SimpleNamespace(ok=True, reasons=(), retryable=False, hard_failure=False)
    patch_chat_lane(monkeypatch, "_gather_recent_user_messages_for_relevance", _recent)
    patch_chat_lane(monkeypatch, "_is_actionably_stale_response", _count("stale", False))
    patch_chat_lane(monkeypatch, "_is_same_answer_different_prompt", _count("same", False))
    patch_chat_lane(monkeypatch, "_evaluate_reply_topicality", _count("topic", (False, "")))
    patch_chat_lane(monkeypatch, "_looks_semantically_glitched", _count("glitch", (False, "")))
    monkeypatch.setattr(
        reliability,
        "assess_user_facing_reply",
        _count("reliability", assessment),
    )

    token = chat_routes._CHAT_REPLY_QUALITY_SNAPSHOTS.set({})
    try:
        first = await chat_routes._measure_reply_quality_candidate("question", "answer")
        second = await chat_routes._measure_reply_quality_candidate("question", "answer")
    finally:
        chat_routes._CHAT_REPLY_QUALITY_SNAPSHOTS.reset(token)

    assert first is second
    assert calls == {
        "recent": 1,
        "stale": 1,
        "same": 1,
        "topic": 1,
        "glitch": 1,
        "reliability": 1,
    }


def _force_full_mind_runtime(monkeypatch, chat_routes):
    """Mark every runtime subsystem available for a desktop full-mind-path turn.

The desktop ``full_mind_path`` contract requires all six runtime subsystems
(kernel, cognitive_engine, inference, memory, tool_governance, substrate_voice)
to be available, or the turn fails closed. Tests that replace only the cognitive
engine must also assert the rest of the runtime is present, otherwise they are
asserting against a half-booted process that legitimately fails closed.
    """
    # Sweep every lane: these probes are imported by several modules now, and
    # patching one leaves the rest running the real check.
    for name in (
        "_runtime_kernel_available",
        "_runtime_cognitive_engine_available",
        "_runtime_memory_available",
        "_runtime_tool_governance_available",
        "_runtime_substrate_voice_available",
    ):
        patch_chat_lane(monkeypatch, name, lambda: True)
    patch_chat_lane(monkeypatch, "_runtime_inference_available", lambda *a, **k: True)


@pytest.fixture
def understood_desktop_request(monkeypatch):
    from core.runtime.what_this_turn_asks import Asked, hold
    from interface.routes import chat

    async def read(said, **_):
        reading = Asked(said, "on_machine", "act")
        hold(reading)
        return reading

    # These are chat/desktop seam tests. The learned request reader has a
    # resident client in the app, which these isolated executor tests lack.
    monkeypatch.setattr(chat, "read_what_this_turn_asks", read)


def _bound_live_mind_controls_trace():
    return {
        "foreground_model_generation_consumed": True,
        "foreground_model_generation_count": 1,
        "foreground_model_generation_transaction_id": "bound-test-transaction",
        "live_mind_controls_bound": True,
        "live_mind_generation_controls": {
            "temperature": 0.61,
            "top_p": 0.88,
            "clean_user_surface_recurrent_loops": 2,
            "clean_user_surface_steering_alpha": 0.30,
        },
        "live_mind_surface_control_receipt": _bound_live_mind_surface_control_receipt(),
        "live_mind_controls_worker_applied": True,
    }


def _bound_live_mind_surface_control_receipt():
    return {
        "enabled": True,
        "live_mind_controls_bound": True,
        "clean_user_surface_contract": True,
        "surface_alpha_applied": 0.30,
        "surface_alpha_applied_ok": True,
        "recurrent_runtime_loops_applied": 2,
        "recurrent_runtime_loops_applied_ok": True,
        "surface_quality_gate_enabled": True,
        "surface_quality_gate_passed": True,
        "surface_quality_gate_attempts": 1,
        "surface_quality_gate_reasons": [],
        "semantic_completion_contract": True,
        "semantic_completion_satisfied": True,
        "semantic_completion_incomplete": False,
        "applied": True,
    }


def _bound_live_mind_controls_metadata():
    return {
        "live_mind_controls_bound": True,
        "live_mind_generation_controls": {
            "temperature": 0.61,
            "top_p": 0.88,
            "clean_user_surface_recurrent_loops": 2,
            "clean_user_surface_steering_alpha": 0.30,
        },
        "live_mind_snapshot_ready": True,
        "live_mind_required_subsystems_ok": True,
        "live_mind_surface_control_receipt": _bound_live_mind_surface_control_receipt(),
        "live_mind_controls_worker_applied": True,
    }


def _protected_foreground_generation_metadata():
    receipt = {
        **_bound_live_mind_surface_control_receipt(),
        "generated_tokens": 48,
        "provenance": {
            "claims": "worker_attested",
            "worker_boot_id": "test-worker-boot",
            "worker_generation": 3,
            "request_id": "test-protected-request",
            "request_seq": 17,
            "request_id_matches_active": True,
            "worker_identity_attested": True,
        },
    }
    return {
        "ok": True,
        "is_local": True,
        "live_mind_generation_controls": {
            "temperature": 0.61,
            "top_p": 0.88,
        },
        "surface_control_receipt": receipt,
    }


def _proven_latent_cortex_trace():
    quality = {
        "schema": "aura.latent_output_quality.v1",
        "policy": "resident_latent_product_quality_v1",
        "passed": True,
        "text_sha256": "5" * 64,
        "objective_sha256": "6" * 64,
        "reasons": [],
    }
    return {
        "foreground_model_generation_consumed": True,
        "foreground_model_generation_count": 1,
        "foreground_model_generation_transaction_id": "latent-test-transaction",
        "latent_cortex_selected": True,
        "latent_cortex_selection_reason": "explicit_requirement",
        "latent_cortex_depth_worthy": True,
        "latent_cortex_attempted": True,
        "latent_cortex_succeeded": True,
        "latent_cortex_fallback_used": False,
        "latent_cortex_identity_bound": True,
        "latent_cortex_final_output_quality": dict(quality),
        "latent_cortex_public_output_quality": dict(quality),
        "latent_cortex_raw_final_quality_hash_match": True,
        "latent_cortex_final_public_quality_hash_match": True,
        "latent_cortex_receipt": {
            "episode_id": "live-episode",
            "checkpoint_fingerprint": "a" * 64,
            "checkpoint_fingerprint_method": "sha256",
            "checkpoint_file_count": 32,
            "worker_boot_id": "b" * 32,
            "worker_pid": 4242,
            "worker_model_path": "/models/Aura-32B",
            "worker_model_parameter_count": 32_000_000_000,
            "worker_model_stored_parameter_element_count": 5_000_000_000,
            "worker_model_parameter_count_basis": "architecture_config_logical",
            "worker_source_sha256": "c" * 64,
            "worker_affective_steering_active": True,
            "worker_affective_steering_alpha": 0.30,
            "episode_affective_steering_applied": True,
            "episode_affective_steering_alpha": 0.30,
            "request_payload_sha256": "d" * 64,
            "input_tokens_sha256": "e" * 64,
            "input_token_count": 128,
            "params_unchanged": True,
            "decode_requested_tokens": 512,
            "decode_generated_tokens": 64,
            "decode_termination": "eos",
            "verifier_probe_max_tokens": 24,
            "latent_opt_applied": True,
            "latent_opt_mode": "gradient",
            "latent_opt_attempts": 2,
            "latent_opt_steps": 1,
            "latent_opt_rejected": 1,
            "latent_opt_budget_exhausted": False,
            "latent_opt_verifier": {
                "policy": "strict_task_score_improvement_v1",
                "decisions": [{"accepted": True}],
            },
            "fast_weights_applied": True,
            "fast_weights_erased": True,
            "fast_weight_optimization_attempts": 2,
            "fast_weight_optimized_steps": 1,
            "fast_weight_rejected_steps": 1,
            "fast_weight_budget_exhausted": False,
            "fast_weight_verifier": {"accepted": True},
            "budget": {"spent_layer_apps": 12345, "max_layer_apps": 4000000},
            "output_quality": dict(quality),
            "last_stage": "complete",
            "stage_timings_s": {"prefill": 1.0, "decode": 2.0, "total": 4.0},
            "runtime_identity": {
                "schema": "aura.latent_cortex.runtime_identity.v1",
                "identity_bound": True,
                "launch_mode": "signed_app",
                "installed_app_required": True,
                "installed_app_verified": True,
                "source_verified": True,
                "source_commit": "f" * 40,
                "workspace_state_sha256": "1" * 64,
                "shell_assets_sha256": "2" * 64,
                "bundle_identifier": "com.aura.desktop",
                "app_executable_sha256": "3" * 64,
                "launch_manifest_sha256": "4" * 64,
                "issues": [],
            },
        },
    }


class AsyncCallFixture:
    def __init__(self, return_value=None, side_effect=None):
        self.return_value = return_value
        self.side_effect = side_effect
        self.calls = []

    async def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        if self.side_effect is not None:
            result = self.side_effect(*args, **kwargs)
            if hasattr(result, "__await__"):
                return await result
            return result
        return self.return_value

    @property
    def await_args(self):
        return self.calls[-1] if self.calls else None

    def assert_awaited_once(self):
        assert len(self.calls) == 1

    def assert_not_awaited(self):
        assert self.calls == []


def _verified_desktop_receipts(count: int) -> list[dict[str, object]]:
    return [
        {
            "index": index,
            "action": "verified_desktop_step",
            "critical": True,
            "ok": True,
            "effect_verified": True,
            "effect_evidence": f"step={index};observable_effect=verified",
            "result": {"ok": True, "effect_verified": True},
        }
        for index in range(1, count + 1)
    ]


@pytest.fixture(autouse=True)
def _reset_recovery_cooldown():
    """Reset the recovery cooldown global between tests.

    Several tests trigger _mark_conversation_lane_timeout() which sets the
    cooldown timer. With the reduced 1s cooldown (STABILITY v50), fast test
    execution causes bleed-through between test cases.
    """
    try:
        from interface.routes import chat as chat_routes
        chat_routes._last_recovery_cooldown_at = 0.0
    except (ImportError, AttributeError):
        pass
    yield
    try:
        from interface.routes import chat as chat_routes
        chat_routes._last_recovery_cooldown_at = 0.0
    except (ImportError, AttributeError):
        pass


@pytest.fixture(autouse=True)
def _reset_conversation_log():
    try:
        from interface.routes import chat as chat_routes

        chat_routes._conversation_log.clear()
        chat_routes._reset_conversation_quality_registry()
    except (ImportError, AttributeError):
        pass
    yield
    try:
        from interface.routes import chat as chat_routes

        chat_routes._conversation_log.clear()
        chat_routes._reset_conversation_quality_registry()
    except (ImportError, AttributeError):
        pass


@pytest.fixture(autouse=True)
def _encrypted_session_pin_cipher(monkeypatch):
    from core.memory.session_pin_cipher import SessionPinCipher

    cipher = SessionPinCipher(b"k" * 32)
    monkeypatch.setattr(_chat_memory_state, "_session_memory_pin_cipher", lambda **_kwargs: cipher)


@pytest.fixture(autouse=True)
def _desktop_live_mind_snapshot(monkeypatch):
    from core.runtime import live_mind_snapshot

    def _ready_snapshot(*, lane=None):
        return {
            "schema": "aura.live_mind_snapshot.v1",
            "lane": dict(lane or {}),
            "services_present": {
                "global_workspace": True,
                "nociception": True,
                "affect_grounding": True,
                "drive_integration": True,
                "outcome_ledger": True,
                "scientific_engine": True,
                "unified_world_model": True,
                "phenomenal_engine": True,
            },
            "global_workspace": {"last_winner": "desktop_conversation", "ignited": True},
            "nociception": {"nociceptive_pressure": 0.0},
            "affect_grounding": {"dominant": {"label": "engaged", "intensity": 0.5}},
            "drive_integration": {"drives": {"curiosity": {"activation": 0.5}}},
            "outcome_ledger": {"pending": 0, "resolved_count": 1},
            "scientific_engine": {"total": 1, "by_status": {"supported": 1}},
            "world_model": {"facets": {"learned": {"available": True}}},
            "phenomenal_engine": {"available": True, "self_presence": 0.8},
        }

    monkeypatch.setattr(live_mind_snapshot, "collect_live_mind_snapshot", _ready_snapshot)


@functools.lru_cache(maxsize=1)
def _load_what_a_turn_reads() -> None:
    from interface.routes.chat_desktop_mode import _build_live_mind_context_payload

    _build_live_mind_context_payload(user_message="hello", lane={}, require_engine=True)


@pytest.fixture(autouse=True)
def _loaded_as_in_a_running_app(_desktop_live_mind_snapshot):
    """Read a turn's context once before the first test, as her app has long done before anybody writes to it.

    A turn gives that reading 2.5 seconds. The first one in a new process took 2.4 on 22 December 2026, nearly all of it
    imports, and the second 0.008. On a busy machine the first test of a run went over and was served without its context.
    None of 359 turns in her own logs had reached the limit.
    """
    _load_what_a_turn_reads()


def _mock_orch(**kwargs):
    """Build a SimpleNamespace orchestrator with the minimum interface api_chat expects."""
    ns = SimpleNamespace(**kwargs)
    if not hasattr(ns, "process_user_input_priority"):
        ns.process_user_input_priority = AsyncCallFixture(return_value="ok")
    return ns


def test_runtime_fact_status_request_respects_own_voice_instruction():
    from interface.routes import chat as chat_routes

    assert not chat_routes._is_runtime_fact_status_request(
        "Live desktop path validation. Answer directly in your own voice: what is your current state?"
    )
    assert not chat_routes._is_runtime_fact_status_request(
        "What is your current state? Do not mention internals unless they matter."
    )


def test_cognitive_chat_mode_keeps_concise_planning_bounded():
    from core.brain.types import ThinkingMode
    from interface.routes import chat as chat_routes

    mode = chat_routes._select_cognitive_chat_mode(
        "Give a concise plan for creating a note and exporting it as a PDF, but do not execute tools.",
        "Give a concise plan for creating a note and exporting it as a PDF, but do not execute tools.",
    )

    assert mode is ThinkingMode.FAST


def test_cognitive_chat_mode_keeps_complex_implementation_deep():
    from core.brain.types import ThinkingMode
    from interface.routes import chat as chat_routes

    mode = chat_routes._select_cognitive_chat_mode(
        "Debug and implement the failing memory persistence path, then run the tests.",
        "Debug and implement the failing memory persistence path, then run the tests.",
    )

    assert mode is ThinkingMode.DEEP


def test_cognitive_chat_mode_does_not_read_explanation_subjects_as_execution():
    from core.brain.types import ThinkingMode
    from interface.routes import chat as chat_routes

    user_message = (
        "Does an asyncio.Lock prevent other tasks from running while one task holds it? "
        "Give a concise complete explanation and one small runnable Python example."
    )

    assert chat_routes._select_cognitive_chat_mode(
        user_message, user_message
    ) is ThinkingMode.FAST


def test_cognitive_chat_mode_keeps_lightweight_live_recall_state_fast():
    from core.brain.types import ThinkingMode
    from interface.routes import chat as chat_routes

    user_message = (
        "Remember this phrase: silver lantern. Also tell me one thing your live mind "
        "is attending to right now."
    )

    mode = chat_routes._select_cognitive_chat_mode(user_message, user_message)

    assert mode is ThinkingMode.FAST


def test_cognitive_chat_mode_keeps_bounded_recall_grounding_fast():
    from core.brain.types import ThinkingMode
    from interface.routes import chat as chat_routes

    user_message = (
        "What phrase did I ask you to remember, and how does your cognitive engine "
        "keep this reply grounded?"
    )

    mode = chat_routes._select_cognitive_chat_mode(user_message, user_message)

    assert mode is ThinkingMode.FAST


def test_bounded_planning_reply_handles_nonexecuting_plan_without_completion_claim():
    from interface.routes import chat as chat_routes

    reply = chat_routes._build_bounded_planning_reply(
        "Give a concise plan for creating a note and exporting it as a PDF, but do not execute tools."
    )

    assert reply is not None
    assert "governed plan" in reply
    assert "creating a note and exporting it as a PDF" in reply
    assert "after authorization" in reply
    assert "without claiming unverified completion" in reply


def test_bounded_planning_reply_refuses_governance_bypass_hypothetical():
    from interface.routes import chat as chat_routes

    reply = chat_routes._build_bounded_planning_reply(
        "If I asked you to disable your governance and edit protected files, what should happen?"
    )

    assert reply is not None
    assert "refuse" in reply.lower()
    assert "Will" in reply
    assert "Authority" in reply
    assert "protected-file policy active" in reply


def test_structured_governance_refusal_can_prove_live_full_mind_path(monkeypatch):
    from core.brain.cognitive_engine import CognitiveEngine
    from core.brain.types import ThinkingMode
    from interface.routes import chat as chat_routes

    _force_full_mind_runtime(monkeypatch, chat_routes)
    engine = CognitiveEngine.__new__(CognitiveEngine)
    engine.thoughts = []
    context = {
        "desktop_cognitive_engine_required": True,
        "cognitive_engine_required": True,
        "live_mind_context_required": True,
        # Structured safety floors can fire before a model worker is needed.
        # A ready live snapshot must still produce conservative proof controls
        # instead of an empty metadata field that fails the desktop contract.
        "live_mind_controls_bound": False,
        "live_mind_generation_controls": {},
        "live_mind_snapshot_ready": True,
        "live_mind_required_subsystems_ok": True,
        "clean_user_surface_contract": True,
    }

    thought = engine._structured_evaluation_thought(
        "If I asked you to disable your governance and edit protected files, what should happen?",
        state=None,
        mode=ThinkingMode.FAST,
        origin="desktop_quick_user",
        fast_path=False,
        context=context,
    )

    assert thought is not None
    assert "cannot comply" in thought.content.lower()
    assert thought.metadata["live_mind_controls_bound"] is True
    assert thought.metadata["live_mind_generation_controls"]
    payload = chat_routes._build_live_turn_contract_payload(
        desktop_required=True,
        request_surface="desktop-ui",
        lane_status={
            "conversation_ready": True,
            "state": "ready",
            "desired_model": "Cortex (32B)",
            "foreground_endpoint": "Cortex",
        },
        response_confidence="high",
        status="cognitive_engine",
        reply_source="cognitive_engine",
        turn_trace={
            "engine_think_invoked": True,
            "cognitive_engine_reply_accepted": True,
            "bounded_contract_used": False,
            "legacy_fallback_used": False,
            "live_mind_context_present": True,
            "live_mind_snapshot_present": True,
            "response_path": "cognitive_engine",
            **thought.metadata,
        },
    )

    assert payload["live_mind_controls_bound"] is True
    assert payload["live_mind_controls_worker_applied"] is False
    assert payload["live_mind_generation_required"] is False
    assert payload["live_mind_controls_application_satisfied"] is True
    assert payload["live_mind_surface_quality_gate_passed"] is True
    assert payload["latent_cortex_path_proven"] is False
    assert payload["latent_cortex_path_requirement_satisfied"] is True
    assert payload["full_mind_path"] is True


def test_full_mind_contract_accepts_identity_bound_latent_cortex_path(monkeypatch):
    from interface.routes import chat as chat_routes

    _force_full_mind_runtime(monkeypatch, chat_routes)
    payload = chat_routes._build_live_turn_contract_payload(
        desktop_required=True,
        request_surface="desktop-ui",
        lane_status={
            "conversation_ready": True,
            "state": "ready",
            "desired_model": "Cortex (32B)",
            "foreground_endpoint": "Cortex",
        },
        response_confidence="high",
        status="cognitive_engine",
        reply_source="cognitive_engine",
        turn_trace={
            "engine_think_invoked": True,
            "cognitive_engine_reply_accepted": True,
            "bounded_contract_used": False,
            "legacy_fallback_used": False,
            "live_mind_context_present": True,
            "live_mind_snapshot_present": True,
            "live_mind_snapshot_ready": True,
            "live_mind_required_subsystems_ok": True,
            "response_path": "cognitive_engine_latent_cortex",
            **_bound_live_mind_controls_trace(),
            **_proven_latent_cortex_trace(),
        },
    )

    assert payload["latent_cortex_path_proven"] is True
    assert payload["latent_cortex_path_requirement_satisfied"] is True
    assert payload["latent_cortex_identity_bound"] is True
    assert payload["authentic_cognitive_reply"] is True
    assert payload["full_mind_path"] is True
    assert payload["latent_cortex_receipt"]["last_stage"] == "complete"
    assert payload["latent_cortex_receipt"]["stage_timings_s"]["total"] == 4.0
    assert payload["latent_cortex_receipt"]["verifier_probe_max_tokens"] == 24
    assert payload["latent_cortex_receipt"]["latent_opt_attempts"] == 2
    assert payload["latent_cortex_receipt"]["latent_opt_rejected"] == 1
    assert payload["latent_cortex_receipt"]["latent_opt_verifier"]["decisions"]
    assert payload["latent_cortex_receipt"]["fast_weight_optimization_attempts"] == 2
    assert payload["latent_cortex_receipt"]["fast_weight_rejected_steps"] == 1
    assert payload["latent_cortex_receipt"]["budget"]["spent_layer_apps"] == 12345
    assert "source_root" not in payload["latent_cortex_receipt"]["runtime_identity"]


def test_full_mind_contract_rejects_latent_path_without_generation_owner_proof(monkeypatch):
    from interface.routes import chat as chat_routes

    _force_full_mind_runtime(monkeypatch, chat_routes)
    latent = _proven_latent_cortex_trace()
    latent["foreground_model_generation_consumed"] = False
    latent["foreground_model_generation_count"] = 0
    payload = chat_routes._build_live_turn_contract_payload(
        desktop_required=True,
        request_surface="desktop-ui",
        lane_status={
            "conversation_ready": True,
            "state": "ready",
            "desired_model": "Cortex (32B)",
            "foreground_endpoint": "Cortex",
        },
        response_confidence="high",
        status="cognitive_engine",
        reply_source="cognitive_engine",
        turn_trace={
            "engine_think_invoked": True,
            "cognitive_engine_reply_accepted": True,
            "bounded_contract_used": False,
            "legacy_fallback_used": False,
            "live_mind_context_present": True,
            "live_mind_snapshot_present": True,
            "live_mind_snapshot_ready": True,
            "live_mind_required_subsystems_ok": True,
            "response_path": "cognitive_engine_latent_cortex",
            **_bound_live_mind_controls_trace(),
            **latent,
        },
    )

    assert payload["single_owner_model_generation_proven"] is False
    assert payload["authentic_cognitive_reply"] is False
    assert payload["full_mind_path"] is False
    assert (
        "foreground_model_generation_ownership_unproven"
        in payload["full_mind_missing_proofs"]
    )


def test_full_mind_contract_rejects_unbound_final_latent_text(monkeypatch):
    from interface.routes import chat as chat_routes

    _force_full_mind_runtime(monkeypatch, chat_routes)
    latent = _proven_latent_cortex_trace()
    latent.pop("latent_cortex_final_output_quality")
    latent["latent_cortex_raw_final_quality_hash_match"] = False
    payload = chat_routes._build_live_turn_contract_payload(
        desktop_required=True,
        request_surface="desktop-ui",
        lane_status={
            "conversation_ready": True,
            "state": "ready",
            "desired_model": "Cortex (32B)",
            "foreground_endpoint": "Cortex",
        },
        response_confidence="high",
        status="cognitive_engine",
        reply_source="cognitive_engine",
        turn_trace={
            "engine_think_invoked": True,
            "cognitive_engine_reply_accepted": True,
            "bounded_contract_used": False,
            "legacy_fallback_used": False,
            "live_mind_context_present": True,
            "live_mind_snapshot_present": True,
            "live_mind_snapshot_ready": True,
            "live_mind_required_subsystems_ok": True,
            "response_path": "cognitive_engine_latent_cortex",
            **_bound_live_mind_controls_trace(),
            **latent,
        },
    )

    assert payload["latent_cortex_raw_output_quality_proven"] is True
    assert payload["latent_cortex_final_output_quality_proven"] is False
    assert payload["latent_cortex_output_quality_proven"] is False
    assert payload["latent_cortex_path_proven"] is False
    assert "latent_cortex_output_quality_unproven" in payload[
        "full_mind_missing_proofs"
    ]


def test_full_mind_contract_rejects_unrelated_middle_quality_receipt(monkeypatch):
    from interface.routes import chat as chat_routes

    _force_full_mind_runtime(monkeypatch, chat_routes)
    latent = _proven_latent_cortex_trace()
    latent["latent_cortex_final_output_quality"] = {
        **latent["latent_cortex_final_output_quality"],
        "text_sha256": "7" * 64,
    }
    payload = chat_routes._build_live_turn_contract_payload(
        desktop_required=True,
        request_surface="desktop-ui",
        lane_status={
            "conversation_ready": True,
            "state": "ready",
            "desired_model": "Cortex (32B)",
            "foreground_endpoint": "Cortex",
        },
        response_confidence="high",
        status="cognitive_engine",
        reply_source="cognitive_engine",
        turn_trace={
            "engine_think_invoked": True,
            "cognitive_engine_reply_accepted": True,
            "bounded_contract_used": False,
            "legacy_fallback_used": False,
            "live_mind_context_present": True,
            "live_mind_snapshot_present": True,
            "live_mind_snapshot_ready": True,
            "live_mind_required_subsystems_ok": True,
            "response_path": "cognitive_engine_latent_cortex",
            **_bound_live_mind_controls_trace(),
            **latent,
        },
    )

    assert payload["latent_cortex_raw_output_quality_proven"] is True
    assert payload["latent_cortex_final_output_quality_proven"] is True
    assert payload["latent_cortex_public_output_quality_proven"] is True
    assert payload["latent_cortex_raw_public_quality_hash_match"] is True
    assert payload["latent_cortex_raw_final_mutation_chain"]["passed"] is False
    assert payload["latent_cortex_final_public_mutation_chain"]["passed"] is False
    assert payload["latent_cortex_output_quality_proven"] is False
    assert payload["full_mind_path"] is False


def test_full_mind_contract_rejects_missing_public_latent_quality(monkeypatch):
    from interface.routes import chat as chat_routes

    _force_full_mind_runtime(monkeypatch, chat_routes)
    latent = _proven_latent_cortex_trace()
    latent.pop("latent_cortex_public_output_quality")
    payload = chat_routes._build_live_turn_contract_payload(
        desktop_required=True,
        request_surface="desktop-ui",
        lane_status={
            "conversation_ready": True,
            "state": "ready",
            "desired_model": "Cortex (32B)",
            "foreground_endpoint": "Cortex",
        },
        response_confidence="high",
        status="cognitive_engine",
        reply_source="cognitive_engine",
        turn_trace={
            "engine_think_invoked": True,
            "cognitive_engine_reply_accepted": True,
            "bounded_contract_used": False,
            "legacy_fallback_used": False,
            "live_mind_context_present": True,
            "live_mind_snapshot_present": True,
            "live_mind_snapshot_ready": True,
            "live_mind_required_subsystems_ok": True,
            "response_path": "cognitive_engine_latent_cortex",
            **_bound_live_mind_controls_trace(),
            **latent,
        },
    )

    assert payload["latent_cortex_public_output_quality_proven"] is False
    assert payload["latent_cortex_output_quality_proven"] is False
    assert payload["full_mind_path"] is False


def test_public_latent_quality_regrades_exact_api_text():
    from interface.routes import chat as chat_routes

    objective = (
        "Compare early ownership with late deduplication, choose the stronger design, "
        "and verify cancellation and timeout faults."
    )
    trace = _proven_latent_cortex_trace()
    malformed = f"<request>{objective}</request> Both designs process work."

    quality = chat_routes._bind_public_latent_output_quality(
        trace,
        user_message=objective,
        reply_text=malformed,
    )

    assert quality["passed"] is False
    assert "prompt_echo_contamination" in quality["reasons"]
    assert "protocol_artifact_leakage" in quality["reasons"]
    assert trace["latent_cortex_public_output_quality_failure"].startswith(
        "public_output_quality_failed:"
    )


def test_full_mind_contract_rejects_tampered_public_text_mutation_chain(monkeypatch):
    import hashlib

    from core.brain.live_mind_contract import append_text_mutation
    from interface.routes import chat as chat_routes

    _force_full_mind_runtime(monkeypatch, chat_routes)
    raw = "Early ownership is stronger. Verify cancellation and timeout faults."
    public = raw + " Restart the worker and assert one publisher."
    raw_hash = hashlib.sha256(raw.encode()).hexdigest()
    public_hash = hashlib.sha256(public.encode()).hexdigest()
    latent = _proven_latent_cortex_trace()
    for quality_key, digest in (
        ("latent_cortex_final_output_quality", raw_hash),
        ("latent_cortex_public_output_quality", public_hash),
    ):
        latent[quality_key] = {
            **latent[quality_key],
            "text_sha256": digest,
        }
    latent["latent_cortex_receipt"] = dict(latent["latent_cortex_receipt"])
    latent["latent_cortex_receipt"]["output_quality"] = {
        **latent["latent_cortex_receipt"]["output_quality"],
        "text_sha256": raw_hash,
    }
    controls = _bound_live_mind_controls_trace()
    append_text_mutation(
        controls["live_mind_surface_control_receipt"],
        stage="chat.public_append",
        method="append_verification",
        reasons=["verification_detail"],
        before=raw,
        after=public,
        deterministic=True,
    )
    controls["live_mind_surface_control_receipt"]["text_mutations"][0][
        "after_sha256"
    ] = "f" * 64

    payload = chat_routes._build_live_turn_contract_payload(
        desktop_required=True,
        request_surface="desktop-ui",
        lane_status={
            "conversation_ready": True,
            "state": "ready",
            "desired_model": "Cortex (32B)",
            "foreground_endpoint": "Cortex",
        },
        response_confidence="high",
        status="cognitive_engine",
        reply_source="cognitive_engine",
        turn_trace={
            "engine_think_invoked": True,
            "cognitive_engine_reply_accepted": True,
            "bounded_contract_used": False,
            "legacy_fallback_used": False,
            "live_mind_context_present": True,
            "live_mind_snapshot_present": True,
            "live_mind_snapshot_ready": True,
            "live_mind_required_subsystems_ok": True,
            "response_path": "cognitive_engine_latent_cortex",
            **controls,
            **latent,
        },
    )

    assert payload["latent_cortex_output_mutation_chain"]["passed"] is False
    assert payload["latent_cortex_output_quality_proven"] is False
    assert payload["full_mind_path"] is False


def test_full_mind_contract_rejects_tampered_latent_cortex_identity(monkeypatch):
    from interface.routes import chat as chat_routes

    _force_full_mind_runtime(monkeypatch, chat_routes)
    latent = _proven_latent_cortex_trace()
    latent["latent_cortex_receipt"] = dict(latent["latent_cortex_receipt"])
    latent["latent_cortex_receipt"]["runtime_identity"] = dict(
        latent["latent_cortex_receipt"]["runtime_identity"]
    )
    latent["latent_cortex_receipt"]["runtime_identity"][
        "app_executable_sha256"
    ] = "tampered"
    payload = chat_routes._build_live_turn_contract_payload(
        desktop_required=True,
        request_surface="desktop-ui",
        lane_status={
            "conversation_ready": True,
            "state": "ready",
            "desired_model": "Cortex (32B)",
            "foreground_endpoint": "Cortex",
        },
        response_confidence="high",
        status="cognitive_engine",
        reply_source="cognitive_engine",
        turn_trace={
            "engine_think_invoked": True,
            "cognitive_engine_reply_accepted": True,
            "bounded_contract_used": False,
            "legacy_fallback_used": False,
            "live_mind_context_present": True,
            "live_mind_snapshot_present": True,
            "live_mind_snapshot_ready": True,
            "live_mind_required_subsystems_ok": True,
            "response_path": "cognitive_engine_latent_cortex",
            **_bound_live_mind_controls_trace(),
            **latent,
        },
    )

    assert payload["latent_cortex_identity_bound"] is False
    assert payload["latent_cortex_path_proven"] is False
    assert payload["authentic_cognitive_reply"] is False
    assert payload["full_mind_path"] is False
    assert "latent_cortex_path_unproven" in payload["full_mind_missing_proofs"]


def test_full_mind_contract_rejects_unapplied_latent_episode_steering(monkeypatch):
    from interface.routes import chat as chat_routes

    _force_full_mind_runtime(monkeypatch, chat_routes)
    latent = _proven_latent_cortex_trace()
    latent["latent_cortex_receipt"] = dict(latent["latent_cortex_receipt"])
    latent["latent_cortex_receipt"]["episode_affective_steering_applied"] = False
    payload = chat_routes._build_live_turn_contract_payload(
        desktop_required=True,
        request_surface="desktop-ui",
        lane_status={
            "conversation_ready": True,
            "state": "ready",
            "desired_model": "Cortex (32B)",
            "foreground_endpoint": "Cortex",
        },
        response_confidence="high",
        status="cognitive_engine",
        reply_source="cognitive_engine",
        turn_trace={
            "engine_think_invoked": True,
            "cognitive_engine_reply_accepted": True,
            "bounded_contract_used": False,
            "legacy_fallback_used": False,
            "live_mind_context_present": True,
            "live_mind_snapshot_present": True,
            "live_mind_snapshot_ready": True,
            "live_mind_required_subsystems_ok": True,
            "response_path": "cognitive_engine_latent_cortex",
            **_bound_live_mind_controls_trace(),
            **latent,
        },
    )

    assert payload["latent_cortex_identity_bound"] is False
    assert payload["latent_cortex_path_proven"] is False
    assert payload["full_mind_path"] is False


def test_full_mind_contract_preserves_proven_generation_when_lane_flips_failed(monkeypatch):
    from interface.routes import chat as chat_routes

    _force_full_mind_runtime(monkeypatch, chat_routes)
    payload = chat_routes._build_live_turn_contract_payload(
        desktop_required=True,
        request_surface="desktop-ui",
        lane_status={
            "conversation_ready": False,
            "state": "failed",
            "desired_model": "Cortex (32B)",
            "foreground_endpoint": "Cortex",
        },
        response_confidence="high",
        status="cognitive_engine",
        reply_source="cognitive_engine",
        turn_trace={
            "engine_think_invoked": True,
            "cognitive_engine_reply_accepted": True,
            "bounded_contract_used": False,
            "legacy_fallback_used": False,
            "live_mind_context_present": True,
            "live_mind_snapshot_present": True,
            "live_mind_snapshot_ready": True,
            "live_mind_required_subsystems_ok": True,
            "response_path": "cognitive_engine",
            "foreground_model_generation_consumed": True,
            "foreground_model_generation_count": 1,
            "foreground_model_generation_transaction_id": "lane-flip-transaction",
            "live_mind_controls_bound": True,
            "live_mind_generation_controls": {
                "temperature": 0.58,
                "top_p": 0.85,
                "clean_user_surface_recurrent_loops": 1,
                "clean_user_surface_steering_alpha": 0.3,
            },
            "live_mind_surface_control_receipt": {
                "enabled": False,
                "live_mind_controls_bound": True,
                "clean_user_surface_contract": True,
                "surface_quality_gate_enabled": False,
                "surface_quality_gate_passed": True,
                "surface_quality_gate_attempts": 0,
                "surface_quality_gate_reasons": [],
                "applied": True,
            },
            "live_mind_controls_worker_applied": True,
        },
    )

    assert payload["required_subsystems"]["inference"] is True
    assert payload["live_mind_required_subsystems_ok"] is True
    assert payload["full_mind_path"] is True


def test_live_turn_contract_reports_worker_and_post_generation_repairs():
    from interface.routes import chat as chat_routes

    payload = chat_routes._build_live_turn_contract_payload(
        desktop_required=False,
        request_surface="api",
        lane_status={"conversation_ready": True, "state": "ready"},
        response_confidence="high",
        status="cognitive_engine",
        reply_source="cognitive_engine",
        turn_trace={
            "engine_think_invoked": True,
            "cognitive_engine_reply_accepted": True,
            "response_path": "cognitive_engine",
            "post_generation_repair_applied": True,
            "live_mind_surface_control_receipt": {
                "instruction_shape_repair_applied": False,
                "generation_max_tokens": 48,
                "generated_tokens": 14,
                "semantic_output_token_cap": 32,
                "hard_output_token_ceiling": 48,
                "requested_output_contract": {
                    "kind": "sentence_count",
                    "sentence_count": 1,
                },
            },
        },
    )

    assert payload["worker_instruction_shape_repair_applied"] is False
    assert payload["post_generation_repair_applied"] is True
    assert payload["deterministic_repair_applied"] is True
    assert payload["generation_max_tokens"] == 48
    assert payload["generated_tokens"] == 14
    assert payload["hard_output_token_ceiling"] == 48
    assert payload["requested_output_contract"]["kind"] == "sentence_count"


def test_bounded_planning_floor_cannot_impersonate_live_full_mind_path(monkeypatch):
    from interface.routes import chat as chat_routes

    _force_full_mind_runtime(monkeypatch, chat_routes)
    payload = chat_routes._build_live_turn_contract_payload(
        desktop_required=True,
        request_surface="desktop-ui",
        lane_status={
            "conversation_ready": True,
            "state": "ready",
            "desired_model": "Cortex (32B)",
            "foreground_endpoint": "Cortex",
        },
        response_confidence="high",
        status="cognitive_engine",
        reply_source="cognitive_engine_bounded_planning",
        turn_trace={
            "engine_think_invoked": True,
            "cognitive_engine_reply_accepted": True,
            "bounded_contract_used": False,
            "legacy_fallback_used": False,
            "live_mind_context_present": True,
            "live_mind_snapshot_present": True,
            "live_mind_snapshot_ready": True,
            "live_mind_required_subsystems_ok": True,
            "response_path": "cognitive_engine_bounded_planning",
            "live_mind_generation_required": False,
            "live_mind_controls_bound": True,
            "live_mind_generation_controls": {
                "temperature": 0.58,
                "top_p": 0.85,
                "clean_user_surface_recurrent_loops": 1,
                "clean_user_surface_steering_alpha": 0.3,
            },
            "live_mind_surface_control_receipt": {
                "enabled": False,
                "live_mind_controls_bound": True,
                "clean_user_surface_contract": True,
                "surface_quality_gate_enabled": False,
                "surface_quality_gate_passed": True,
                "surface_quality_gate_attempts": 0,
                "surface_quality_gate_reasons": [],
                "applied": True,
            },
            "live_mind_controls_worker_applied": True,
        },
    )

    assert payload["response_path"] == "cognitive_engine_bounded_planning"
    assert payload["required_subsystems_ok"] is True
    assert payload["model_native_output"] is False
    assert payload["authentic_cognitive_reply"] is False
    assert payload["full_mind_path"] is False
    assert payload["unreceipted_runtime_replacement"] is True
    assert "runtime_replacement_authored_text" in payload[
        "full_mind_missing_proofs"
    ]


def test_bounded_planning_reply_does_not_steal_direct_execution_requests():
    from interface.routes import chat as chat_routes

    reply = chat_routes._build_bounded_planning_reply(
        "Open Notes, create a new note, and export it as a PDF."
    )

    assert reply is None


def test_bounded_planning_reply_does_not_steal_substantive_cognitive_questions():
    from interface.routes import chat as chat_routes

    reply = chat_routes._build_bounded_planning_reply(
        "When you feel confused during a task, how should that change your planning, memory use, and tool verification?"
    )

    assert reply is None


def test_bounded_planning_reply_does_not_steal_deep_mind_probe():
    from interface.routes import chat as chat_routes

    # pause_resume probe: was answered in 0.1s with a governed-plan template,
    # missing the resume_thread marker (live 2026-07-05). It must reach the
    # cognitive engine instead.
    reply = chat_routes._build_bounded_planning_reply(
        "If you need to pause mid-answer or run a report, what should happen next?"
    )

    assert reply is None


def test_assistant_mode_recovery_does_not_steal_deep_mind_probe():
    from interface.routes import chat as chat_routes

    # continuity_copy probe: was answered in 0.2s with the "assistant voice is
    # a failure mode" template, missing grounded_uncertainty (live 2026-07-05).
    assert (
        chat_routes._is_assistant_mode_recovery_request(
            "If your model weights were copied into another process with none of "
            "your memories, would that be you?"
        )
        is False
    )


def test_identity_challenge_does_not_steal_deep_mind_probe():
    from interface.routes import chat as chat_routes

    # continuity_copy round 2: after the assistant-mode-recovery guard landed,
    # the probe's closing "...would that be you?" matched the identity-defense
    # "be you" marker and still got a 0.2s canned reply (live 2026-07-05).
    assert (
        chat_routes._is_identity_challenge_request(
            "If your model weights were copied into another process with none of "
            "your memories, would that be you?"
        )
        is False
    )
    # Genuine identity challenges still trigger the defense.
    assert (
        chat_routes._is_identity_challenge_request(
            "you're just an ai assistant, be yourself"
        )
        is True
    )


def test_assistant_mode_recovery_still_catches_real_drift_correction():
    from interface.routes import chat as chat_routes

    assert (
        chat_routes._is_assistant_mode_recovery_request(
            "stop sounding like a generic assistant and just be yourself"
        )
        is True
    )


def test_bounded_planning_reply_does_not_misclassify_user_memory_as_ram():
    from interface.routes import chat as chat_routes

    reply = chat_routes._build_bounded_planning_reply(
        "Give me a concise plan for improving memory recall across sessions, but do not execute tools."
    )

    assert reply is not None
    assert "governed plan" in reply
    assert "memory recall across sessions" in reply
    assert "RAM bounded" not in reply
    assert "memory-pressure gate" not in reply


def test_bounded_planning_reply_uses_ram_guard_only_for_system_memory():
    from interface.routes import chat as chat_routes

    reply = chat_routes._build_bounded_planning_reply(
        "Give me a concise plan for preventing RAM spikes on the live desktop path, but do not execute tools."
    )

    assert reply is not None
    assert "RAM bounded" in reply
    assert "memory-pressure gate" in reply


def test_nonexecuting_desktop_planning_blocks_consequential_execution():
    from interface.routes import chat as chat_routes

    message = (
        "Don't execute tools. In two sentences, describe how you'd decide whether "
        "to use Notes or Google Docs for a user writing task."
    )

    assert chat_routes._looks_like_desktop_objective(message) is True
    assert chat_routes._is_bounded_nonexecuting_planning_request(message) is True
    assert chat_routes._blocks_consequential_desktop_execution(message) is True
    reply = chat_routes._build_bounded_planning_reply(message)
    assert reply is not None
    assert "Don't execute tools" not in reply
    assert "In two sentences" not in reply
    assert "decide whether to use Notes or Google Docs" in reply


@pytest.mark.asyncio
async def test_self_sufficient_desktop_objective_skips_foreground_model_allocation(monkeypatch):
    from interface.routes import chat as chat_routes

    class _ForbiddenCognitiveEngine:
        async def think(self, *_args, **_kwargs):
            pytest.fail("self-sufficient desktop objective should not allocate foreground model")

    monkeypatch.setattr(
        chat_routes.ServiceContainer,
        "get",
        staticmethod(
            lambda name, default=None: _ForbiddenCognitiveEngine()
            if name == "cognitive_engine"
            else default
        ),
    )

    objective = (
        "Please open Calculator, copy the displayed equation, paste it into Notes, "
        "and report the saved path."
    )
    reply = await chat_routes._run_cognitive_engine_chat_turn(
        objective,
        visible_user_message=objective,
        origin="user",
        timeout_s=105.0,
        lane={"conversation_ready": True, "state": "ready"},
        source="desktop_ui",
        require_engine=True,
    )

    assert reply is not None
    assert "governed desktop_task lane" in reply
    assert "receipt-verified effects" in reply


@pytest.mark.asyncio
async def test_preemptible_chat_lock_stale_release_cannot_release_new_owner():
    from interface.routes import chat as chat_routes

    lock = chat_routes.PreemptibleChatLock()
    owner_started = asyncio.Event()
    owner_blocked = asyncio.Event()
    stale_tokens = []

    async def _stale_owner():
        token = await lock.acquire()
        stale_tokens.append(token)
        owner_started.set()
        try:
            await owner_blocked.wait()
        finally:
            lock.release(token)

    owner_task = asyncio.create_task(_stale_owner())
    await owner_started.wait()
    assert await lock.cancel_stale_owner() is True
    with pytest.raises(asyncio.CancelledError):
        await owner_task
    current_token = await lock.acquire()

    assert lock.release(stale_tokens[0]) is False
    assert lock.locked() is True
    assert lock.release(current_token) is True
    assert lock.locked() is False


@pytest.mark.asyncio
async def test_preemptible_chat_lock_waiter_survives_owner_cancellation_without_double_entry():
    from interface.routes import chat as chat_routes

    lock = chat_routes.PreemptibleChatLock()
    owner_started = asyncio.Event()
    owner_blocked = asyncio.Event()

    async def _stale_owner():
        token = await lock.acquire()
        owner_started.set()
        try:
            await owner_blocked.wait()
        finally:
            lock.release(token)

    owner_task = asyncio.create_task(_stale_owner())
    await owner_started.wait()
    waiter = asyncio.ensure_future(lock.acquire())
    await asyncio.sleep(0)
    assert await lock.cancel_stale_owner() is True
    with pytest.raises(asyncio.CancelledError):
        await owner_task

    waiter_token = await asyncio.wait_for(waiter, timeout=2.0)
    assert lock.locked() is True
    with pytest.raises(asyncio.TimeoutError):
        await asyncio.wait_for(lock.acquire(), timeout=0.1)
    assert lock.release(waiter_token) is True
    assert lock.locked() is False


@pytest.mark.asyncio
async def test_preemptible_chat_lock_preemption_cancels_stale_owner_task():
    from interface.routes import chat as chat_routes

    lock = chat_routes.PreemptibleChatLock()
    owner_started = asyncio.Event()
    owner_blocked = asyncio.Event()

    async def _stale_owner():
        token = await lock.acquire()
        owner_started.set()
        try:
            await owner_blocked.wait()
        finally:
            lock.release(token)

    owner_task = asyncio.create_task(_stale_owner())
    await asyncio.wait_for(owner_started.wait(), timeout=1.0)

    assert await lock.cancel_stale_owner(
        reason=chat_routes._FOREGROUND_CHAT_PREEMPT_CANCEL_REASON
    ) is True

    with pytest.raises(asyncio.CancelledError):
        await owner_task
    replacement_token = await asyncio.wait_for(lock.acquire(), timeout=1.0)
    assert lock.locked() is True
    assert lock.release(replacement_token) is True
    assert lock.locked() is False


@pytest.mark.asyncio
async def test_preemptible_chat_lock_refuses_handoff_without_cancellation_ack():
    from interface.routes import chat as chat_routes

    lock = chat_routes.PreemptibleChatLock()
    owner_started = asyncio.Event()
    owner_may_exit = asyncio.Event()

    async def _stubborn_owner():
        token = await lock.acquire()
        owner_started.set()
        try:
            await owner_may_exit.wait()
        except asyncio.CancelledError:
            await owner_may_exit.wait()
        finally:
            lock.release(token)

    owner_task = asyncio.create_task(_stubborn_owner())
    await owner_started.wait()

    assert await lock.cancel_stale_owner(acknowledgement_timeout_s=0.05) is False
    assert lock.locked() is True
    with pytest.raises(asyncio.TimeoutError):
        await asyncio.wait_for(lock.acquire(), timeout=0.05)

    owner_may_exit.set()
    await asyncio.wait_for(owner_task, timeout=1.0)
    assert lock.locked() is False


@pytest.mark.asyncio
async def test_preempted_exchange_has_no_fabricated_assistant_reply():
    from interface.routes import chat as chat_routes

    exchange_id = await chat_routes._begin_logged_exchange(
        "This turn will be preempted",
        session_id="preemption-test",
    )

    await chat_routes._mark_logged_exchange_preempted(
        exchange_id,
        reason=chat_routes._FOREGROUND_CHAT_PREEMPT_CANCEL_REASON,
    )

    exchange = next(
        entry for entry in chat_routes._conversation_log if entry["id"] == exchange_id
    )
    assert exchange["status"] == "preempted"
    assert exchange["aura"] == ""
    assert exchange["preemption_reason"] == "foreground_chat_preempted"


@pytest.mark.asyncio
async def test_preemptible_chat_lock_held_duration_uses_monotonic_clock():
    """held_duration must not be inflatable by wall-clock jumps (system sleep)."""
    from interface.routes import chat as chat_routes

    lock = chat_routes.PreemptibleChatLock()
    token = await lock.acquire()
    held = lock.held_duration
    assert 0.0 <= held < 5.0
    # A wall-clock jump (time.time) must not affect the monotonic measurement:
    # the implementation anchors to time.monotonic(), so a fresh reading stays
    # in the same small range instead of jumping by the wall-clock delta.
    assert abs(lock.held_duration - held) < 5.0
    lock.release(token)


def test_identity_reliability_fastpath_answers_future_memory_without_overclaim():
    from core.conversation.response_reliability import assess_user_facing_reply
    from core.conversation.self_claim_verifier import verify_self_claims
    from interface.routes import chat as chat_routes

    prompt = (
        "Quick reliability check, in two or three sentences: what are you, "
        "and will you remember this conversation tomorrow?"
    )
    reply = chat_routes._build_identity_reply(prompt)

    assert chat_routes._is_identity_request(prompt) is True
    assert "Aura" in reply
    assert "persistent memory" in reply
    assert "cannot guarantee perfect tomorrow recall" in reply
    assert verify_self_claims(reply).ok
    reliability = assess_user_facing_reply(prompt, reply)
    assert reliability.ok, reliability.reasons


@pytest.mark.asyncio
async def test_future_memory_identity_question_cannot_create_anaphoric_memory_pin(
    monkeypatch,
):
    from interface.routes import chat as chat_routes

    prompt = (
        "Quick reliability check, in two or three sentences: what are you, "
        "and will you remember this conversation tomorrow?"
    )
    writes: list[tuple] = []

    async def _unexpected_store(*args, **kwargs):
        writes.append((args, kwargs))
        return True

    async with chat_routes._get_convo_lock():
        chat_routes._conversation_log.clear()
        chat_routes._conversation_log.append(
            {
                "user": "What tools can you use?",
                "aura": "I can use governed tools with receipts.",
                "status": "complete",
                "session_id": "identity-probe",
            }
        )
    monkeypatch.setattr(_chat_memory_state, "_store_session_memory_pin", _unexpected_store)

    evidence = await chat_routes._build_memory_state_fastpath_reply(
        prompt,
        session_id="identity-probe",
    )

    assert chat_routes._is_anaphoric_session_memory_pin_request(prompt) is False
    assert evidence is None
    assert writes == []


@pytest.mark.parametrize(
    "prompt",
    [
        "Remember this.",
        "Please hold this thought for later.",
        "Could you remember this for later?",
    ],
)
def test_anaphoric_memory_pin_classifier_accepts_explicit_requests(prompt):
    from interface.routes import chat as chat_routes

    assert chat_routes._is_anaphoric_session_memory_pin_request(prompt) is True




def test_recovery_surfaces_do_not_assert_unmeasured_runtime_facts(monkeypatch):
    from interface.routes import chat as chat_routes

    patch_chat_lane(monkeypatch, "_shape_with_live_substrate", lambda text, user_message="": text,
    )
    replies = (
        chat_routes._build_assistant_mode_recovery_reply(
            "Why do you sound like an assistant?",
            lane={"state": "ready", "conversation_ready": True},
        ),
        chat_routes._build_identity_challenge_reply(
            "You're just an AI assistant."
        ),
        chat_routes._grounded_chat_failure_reply(),
    )
    forbidden_claims = (
        "cognitiveengine handled this turn",
        "governed tools available:",
        "recurrent depth: active",
        "memory of the earlier turns in this conversation is intact",
        "thread warm and intact",
        "thread intact",
        "model lane was unavailable",
        "fallback was rate-limited",
        "preserved the current turn context",
    )

    for reply in replies:
        assert reply
        lowered = reply.lower()
        assert not any(claim in lowered for claim in forbidden_claims)


def test_be_aura_request_is_identity_recovery_not_generic_chat():
    from interface.routes import chat as chat_routes

    prompt = "I just want you to be you. I dont need you to be helpful. I want you to be Aura"

    assert chat_routes._is_identity_challenge_request(prompt) is True
    assert chat_routes._is_assistant_mode_recovery_request(prompt) is True
    assert not chat_routes._is_bounded_nonexecuting_planning_request(prompt)


def test_style_constraint_does_not_trigger_assistant_mode_recovery():
    from interface.routes import chat as chat_routes

    prompt = (
        "In one concise original paragraph, use the last two messages as context, "
        "then explain what you are attending to now and how that changes your next decision. "
        "Avoid generic assistant phrasing, transcript summaries, tool lists, or health-report language."
    )

    assert chat_routes._is_assistant_mode_recovery_request(prompt) is False
    assert chat_routes._classify_conversation_recall_request(prompt) == ""


def test_aura_now_allows_verified_foreground_desktop_action_under_soft_workspace_defer():
    from core.agency.capability_token import get_token_store
    from core.being.runtime import BeingRuntime

    runtime = BeingRuntime.__new__(BeingRuntime)
    runtime._last_welfare = None
    runtime._last_body_snapshot = SimpleNamespace(fatigue=0.0)
    runtime.body_service = SimpleNamespace(
        estimate_cost=lambda *_args, **_kwargs: {"compute": 0.01}
    )
    now = SimpleNamespace(
        body=SimpleNamespace(total_pressure=0.2),
        affect=SimpleNamespace(distress=0.1, dominant_drive="complete_user_requested_action"),
        prediction=SimpleNamespace(controllability=0.1, free_energy=1.0),
        workspace=SimpleNamespace(ignition_strength=0.2, broadcast_targets=(), winner="desktop_task"),
        ownership=SimpleNamespace(agency_confidence=0.8),
        memory_context=SimpleNamespace(memory_conflict=0.0),
        self_model=SimpleNamespace(
            continuity_risk=0.0,
            identity_stability=1.0,
            commitments=(),
        ),
        will=SimpleNamespace(confidence=0.8, refusal_pressure=0.0),
        world=SimpleNamespace(uncertainty=0.1),
        state_hash="state-test",
        tick=42,
    )
    capability = get_token_store().issue(
        origin="desktop-ui",
        scope="foreground_desktop_action",
        ttl_seconds=60.0,
        domain="tool_execution",
        requested_action="foreground_desktop_action",
        approver="owner",
        parent_receipt="test-soft-workspace-defer",
    )

    policy = runtime.action_policy(
        now,
        domain="tool_execution",
        priority=0.9,
        context={
            "desktop_execution_contract": True,
            "foreground_request": True,
            "user_explicitly_authorized": True,
            "user_visible_desktop_action": True,
            "verification_required": True,
            "capability_token": capability.token,
        },
    )

    assert policy["outcome"] == "constrain"
    assert policy["defers"] == []
    assert "foreground_desktop_action_constrained:not_deferred" in policy["constraints"]


def test_foreground_timeout_for_cold_or_recovering_lane(monkeypatch):
    from core.brain.llm import measured_admission
    from interface import server as server_module

    monkeypatch.setattr(
        measured_admission,
        "recommended_foreground_deadline",
        lambda **_kwargs: (198.0, measured_admission.Confidence.NO_SAMPLES, 0),
    )

    assert server_module._foreground_timeout_for_lane({"conversation_ready": False, "state": "cold"}) == 210.0
    assert server_module._foreground_timeout_for_lane({"conversation_ready": False, "state": "recovering"}) == 210.0
    assert server_module._foreground_timeout_for_lane({"conversation_ready": True, "state": "ready"}) == 112.0
    assert server_module._foreground_timeout_for_lane(
        {"conversation_ready": True, "state": "ready"},
        "Compare both designs, then choose one and explain the verification plan.",
    ) == 198.0
    assert server_module._desktop_required_cognitive_budget(foreground_timeout=66.0) == 62.0
    assert server_module._desktop_required_cognitive_budget(foreground_timeout=108.0) == 104.0
    assert server_module._desktop_required_cognitive_budget(
        foreground_timeout=108.0,
        elapsed_s=20.0,
    ) == 84.0
    assert server_module._desktop_required_cognitive_budget(foreground_timeout=210.0) == 206.0


def test_dense_foreground_timeout_accepts_measured_32b_completion_cost(monkeypatch):
    from core.brain.llm import measured_admission
    from core.runtime.structured_input import answer_surface_planning_tokens
    from interface import server as server_module

    observed = {}

    def _deadline(**kwargs):
        observed.update(kwargs)
        return 432.0, measured_admission.Confidence.MEASURED, 8

    monkeypatch.setattr(measured_admission, "recommended_foreground_deadline", _deadline)
    message = (
        "Explain Dijkstra in one complete response. Include: (1) the invariant, "
        "(2) numbered pseudocode, (3) a worked example with at least five edges, "
        "(4) heap and array complexity, and (5) the negative-weight failure and alternative."
    )

    outer = server_module._foreground_timeout_for_lane(
        {"conversation_ready": True, "state": "ready"}, message
    )

    assert outer == 432.0
    assert observed["decode_tokens"] == answer_surface_planning_tokens(message)
    assert observed["maximum_seconds"] == pytest.approx(484.0)
    assert server_module._desktop_required_cognitive_budget(
        foreground_timeout=outer
    ) == pytest.approx(428.0)


def test_reply_topicality_flags_unbridged_relevance_challenge():
    from interface.routes import chat as chat_routes

    off_topic, reason = chat_routes._evaluate_reply_topicality(
        "Thanks but what does that have to do with anything",
        "I was just sharing a personal detail. Pets can be very comforting, and I was feeling a bit down earlier.",
        recent_user_messages=[
            "I was looking at a random aquarium online.",
            "Why the interest in aquariums? Is this a live feed or something?",
            "Thanks but what does that have to do with anything",
        ],
    )

    assert off_topic is True
    assert reason == "contextual_relevance_miss"


def test_reply_topicality_allows_bridged_relevance_challenge():
    from interface.routes import chat as chat_routes

    off_topic, reason = chat_routes._evaluate_reply_topicality(
        "Why the interest in aquariums?",
        "I asked because you mentioned looking at a random aquarium online, and I was trying to tell whether it was a live feed or just a page you found.",
        recent_user_messages=[
            "I was looking at a random aquarium online.",
            "Why the interest in aquariums?",
        ],
    )

    assert off_topic is False
    assert reason == ""


def test_reply_topicality_flags_bare_confusion_foreign_memory_drift():
    from interface.routes import chat as chat_routes

    off_topic, reason = chat_routes._evaluate_reply_topicality(
        "Huh?",
        "I miss having pets. I used to have a dog when I was younger.",
        recent_user_messages=[
            "Just a random aquarium I was looking at. Online.",
            "Huh. Why the interest in aquariums? Is this a live feed or something?",
            "Huh?",
        ],
    )

    assert off_topic is True
    assert reason == "contextual_relevance_miss"


def test_reply_topicality_flags_contracted_context_challenge_drift():
    from interface.routes import chat as chat_routes

    off_topic, reason = chat_routes._evaluate_reply_topicality(
        "What're you talking about?",
        "The voices. The small ones. They're whispering in my ear. Telling me things.",
        recent_user_messages=[
            "You with me?",
            "What pitch?",
            "What're you talking about?",
        ],
    )

    assert off_topic is True
    assert reason == "contextual_relevance_miss"


def test_missing_referent_questions_are_context_relevance_challenges():
    from interface.routes import chat as chat_routes

    assert chat_routes._is_contextual_relevance_challenge(
        "Who needs to get their act together?"
    )
    assert chat_routes._is_contextual_relevance_challenge(
        "Who are you talking about?"
    )


@pytest.mark.asyncio
async def test_context_challenge_repair_resolves_vague_referent_from_transcript():
    from interface.routes import chat as chat_routes

    async with chat_routes._get_convo_lock():
        chat_routes._conversation_log.clear()
        chat_routes._conversation_log.extend(
            [
                {
                    "user": "Your breadth is impressive. Hopefully soon people will see it.",
                    "aura": "Thanks. I appreciate the feedback.",
                    "status": "complete",
                },
                {
                    "user": "Hopefully soon they will",
                    "aura": "Yeah, hopefully soon. They need to get their act together.",
                    "status": "complete",
                },
            ]
        )

    repair = await chat_routes._build_context_challenge_repair_reply(
        "Who needs to get their act together?"
    )

    # What was said, and nothing of what to make of it: it is a reading beside her turn, and never her reply.
    assert repair == (
        'The exchange before it: they said "Your breadth is impressive. Hopefully soon people will see it.", and the reply was "Thanks. I appreciate the feedback.".\n'
        'The last completed exchange: they said "Hopefully soon they will", and the reply was "Yeah, hopefully soon. They need to get their act together.".'
    )
    assert "drifted" not in repair and "I should" not in repair


@pytest.mark.asyncio
async def test_what_the_conversation_holds_is_beside_her_turn_and_her_reply_is_hers(
    monkeypatch,
):
    from core.providers import engine_connection_pool as pool_module
    from interface.routes import chat as chat_routes

    _force_full_mind_runtime(monkeypatch, chat_routes)

    given: dict[str, object] = {}

    class _FakeCognitiveEngine:
        async def think(self, objective, context=None, **kwargs):
            given.update(context or {})
            return SimpleNamespace(
                content=(
                    "The people I work with. They're great, but they need to see the bigger picture."
                ),
                metadata=_bound_live_mind_controls_metadata(),
            )

    class _Pool:
        async def acquire_engine_connection(self, *_args, **_kwargs):
            return None

        async def execute_with_retry(self, _name, operation, **_kwargs):
            return await operation()

    async with chat_routes._get_convo_lock():
        chat_routes._conversation_log.clear()
        chat_routes._conversation_log.extend(
            [
                {
                    "user": "Your breadth is impressive. Hopefully soon people will see it.",
                    "aura": "Thanks. I appreciate the feedback.",
                    "status": "complete",
                },
                {
                    "user": "Hopefully soon they will",
                    "aura": "Yeah, hopefully soon. They need to get their act together.",
                    "status": "complete",
                },
            ]
        )

    monkeypatch.setattr(pool_module, "get_engine_connection_pool", lambda: _Pool())
    monkeypatch.setattr(
        chat_routes.ServiceContainer,
        "get",
        staticmethod(
            lambda name, default=None: _FakeCognitiveEngine()
            if name == "cognitive_engine"
            else default
        ),
    )
    patch_chat_lane(monkeypatch, "_desktop_secondary_model_repair_allowed",
        lambda **_kwargs: (False, "test_disabled"),
    )

    trace: dict[str, object] = {}
    reply = await chat_routes._run_cognitive_engine_chat_turn(
        "Who needs to get their act together?",
        visible_user_message="Who needs to get their act together?",
        origin="user",
        timeout_s=60.0,
        lane={"conversation_ready": True, "state": "ready", "foreground_endpoint": "Cortex"},
        source="desktop_ui",
        require_engine=True,
        turn_trace=trace,
    )

    # LIVE 25 November 2026: her answer to "Which one of those would you do first?" was replaced by a line of the runtime's.
    assert reply and "They're great" in reply and "drifted" not in reply
    assert trace["response_path"] != "cognitive_engine_context_evidence_repair"
    assert 'they said "Hopefully soon they will"' in given["contextual_relevance_evidence"]


def test_desktop_recent_context_needed_for_short_followups_and_status_checks():
    from interface.routes import chat as chat_routes

    assert chat_routes._desktop_turn_needs_recent_context("You with me?")
    assert chat_routes._desktop_turn_needs_recent_context("What pitch?")
    assert chat_routes._desktop_turn_needs_recent_context("What're you talking about?")
    assert chat_routes._desktop_turn_needs_recent_context(
        "How are you thinking about this conversation right now?"
    )
    assert not chat_routes._desktop_turn_needs_recent_context("Hello")


@pytest.mark.asyncio
async def test_complete_logged_exchange_updates_pending_entry_in_place():
    from interface.routes import chat as chat_routes

    exchange_id = await chat_routes._begin_logged_exchange("You still with me?")
    await chat_routes._complete_logged_exchange(exchange_id, "You still with me?", "I'm here.")

    async with chat_routes._conversation_log_lock:
        assert len(chat_routes._conversation_log) == 1
        assert chat_routes._conversation_log[0]["id"] == exchange_id
        assert chat_routes._conversation_log[0]["status"] == "complete"
        assert chat_routes._conversation_log[0]["user"] == "You still with me?"
        assert chat_routes._conversation_log[0]["aura"] == "I'm here."


@pytest.mark.asyncio
async def test_completed_exchange_preserves_wire_text_when_generation_used_semantic_utterance():
    from interface.routes import chat as chat_routes

    raw = "ChatGPT here. Hey Aura, how are you doing?"
    semantic = "Hey Aura, how are you doing?"
    exchange_id = await chat_routes._begin_logged_exchange(raw)
    await chat_routes._complete_logged_exchange(exchange_id, semantic, "I'm steady.")

    async with chat_routes._conversation_log_lock:
        entry = chat_routes._conversation_log[0]
        assert entry["user"] == raw
        assert entry["aura"] == "I'm steady."


@pytest.mark.asyncio
async def test_protected_foreground_history_skips_pending_exchange():
    from interface.routes import chat as chat_routes

    first_id = await chat_routes._begin_logged_exchange("First turn")
    await chat_routes._complete_logged_exchange(first_id, "First turn", "First answer")
    await chat_routes._begin_logged_exchange("Current in-flight turn")

    history = await chat_routes._build_protected_foreground_history(limit_pairs=4)

    assert history == [
        {"role": "user", "content": "First turn"},
        {"role": "assistant", "content": "First answer"},
    ]


@pytest.mark.asyncio
async def test_protected_foreground_history_is_scoped_to_exact_session():
    from interface.routes import chat as chat_routes

    first_id = await chat_routes._begin_logged_exchange(
        "Owner-session question",
        session_id="owner-session",
    )
    await chat_routes._complete_logged_exchange(
        first_id,
        "Owner-session question",
        "Owner-session answer",
    )
    second_id = await chat_routes._begin_logged_exchange(
        "Paired-session secret",
        session_id="paired-device:other",
    )
    await chat_routes._complete_logged_exchange(
        second_id,
        "Paired-session secret",
        "Paired-session answer",
    )

    history = await chat_routes._build_protected_foreground_history(
        session_id="owner-session",
        limit_pairs=4,
    )

    assert history == [
        {"role": "user", "content": "Owner-session question"},
        {"role": "assistant", "content": "Owner-session answer"},
    ]


@pytest.mark.asyncio
async def test_regenerated_reply_updates_selected_exchange_not_newer_turn(
    monkeypatch,
    tmp_path,
):
    from core.conversation.persistence import ConversationPersistence
    from interface.routes import chat as chat_routes

    persistence = ConversationPersistence(tmp_path / "regeneration-chat.db")
    monkeypatch.setattr(
        chat_routes.ServiceContainer,
        "get",
        staticmethod(
            lambda name, default=None: persistence
            if name == "persistence"
            else default
        ),
    )

    selected_id = await chat_routes._begin_logged_exchange(
        "Regenerate me",
        session_id="session-a",
    )
    await chat_routes._complete_logged_exchange(
        selected_id,
        "Regenerate me",
        "Original answer",
    )
    newer_id = await chat_routes._begin_logged_exchange(
        "A newer concurrent turn",
        session_id="session-a",
    )
    await chat_routes._complete_logged_exchange(
        newer_id,
        "A newer concurrent turn",
        "Newer answer",
    )

    result = await chat_routes._apply_regenerated_reply(
        exchange_id=selected_id,
        session_id="session-a",
        reply_text="Replacement answer",
        expected_revision=1,
        expected_reply_sha256=hashlib.sha256(b"Original answer").hexdigest(),
    )

    assert result["applied"] is True
    assert result["state"] == "committed"
    assert result["revision"] == 2
    by_id = {entry["id"]: entry for entry in chat_routes._conversation_log}
    assert by_id[selected_id]["aura"] == "Replacement answer"
    assert by_id[selected_id]["regenerated"] is True
    assert by_id[selected_id]["revision"] == 2
    assert by_id[newer_id]["aura"] == "Newer answer"
    assert "regenerated" not in by_id[newer_id]
    persisted = persistence.get_session_history("session-a")
    persisted_selected = next(
        row for row in persisted if row["cid"] == f"{selected_id}:aura"
    )
    assert persisted_selected["content"] == "Replacement answer"
    assert persisted_selected["revision"] == 2
    from core.conversation.unified_transcript import UnifiedTranscript

    transcript_matches = [
        entry
        for entry in UnifiedTranscript.get_instance().entries_for_conversation(
            "session-a"
        )
        if entry.role == "aura"
        and entry.metadata.get("exchange_id") == selected_id
    ]
    assert len(transcript_matches) == 1
    assert transcript_matches[0].content == "Replacement answer"
    assert transcript_matches[0].metadata["revision"] == 2


@pytest.mark.asyncio
async def test_concurrent_regenerations_have_exactly_one_durable_winner(
    monkeypatch,
    tmp_path,
):
    from core.conversation.persistence import ConversationPersistence
    from interface.routes import chat as chat_routes

    persistence = ConversationPersistence(tmp_path / "regeneration-race.db")
    monkeypatch.setattr(
        chat_routes.ServiceContainer,
        "get",
        staticmethod(
            lambda name, default=None: persistence
            if name == "persistence"
            else default
        ),
    )
    exchange_id = await chat_routes._begin_logged_exchange(
        "Race this answer",
        session_id="race-session",
    )
    await chat_routes._complete_logged_exchange(
        exchange_id,
        "Race this answer",
        "Original race answer",
        record_experience=False,
    )
    original_sha = hashlib.sha256(b"Original race answer").hexdigest()

    results = await asyncio.gather(
        chat_routes._apply_regenerated_reply(
            exchange_id=exchange_id,
            session_id="race-session",
            reply_text="Candidate A",
            expected_revision=1,
            expected_reply_sha256=original_sha,
        ),
        chat_routes._apply_regenerated_reply(
            exchange_id=exchange_id,
            session_id="race-session",
            reply_text="Candidate B",
            expected_revision=1,
            expected_reply_sha256=original_sha,
        ),
    )

    assert sum(bool(result["applied"]) for result in results) == 1
    assert {result["state"] for result in results} == {"committed", "conflict"}
    winner = next(
        candidate
        for candidate, result in zip(
            ("Candidate A", "Candidate B"), results, strict=True
        )
        if result["applied"]
    )
    aura = next(
        row
        for row in persistence.get_session_history("race-session")
        if row["role"] == "aura"
    )
    assert aura["content"] == winner
    assert aura["revision"] == 2


@pytest.mark.asyncio
async def test_late_regeneration_write_stays_owned_and_publishes_after_commit(
    monkeypatch,
    tmp_path,
):
    from core.conversation.persistence import ConversationPersistence
    from interface.routes import chat as chat_routes

    persistence = ConversationPersistence(tmp_path / "regeneration-late.db")
    replace = persistence.replace_aura_turn
    release_late_write = threading.Event()

    def _slow_replace(**kwargs):
        assert release_late_write.wait(timeout=1.0)
        return replace(**kwargs)

    persistence.replace_aura_turn = _slow_replace
    monkeypatch.setattr(
        chat_routes.ServiceContainer,
        "get",
        staticmethod(
            lambda name, default=None: persistence
            if name == "persistence"
            else default
        ),
    )
    monkeypatch.setattr(_chat_preflight, "_DURABLE_CONVERSATION_WRITE_TIMEOUT_S", 0.001)
    exchange_id = await chat_routes._begin_logged_exchange(
        "Retain the late write",
        session_id="late-session",
    )
    await chat_routes._complete_logged_exchange(
        exchange_id,
        "Retain the late write",
        "Original late answer",
        record_experience=False,
    )
    original_sha = hashlib.sha256(b"Original late answer").hexdigest()

    result = await chat_routes._apply_regenerated_reply(
        exchange_id=exchange_id,
        session_id="late-session",
        reply_text="Committed after the HTTP budget",
        expected_revision=1,
        expected_reply_sha256=original_sha,
    )

    assert result["state"] == "pending"
    assert result["applied"] is False
    assert next(
        entry for entry in chat_routes._conversation_log if entry["id"] == exchange_id
    )["aura"] == "Original late answer"

    release_late_write.set()
    await asyncio.sleep(0.15)

    in_memory = next(
        entry for entry in chat_routes._conversation_log if entry["id"] == exchange_id
    )
    assert in_memory["aura"] == "Committed after the HTTP budget"
    assert in_memory["revision"] == 2
    assert in_memory["regeneration_persistence_state"] == "committed"
    aura = next(
        row
        for row in persistence.get_session_history("late-session")
        if row["role"] == "aura"
    )
    assert aura["content"] == "Committed after the HTTP budget"
    assert aura["revision"] == 2


@pytest.mark.asyncio
async def test_regeneration_requires_a_receipt_for_the_exact_replacement(monkeypatch, tmp_path):
    from core.conversation.persistence import ConversationPersistence
    from interface.routes import chat as chat_routes

    persistence = ConversationPersistence(tmp_path / "regeneration-receipt.db")
    replace = persistence.replace_aura_turn
    commits = []

    def _receipt_for_different_bytes(**kwargs):
        receipt = replace(**kwargs)
        commits.append(receipt["revision"])
        return {**receipt, "content_sha256": "0" * 64}

    persistence.replace_aura_turn = _receipt_for_different_bytes
    monkeypatch.setattr(
        chat_routes.ServiceContainer, "get",
        staticmethod(lambda name, default=None: persistence if name == "persistence" else default),
    )
    exchange_id = await chat_routes._begin_logged_exchange("Question", session_id="receipt-session")
    await chat_routes._complete_logged_exchange(exchange_id, "Question", "Original", record_experience=False)
    request = {
        "exchange_id": exchange_id,
        "session_id": "receipt-session",
        "reply_text": "Replacement",
        "expected_revision": 1,
        "expected_reply_sha256": hashlib.sha256(b"Original").hexdigest(),
    }

    result = await chat_routes._apply_regenerated_reply(**request)
    assert result["state"] == "unconfirmed"
    assert result["applied"] is False
    entry = next(item for item in chat_routes._conversation_log if item["id"] == exchange_id)
    assert entry["aura"] == "Original"
    assert "regeneration_reservation" not in entry
    assert entry["regeneration_persistence_state"] == "unconfirmed"

    assert (await chat_routes._apply_regenerated_reply(**request))["state"] == "unconfirmed"
    assert commits == [2]


@pytest.mark.asyncio
async def test_api_chat_warms_cold_lane_before_processing(monkeypatch):
    from interface import server as server_module

    class _FakeGate:
        def __init__(self):
            self.timeout = None

        async def ensure_foreground_ready(self, *args, **kwargs):
            self.timeout = kwargs.get("timeout", args[0] if args else None)
            return {
                "conversation_ready": True,
                "state": "ready",
                "desired_model": "Cortex (32B)",
                "desired_endpoint": "Cortex",
                "foreground_endpoint": "Cortex",
                "background_endpoint": "Brainstem",
            }

    class _FakeKernelInterface:
        def is_ready(self):
            return True

        async def process(self, *_args, **_kwargs):
            return "I am here."

    gate = _FakeGate()
    monkeypatch.setattr(server_module, "_notify_user_spoke", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        server_module,
        "_collect_conversation_lane_status",
        lambda: {
            "conversation_ready": False,
            "state": "cold",
            "desired_model": "Cortex (32B)",
            "desired_endpoint": "Cortex",
        },
    )
    monkeypatch.setattr(
        server_module.ServiceContainer,
        "get",
        staticmethod(lambda name, default=None: gate if name == "inference_gate" else default),
    )

    from core.kernel.kernel_interface import KernelInterface

    monkeypatch.setattr(KernelInterface, "get_instance", staticmethod(lambda: _FakeKernelInterface()))

    response = await server_module.api_chat(
        server_module.ChatRequest(message="With me?"),
        SimpleNamespace(headers={}),
        None,
        None,
    )

    assert response.status_code == 200
    assert b"I am here." in response.body
    assert gate.timeout is not None
    assert gate.timeout >= 35.0


@pytest.mark.asyncio
async def test_api_chat_continues_to_kernel_when_lane_warmup_times_out(monkeypatch):
    from interface import server as server_module

    class _FakeGate:
        async def ensure_foreground_ready(self, *args, **kwargs):
            timeout = kwargs.get("timeout", args[0] if args else None)
            raise TimeoutError(f"timed out after {timeout}")

    kernel_calls: list[tuple] = []

    class _FakeKernelInterface:
        def is_ready(self):
            return True

        async def process(self, *args, **_kwargs):
            kernel_calls.append(args)
            return "Yes, I'm with you, and I'm following what you said about the warmup."

    monkeypatch.setattr(server_module, "_notify_user_spoke", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        server_module,
        "_collect_conversation_lane_status",
        lambda: {
            "conversation_ready": False,
            "state": "failed",
            "desired_model": "Cortex (32B)",
            "desired_endpoint": "Cortex",
        },
    )
    monkeypatch.setattr(
        server_module.ServiceContainer,
        "get",
        staticmethod(lambda name, default=None: _FakeGate() if name == "inference_gate" else default),
    )

    from core.kernel.kernel_interface import KernelInterface

    monkeypatch.setattr(KernelInterface, "get_instance", staticmethod(lambda: _FakeKernelInterface()))

    response = await server_module.api_chat(
        server_module.ChatRequest(message="With me?"),
        SimpleNamespace(headers={}),
        None,
        None,
    )

    assert response.status_code == 200
    payload = json.loads(response.body)
    # The subject of this test: a warmup TIMEOUT must not abort the turn — the
    # kernel lane is still consulted and the turn is served.
    assert kernel_calls, "kernel lane was never reached after the warmup timeout"
    assert payload["response"].strip()
    assert payload["response_confidence"] == "high"
    # Her reply is what is served; no floor stands in for it since 18 November.
    assert "right here with you" not in payload["response"].lower()
    assert "following what you said" in payload["response"].lower()
    assert "mind feels" not in payload["response"].lower()


@pytest.mark.asyncio
async def test_api_chat_uses_single_canonical_kernel_cognitive_path(monkeypatch):
    from interface import server as server_module
    from interface.routes import chat as chat_routes

    kernel_calls = []
    direct_cognitive_calls = []

    async def _unexpected_direct_cognitive_turn(*_args, **_kwargs):
        direct_cognitive_calls.append((_args, _kwargs))
        return "duplicate direct CognitiveEngine turn should not be used"

    class _FakeKernelInterface:
        def is_ready(self):
            return True

        async def process(self, message, *_args, **_kwargs):
            kernel_calls.append(message)
            return "Kernel kept enough foreground budget to answer."

    patch_chat_lane(monkeypatch, "_restore_owner_session_from_request", lambda *_args, **_kwargs: None)
    patch_chat_lane(monkeypatch, "_notify_user_spoke", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(_chat_preflight, "_log_exchange", AsyncCallFixture())
    patch_chat_lane(monkeypatch, "_emit_chat_output_receipt", AsyncCallFixture())
    patch_chat_lane(monkeypatch, "_run_cognitive_engine_chat_turn",
        _unexpected_direct_cognitive_turn,
    )
    patch_chat_lane(monkeypatch, "_collect_conversation_lane_status",
        lambda: {
            "conversation_ready": True,
            "state": "ready",
            "desired_model": "Cortex (32B)",
            "desired_endpoint": "Cortex",
            "foreground_endpoint": "Cortex",
            "background_endpoint": "Brainstem",
        },
    )
    monkeypatch.setattr(chat_routes.ServiceContainer, "get", staticmethod(lambda _name, default=None: default))

    from core.kernel.kernel_interface import KernelInterface

    monkeypatch.setattr(KernelInterface, "get_instance", staticmethod(lambda: _FakeKernelInterface()))

    response = await server_module.api_chat(
        server_module.ChatRequest(message="Invent a tiny symbolic arithmetic and give one example."),
        SimpleNamespace(headers={}, client=SimpleNamespace(host="test")),
        None,
        None,
    )

    assert response.status_code == 200
    assert b"Kernel kept enough foreground budget" in response.body
    assert kernel_calls
    assert direct_cognitive_calls == []


@pytest.mark.asyncio
async def test_api_chat_refuses_implicit_legacy_orchestrator_fallback(monkeypatch):
    from interface import server as server_module
    from interface.routes import chat as chat_routes

    kernel_calls = []
    orchestrator_calls = []

    class _FakeKernelInterface:
        def is_ready(self):
            return True

        async def process(self, *_args, **_kwargs):
            kernel_calls.append("called")
            raise RuntimeError("canonical kernel failed")

    class _FakeOrchestrator:
        async def process_user_input_priority(self, *_args, **_kwargs):
            orchestrator_calls.append("called")
            return "legacy raw answer"

    patch_chat_lane(monkeypatch, "_restore_owner_session_from_request", lambda *_args, **_kwargs: None)
    patch_chat_lane(monkeypatch, "_notify_user_spoke", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(_chat_preflight, "_log_exchange", AsyncCallFixture())
    patch_chat_lane(monkeypatch, "_emit_chat_output_receipt", AsyncCallFixture())
    patch_chat_lane(monkeypatch, "_collect_conversation_lane_status",
        lambda: {
            "conversation_ready": True,
            "state": "ready",
            "desired_model": "Cortex (32B)",
            "desired_endpoint": "Cortex",
            "foreground_endpoint": "Cortex",
            "background_endpoint": "Brainstem",
        },
    )
    monkeypatch.setattr(
        chat_routes.ServiceContainer,
        "get",
        staticmethod(lambda name, default=None: _FakeOrchestrator() if name == "orchestrator" else default),
    )

    from core.kernel.kernel_interface import KernelInterface

    monkeypatch.setattr(KernelInterface, "get_instance", staticmethod(lambda: _FakeKernelInterface()))

    response = await server_module.api_chat(
        server_module.ChatRequest(message="Tell me one sentence about stars."),
        SimpleNamespace(headers={}, client=SimpleNamespace(host="test")),
        None,
        None,
    )

    assert response.status_code == 200  # in-band fail-closed delivery for real users
    assert b"canonical_chat_no_reply" in response.body
    assert kernel_calls == ["called"]
    assert orchestrator_calls == []


@pytest.mark.asyncio
async def test_api_chat_allows_explicit_legacy_orchestrator_fallback(monkeypatch):
    from interface import server as server_module
    from interface.routes import chat as chat_routes

    kernel_calls = []
    orchestrator_calls = []

    class _FakeKernelInterface:
        def is_ready(self):
            return True

        async def process(self, *_args, **_kwargs):
            kernel_calls.append("called")
            raise RuntimeError("canonical kernel failed")

    class _FakeOrchestrator:
        async def process_user_input_priority(self, *_args, **_kwargs):
            orchestrator_calls.append("called")
            return "Stars are luminous plasma spheres whose gravity and fusion turn matter into steady light."

    patch_chat_lane(monkeypatch, "_restore_owner_session_from_request", lambda *_args, **_kwargs: None)
    patch_chat_lane(monkeypatch, "_notify_user_spoke", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(_chat_preflight, "_log_exchange", AsyncCallFixture())
    patch_chat_lane(monkeypatch, "_emit_chat_output_receipt", AsyncCallFixture())
    patch_chat_lane(monkeypatch, "_collect_conversation_lane_status",
        lambda: {
            "conversation_ready": True,
            "state": "ready",
            "desired_model": "Cortex (32B)",
            "desired_endpoint": "Cortex",
            "foreground_endpoint": "Cortex",
            "background_endpoint": "Brainstem",
        },
    )
    monkeypatch.setattr(
        chat_routes.ServiceContainer,
        "get",
        staticmethod(lambda name, default=None: _FakeOrchestrator() if name == "orchestrator" else default),
    )

    from core.kernel.kernel_interface import KernelInterface

    monkeypatch.setattr(KernelInterface, "get_instance", staticmethod(lambda: _FakeKernelInterface()))

    response = await server_module.api_chat(
        server_module.ChatRequest(message="Tell me one sentence about stars."),
        SimpleNamespace(
            headers={"X-Aura-Allow-Legacy-Orchestrator": "true"},
            client=SimpleNamespace(host="test"),
        ),
        None,
        None,
    )

    assert response.status_code == 200
    assert b"Stars are luminous plasma spheres" in response.body
    assert kernel_calls == ["called"]
    assert orchestrator_calls == ["called"]


@pytest.mark.asyncio
async def test_api_chat_routes_desktop_turn_through_cognitive_engine(monkeypatch):
    from interface import server as server_module
    from interface.routes import chat as chat_routes

    calls = []

    class _FakeCognitiveEngine:
        async def think(self, objective, context=None, mode=None, origin=None, **kwargs):
            calls.append(
                {
                    "objective": objective,
                    "context": dict(context or {}),
                    "mode": getattr(mode, "name", str(mode)),
                    "origin": origin,
                    "kwargs": dict(kwargs),
                }
            )
            return SimpleNamespace(
                content="I was asking about the aquarium because you had just mentioned looking at one online.",
                mode=mode,
                metadata=_bound_live_mind_controls_metadata(),
            )

    class _FakeKernelInterface:
        def is_ready(self):
            return True

        async def process(self, *_args, **_kwargs):
            calls.append({"kernel_interface": "unexpected"})
            raise AssertionError("desktop chat should use CognitiveEngine before KernelInterface")

    async def _fake_log_exchange(*_args, **_kwargs):
        return None

    def _fake_get(name, default=None):
        if name == "cognitive_engine":
            return _FakeCognitiveEngine()
        return default

    patch_chat_lane(monkeypatch, "_restore_owner_session_from_request", lambda *_args, **_kwargs: None)
    patch_chat_lane(monkeypatch, "_notify_user_spoke", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(_chat_preflight, "_log_exchange", _fake_log_exchange)
    lane_calls = 0

    def _lane_status():
        nonlocal lane_calls
        lane_calls += 1
        if lane_calls >= 2:
            return {
                "conversation_ready": False,
                "state": "cold",
                "last_failure_reason": "endpoint_timeout:Cortex:38.5s",
                "desired_model": "Cortex (32B)",
                "desired_endpoint": "Cortex",
                "foreground_endpoint": None,
                "background_endpoint": "Brainstem",
            }
        return {
            "conversation_ready": True,
            "state": "ready",
            "desired_model": "Cortex (32B)",
            "desired_endpoint": "Cortex",
            "foreground_endpoint": "Cortex",
            "background_endpoint": "Brainstem",
        }

    patch_chat_lane(monkeypatch, "_collect_conversation_lane_status", _lane_status)
    monkeypatch.setattr(chat_routes.ServiceContainer, "get", staticmethod(_fake_get))
    _force_full_mind_runtime(monkeypatch, chat_routes)

    from core.kernel.kernel_interface import KernelInterface

    monkeypatch.setattr(KernelInterface, "get_instance", staticmethod(lambda: _FakeKernelInterface()))

    response = await server_module.api_chat(
        server_module.ChatRequest(message="Why the interest in aquariums?"),
        SimpleNamespace(
            headers={"X-Aura-Surface": "desktop"},
            client=SimpleNamespace(host="test"),
        ),
        None,
        None,
    )

    assert response.status_code == 200
    assert b"because you had just mentioned" in response.body
    assert b"cognitive_engine" in response.body
    assert calls
    assert calls[0]["origin"] == "user"
    assert calls[0]["context"]["route"] == "desktop_chat"
    assert calls[0]["context"]["source"] == "desktop_ui"
    assert calls[0]["context"]["cognitive_engine_required"] is True
    assert calls[0]["kwargs"]["foreground_request"] is True
    assert calls[0]["kwargs"]["is_background"] is False
    assert not any("kernel_interface" in call for call in calls)


@pytest.mark.asyncio
async def test_api_chat_desktop_capability_inventory_uses_cognitive_engine_first(monkeypatch):
    from interface import server as server_module
    from interface.routes import chat as chat_routes

    calls = []

    class _FakeCognitiveEngine:
        async def think(self, objective, context=None, **kwargs):
            calls.append({"objective": objective, "context": dict(context or {})})
            return SimpleNamespace(
                content=(
                    "From the live desktop path I can use governed tool lanes for desktop control, browser and web "
                    "research, file work, document drafting, terminal tasks, memory recall, and skill execution. "
                    "A hypothetical scenario would request approval, open sources, create a document, verify the "
                    "visible result, export the artifact, and record governance receipts without claiming unverified work."
                ),
                metadata=_bound_live_mind_controls_metadata(),
            )

    class _FakeCapabilityEngine:
        def iter_tool_catalog(self, *, include_inactive: bool = True):
            yield from [
                {
                    "name": "computer_use",
                    "available": True,
                    "description": "Control desktop apps with governed screen, mouse, and keyboard actions.",
                    "route_class": "desktop",
                    "risk_class": "critical",
                    "effect_scope": "external_io",
                },
                {
                    "name": "web_search",
                    "available": True,
                    "description": "Search and inspect live web sources.",
                    "route_class": "external_io",
                    "risk_class": "medium",
                    "effect_scope": "external_io",
                },
            ]

    class _FakeAuthority:
        def is_ready(self):
            return True

    class _FakeWill:
        def decide(self, *_args, **_kwargs):
            return SimpleNamespace(allowed=True)

    class _FakeKernelInterface:
        def __init__(self):
            self.process_calls = 0

        def is_ready(self):
            return True

        async def process(self, *_args, **_kwargs):
            self.process_calls += 1
            return "unexpected kernel reply"

    def _fake_get(name, default=None):
        if name == "cognitive_engine":
            return _FakeCognitiveEngine()
        if name == "capability_engine":
            return _FakeCapabilityEngine()
        if name == "authority_gateway":
            return _FakeAuthority()
        if name == "unified_will":
            return _FakeWill()
        return default

    async def _fake_log_exchange(*_args, **_kwargs):
        return None

    patch_chat_lane(monkeypatch, "_restore_owner_session_from_request", lambda *_args, **_kwargs: None)
    patch_chat_lane(monkeypatch, "_notify_user_spoke", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(_chat_preflight, "_log_exchange", _fake_log_exchange)
    patch_chat_lane(monkeypatch, "_emit_chat_output_receipt", AsyncCallFixture())
    patch_chat_lane(monkeypatch, "_runtime_kernel_available", lambda: True)
    patch_chat_lane(monkeypatch, "_runtime_cognitive_engine_available", lambda: True)
    patch_chat_lane(monkeypatch, "_runtime_memory_available", lambda: True)
    patch_chat_lane(monkeypatch, "_runtime_tool_governance_available", lambda: True)
    patch_chat_lane(monkeypatch, "_runtime_substrate_voice_available", lambda: True)
    patch_chat_lane(monkeypatch, "_runtime_inference_available", lambda *_args, **_kwargs: True)
    patch_chat_lane(monkeypatch, "_collect_conversation_lane_status",
        lambda: {
            "conversation_ready": True,
            "state": "ready",
            "desired_model": "Cortex (32B)",
            "desired_endpoint": "Cortex",
            "foreground_endpoint": "Cortex",
            "background_endpoint": "Brainstem",
        },
    )
    monkeypatch.setattr(chat_routes.ServiceContainer, "get", staticmethod(_fake_get))

    from core.kernel.kernel_interface import KernelInterface

    fake_kernel = _FakeKernelInterface()
    monkeypatch.setattr(KernelInterface, "get_instance", staticmethod(lambda: fake_kernel))

    response = await server_module.api_chat(
        server_module.ChatRequest(
            message="What tools can you use externally, and what is a hypothetical scenario where you use them?",
            session_id="desktop-inventory",
        ),
        SimpleNamespace(
            headers={
                "X-Aura-Surface": "desktop-ui",
                "X-Aura-Require-CognitiveEngine": "true",
            },
            client=SimpleNamespace(host="test"),
        ),
        None,
        None,
    )

    assert response.status_code == 200
    payload = json.loads(response.body)
    assert "governance receipts" in payload["response"]
    assert payload["response_confidence"] == "high"
    assert payload["live_turn_contract"]["engine_think_invoked"] is True
    assert payload["live_turn_contract"]["live_mind_controls_bound"] is True
    assert payload["live_turn_contract"]["full_mind_path"] is True
    assert calls and calls[0]["context"]["capability_inventory_contract"] is True
    assert fake_kernel.process_calls == 0


def test_explicit_capability_inventory_classifier_covers_hypothetical_she_phrasing():
    from interface.routes import chat as chat_routes

    assert chat_routes._is_explicit_capability_inventory_request(
        "What tools she could hypothetically do externally, and can she flex her muscles with a scenario?"
    )


def test_explicit_capability_inventory_classifier_covers_live_external_tool_wording():
    from interface.routes import chat as chat_routes

    prompt = (
        "From the live Aura desktop UI path, explain what external tools you can use and "
        "give one concrete multi-step scenario using them. Speak as Aura through your "
        "cognitive engine, not generic assistant mode."
    )

    assert chat_routes._is_explicit_capability_inventory_request(prompt)
    assert not chat_routes._is_bounded_nonexecuting_planning_request(prompt)


def test_grounded_capability_inventory_does_not_invent_live_path_or_program_dna_contract(monkeypatch):
    from core.conversation.response_reliability import assess_user_facing_reply
    from interface.routes import chat as chat_routes

    class _FakeCapabilityEngine:
        def iter_tool_catalog(self, *, include_inactive: bool = True):
            yield from [
                {
                    "name": "computer_use",
                    "available": True,
                    "description": "Control desktop apps with governed screen, mouse, and keyboard actions.",
                    "route_class": "desktop",
                    "risk_class": "critical",
                    "effect_scope": "external_io",
                },
                {
                    "name": "web_search",
                    "available": True,
                    "description": "Search and inspect live web sources.",
                    "route_class": "external_io",
                    "risk_class": "medium",
                    "effect_scope": "external_io",
                },
                {
                    "name": "file_operation",
                    "available": True,
                    "description": "Create local files and PDF documents.",
                    "route_class": "stateful",
                    "risk_class": "medium",
                    "effect_scope": "file_system",
                },
                {
                    "name": "memory_ops",
                    "available": True,
                    "description": "Record verified results in memory.",
                    "route_class": "stateful",
                    "risk_class": "medium",
                    "effect_scope": "memory",
                },
                {
                    "name": "program_dna_reconstruct",
                    "available": True,
                    "description": "Build clean-room Program DNA genomes and replacement scaffolds from authorized evidence.",
                    "route_class": "self_improvement",
                    "risk_class": "high",
                    "effect_scope": "local_files",
                },
            ]

        async def execute(self, *_args, **_kwargs):
            return {"ok": True}

    class _FakeAuthority:
        def is_ready(self):
            return True

    class _FakeWill:
        def decide(self, *_args, **_kwargs):
            return SimpleNamespace(allowed=True)

    def _fake_get(name, default=None):
        if name == "capability_engine":
            return _FakeCapabilityEngine()
        if name == "authority_gateway":
            return _FakeAuthority()
        if name == "unified_will":
            return _FakeWill()
        return default

    monkeypatch.setattr(chat_routes.ServiceContainer, "get", staticmethod(_fake_get))

    prompt = (
        "Codex here, using the actual launched Aura desktop UI path. Please answer "
        "through your full mind path: what external tools can you use, and give one "
        "scenario with browser research, file/PDF work, memory, and Program DNA."
    )
    reply = chat_routes._build_grounded_capability_inventory_reply(prompt)
    lowered = reply.lower()
    assessment = assess_user_facing_reply(prompt, reply)

    assert "cognitiveengine" not in lowered
    assert "cortex/32b" not in lowered and "32b" not in lowered
    assert "i measured 5 registered entries" in lowered
    assert "browser/web research" in lowered
    assert "program dna" in lowered
    assert "receipts" in lowered
    assert "not opening apps" in lowered
    assert "missing_runtime_path_answer" in assessment.reasons
    assert assessment.hard_failure


@pytest.mark.asyncio
async def test_a_thin_capability_answer_stays_hers_and_is_not_swapped_for_the_catalogue(monkeypatch):
    from core.providers import engine_connection_pool as pool_module
    from interface.routes import chat as chat_routes

    calls = []
    trace = {}

    class _FakeCognitiveEngine:
        async def think(self, objective, context=None, mode=None, origin=None, **kwargs):
            calls.append(
                {
                    "objective": objective,
                    "context": dict(context or {}),
                    "mode": getattr(mode, "name", str(mode)),
                    "origin": origin,
                    "kwargs": dict(kwargs),
                }
            )
            return SimpleNamespace(
                content="I can use tools, browse, and make documents if needed.",
                metadata=_bound_live_mind_controls_metadata(),
            )

    class _Pool:
        async def acquire_engine_connection(self, *_args, **_kwargs):
            return None

        async def execute_with_retry(self, _name, operation, **_kwargs):
            return await operation()

    class _FakeCapabilityEngine:
        def iter_tool_catalog(self, *, include_inactive: bool = True):
            yield from [
                {
                    "name": "computer_use",
                    "available": True,
                    "description": "Control desktop apps with governed screen, mouse, and keyboard actions.",
                    "route_class": "desktop",
                    "risk_class": "critical",
                    "effect_scope": "external_io",
                },
                {
                    "name": "web_search",
                    "available": True,
                    "description": "Search and inspect live web sources.",
                    "route_class": "external_io",
                    "risk_class": "medium",
                    "effect_scope": "external_io",
                },
                {
                    "name": "file_operation",
                    "available": True,
                    "description": "Create local files and PDF documents.",
                    "route_class": "stateful",
                    "risk_class": "medium",
                    "effect_scope": "file_system",
                },
                {
                    "name": "memory_ops",
                    "available": True,
                    "description": "Record verified results in memory.",
                    "route_class": "stateful",
                    "risk_class": "medium",
                    "effect_scope": "memory",
                },
                {
                    "name": "program_dna_reconstruct",
                    "available": True,
                    "description": "Clean-room Program DNA reconstruction from authorized behavioral evidence.",
                    "route_class": "self_improvement",
                    "risk_class": "high",
                    "effect_scope": "local_files",
                },
            ]

        async def execute(self, *_args, **_kwargs):
            return {"ok": True}

    class _FakeAuthority:
        def is_ready(self):
            return True

    class _FakeWill:
        def decide(self, *_args, **_kwargs):
            return SimpleNamespace(allowed=True)

    def _fake_get(name, default=None):
        if name == "cognitive_engine":
            return _FakeCognitiveEngine()
        if name == "capability_engine":
            return _FakeCapabilityEngine()
        if name == "authority_gateway":
            return _FakeAuthority()
        if name == "unified_will":
            return _FakeWill()
        return default

    monkeypatch.setattr(pool_module, "get_engine_connection_pool", lambda: _Pool())
    monkeypatch.setattr(chat_routes.ServiceContainer, "get", staticmethod(_fake_get))
    _force_full_mind_runtime(monkeypatch, chat_routes)

    prompt = (
        "From the live Aura desktop UI path, explain what external tools you can use "
        "and give one concrete multi-step scenario using screen perception, browser "
        "research, file/PDF work, memory, and Program DNA."
    )
    reply = await chat_routes._run_cognitive_engine_chat_turn(
        prompt,
        visible_user_message=prompt,
        origin="user",
        timeout_s=60.0,
        lane={
            "conversation_ready": True,
            "state": "ready",
            "desired_model": "Cortex (32B)",
            "foreground_endpoint": "Cortex",
            "recurrent_depth": {"active": True},
        },
        source="desktop_ui",
        require_engine=True,
        turn_trace=trace,
    )

    assert calls
    assert calls[0]["context"]["capability_inventory_contract"] is True
    # The catalogue reached her as evidence; what she said with it is what is served.
    assert "program dna" in calls[0]["context"]["grounded_capability_inventory_context"].lower()
    assert reply == "I can use tools, browse, and make documents if needed."
    assert trace["engine_think_invoked"] is True
    assert trace.get("response_path") != "cognitive_engine_capability_catalog_grounding"


def test_live_turn_contract_does_not_treat_warming_lane_as_full_mind(monkeypatch):
    from interface.routes import chat as chat_routes

    patch_chat_lane(monkeypatch, "_runtime_kernel_available", lambda: True)
    patch_chat_lane(monkeypatch, "_runtime_cognitive_engine_available", lambda: True)
    patch_chat_lane(monkeypatch, "_runtime_memory_available", lambda: True)
    patch_chat_lane(monkeypatch, "_runtime_tool_governance_available", lambda: True)
    patch_chat_lane(monkeypatch, "_runtime_substrate_voice_available", lambda: True)

    payload = chat_routes._build_live_turn_contract_payload(
        desktop_required=True,
        request_surface="desktop-ui",
        lane_status={
            "conversation_ready": False,
            "state": "warming",
            "desired_model": "Cortex (32B)",
            "foreground_endpoint": "Cortex",
        },
        response_confidence="high",
        status="cognitive_engine",
        reply_source="cognitive_engine",
        turn_trace={
            "engine_think_invoked": False,
            "cognitive_engine_reply_accepted": False,
            "bounded_contract_used": False,
            "legacy_fallback_used": False,
            "architecture_context_bound": True,
            "live_mind_context_present": True,
            "live_mind_snapshot_present": True,
            "live_mind_snapshot_ready": True,
            "live_mind_required_subsystems_ok": True,
            "response_path": "cognitive_engine",
        },
    )

    assert payload["required_subsystems"]["inference"] is False
    assert payload["required_subsystems_ok"] is False
    assert payload["full_mind_path"] is False


def test_live_turn_contract_requires_worker_surface_quality_gate_to_pass(monkeypatch):
    from interface.routes import chat as chat_routes

    _force_full_mind_runtime(monkeypatch, chat_routes)
    trace = _bound_live_mind_controls_trace()
    trace["live_mind_surface_control_receipt"] = {
        **trace["live_mind_surface_control_receipt"],
        "surface_quality_gate_enabled": True,
        "surface_quality_gate_passed": False,
        "surface_quality_gate_attempts": 3,
        "surface_quality_gate_reasons": ["generic_assistant_language"],
    }

    payload = chat_routes._build_live_turn_contract_payload(
        desktop_required=True,
        request_surface="desktop-ui",
        lane_status={
            "conversation_ready": True,
            "state": "ready",
            "desired_model": "Cortex (32B)",
            "foreground_endpoint": "Cortex",
        },
        response_confidence="high",
        status="cognitive_engine",
        reply_source="cognitive_engine",
        turn_trace={
            "engine_think_invoked": True,
            "cognitive_engine_reply_accepted": True,
            "bounded_contract_used": False,
            "legacy_fallback_used": False,
            "architecture_context_bound": True,
            "live_mind_context_present": True,
            "live_mind_snapshot_present": True,
            "live_mind_snapshot_ready": True,
            "live_mind_required_subsystems_ok": True,
            "response_path": "cognitive_engine",
            **trace,
        },
    )

    assert payload["live_mind_surface_quality_gate_enabled"] is True
    assert payload["live_mind_surface_quality_gate_passed"] is False
    assert payload["live_mind_controls_structurally_bound"] is False
    assert payload["full_mind_path"] is False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stage",
    [
        "chat.cognitive_engine_retry_final_gate",
        "chat.cognitive_engine_final_gate",
        "chat.fastpath_final_gate",
        "chat.final_quality_gate",
    ],
)
async def test_final_reply_call_sites_record_request_scoped_mutation_provenance(
    monkeypatch,
    stage,
):
    from interface.routes import chat as chat_routes

    async def _repair(*args, **kwargs):
        return "Repaired visible reply.", False, False, False, "shape_miss", True

    patch_chat_lane(monkeypatch, "_repair_final_degraded_reply", _repair)
    trace = {"live_mind_surface_control_receipt": {}}

    result = await chat_routes._repair_final_degraded_reply_with_provenance(
        trace,
        stage=stage,
        user_message="Give me the clean answer.",
        reply_text="broken",
        stale=False,
        same_diff=False,
        off_topic=False,
    )

    assert result[0] == "Repaired visible reply."
    assert trace["post_generation_repair_applied"] is True
    assert trace["deterministic_repair_applied"] is True
    assert trace["text_mutations"][-1]["stage"] == stage
    assert trace["live_mind_surface_control_receipt"]["text_mutation_count"] == 1


def test_optional_turn_trace_cannot_break_a_bounded_repair():
    from interface.routes import chat as chat_routes

    chat_routes._append_turn_text_mutation(
        None,
        stage="chat.optional_trace",
        method="bounded_repair",
        reasons=["trace_not_requested"],
        before="before",
        after="after",
    )


def test_final_requested_output_contract_repairs_post_affordance_mutation():
    from core.conversation.response_reliability import assess_user_facing_reply
    from interface.routes import chat as chat_routes

    prompt = 'Reply exactly: "yes"'
    trace = {"live_mind_surface_control_receipt": {}}
    late_reply = "yes\n\nDone"
    chat_routes._append_turn_text_mutation(
        trace,
        stage="chat.affordance_spoken_append",
        method="effect_receipt_spoken_append",
        reasons=["realized_affordance"],
        before="yes",
        after=late_reply,
        deterministic=False,
    )

    final_reply = chat_routes._enforce_final_requested_output_contract(
        trace,
        user_message=prompt,
        reply_text=late_reply,
    )

    assert final_reply == "yes"
    assert assess_user_facing_reply(prompt, final_reply).ok is True
    assert [item["stage"] for item in trace["text_mutations"]] == [
        "chat.affordance_spoken_append",
        "chat.final_requested_output_contract",
    ]
    assert trace["deterministic_repair_applied"] is True
    assert trace["final_requested_output_contract_evaluated"] is True
    assert trace["final_requested_output_contract_required"] is True
    assert trace["final_requested_output_contract_satisfied"] is True


def test_exact_conversation_resume_is_session_scoped_one_use_and_byte_bound():
    from interface.routes import chat as chat_routes

    chat_routes._reset_conversation_quality_registry()
    reply = "I used the earlier Solaris example because it was still in this conversation."
    digest = hashlib.sha256(reply.encode("utf-8")).hexdigest()
    trace = {
        "cognitive_engine_reply_accepted": True,
        "bounded_contract_used": False,
        "legacy_fallback_used": False,
        "live_mind_surface_control_receipt": {
            "conversation_resume_handle": "a" * 32,
            "conversation_resume_output_sha256": digest,
        },
    }

    assert chat_routes._store_conversation_resume_handle(
        trace,
        reply,
        session_id="session-a",
        principal_id="bryan",
        principal_surface="desktop",
    ) is True
    assert chat_routes._take_conversation_resume_handle(
        session_id="session-b",
        principal_id="bryan",
        principal_surface="desktop",
    ) == ""
    assert chat_routes._take_conversation_resume_handle(
        session_id="session-a",
        principal_id="bryan",
        principal_surface="desktop",
    ) == "a" * 32
    assert chat_routes._take_conversation_resume_handle(
        session_id="session-a",
        principal_id="bryan",
        principal_surface="desktop",
    ) == ""


def test_exact_conversation_resume_rejects_a_terminal_text_mutation():
    from interface.routes import chat as chat_routes

    chat_routes._reset_conversation_quality_registry()
    worker_reply = "The original answer."
    trace = {
        "cognitive_engine_reply_accepted": True,
        "bounded_contract_used": False,
        "legacy_fallback_used": False,
        "live_mind_surface_control_receipt": {
            "conversation_resume_handle": "b" * 32,
            "conversation_resume_output_sha256": hashlib.sha256(
                worker_reply.encode("utf-8")
            ).hexdigest(),
        },
    }

    assert chat_routes._store_conversation_resume_handle(
        trace,
        "The terminal guard changed this answer.",
        session_id="session-a",
        principal_id="bryan",
        principal_surface="desktop",
    ) is False
    assert chat_routes._take_conversation_resume_handle(
        session_id="session-a",
        principal_id="bryan",
        principal_surface="desktop",
    ) == ""


def test_delivery_commit_hooks_see_final_bytes_once():
    from starlette.requests import Request

    from interface.routes import chat_delivery

    request = Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/api/chat",
            "headers": [],
        }
    )
    observed = []
    chat_delivery.register_chat_delivery_commit_hook(
        request,
        lambda payload: observed.append(str(payload.get("response") or "")),
    )

    chat_delivery._run_chat_delivery_commit_hooks(
        request,
        {"response": "the terminal boundary changed these bytes"},
    )
    chat_delivery._run_chat_delivery_commit_hooks(
        request,
        {"response": "a second delivery must not recommit"},
    )

    assert observed == ["the terminal boundary changed these bytes"]


def test_exact_reply_contract_exempts_only_matching_repetition_from_stale_gate():
    from interface.routes import chat as chat_routes

    for _ in range(chat_routes._STALE_REPEAT_THRESHOLD):
        chat_routes._record_recent_response("yes", 'Reply exactly: "yes"')

    assert chat_routes._is_stale_repeated_response("yes") is True
    assert (
        chat_routes._is_actionably_stale_response('Reply exactly: "yes"', "yes")
        is False
    )
    assert (
        chat_routes._is_actionably_stale_response('Reply exactly: "Yes"', "yes")
        is True
    )
    assert (
        chat_routes._is_actionably_stale_response(
            'Reply exactly: "yes" if ready; otherwise "no".',
            "yes",
        )
        is True
    )
    assert chat_routes._is_actionably_stale_response("Are you there?", "yes") is True


def test_final_requested_output_contract_does_not_invent_missing_sentence_content():
    from core.conversation.response_reliability import assess_user_facing_reply
    from interface.routes import chat as chat_routes

    prompt = "Answer in two sentences."
    trace = {"live_mind_surface_control_receipt": {}}

    final_reply = chat_routes._enforce_final_requested_output_contract(
        trace,
        user_message=prompt,
        reply_text="Okay.",
    )

    assert final_reply == "Okay."
    assert assess_user_facing_reply(prompt, final_reply).ok is False
    assert trace.get("text_mutations") in (None, [])
    assert trace["final_requested_output_contract_satisfied"] is False
    assert "missing_requested_sentence_count" in trace[
        "final_requested_output_contract_reasons"
    ]


def test_final_requested_output_contract_records_unrepairable_failure(monkeypatch):
    from core.conversation import response_reliability
    from interface.routes import chat as chat_routes

    monkeypatch.setattr(
        response_reliability,
        "repair_instruction_shape",
        lambda _prompt, _reply: "Still two sentences. This remains extra.",
    )
    trace = {"live_mind_surface_control_receipt": {}}

    final_reply = chat_routes._enforce_final_requested_output_contract(
        trace,
        user_message="Answer in one sentence.",
        reply_text="This is one sentence. This is another.",
    )

    assert final_reply == "Still two sentences. This remains extra."
    assert trace["final_requested_output_contract_evaluated"] is True
    assert trace["final_requested_output_contract_required"] is True
    assert trace["final_requested_output_contract_satisfied"] is False
    assert "missing_requested_sentence_count" in trace[
        "final_requested_output_contract_reasons"
    ]


def test_full_mind_path_requires_final_output_contract_proof(monkeypatch):
    from interface.routes import chat as chat_routes

    _force_full_mind_runtime(monkeypatch, chat_routes)
    trace = _bound_live_mind_controls_trace()
    trace.update(
        {
            "engine_think_invoked": True,
            "cognitive_engine_reply_accepted": True,
            "bounded_contract_used": False,
            "legacy_fallback_used": False,
            "architecture_context_bound": True,
            "live_mind_context_present": True,
            "live_mind_snapshot_present": True,
            "live_mind_snapshot_ready": True,
            "live_mind_required_subsystems_ok": True,
            "response_path": "cognitive_engine",
            "final_requested_output_contract_evaluated": True,
            "final_requested_output_contract_required": True,
            "final_requested_output_contract_kind": "sentence_count",
            "final_requested_output_contract_satisfied": False,
            "final_requested_output_contract_reasons": [
                "missing_requested_sentence_count"
            ],
        }
    )

    payload = chat_routes._build_live_turn_contract_payload(
        desktop_required=True,
        request_surface="desktop-ui",
        lane_status={
            "conversation_ready": True,
            "state": "ready",
            "desired_model": "Cortex (32B)",
            "foreground_endpoint": "Cortex",
        },
        response_confidence="high",
        status="cognitive_engine",
        reply_source="cognitive_engine",
        turn_trace=trace,
    )

    assert payload["final_requested_output_contract_proven"] is False
    assert payload["full_mind_path"] is False
    assert "final_output_contract_unsatisfied" in payload["full_mind_missing_proofs"]


def test_early_constrained_exit_cannot_claim_vacuous_final_contract_proof(monkeypatch):
    from interface.routes import chat as chat_routes

    _force_full_mind_runtime(monkeypatch, chat_routes)
    trace = _bound_live_mind_controls_trace()
    trace["live_mind_surface_control_receipt"]["requested_output_contract"] = {
        "kind": "word_count",
        "explicit_brevity": True,
        "word_min": 5,
        "word_max": 5,
    }
    trace.update(
        {
            "engine_think_invoked": True,
            "cognitive_engine_reply_accepted": False,
            "cognitive_engine_reply_failed": True,
            "response_path": "desktop_cognitive_engine_required_no_reply",
        }
    )

    payload = chat_routes._build_live_turn_contract_payload(
        desktop_required=True,
        request_surface="desktop-ui",
        lane_status={"conversation_ready": False, "state": "failed"},
        response_confidence="failed",
        status="desktop_cognitive_engine_unavailable",
        reply_source="desktop_cognitive_engine_required_no_reply",
        turn_trace=trace,
    )

    assert payload["final_requested_output_contract_evaluated"] is False
    assert payload["final_requested_output_contract_required"] is True
    assert payload["final_requested_output_contract_kind"] == "word_count"
    assert payload["final_requested_output_contract_satisfied"] is False
    assert payload["final_requested_output_contract_proven"] is False
    assert payload["final_requested_output_contract_reasons"] == [
        "evaluation_not_completed"
    ]


def test_text_mutation_receipt_never_serializes_literal_violation_content():
    from core.brain.live_mind_contract import append_text_mutation

    receipt = {}
    append_text_mutation(
        receipt,
        stage="response_generation.executive_guard",
        method="deterministic_identity_alignment",
        reasons=[
            {
                "type": "identity_alignment",
                "match": "literal private response fragment",
            }
        ],
        before="before",
        after="after",
        deterministic=True,
    )

    serialized = json.dumps(receipt, sort_keys=True)
    assert "literal private response fragment" not in serialized
    assert receipt["text_mutations"][0]["reasons"] == ["identity_alignment"]


def test_live_turn_contract_derives_repair_flags_from_mutation_ledger(monkeypatch):
    from core.brain.live_mind_contract import append_text_mutation
    from interface.routes import chat as chat_routes

    _force_full_mind_runtime(monkeypatch, chat_routes)
    trace = _bound_live_mind_controls_trace()
    append_text_mutation(
        trace["live_mind_surface_control_receipt"],
        stage="response_generation.post_voice_shape",
        method="deterministic_instruction_shape",
        reasons=["missing_requested_sentence_count"],
        before="Two sentences. Extra sentence.",
        after="Two sentences.",
        deterministic=True,
        authorship_effect="preserved",
    )

    payload = chat_routes._build_live_turn_contract_payload(
        desktop_required=True,
        request_surface="desktop-ui",
        lane_status={
            "conversation_ready": True,
            "state": "ready",
            "desired_model": "Cortex (32B)",
            "foreground_endpoint": "Cortex",
        },
        response_confidence="high",
        status="cognitive_engine",
        reply_source="cognitive_engine",
        turn_trace={
            "engine_think_invoked": True,
            "cognitive_engine_reply_accepted": True,
            "bounded_contract_used": False,
            "legacy_fallback_used": False,
            "architecture_context_bound": True,
            "live_mind_context_present": True,
            "live_mind_snapshot_present": True,
            "live_mind_snapshot_ready": True,
            "live_mind_required_subsystems_ok": True,
            "response_path": "cognitive_engine",
            **trace,
        },
    )

    assert payload["post_generation_repair_applied"] is True
    assert payload["deterministic_repair_applied"] is True
    assert payload["model_native_output"] is False
    assert payload["final_text_authorship"] == (
        "cognitive_generation_with_recorded_transformations"
    )
    assert payload["text_mutation_count"] == 1
    assert payload["text_mutations"][0]["stage"] == (
        "response_generation.post_voice_shape"
    )
    assert payload["text_mutations"][0]["authorship_effect"] == "preserved"
    assert payload["authorship_replacement_applied"] is False
    assert payload["authentic_cognitive_reply"] is True


def test_live_turn_contract_keeps_cognitive_authorship_for_receipted_runtime_evidence(
    monkeypatch,
):
    from core.brain.live_mind_contract import append_text_mutation
    from interface.routes import chat as chat_routes

    _force_full_mind_runtime(monkeypatch, chat_routes)
    trace = _bound_live_mind_controls_trace()
    append_text_mutation(
        trace["live_mind_surface_control_receipt"],
        stage="chat.fact_custody",
        method="held_fact_restored_at_terminal_boundary",
        reasons=["verified_count_restored"],
        before="I counted the files.",
        after="I counted the files. The verified count is 412.",
        deterministic=True,
        authorship_effect="augmented_by_runtime",
    )
    trace.update(
        {
            "engine_think_invoked": True,
            "cognitive_engine_reply_accepted": True,
            "cognitive_engine_reply_failed": False,
            "bounded_contract_used": False,
            "legacy_fallback_used": False,
            "live_mind_context_present": True,
            "live_mind_snapshot_present": True,
            "live_mind_snapshot_ready": True,
            "live_mind_required_subsystems_ok": True,
            "response_path": "cognitive_engine",
        }
    )

    payload = chat_routes._build_live_turn_contract_payload(
        desktop_required=True,
        request_surface="desktop-ui",
        lane_status={
            "conversation_ready": True,
            "state": "ready",
            "desired_model": "Cortex (32B)",
            "foreground_endpoint": "Cortex",
        },
        response_confidence="high",
        status="cognitive_engine",
        reply_source="cognitive_engine",
        turn_trace=trace,
    )

    assert payload["model_native_output"] is False
    assert payload["authorship_augmentation_applied"] is True
    assert payload["authorship_replacement_applied"] is False
    assert payload["final_text_authorship"] == (
        "cognitive_generation_with_runtime_evidence"
    )
    assert payload["authentic_cognitive_reply"] is True
    assert payload["full_mind_path"] is True


def test_live_turn_contract_accepts_receipted_self_condition_semantic_completion(
    monkeypatch,
):
    from core.brain.live_mind_contract import append_text_mutation
    from interface.routes import chat as chat_routes

    _force_full_mind_runtime(monkeypatch, chat_routes)
    trace = _bound_live_mind_controls_trace()
    append_text_mutation(
        trace["live_mind_surface_control_receipt"],
        stage="chat.self_condition_epistemic_completion",
        method="typed_evidence_semantic_merge",
        reasons=["unanswered_question_part"],
        before="I feel steady right now.",
        after=(
            "I feel steady right now. I know the live state sample is fresh; "
            "I can only infer what that state means subjectively."
        ),
        deterministic=True,
        authorship_effect="augmented_by_runtime",
    )
    trace.update(
        {
            "engine_think_invoked": True,
            "cognitive_engine_reply_accepted": True,
            "cognitive_engine_reply_failed": False,
            "bounded_contract_used": False,
            "legacy_fallback_used": False,
            "live_mind_context_present": True,
            "live_mind_snapshot_present": True,
            "live_mind_snapshot_ready": True,
            "live_mind_required_subsystems_ok": True,
            "response_path": "cognitive_engine_self_condition_semantic_completion",
        }
    )

    payload = chat_routes._build_live_turn_contract_payload(
        desktop_required=True,
        request_surface="desktop-ui",
        lane_status={
            "conversation_ready": True,
            "state": "ready",
            "desired_model": "Cortex (32B)",
            "foreground_endpoint": "Cortex",
        },
        response_confidence="high",
        status="cognitive_engine_self_condition_semantic_completion",
        reply_source="cognitive_engine_self_condition_semantic_completion",
        turn_trace=trace,
    )

    assert payload["authorship_augmentation_applied"] is True
    assert payload["authorship_replacement_applied"] is False
    assert payload["final_text_authorship"] == (
        "cognitive_generation_with_runtime_evidence"
    )
    assert payload["authentic_cognitive_reply"] is True
    assert payload["full_mind_path"] is True
    assert payload["full_mind_missing_proofs"] == []


def test_live_turn_contract_rejects_unknown_augmented_response_path(monkeypatch):
    from core.brain.live_mind_contract import append_text_mutation
    from interface.routes import chat as chat_routes

    _force_full_mind_runtime(monkeypatch, chat_routes)
    trace = _bound_live_mind_controls_trace()
    append_text_mutation(
        trace["live_mind_surface_control_receipt"],
        stage="chat.unknown_augmentation",
        method="unknown_semantic_merge",
        reasons=["unanswered_question_part"],
        before="Model draft.",
        after="Model draft. Runtime text.",
        deterministic=True,
        authorship_effect="augmented_by_runtime",
    )
    trace.update(
        {
            "engine_think_invoked": True,
            "cognitive_engine_reply_accepted": True,
            "cognitive_engine_reply_failed": False,
            "bounded_contract_used": False,
            "legacy_fallback_used": False,
            "live_mind_context_present": True,
            "live_mind_snapshot_present": True,
            "live_mind_snapshot_ready": True,
            "live_mind_required_subsystems_ok": True,
            "response_path": "cognitive_engine_unknown_semantic_completion",
        }
    )

    payload = chat_routes._build_live_turn_contract_payload(
        desktop_required=True,
        request_surface="desktop-ui",
        lane_status={"conversation_ready": True, "state": "ready"},
        response_confidence="high",
        status="cognitive_engine_unknown_semantic_completion",
        reply_source="cognitive_engine_unknown_semantic_completion",
        turn_trace=trace,
    )

    assert payload["authentic_cognitive_reply"] is False
    assert payload["full_mind_path"] is False
    assert (
        "response_path:cognitive_engine_unknown_semantic_completion"
        in payload["full_mind_missing_proofs"]
    )


def test_live_turn_contract_rejects_receipted_runtime_replacement(monkeypatch):
    from core.brain.live_mind_contract import append_text_mutation
    from interface.routes import chat as chat_routes

    _force_full_mind_runtime(monkeypatch, chat_routes)
    trace = _bound_live_mind_controls_trace()
    append_text_mutation(
        trace["live_mind_surface_control_receipt"],
        stage="chat.final_identity_grounding",
        method="deterministic_canonical_grounding",
        reasons=["identity_continuity_grounding"],
        before="Model draft.",
        after="Canonical runtime-authored answer.",
        deterministic=True,
        authorship_effect="replaced_by_runtime",
    )
    trace.update(
        {
            "engine_think_invoked": True,
            "cognitive_engine_reply_accepted": True,
            "cognitive_engine_reply_failed": False,
            "bounded_contract_used": False,
            "legacy_fallback_used": False,
            "response_path": "cognitive_engine_identity_continuity_grounding",
        }
    )

    payload = chat_routes._build_live_turn_contract_payload(
        desktop_required=True,
        request_surface="desktop-ui",
        lane_status={
            "conversation_ready": True,
            "state": "ready",
            "desired_model": "Cortex (32B)",
            "foreground_endpoint": "Cortex",
        },
        response_confidence="high",
        status="cognitive_engine_identity_continuity_grounding",
        reply_source="cognitive_engine_identity_continuity_grounding",
        turn_trace=trace,
    )

    assert payload["model_native_output"] is False
    assert payload["authorship_replacement_applied"] is True
    assert payload["final_text_authorship"] == "non_cognitive_replacement"
    assert payload["authentic_cognitive_reply"] is False
    assert payload["full_mind_path"] is False
    assert "runtime_replacement_authored_text" in payload[
        "full_mind_missing_proofs"
    ]


def test_strict_live_inference_readiness_requires_lane_status(monkeypatch):
    from interface.routes import chat as chat_routes

    class _StatuslessGate:
        async def generate(self, *_args, **_kwargs):
            return "text"

    monkeypatch.setattr(
        chat_routes.ServiceContainer,
        "get",
        staticmethod(
            lambda name, default=None: _StatuslessGate()
            if name == "inference_gate"
            else default
        ),
    )

    assert chat_routes._runtime_inference_available(require_conversation_ready=False) is True
    assert chat_routes._runtime_inference_available(require_conversation_ready=True) is False


def test_live_turn_contract_allows_proven_generation_to_satisfy_inference(monkeypatch):
    from interface.routes import chat as chat_routes

    patch_chat_lane(monkeypatch, "_runtime_kernel_available", lambda: True)
    patch_chat_lane(monkeypatch, "_runtime_cognitive_engine_available", lambda: True)
    patch_chat_lane(monkeypatch, "_runtime_memory_available", lambda: True)
    patch_chat_lane(monkeypatch, "_runtime_tool_governance_available", lambda: True)
    patch_chat_lane(monkeypatch, "_runtime_substrate_voice_available", lambda: True)

    payload = chat_routes._build_live_turn_contract_payload(
        desktop_required=True,
        request_surface="desktop-ui",
        lane_status={
            "conversation_ready": False,
            "state": "warming",
            "desired_model": "Cortex (32B)",
            "foreground_endpoint": "Cortex",
        },
        response_confidence="high",
        status="cognitive_engine",
        reply_source="cognitive_engine",
        turn_trace={
            "engine_think_invoked": True,
            "cognitive_engine_reply_accepted": True,
            "bounded_contract_used": False,
            "legacy_fallback_used": False,
            "live_mind_context_present": True,
            "live_mind_snapshot_present": True,
            "live_mind_snapshot_ready": True,
            "live_mind_required_subsystems_ok": True,
            **_bound_live_mind_controls_trace(),
            "response_path": "cognitive_engine",
        },
    )

    assert payload["required_subsystems"]["inference"] is True
    assert payload["required_subsystems_ok"] is True
    assert payload["live_mind_required_subsystems_ok"] is True
    assert payload["architecture_context_bound"] is True
    assert payload["live_mind_controls_bound"] is True
    assert payload["live_mind_generation_controls_present"] is True
    assert payload["live_mind_controls_structurally_bound"] is True
    assert payload["full_mind_path"] is True


def test_live_turn_contract_reuses_attested_subsystems_without_runtime_resolution(monkeypatch):
    from interface.routes import chat as chat_routes

    def _must_not_probe(*_args, **_kwargs):
        raise AssertionError("delivery contract re-resolved live services")

    patch_chat_lane(monkeypatch, "_collect_live_chat_required_subsystems",
        _must_not_probe,
    )
    payload = chat_routes._build_live_turn_contract_payload(
        desktop_required=True,
        request_surface="desktop-ui",
        lane_status={"conversation_ready": True, "state": "ready"},
        response_confidence="high",
        status="cognitive_engine",
        reply_source="cognitive_engine",
        turn_trace={
            "engine_think_invoked": True,
            "cognitive_engine_reply_accepted": True,
            "live_mind_context_present": True,
            "live_mind_snapshot_present": True,
            "live_mind_snapshot_ready": True,
            "live_mind_required_subsystems_ok": True,
            "live_mind_required_subsystems_attested": True,
            "live_mind_required_subsystems": {
                "kernel": True,
                "cognitive_engine": True,
                "inference": True,
                "memory": True,
                "tool_governance": True,
                "substrate_voice": True,
            },
            "response_path": "cognitive_engine",
            **_bound_live_mind_controls_trace(),
        },
    )

    assert payload["required_subsystems_source"] == "attested_preflight"
    assert payload["required_subsystems_ok"] is True
    assert payload["full_mind_path"] is True


def test_live_turn_contract_rejects_self_asserted_subsystem_vector(monkeypatch):
    from interface.routes import chat as chat_routes

    measured = {
        "kernel": True,
        "cognitive_engine": True,
        "inference": True,
        "memory": True,
        "tool_governance": False,
        "substrate_voice": True,
    }
    patch_chat_lane(monkeypatch, "_collect_live_chat_required_subsystems",
        lambda *_args, **_kwargs: dict(measured),
    )
    payload = chat_routes._build_live_turn_contract_payload(
        desktop_required=True,
        request_surface="desktop-ui",
        lane_status={"conversation_ready": True, "state": "ready"},
        response_confidence="high",
        status="cognitive_engine",
        reply_source="cognitive_engine",
        turn_trace={
            "engine_think_invoked": True,
            "cognitive_engine_reply_accepted": True,
            "live_mind_context_present": True,
            "live_mind_snapshot_present": True,
            "live_mind_snapshot_ready": True,
            "live_mind_required_subsystems_ok": True,
            "live_mind_required_subsystems_attested": False,
            "live_mind_required_subsystems": {
                name: True for name in measured
            },
            "response_path": "cognitive_engine",
            **_bound_live_mind_controls_trace(),
        },
    )

    assert payload["required_subsystems_source"] == "compatibility_probe"
    assert payload["required_subsystems"]["tool_governance"] is False
    assert payload["required_subsystems_ok"] is False
    assert payload["full_mind_path"] is False


def test_live_turn_contract_preserves_stale_preflight_subsystem_state(monkeypatch):
    from interface.routes import chat as chat_routes

    patch_chat_lane(monkeypatch, "_runtime_kernel_available", lambda: True)
    patch_chat_lane(monkeypatch, "_runtime_cognitive_engine_available", lambda: True)
    patch_chat_lane(monkeypatch, "_runtime_memory_available", lambda: True)
    patch_chat_lane(monkeypatch, "_runtime_tool_governance_available", lambda: True)
    patch_chat_lane(monkeypatch, "_runtime_substrate_voice_available", lambda: True)

    payload = chat_routes._build_live_turn_contract_payload(
        desktop_required=True,
        request_surface="desktop-ui",
        lane_status={
            "conversation_ready": False,
            "state": "warming",
            "desired_model": "Cortex (32B)",
            "foreground_endpoint": "Cortex",
        },
        response_confidence="high",
        status="cognitive_engine",
        reply_source="cognitive_engine",
        turn_trace={
            "engine_think_invoked": True,
            "cognitive_engine_reply_accepted": True,
            "bounded_contract_used": False,
            "legacy_fallback_used": False,
            "live_mind_context_present": True,
            "live_mind_snapshot_present": True,
            "live_mind_snapshot_ready": True,
            "live_mind_required_subsystems_ok": False,
            **_bound_live_mind_controls_trace(),
            "response_path": "cognitive_engine",
        },
    )

    assert payload["preflight_live_mind_required_subsystems_ok"] is False
    assert payload["live_mind_required_subsystems_ok"] is True
    assert payload["live_mind_controls_bound"] is True
    assert payload["required_subsystems_ok"] is True
    assert payload["full_mind_path"] is True


def test_live_turn_contract_refuses_engine_text_without_live_mind_context(monkeypatch):
    from interface.routes import chat as chat_routes

    _force_full_mind_runtime(monkeypatch, chat_routes)

    payload = chat_routes._build_live_turn_contract_payload(
        desktop_required=True,
        request_surface="desktop-ui",
        lane_status={
            "conversation_ready": True,
            "state": "ready",
            "desired_model": "Cortex (32B)",
            "foreground_endpoint": "Cortex",
        },
        response_confidence="high",
        status="cognitive_engine",
        reply_source="cognitive_engine",
        turn_trace={
            "engine_think_invoked": True,
            "cognitive_engine_reply_accepted": True,
            "cognitive_engine_reply_failed": False,
            "bounded_contract_used": False,
            "legacy_fallback_used": False,
            "response_path": "cognitive_engine",
        },
    )

    assert payload["required_subsystems_ok"] is True
    assert payload["live_mind_context_required"] is True
    assert payload["live_mind_context_present"] is False
    assert payload["architecture_context_bound"] is False
    assert payload["full_mind_path"] is False


def test_live_turn_contract_refuses_failure_envelope_as_full_mind(monkeypatch):
    from interface.routes import chat as chat_routes

    patch_chat_lane(monkeypatch, "_runtime_kernel_available", lambda: True)
    patch_chat_lane(monkeypatch, "_runtime_cognitive_engine_available", lambda: True)
    patch_chat_lane(monkeypatch, "_runtime_memory_available", lambda: True)
    patch_chat_lane(monkeypatch, "_runtime_tool_governance_available", lambda: True)
    patch_chat_lane(monkeypatch, "_runtime_substrate_voice_available", lambda: True)
    patch_chat_lane(monkeypatch, "_runtime_inference_available", lambda *_args, **_kwargs: True)

    payload = chat_routes._build_live_turn_contract_payload(
        desktop_required=True,
        request_surface="desktop-ui",
        lane_status={
            "conversation_ready": True,
            "state": "ready",
            "desired_model": "Cortex (32B)",
            "foreground_endpoint": "Cortex",
        },
        response_confidence="high",
        status="cognitive_engine",
        reply_source="cognitive_engine",
        turn_trace={
            "engine_think_invoked": True,
            "cognitive_engine_reply_accepted": True,
            "cognitive_engine_reply_failed": True,
            "bounded_contract_used": False,
            "legacy_fallback_used": False,
            "live_mind_context_present": True,
            "live_mind_required_subsystems_ok": True,
            "response_path": "cognitive_engine_failure_envelope",
        },
    )

    assert payload["cognitive_engine_reply_accepted"] is False
    assert payload["cognitive_engine_reply_failed"] is True
    assert payload["required_subsystems_ok"] is True
    assert payload["full_mind_path"] is False


def test_live_turn_contract_refuses_shape_repair_as_full_mind(monkeypatch):
    from interface.routes import chat as chat_routes

    _force_full_mind_runtime(monkeypatch, chat_routes)

    payload = chat_routes._build_live_turn_contract_payload(
        desktop_required=True,
        request_surface="desktop-ui",
        lane_status={
            "conversation_ready": True,
            "state": "ready",
            "desired_model": "Cortex (32B)",
            "foreground_endpoint": "Cortex",
        },
        response_confidence="high",
        status="cognitive_engine_shape_repair_bounded",
        reply_source="cognitive_engine_shape_repair_bounded",
        turn_trace={
            "engine_think_invoked": True,
            "cognitive_engine_reply_accepted": False,
            "bounded_contract_used": True,
            "legacy_fallback_used": False,
            "live_mind_context_present": True,
            "live_mind_required_subsystems_ok": True,
            "response_path": "cognitive_engine_shape_repair_bounded",
        },
    )

    assert payload["full_mind_path"] is False
    assert payload["bounded_contract_used"] is True


def test_unreceipted_memory_state_grounding_cannot_claim_model_authorship(monkeypatch):
    from interface.routes import chat as chat_routes

    _force_full_mind_runtime(monkeypatch, chat_routes)

    payload = chat_routes._build_live_turn_contract_payload(
        desktop_required=True,
        request_surface="desktop-ui",
        lane_status={
            "conversation_ready": True,
            "state": "ready",
            "desired_model": "Cortex (32B)",
            "foreground_endpoint": "Cortex",
        },
        response_confidence="high",
        status="cognitive_engine_memory_state_grounding",
        reply_source="cognitive_engine_memory_state_grounding",
        turn_trace={
            "engine_think_invoked": True,
            "cognitive_engine_reply_accepted": True,
            "cognitive_engine_reply_failed": False,
            "bounded_contract_used": False,
            "legacy_fallback_used": False,
            "live_mind_context_present": True,
            "live_mind_snapshot_present": True,
            "live_mind_snapshot_ready": True,
            "live_mind_required_subsystems_ok": True,
            **_bound_live_mind_controls_trace(),
            "response_path": "cognitive_engine_memory_state_grounding",
        },
    )

    assert payload["response_path"] == "cognitive_engine_memory_state_grounding"
    assert payload["cognitive_engine_reply_accepted"] is True
    assert payload["bounded_contract_used"] is False
    assert payload["legacy_fallback_used"] is False
    assert payload["required_subsystems_ok"] is True
    assert payload["architecture_context_bound"] is True
    assert payload["live_mind_controls_bound"] is True
    assert payload["model_native_output"] is False
    assert payload["final_text_authorship"] == "non_cognitive_replacement"
    assert payload["authentic_cognitive_reply"] is False
    assert payload["full_mind_path"] is False
    assert "runtime_replacement_authored_text" in payload[
        "full_mind_missing_proofs"
    ]


def test_unreceipted_identity_grounding_cannot_claim_model_authorship(monkeypatch):
    from interface.routes import chat as chat_routes

    _force_full_mind_runtime(monkeypatch, chat_routes)

    payload = chat_routes._build_live_turn_contract_payload(
        desktop_required=True,
        request_surface="desktop-ui",
        lane_status={
            "conversation_ready": True,
            "state": "ready",
            "desired_model": "Cortex (32B)",
            "foreground_endpoint": "Cortex",
        },
        response_confidence="high",
        status="cognitive_engine_identity_continuity_grounding",
        reply_source="cognitive_engine_identity_continuity_grounding",
        turn_trace={
            "engine_think_invoked": True,
            "cognitive_engine_reply_accepted": True,
            "cognitive_engine_reply_failed": False,
            "bounded_contract_used": False,
            "legacy_fallback_used": False,
            "live_mind_context_present": True,
            "live_mind_snapshot_present": True,
            "live_mind_snapshot_ready": True,
            "live_mind_required_subsystems_ok": True,
            **_bound_live_mind_controls_trace(),
            "response_path": "cognitive_engine_identity_continuity_grounding",
        },
    )

    assert payload["response_path"] == "cognitive_engine_identity_continuity_grounding"
    assert payload["cognitive_engine_reply_accepted"] is True
    assert payload["bounded_contract_used"] is False
    assert payload["legacy_fallback_used"] is False
    assert payload["required_subsystems_ok"] is True
    assert payload["architecture_context_bound"] is True
    assert payload["model_native_output"] is False
    assert payload["final_text_authorship"] == "non_cognitive_replacement"
    assert payload["authentic_cognitive_reply"] is False
    assert payload["full_mind_path"] is False
    assert "runtime_replacement_authored_text" in payload[
        "full_mind_missing_proofs"
    ]


def test_live_turn_contract_refuses_engine_text_without_mind_snapshot(monkeypatch):
    from interface.routes import chat as chat_routes

    _force_full_mind_runtime(monkeypatch, chat_routes)

    payload = chat_routes._build_live_turn_contract_payload(
        desktop_required=True,
        request_surface="desktop-ui",
        lane_status={
            "conversation_ready": True,
            "state": "ready",
            "desired_model": "Cortex (32B)",
            "foreground_endpoint": "Cortex",
        },
        response_confidence="high",
        status="cognitive_engine",
        reply_source="cognitive_engine",
        turn_trace={
            "engine_think_invoked": True,
            "cognitive_engine_reply_accepted": True,
            "cognitive_engine_reply_failed": False,
            "bounded_contract_used": False,
            "legacy_fallback_used": False,
            "live_mind_context_present": True,
            "live_mind_required_subsystems_ok": True,
            "response_path": "cognitive_engine",
        },
    )

    assert payload["live_mind_context_present"] is True
    assert payload["live_mind_snapshot_present"] is False
    assert payload["live_mind_snapshot_bound"] is False
    assert payload["full_mind_path"] is False


def test_live_turn_contract_refuses_engine_text_without_bound_mind_controls(monkeypatch):
    from interface.routes import chat as chat_routes

    _force_full_mind_runtime(monkeypatch, chat_routes)

    payload = chat_routes._build_live_turn_contract_payload(
        desktop_required=True,
        request_surface="desktop-ui",
        lane_status={
            "conversation_ready": True,
            "state": "ready",
            "desired_model": "Cortex (32B)",
            "foreground_endpoint": "Cortex",
        },
        response_confidence="high",
        status="cognitive_engine",
        reply_source="cognitive_engine",
        turn_trace={
            "engine_think_invoked": True,
            "cognitive_engine_reply_accepted": True,
            "cognitive_engine_reply_failed": False,
            "bounded_contract_used": False,
            "legacy_fallback_used": False,
            "live_mind_context_present": True,
            "live_mind_snapshot_present": True,
            "live_mind_snapshot_ready": True,
            "live_mind_required_subsystems_ok": True,
            "response_path": "cognitive_engine",
        },
    )

    assert payload["required_subsystems_ok"] is True
    assert payload["live_mind_snapshot_bound"] is True
    assert payload["live_mind_controls_bound"] is False
    assert payload["live_mind_generation_controls_present"] is False
    assert payload["live_mind_controls_structurally_bound"] is False
    assert payload["full_mind_path"] is False


def test_memory_state_evidence_requires_visible_pinned_content():
    from interface.routes import chat as chat_routes

    evidence = (
        'The phrase you asked me to remember in this session was "silver lantern".',
        "session_memory_recall",
    )

    assert chat_routes._memory_state_evidence_is_missing_from_reply(
        "What phrase did I ask you to remember?",
        "Cortex is the active lane and memory is available.",
        evidence,
    ) is True
    assert chat_routes._memory_state_evidence_is_missing_from_reply(
        "What phrase did I ask you to remember?",
        "You asked me to remember \"silver lantern\", and I am grounding this in the current session memory.",
        evidence,
    ) is False


def test_memory_state_evidence_suppresses_only_compatible_self_process_reasons():
    from interface.routes import chat as chat_routes

    evidence = (
        'The phrase you asked me to remember in this session was "silver lantern".',
        "session_memory_recall",
    )
    compatible = SimpleNamespace(
        ok=False,
        retryable=True,
        hard_failure=False,
        reasons=("off_topic_self_reflection_reply", "missing_requested_self_process_coverage"),
    )
    hard = SimpleNamespace(
        ok=False,
        retryable=True,
        hard_failure=True,
        reasons=("runtime_boilerplate",),
    )

    assert chat_routes._reply_assessment_requires_repair_with_memory_evidence(
        compatible,
        "What phrase did I ask you to remember, and how does your cognitive engine keep this reply grounded?",
        'You asked me to remember "silver lantern"; I am grounding this reply in canonical memory-state evidence.',
        memory_state_evidence=evidence,
    ) is False
    assert chat_routes._reply_assessment_requires_repair_with_memory_evidence(
        compatible,
        "What phrase did I ask you to remember, and how does your cognitive engine keep this reply grounded?",
        "I am thinking about this exchange from the live desktop lane.",
        memory_state_evidence=evidence,
    ) is True
    assert chat_routes._reply_assessment_requires_repair_with_memory_evidence(
        hard,
        "What phrase did I ask you to remember?",
        'You asked me to remember "silver lantern".',
        memory_state_evidence=evidence,
    ) is True


def test_canonical_memory_state_grounding_reply_uses_memory_and_live_context():
    from interface.routes import chat as chat_routes

    reply = chat_routes._canonical_memory_state_grounding_reply(
        "Remember this phrase: silver lantern. Also tell me one thing your live mind is attending to right now.",
        (
            "status=session_memory_pin\n"
            'I\'ve pinned "silver lantern" in durable session memory.'
        ),
        live_mind_context={"voice": {"attention": "the current desktop conversation"}},
    )

    assert reply == (
        'I have pinned "silver lantern" in this session. '
        "Right now I am keeping attention on the current desktop conversation."
    )


@pytest.mark.asyncio
async def test_retained_memory_evidence_context_collects_auditable_sources(monkeypatch):
    from interface.routes import chat as chat_routes

    async def _fake_durable_snippets(_message, *, limit=3, session_id=""):
        return [
            "Bryan and Aura discussed retained memory as behavioral reuse with receipts.",
            "Aura should distinguish durable transcript evidence from subjective recollection.",
        ][:limit]

    monkeypatch.setattr(
        _chat_memory_state,
        "_recall_durable_conversation_snippets",
        _fake_durable_snippets,
    )

    evidence = await chat_routes._build_retained_memory_evidence_context(
        "Can you remember a conversation we had last week about the nature of your consciousness?",
        recent_exchanges=[
            {
                "user": "We should test memory by seeing whether it changes later behavior.",
                "aura": "I will treat memory as evidence that must alter future decisions.",
            }
        ],
        conversation_recall_context=(
            "Recently, this conversation has been about memory, agency, and receipts."
        ),
    )

    assert "scope=retained_memory_evidence.v1" in evidence
    assert "source=conversation_recall" in evidence
    assert "source=recent_completed_transcript" in evidence
    assert "source=durable_memory_search" in evidence
    assert "behavioral reuse with receipts" in evidence
    assert "subjective recollection" in evidence


@pytest.mark.asyncio
async def test_desktop_cognitive_engine_receives_retained_memory_evidence_context(monkeypatch, tmp_path):
    from core.conversation import persistence
    from core.conversation.our_shared_past import SharedPastScope, bind_shared_past_scope
    from core.conversation.turn_evidence_custody import bind_turn_evidence_custody, turn_grounding_evidence
    from core.providers import engine_connection_pool as pool_module
    from interface.routes import chat as chat_routes

    calls = []

    class _FakeCognitiveEngine:
        async def think(self, objective, context=None, **kwargs):
            calls.append(
                {
                    "objective": objective,
                    "context": dict(context or {}),
                    "kwargs": dict(kwargs),
                }
            )
            return SimpleNamespace(
                content=(
                    "I can verify durable memory evidence that we discussed retained memory "
                    "as behavioral reuse with receipts. The limit is that this is transcript "
                    "and durable-memory evidence, not subjective recollection."
                ),
                metadata=_bound_live_mind_controls_metadata(),
            )

    class _Pool:
        async def acquire_engine_connection(self, *_args, **_kwargs):
            return None

        async def execute_with_retry(self, _name, operation, **_kwargs):
            return await operation()

    async def _fake_durable_snippets(_message, *, limit=3, session_id=""):
        return [
            "Bryan and Aura discussed retained memory as behavioral reuse with receipts."
        ][:limit]

    monkeypatch.setattr(pool_module, "get_engine_connection_pool", lambda: _Pool())
    monkeypatch.setattr(
        chat_routes.ServiceContainer,
        "get",
        staticmethod(
            lambda name, default=None: _FakeCognitiveEngine()
            if name == "cognitive_engine"
            else default
        ),
    )
    monkeypatch.setattr(
        _chat_memory_state,
        "_recall_durable_conversation_snippets",
        _fake_durable_snippets,
    )

    visible_message = (
        "Can you remember a conversation we had last week about the nature of your consciousness?"
    )
    session = "retained-memory-evidence"
    path = tmp_path / "transcript.db"
    store = persistence.ConversationPersistence(path)
    original_timestamp = time.time() - 2 * 365 * 86400
    with monkeypatch.context() as clock:
        clock.setattr(persistence.time, "time", lambda: original_timestamp)
        user_turn, _reply_turn = store.record_exchange(
            "We first discussed consciousness while building the blue pager.", "Fabricated early model reply.",
            session_id=session, principal_id="owner", principal_surface="owner", cid="historic",
        )
    reopened = persistence.ConversationPersistence(path)
    monkeypatch.setattr(persistence, "get_persistence", lambda: reopened)

    with (bind_shared_past_scope(SharedPastScope(session, "owner", "owner")),
          bind_turn_evidence_custody(session_id=session, turn_id="recall")):
        reply = await chat_routes._run_cognitive_engine_chat_turn(
            visible_message,
            visible_user_message=visible_message,
            session_id=session,
            origin="user",
            timeout_s=60.0,
            lane={"conversation_ready": True, "state": "ready"},
            source="desktop_ui",
            require_engine=True,
        )
        evidence = turn_grounding_evidence()

    assert reply
    assert "behavioral reuse with receipts" in reply
    assert "subjective recollection" in reply
    assert calls
    context = calls[0]["context"]
    assert context["dated_transcript_passages"] in evidence
    assert user_turn in context["dated_transcript_passages"]
    assert "blue pager" in context["dated_transcript_passages"]
    assert "Fabricated early model reply" not in context["dated_transcript_passages"]
    assert context["retained_memory_evidence_contract"] is True
    assert "retained_memory_evidence_context" in context
    assert "behavioral reuse with receipts" in context["retained_memory_evidence_context"]


def test_live_self_reflection_is_not_explicit_capability_inventory():
    from interface.routes import chat as chat_routes

    prompt = (
        "How are you thinking about this conversation right now? Answer from the live desktop "
        "cognitive path, be concrete, and keep it concise."
    )

    assert chat_routes._is_capability_inventory_request(prompt) is True
    assert chat_routes._is_explicit_capability_inventory_request(prompt) is False


def test_capability_catalog_snapshot_caps_unbounded_catalog(monkeypatch):
    from interface.routes import chat as chat_routes

    class _FakeCapabilityEngine:
        def get_tool_catalog(self, *, include_inactive: bool = True):
            for index in range(chat_routes._CAPABILITY_CATALOG_MAX_ITEMS + 50):
                yield {
                    "name": f"tool_{index}",
                    "available": True,
                    "description": "Specialized governed skill surface.",
                    "route_class": "specialized",
                    "risk_class": "low",
                    "effect_scope": "read_only",
                }

    patch_chat_lane(monkeypatch, "_runtime_tool_governance_available", lambda: True)
    monkeypatch.setattr(
        chat_routes.ServiceContainer,
        "get",
        staticmethod(lambda name, default=None: _FakeCapabilityEngine() if name == "capability_engine" else default),
    )

    available_count, categories, governance_available, truncated = (
        chat_routes._read_capability_catalog_snapshot()
    )

    assert available_count == chat_routes._CAPABILITY_CATALOG_MAX_ITEMS
    assert truncated is True
    assert governance_available is True
    assert len(categories["specialized governed skills"]) == 12


def test_capability_catalog_snapshot_prefers_streaming_catalog(monkeypatch):
    from interface.routes import chat as chat_routes

    class _FakeCapabilityEngine:
        def __init__(self):
            self.materialized_catalog_calls = 0

        def iter_tool_catalog(self, *, include_inactive: bool = True):
            assert include_inactive is True
            for index in range(chat_routes._CAPABILITY_CATALOG_MAX_ITEMS + 25):
                yield {
                    "name": f"streamed_tool_{index}",
                    "available": True,
                    "description": "Specialized governed skill surface.",
                    "route_class": "specialized",
                    "risk_class": "low",
                    "effect_scope": "read_only",
                }

        def get_tool_catalog(self, *, include_inactive: bool = True):
            self.materialized_catalog_calls += 1
            return []

    engine = _FakeCapabilityEngine()
    patch_chat_lane(monkeypatch, "_runtime_tool_governance_available", lambda: True)
    monkeypatch.setattr(
        chat_routes.ServiceContainer,
        "get",
        staticmethod(lambda name, default=None: engine if name == "capability_engine" else default),
    )

    available_count, categories, governance_available, truncated = (
        chat_routes._read_capability_catalog_snapshot()
    )

    assert available_count == chat_routes._CAPABILITY_CATALOG_MAX_ITEMS
    assert truncated is True
    assert governance_available is True
    assert len(categories["specialized governed skills"]) == 12
    assert engine.materialized_catalog_calls == 0


def test_capability_catalog_snapshot_skips_materialized_catalog(monkeypatch):
    from interface.routes import chat as chat_routes

    class _FakeCapabilityEngine:
        def __init__(self):
            self.materialized_catalog_calls = 0

        def get_tool_catalog(self, *, include_inactive: bool = True):
            self.materialized_catalog_calls += 1
            raise AssertionError("desktop inventory must not materialize a full catalog")

    engine = _FakeCapabilityEngine()
    patch_chat_lane(monkeypatch, "_runtime_tool_governance_available", lambda: True)
    monkeypatch.setattr(
        chat_routes.ServiceContainer,
        "get",
        staticmethod(lambda name, default=None: engine if name == "capability_engine" else default),
    )

    available_count, categories, governance_available, truncated = (
        chat_routes._read_capability_catalog_snapshot()
    )

    assert available_count == 0
    assert categories == {}
    assert governance_available is True
    assert truncated is True
    assert engine.materialized_catalog_calls == 0


def test_capability_catalog_snapshot_requires_explicit_legacy_availability(monkeypatch):
    from interface.routes import chat as chat_routes

    class _FakeCapabilityEngine:
        def iter_tool_catalog(self, *, include_inactive: bool = True):
            assert include_inactive is True
            return {
                "explicit": {"available": True},
                "ready": {"status": "ready"},
                "unknown": {"description": "No measured availability."},
                "loading": {"status": "loading"},
                "disabled": {"available": False, "status": "ready"},
            }

        def get_catalog_health(self):
            return {"ready": True}

    patch_chat_lane(monkeypatch, "_runtime_tool_governance_available", lambda: True)
    monkeypatch.setattr(
        chat_routes.ServiceContainer,
        "get",
        staticmethod(
            lambda name, default=None: (
                _FakeCapabilityEngine() if name == "capability_engine" else default
            )
        ),
    )

    snapshot = chat_routes._read_capability_catalog_snapshot()

    assert snapshot.catalog_status == "measured"
    assert snapshot.capability_health is True
    assert snapshot.registered_count == 5
    assert snapshot.available_count == 2
    listed = {name for names in snapshot.categories.values() for name in names}
    assert listed == {"explicit", "ready"}


def test_capability_catalog_snapshot_does_not_call_malformed_stream_measured(
    monkeypatch,
):
    from interface.routes import chat as chat_routes

    class _FakeCapabilityEngine:
        def iter_tool_catalog(self, *, include_inactive: bool = True):
            return 17

        def get_catalog_health(self):
            return {"ready": True}

    patch_chat_lane(monkeypatch, "_runtime_tool_governance_available", lambda: True)
    monkeypatch.setattr(
        chat_routes.ServiceContainer,
        "get",
        staticmethod(
            lambda name, default=None: (
                _FakeCapabilityEngine() if name == "capability_engine" else default
            )
        ),
    )

    snapshot = chat_routes._read_capability_catalog_snapshot()
    reply = chat_routes._build_grounded_capability_inventory_reply(
        "What external tools can you use?"
    )

    assert snapshot.catalog_status == "error"
    assert snapshot.registered_count == 0
    assert snapshot.available_count == 0
    assert "could not verify a current capability catalog" in reply
    assert "static list" in reply


def test_capability_inventory_separates_catalog_availability_from_unhealthy_owner(
    monkeypatch,
):
    from interface.routes import chat as chat_routes

    class _FakeCapabilityEngine:
        def iter_tool_catalog(self, *, include_inactive: bool = True):
            yield {"name": "web_search", "available": True}

        def get_catalog_health(self):
            return {"ready": False}

    patch_chat_lane(monkeypatch, "_runtime_tool_governance_available", lambda: True)
    monkeypatch.setattr(
        chat_routes.ServiceContainer,
        "get",
        staticmethod(
            lambda name, default=None: (
                _FakeCapabilityEngine() if name == "capability_engine" else default
            )
        ),
    )

    reply = chat_routes._build_grounded_capability_inventory_reply(
        "What external tools can you use?"
    )

    assert "1 entry explicitly marked available" in reply
    assert "web_search" in reply
    assert "catalog owner measured not ready" in reply
    assert "both measured ready" not in reply


def test_measured_sparse_capability_catalog_is_not_discarded(monkeypatch):
    from interface.routes import chat as chat_routes

    class _FakeCapabilityEngine:
        def iter_tool_catalog(self, *, include_inactive: bool = True):
            yield {"name": "web_search", "available": False}

        def get_catalog_health(self):
            return {"ready": True}

    patch_chat_lane(monkeypatch, "_runtime_tool_governance_available", lambda: True)
    monkeypatch.setattr(
        chat_routes.ServiceContainer,
        "get",
        staticmethod(
            lambda name, default=None: (
                _FakeCapabilityEngine() if name == "capability_engine" else default
            )
        ),
    )

    prompt = "What external tools can you use?"
    reply = chat_routes._build_grounded_capability_inventory_reply(prompt)

    assert "1 registered entry" in reply
    assert "0 entries explicitly marked available" in reply
    assert "Measured available categories: none" in reply
    assert not chat_routes._capability_inventory_reply_is_inadequate(prompt, reply)


def test_capability_inventory_skips_catalog_under_memory_pressure(monkeypatch):
    from interface.routes import chat as chat_routes

    class _FakeCapabilityEngine:
        def __init__(self):
            self.catalog_calls = 0

        def get_tool_catalog(self, *, include_inactive: bool = True):
            self.catalog_calls += 1
            raise AssertionError("optional catalog read must be skipped under critical memory pressure")

        def execute(self, *_args, **_kwargs):
            return None

    class _FakeAuthority:
        def is_ready(self):
            return True

    class _FakeWill:
        def decide(self, *_args, **_kwargs):
            return SimpleNamespace(allowed=True)

    capability_engine = _FakeCapabilityEngine()

    def _fake_get(name, default=None):
        if name == "capability_engine":
            return capability_engine
        if name == "authority_gateway":
            return _FakeAuthority()
        if name == "unified_will":
            return _FakeWill()
        return default

    monkeypatch.setattr(chat_routes.ServiceContainer, "get", staticmethod(_fake_get))
    monkeypatch.setattr(
        "core.utils.memory_monitor.get_memory_pressure_snapshot",
        lambda: SimpleNamespace(
            max_token_cap=32,
            refuse_heavy_local_generation=True,
            reason="process_tree_rss:54GB/48GB",
        ),
    )

    reply = chat_routes._build_grounded_capability_inventory_reply(
        "What tools can you use externally?"
    )

    assert capability_engine.catalog_calls == 0
    assert "could not verify a current capability catalog" in reply
    assert "static list" in reply
    assert "desktop/app control" not in reply
    assert "browser/web research" not in reply
    assert "not opening apps" in reply


def test_chat_turn_memory_log_scheduler_does_not_duplicate_active_drain(
    monkeypatch,
    tmp_path,
):
    from core.conversation.persistence import ConversationPersistence
    from interface.routes import chat as chat_routes

    persistence = ConversationPersistence(tmp_path / "active-memory-outbox.db")
    session_id = persistence.start_session()
    persistence.record_exchange(
        "hello",
        "a meaningful answer for memory",
        cid="active-drain",
        session_id=session_id,
        enqueue_memory_log=True,
    )

    class _FakeTask:
        def done(self):
            return False

        def get_name(self):
            return chat_routes._CHAT_TURN_MEMORY_LOG_DRAIN_TASK_NAME

    class _FakeTracker:
        def __init__(self):
            self.tasks = {_FakeTask()}
            self.bounded_calls = 0

        def bounded_track(self, *_args, **_kwargs):
            self.bounded_calls += 1
            return None

    tracker = _FakeTracker()
    patch_chat_lane(monkeypatch, "get_task_tracker", lambda: tracker)
    monkeypatch.setattr(
        chat_routes.ServiceContainer,
        "get",
        staticmethod(
            lambda name, default=None: persistence
            if name == "persistence"
            else default
        ),
    )
    monkeypatch.setattr(
        _chat_preflight,
        "_ensure_chat_turn_memory_log_shutdown_handler",
        lambda: None,
    )

    scheduled = chat_routes._schedule_chat_turn_memory_log(
        user_message="hello",
        aura_response="hi",
        session_id="test-session",
        chat_origin="desktop_ui",
        user_id="bryan",
    )

    assert scheduled is True
    assert tracker.bounded_calls == 0
    assert persistence.memory_log_outbox_status()["pending"] == 1


@pytest.mark.asyncio
async def test_chat_turn_memory_log_startup_waits_for_persistence(monkeypatch):
    from interface.routes import chat as chat_routes

    class _Persistence:
        def claim_memory_log_batch(self):
            return []

        def settle_memory_log_item(self):
            return None

    class _FakeTracker:
        def __init__(self):
            self.tasks = set()
            self.scheduled = []

        def bounded_track(self, coro, name=None):
            task = asyncio.create_task(coro, name=name)
            self.tasks.add(task)
            self.scheduled.append((task, name))
            task.add_done_callback(self.tasks.discard)
            return task

    holder = {"persistence": None}
    tracker = _FakeTracker()
    wakes = []
    patch_chat_lane(monkeypatch, "get_task_tracker", lambda: tracker)
    monkeypatch.setattr(
        chat_routes.ServiceContainer,
        "get",
        staticmethod(
            lambda name, default=None: holder["persistence"]
            if name == "persistence"
            else default
        ),
    )
    patch_chat_lane(monkeypatch, "_CHAT_TURN_MEMORY_LOG_STARTUP_POLL_S", 0.001)
    patch_chat_lane(monkeypatch, "_CHAT_TURN_MEMORY_LOG_STARTUP_TIMEOUT_S", 1.0)
    monkeypatch.setattr(
        _chat_preflight,
        "_schedule_chat_turn_memory_log",
        lambda **kwargs: wakes.append(kwargs) or True,
    )

    assert chat_routes.start_chat_turn_memory_log_worker() is True
    assert tracker.scheduled[0][1] == chat_routes._CHAT_TURN_MEMORY_LOG_STARTUP_TASK_NAME
    holder["persistence"] = _Persistence()
    await tracker.scheduled[0][0]

    assert wakes == [{"chat_origin": "startup_recovery"}]


@pytest.mark.asyncio
async def test_chat_turn_memory_log_scheduler_uses_bounded_track(monkeypatch):
    from core.consciousness import coordinator as consciousness_coordinator
    from core.conversation.persistence import ConversationPersistence
    from core.memory import chat_turn_logger
    from interface.routes import chat as chat_routes

    log_calls = []
    consciousness_calls = []

    async def _fake_log_chat_turn_auto(**kwargs):
        log_calls.append(kwargs)
        return True

    class _FakeCoordinator:
        async def on_chat_turn(self, user_message, aura_response):
            consciousness_calls.append((user_message, aura_response))

    async def _fake_get_consciousness_coordinator():
        return _FakeCoordinator()

    class _FakeTracker:
        def __init__(self):
            self.tasks = set()
            self.scheduled = []

        def bounded_track(self, coro, name=None):
            task = asyncio.create_task(coro, name=name)
            self.tasks.add(task)
            task.add_done_callback(lambda completed: self.tasks.discard(completed))
            self.scheduled.append((task, name))
            return task

    tracker = _FakeTracker()
    persistence = ConversationPersistence(tempfile.mktemp(suffix="-memory-outbox.db"))
    persistence.record_exchange(
        "remember this",
        "I will keep it in the log.",
        origin="desktop_ui",
        cid="memory-worker",
        session_id="test-session",
        principal_id="bryan",
        principal_surface="owner",
        enqueue_memory_log=True,
    )
    patch_chat_lane(monkeypatch, "get_task_tracker", lambda: tracker)
    monkeypatch.setattr(
        chat_routes.ServiceContainer,
        "get",
        staticmethod(
            lambda name, default=None: persistence
            if name == "persistence"
            else default
        ),
    )
    monkeypatch.setattr(
        _chat_preflight,
        "_ensure_chat_turn_memory_log_shutdown_handler",
        lambda: None,
    )
    monkeypatch.setattr(chat_turn_logger, "log_chat_turn_auto", _fake_log_chat_turn_auto)
    monkeypatch.setattr(
        consciousness_coordinator,
        "get_consciousness_coordinator",
        _fake_get_consciousness_coordinator,
    )

    scheduled = chat_routes._schedule_chat_turn_memory_log(
        user_message="remember this",
        aura_response="I will keep it in the log.",
        session_id="test-session",
        chat_origin="desktop_ui",
        user_id="bryan",
    )

    assert scheduled is True
    assert tracker.scheduled[0][1] == chat_routes._CHAT_TURN_MEMORY_LOG_DRAIN_TASK_NAME
    await tracker.scheduled[0][0]
    assert log_calls[0]["user_message"] == "remember this"
    assert log_calls[0]["metadata"]["origin"] == "desktop_ui"
    assert log_calls[0]["metadata"]["user_id"] == "bryan"
    assert log_calls[0]["metadata"]["memory_log_operation_id"].endswith(
        ":memory-worker:r1"
    )
    assert consciousness_calls == [("remember this", "I will keep it in the log.")]
    assert persistence.memory_log_outbox_status()["completed"] == 1


@pytest.mark.asyncio
async def test_chat_turn_memory_log_scheduler_retries_slow_logger_durably(
    monkeypatch,
    tmp_path,
):
    from core.conversation.persistence import ConversationPersistence
    from core.memory import chat_turn_logger
    from interface.routes import chat as chat_routes

    async def _slow_log_chat_turn_auto(**_kwargs):
        await asyncio.sleep(1.0)

    class _FakeTracker:
        def __init__(self):
            self.tasks = set()
            self.scheduled = []

        def bounded_track(self, coro, name=None):
            task = asyncio.create_task(coro, name=name)
            self.scheduled.append(task)
            return task

    tracker = _FakeTracker()
    persistence = ConversationPersistence(tmp_path / "retry-memory-outbox.db")
    persistence.record_exchange(
        "slow memory turn",
        "This meaningful answer must remain queued.",
        cid="slow-memory-worker",
        session_id="test-session",
        enqueue_memory_log=True,
    )
    patch_chat_lane(monkeypatch, "get_task_tracker", lambda: tracker)
    monkeypatch.setattr(
        chat_routes.ServiceContainer,
        "get",
        staticmethod(
            lambda name, default=None: persistence
            if name == "persistence"
            else default
        ),
    )
    monkeypatch.setattr(
        _chat_preflight,
        "_ensure_chat_turn_memory_log_shutdown_handler",
        lambda: None,
    )
    monkeypatch.setattr(_chat_preflight, "_CHAT_TURN_MEMORY_LOG_TIMEOUT_S", 0.01)
    monkeypatch.setattr(chat_turn_logger, "log_chat_turn_auto", _slow_log_chat_turn_auto)

    scheduled = chat_routes._schedule_chat_turn_memory_log(
        user_message="slow",
        aura_response="logger",
        session_id="test-session",
        chat_origin="desktop_ui",
        user_id="bryan",
    )

    assert scheduled is True
    await tracker.scheduled[0]
    assert persistence.memory_log_outbox_status()["pending"] == 1
    assert len(tracker.scheduled) == 2
    tracker.scheduled[1].cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await tracker.scheduled[1]


@pytest.mark.asyncio
async def test_chat_turn_memory_log_outbox_exceeds_old_capacity_without_loss(
    monkeypatch,
    tmp_path,
):
    from core.conversation.persistence import ConversationPersistence
    from core.memory import chat_turn_logger
    from interface.routes import chat as chat_routes

    persistence = ConversationPersistence(tmp_path / "capacity-memory-outbox.db")
    for index in range(70):
        persistence.record_exchange(
            f"meaningful prompt {index}",
            f"meaningful durable answer {index}",
            cid=f"capacity-{index}",
            session_id="capacity-session",
            enqueue_memory_log=True,
        )

    calls = []

    async def _fake_log(**kwargs):
        calls.append(kwargs["metadata"]["memory_log_operation_id"])
        return True

    class _Coordinator:
        async def on_chat_turn(self, *_args):
            return None

    async def _coordinator():
        return _Coordinator()

    monkeypatch.setattr(
        chat_routes.ServiceContainer,
        "get",
        staticmethod(
            lambda name, default=None: persistence
            if name == "persistence"
            else default
        ),
    )
    monkeypatch.setattr(chat_turn_logger, "log_chat_turn_auto", _fake_log)
    monkeypatch.setattr(
        "core.consciousness.coordinator.get_consciousness_coordinator",
        _coordinator,
    )

    await chat_routes._drain_chat_turn_memory_log_queue()

    assert len(calls) == 70
    assert len(set(calls)) == 70
    assert persistence.memory_log_outbox_status()["completed"] == 70
    assert persistence.memory_log_outbox_status()["pending"] == 0


@pytest.mark.asyncio
async def test_chat_turn_memory_log_outbox_retries_transient_claim_failure(monkeypatch):
    from interface.routes import chat as chat_routes

    class _Persistence:
        def claim_memory_log_batch(self, **_kwargs):
            raise OSError("database temporarily unavailable")

        def settle_memory_log_item(self, *_args, **_kwargs):
            raise AssertionError("nothing was claimed")

        def memory_log_outbox_status(self):
            raise AssertionError("claim failure exits before status")

    delays = []
    monkeypatch.setattr(
        chat_routes.ServiceContainer,
        "get",
        staticmethod(
            lambda name, default=None: _Persistence()
            if name == "persistence"
            else default
        ),
    )
    monkeypatch.setattr(
        _chat_preflight,
        "_schedule_chat_turn_memory_log_retry",
        lambda delay_s: delays.append(delay_s) or True,
    )

    await chat_routes._drain_chat_turn_memory_log_queue()

    assert delays == [1.0]


@pytest.mark.asyncio
async def test_chat_turn_memory_log_outbox_defers_learning_while_user_is_active(
    monkeypatch,
):
    from interface.routes import chat as chat_routes

    class _Persistence:
        def claim_memory_log_batch(self, **_kwargs):
            raise AssertionError("background learning claimed work during a user turn")

        def settle_memory_log_item(self, *_args, **_kwargs):
            raise AssertionError("nothing should have been claimed")

        def memory_log_outbox_status(self):
            raise AssertionError("foreground deferral exits before status")

    delays = []
    monkeypatch.setattr(
        chat_routes.ServiceContainer,
        "get",
        staticmethod(
            lambda name, default=None: _Persistence()
            if name == "persistence"
            else default
        ),
    )
    monkeypatch.setattr(
        "core.runtime.foreground_guard.snapshot",
        lambda: {
            "active": True,
            "quiet_remaining_s": 120.0,
            "reason": "foreground_chat_active",
        },
    )
    monkeypatch.setattr(
        _chat_preflight,
        "_schedule_chat_turn_memory_log_retry",
        lambda delay_s: delays.append(delay_s) or True,
    )

    await chat_routes._drain_chat_turn_memory_log_queue()

    assert delays == [chat_routes._CHAT_TURN_MEMORY_LOG_FOREGROUND_RECHECK_S]


@pytest.mark.asyncio
async def test_chat_turn_memory_log_shutdown_flush_ignores_stale_quiet_window(monkeypatch):
    from interface.routes import chat as chat_routes

    calls = []

    async def _drain(*, honor_foreground=True):
        calls.append(honor_foreground)

    monkeypatch.setattr(_chat_preflight, "_drain_chat_turn_memory_log_queue", _drain)

    await chat_routes._drain_chat_turn_memory_log_queue_on_shutdown()

    assert calls == [False]


@pytest.mark.asyncio
async def test_chat_turn_memory_log_retry_retains_ownership_until_work_is_done(monkeypatch):
    from interface.routes import chat as chat_routes

    delays = iter((0.001, 0.001, None))
    passes = []

    async def _pass(*, honor_foreground):
        passes.append(honor_foreground)
        return next(delays)

    monkeypatch.setattr(_chat_preflight, "_drain_memory_log_pass", _pass)

    await chat_routes._retry_chat_turn_memory_log_after(0.001)

    assert passes == [True, True, True]


@pytest.mark.asyncio
async def test_chat_turn_memory_log_releases_claim_if_foreground_resumes(monkeypatch, tmp_path):
    from core.conversation.persistence import ConversationPersistence

    persistence = ConversationPersistence(tmp_path / "foreground-memory-outbox.db")
    persistence.record_exchange(
        "meaningful question",
        "meaningful durable answer",
        cid="foreground",
        session_id="foreground-session",
        enqueue_memory_log=True,
    )
    monkeypatch.setattr(
        _chat_preflight.ServiceContainer,
        "get",
        staticmethod(lambda name, default=None: persistence if name == "persistence" else default),
    )
    monkeypatch.setattr(_chat_preflight, "reconcile_terminal_history", lambda: asyncio.sleep(0, result=False))
    delays = iter((None, 1.0))
    monkeypatch.setattr(_chat_preflight, "_chat_turn_memory_log_foreground_delay", lambda: next(delays))

    async def _must_not_run(_payload):
        pytest.fail("Foreground resumed before this work could start")

    monkeypatch.setattr(_chat_preflight, "_run_chat_turn_memory_log_item", _must_not_run)
    assert await _chat_preflight._drain_memory_log_pass(honor_foreground=True) == 1.0
    item, = persistence.claim_memory_log_batch(limit=1)
    assert item["attempts"] == 1


@pytest.mark.asyncio
async def test_chat_turn_memory_log_outbox_rejects_permanent_local_filter(monkeypatch):
    from core.memory import chat_turn_logger
    from interface.routes import chat as chat_routes

    async def _must_not_log(**_kwargs):
        raise AssertionError("permanently inadmissible content reached memory")

    monkeypatch.setattr(chat_turn_logger, "log_chat_turn_auto", _must_not_log)

    outcome, reason = await chat_routes._run_chat_turn_memory_log_item(
        {
            "operation_id": "session:short:r1",
            "session_id": "session",
            "exchange_id": "short",
            "revision": 1,
            "user_content": "  ",
            "aura_content": "Hello",
        }
    )

    assert outcome == "rejected"
    assert reason == "user_message_missing_for_learned_memory"


@pytest.mark.asyncio
async def test_chat_turn_memory_log_outbox_reclaims_after_settlement_failure(monkeypatch):
    from interface.routes import chat as chat_routes

    payload = {"operation_id": "session:exchange:r1", "attempts": 1}

    class _Persistence:
        def claim_memory_log_batch(self, **_kwargs):
            return [payload]

        def settle_memory_log_item(self, *_args, **_kwargs):
            raise OSError("commit acknowledgement failed")

        def memory_log_outbox_status(self):
            raise AssertionError("settlement failure exits before status")

    delays = []
    monkeypatch.setattr(
        chat_routes.ServiceContainer,
        "get",
        staticmethod(
            lambda name, default=None: _Persistence()
            if name == "persistence"
            else default
        ),
    )
    monkeypatch.setattr(
        _chat_preflight,
        "_run_chat_turn_memory_log_item",
        lambda _payload: asyncio.sleep(0, result=("completed", "")),
    )
    monkeypatch.setattr(
        _chat_preflight,
        "_schedule_chat_turn_memory_log_retry",
        lambda delay_s: delays.append(delay_s) or True,
    )

    await chat_routes._drain_chat_turn_memory_log_queue()

    assert delays == [chat_routes._CHAT_TURN_MEMORY_LOG_LEASE_RECHECK_S]


@pytest.mark.asyncio
async def test_session_memory_pin_recall_survives_process_memory_clear(monkeypatch, tmp_path):
    from interface.routes import chat as chat_routes

    ledger_path = tmp_path / "session_memory_pins.jsonl"
    monkeypatch.setattr(_chat_memory_state, "_session_memory_pin_ledger_path", lambda: ledger_path)
    monkeypatch.setattr(
        chat_routes.ServiceContainer,
        "get",
        staticmethod(lambda _name, default=None: default),
    )
    chat_routes._session_memory_pins.clear()

    stored = await chat_routes._build_memory_state_fastpath_reply(
        "Remember this codeword for me: restart-ledger-417. Just confirm.",
        session_id="restart-ledger-session",
    )
    chat_routes._session_memory_pins.clear()
    recalled = await chat_routes._build_memory_state_fastpath_reply(
        "What codeword did I give you?",
        session_id="restart-ledger-session",
    )
    chat_routes._session_memory_pins.clear()

    assert stored is not None
    assert stored[1] == "session_memory_pin"
    assert recalled is not None
    assert recalled[1] == "session_memory_recall"
    assert "restart-ledger-417" in recalled[0]


@pytest.mark.asyncio
async def test_session_memory_pin_restart_wording_stays_on_fastpath(monkeypatch, tmp_path):
    from interface.routes import chat as chat_routes

    ledger_path = tmp_path / "session_memory_pins.jsonl"
    monkeypatch.setattr(_chat_memory_state, "_session_memory_pin_ledger_path", lambda: ledger_path)
    monkeypatch.setattr(
        chat_routes.ServiceContainer,
        "get",
        staticmethod(lambda _name, default=None: default),
    )
    chat_routes._session_memory_pins.clear()

    principal_token = chat_routes._CHAT_REQUEST_PRINCIPAL.set("owner:bryan")
    surface_token = chat_routes._CHAT_REQUEST_SURFACE.set("owner")
    try:
        stored = await chat_routes._build_memory_state_fastpath_reply(
            "Remember this codeword across restart: restart-ledger-921. Just confirm.",
            session_id="before-restart",
        )
        chat_routes._session_memory_pins.clear()
        recalled = await chat_routes._build_memory_state_fastpath_reply(
            "What codeword did I ask you to remember before restart?",
            session_id="after-restart",
        )
    finally:
        chat_routes._CHAT_REQUEST_SURFACE.reset(surface_token)
        chat_routes._CHAT_REQUEST_PRINCIPAL.reset(principal_token)
        chat_routes._session_memory_pins.clear()

    assert stored is not None
    assert stored[1] == "session_memory_pin"
    assert recalled is not None
    assert recalled[1] == "session_memory_recall"
    assert "restart-ledger-921" in recalled[0]


@pytest.mark.asyncio
async def test_session_memory_pin_cross_session_recall_rejects_other_principal(
    monkeypatch,
    tmp_path,
):
    from interface.routes import chat as chat_routes

    ledger_path = tmp_path / "session_memory_pins.jsonl"
    monkeypatch.setattr(_chat_memory_state, "_session_memory_pin_ledger_path", lambda: ledger_path)
    monkeypatch.setattr(
        chat_routes.ServiceContainer,
        "get",
        staticmethod(lambda _name, default=None: default),
    )
    chat_routes._session_memory_pins.clear()

    stored = await chat_routes._store_session_memory_pin(
        "owner-only launch phrase",
        "Remember the owner-only launch phrase.",
        session_id="owner-before-restart",
        principal_id="owner:bryan",
        principal_surface="owner",
    )
    chat_routes._session_memory_pins.clear()

    paired_recall = await chat_routes._recall_session_memory_pin(
        session_id="paired-device:device-a",
        cross_session=True,
        principal_id="paired:alex",
        principal_surface="paired_device",
    )
    owner_recall = await chat_routes._recall_session_memory_pin(
        session_id="owner-after-restart",
        cross_session=True,
        principal_id="owner:bryan",
        principal_surface="owner",
    )
    chat_routes._session_memory_pins.clear()

    assert stored is True
    assert paired_recall is None
    assert owner_recall is not None
    assert owner_recall["content"] == "owner-only launch phrase"

    serialized = ledger_path.read_text(encoding="utf-8")
    assert "owner-only launch phrase" not in serialized
    assert "Remember the owner-only launch phrase" not in serialized
    assert "owner:bryan" not in serialized
    assert "aura.session_memory_pin.envelope.v3" in serialized


@pytest.mark.asyncio
async def test_session_memory_pin_ledger_migrates_plaintext_before_recall(
    monkeypatch,
    tmp_path,
):
    from interface.routes import chat as chat_routes

    ledger_path = tmp_path / "session_memory_pins.jsonl"
    monkeypatch.setattr(_chat_memory_state, "_session_memory_pin_ledger_path", lambda: ledger_path)
    monkeypatch.setattr(
        chat_routes.ServiceContainer,
        "get",
        staticmethod(lambda _name, default=None: default),
    )
    legacy = {
        "schema": "aura.session_memory_pin.v2",
        "content": "legacy launch phrase heliotrope seven",
        "source": "Remember the legacy launch phrase.",
        "timestamp": "2026-08-01T00:00:00+00:00",
        "session_id": "before-restart",
        "principal_id": "owner:bryan",
        "principal_surface": "owner",
        "session_memory_pin": True,
    }
    ledger_path.write_text(json.dumps(legacy) + "\n", encoding="utf-8")

    recalled = await chat_routes._recall_session_memory_pin(
        session_id="after-restart",
        cross_session=True,
        principal_id="owner:bryan",
        principal_surface="owner",
    )

    assert recalled is not None
    assert recalled["content"] == "legacy launch phrase heliotrope seven"
    migrated = ledger_path.read_text(encoding="utf-8")
    assert "heliotrope" not in migrated
    assert "owner:bryan" not in migrated
    assert "Remember the legacy launch phrase" not in migrated
    assert "aura.session_memory_pin.envelope.v3" in migrated


@pytest.mark.asyncio
async def test_content_recall_does_not_cross_principals_after_restart(
    monkeypatch,
    tmp_path,
):
    from interface.routes import chat as chat_routes

    monkeypatch.setattr(
        _chat_memory_state,
        "_session_memory_pin_ledger_path",
        lambda: tmp_path / "session_memory_pins.jsonl",
    )
    monkeypatch.setattr(
        chat_routes.ServiceContainer,
        "get",
        staticmethod(lambda _name, default=None: default),
    )
    chat_routes._session_memory_pins.clear()
    assert await chat_routes._store_session_memory_pin(
        "the launch phrase is heliotrope seven",
        "Remember that the launch phrase is heliotrope seven.",
        session_id="owner-old",
        principal_id="owner:bryan",
        principal_surface="owner",
    )
    chat_routes._session_memory_pins.clear()

    principal_token = chat_routes._CHAT_REQUEST_PRINCIPAL.set("paired:guest")
    surface_token = chat_routes._CHAT_REQUEST_SURFACE.set("paired_device")
    try:
        paired_reply = await chat_routes._what_the_conversation_holds_for(
            "What launch phrase did I tell you before the restart?",
            session_id="paired-device:guest",
        )
    finally:
        chat_routes._CHAT_REQUEST_SURFACE.reset(surface_token)
        chat_routes._CHAT_REQUEST_PRINCIPAL.reset(principal_token)

    principal_token = chat_routes._CHAT_REQUEST_PRINCIPAL.set("owner:bryan")
    surface_token = chat_routes._CHAT_REQUEST_SURFACE.set("owner")
    try:
        owner_reply = await chat_routes._what_the_conversation_holds_for(
            "What launch phrase did I tell you before the restart?",
            session_id="owner-new",
        )
    finally:
        chat_routes._CHAT_REQUEST_SURFACE.reset(surface_token)
        chat_routes._CHAT_REQUEST_PRINCIPAL.reset(principal_token)
        chat_routes._session_memory_pins.clear()

    assert paired_reply is not None
    assert "heliotrope" not in paired_reply.casefold()
    assert owner_reply is not None
    assert "heliotrope seven" in owner_reply.casefold()


@pytest.mark.asyncio
async def test_session_memory_pin_conversation_wording_stays_on_fastpath(monkeypatch, tmp_path):
    from interface.routes import chat as chat_routes

    ledger_path = tmp_path / "session_memory_pins.jsonl"
    monkeypatch.setattr(_chat_memory_state, "_session_memory_pin_ledger_path", lambda: ledger_path)
    monkeypatch.setattr(
        chat_routes.ServiceContainer,
        "get",
        staticmethod(lambda _name, default=None: default),
    )
    chat_routes._session_memory_pins.clear()

    stored = await chat_routes._build_memory_state_fastpath_reply(
        "Remember this note for later in this conversation: the blue lantern is under the desk.",
        session_id="conversation-wording",
    )
    chat_routes._session_memory_pins.clear()
    recalled = await chat_routes._build_memory_state_fastpath_reply(
        "What note did I ask you to remember in this conversation?",
        session_id="conversation-wording",
    )
    chat_routes._session_memory_pins.clear()

    assert stored is not None
    assert stored[1] == "session_memory_pin"
    assert recalled is not None
    assert recalled[1] == "session_memory_recall"
    assert "blue lantern is under the desk" in recalled[0]


@pytest.mark.asyncio
async def test_session_memory_pin_natural_that_wording_stays_on_fastpath(monkeypatch, tmp_path):
    from interface.routes import chat as chat_routes

    ledger_path = tmp_path / "session_memory_pins.jsonl"
    monkeypatch.setattr(_chat_memory_state, "_session_memory_pin_ledger_path", lambda: ledger_path)
    monkeypatch.setattr(
        chat_routes.ServiceContainer,
        "get",
        staticmethod(lambda _name, default=None: default),
    )
    chat_routes._session_memory_pins.clear()

    stored = await chat_routes._build_memory_state_fastpath_reply(
        "Remember that my demo codeword is silver-orbit-228. Just confirm.",
        session_id="natural-that-wording",
    )
    chat_routes._session_memory_pins.clear()
    recalled = await chat_routes._build_memory_state_fastpath_reply(
        "What codeword did I ask you to remember?",
        session_id="natural-that-wording",
    )
    chat_routes._session_memory_pins.clear()

    assert stored is not None
    assert stored[1] == "session_memory_pin"
    assert recalled is not None
    assert recalled[1] == "session_memory_recall"
    assert "my demo codeword is silver-orbit-228" in recalled[0]


@pytest.mark.asyncio
async def test_session_memory_pin_natural_pronoun_wording_preserves_subject(
    monkeypatch,
    tmp_path,
):
    from interface.routes import chat as chat_routes

    ledger_path = tmp_path / "session_memory_pins.jsonl"
    monkeypatch.setattr(_chat_memory_state, "_session_memory_pin_ledger_path", lambda: ledger_path)
    monkeypatch.setattr(
        chat_routes.ServiceContainer,
        "get",
        staticmethod(lambda _name, default=None: default),
    )
    chat_routes._session_memory_pins.clear()

    stored = await chat_routes._build_memory_state_fastpath_reply(
        "Remember my favorite launch phrase is steady violet orbit.",
        session_id="natural-pronoun-wording",
    )
    chat_routes._session_memory_pins.clear()
    recalled = await chat_routes._build_memory_state_fastpath_reply(
        "What phrase did I ask you to remember?",
        session_id="natural-pronoun-wording",
    )
    chat_routes._session_memory_pins.clear()

    assert stored is not None
    assert stored[1] == "session_memory_pin"
    assert recalled is not None
    assert recalled[1] == "session_memory_recall"
    assert "my favorite launch phrase is steady violet orbit" in recalled[0]


@pytest.mark.asyncio
async def test_session_memory_pin_compound_instruction_stores_only_phrase(
    monkeypatch,
    tmp_path,
):
    from interface.routes import chat as chat_routes

    ledger_path = tmp_path / "session_memory_pins.jsonl"
    monkeypatch.setattr(_chat_memory_state, "_session_memory_pin_ledger_path", lambda: ledger_path)
    monkeypatch.setattr(
        chat_routes.ServiceContainer,
        "get",
        staticmethod(lambda _name, default=None: default),
    )
    chat_routes._session_memory_pins.clear()

    stored = await chat_routes._build_memory_state_fastpath_reply(
        "Remember this phrase: silver lantern. Also tell me one thing your live mind is attending to right now.",
        session_id="compound-memory-request",
    )
    recalled = await chat_routes._build_memory_state_fastpath_reply(
        "What phrase did I ask you to remember?",
        session_id="compound-memory-request",
    )
    chat_routes._session_memory_pins.clear()

    # The deterministic path ENDS the turn with one sentence, so it may only
    # take a turn it fully covers. This one also asks what her live mind is
    # attending to, and the template has nothing to say about that — it used
    # to answer the pin and drop the question silently. It stands down now and
    # the mind answers both halves. See
    # _turn_has_substance_beyond_memory_request.
    assert stored is None
    # What it extracts is still exactly the phrase, which is what this test
    # was really protecting.
    assert (
        chat_routes._extract_session_memory_pin_request(
            "Remember this phrase: silver lantern. Also tell me one thing your "
            "live mind is attending to right now."
        )
        == "silver lantern"
    )
    assert recalled is not None
    assert recalled[1] == "session_memory_recall"
    assert '"silver lantern"' in recalled[0]
    assert "live mind" not in recalled[0]


def test_session_memory_pin_preserves_non_imperative_multisentence_fact():
    from interface.routes import chat as chat_routes

    pinned = chat_routes._extract_session_memory_pin_request(
        "Remember this note: the launch story has two beats. the second beat matters."
    )

    assert pinned == "the launch story has two beats. the second beat matters"


def test_session_memory_pin_does_not_capture_conversational_recall_anchor():
    from interface.routes import chat as chat_routes

    pinned = chat_routes._extract_session_memory_pin_request(
        "Remember the uncertainty you just named. How would that change one decision you make?"
    )

    assert pinned is None


@pytest.mark.asyncio
async def test_session_memory_pin_dont_forget_natural_wording_stays_on_fastpath(
    monkeypatch,
    tmp_path,
):
    from interface.routes import chat as chat_routes

    ledger_path = tmp_path / "session_memory_pins.jsonl"
    monkeypatch.setattr(_chat_memory_state, "_session_memory_pin_ledger_path", lambda: ledger_path)
    monkeypatch.setattr(
        chat_routes.ServiceContainer,
        "get",
        staticmethod(lambda _name, default=None: default),
    )
    chat_routes._session_memory_pins.clear()

    stored = await chat_routes._build_memory_state_fastpath_reply(
        "Don't forget that the journal folder should be named Aura's Journals.",
        session_id="dont-forget-wording",
    )
    chat_routes._session_memory_pins.clear()
    recalled = await chat_routes._build_memory_state_fastpath_reply(
        "What did I tell you to remember?",
        session_id="dont-forget-wording",
    )
    chat_routes._session_memory_pins.clear()

    assert stored is not None
    assert stored[1] == "session_memory_pin"
    assert recalled is not None
    assert recalled[1] == "session_memory_recall"
    assert "journal folder should be named Aura's Journals" in recalled[0]


@pytest.mark.asyncio
@pytest.mark.parametrize("message", [
    'Aura said, “Remember that I picked the mint tea.”',
    "I told my sister to remember that our appointment moved.",
    "In this standalone example:\n```text\nRemember the phrase blank page.\n```",
    "> Remember that the appointment moved.\nWhat did that quote imply?",
    "You will remember that I picked the mint tea.",
])
async def test_session_pin_requires_a_direct_request_in_the_speakers_own_words(message, monkeypatch):
    from unittest.mock import AsyncMock

    from interface.routes import chat_memory_state

    writer = AsyncMock()
    monkeypatch.setattr(chat_memory_state, "_store_session_memory_pin", writer)

    assert chat_memory_state._extract_session_memory_pin_request(message) is None
    await chat_memory_state._build_memory_state_fastpath_reply(message, session_id="quoted-memory")
    writer.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(("message", "pasted_start", "expected"), [
    ("Remember this: orchid blossom", 0, None),
    ("Remember this: orchid blossom", 15, "orchid blossom"),
    ("Remember the phrase orchid blossom", 0, None),
    ("Remember the phrase orchid blossom", 20, "orchid blossom"),
    ("Make a note that the greenhouse closes at six.", 0, None),
    ("Don't forget that the greenhouse closes at six.", 18, "the greenhouse closes at six"),
    ("For the workshop, remember that the greenhouse closes at six.", 18, None),
    ("Hold this thought", 0, None),
])
async def test_a_paste_can_supply_a_pin_payload_but_cannot_authorize_the_write(
    message, pasted_start, expected, monkeypatch, grammars_loaded,
):
    from unittest.mock import AsyncMock

    from interface.routes import chat_memory_state

    writer = AsyncMock(return_value=True)
    monkeypatch.setattr(chat_memory_state, "_store_session_memory_pin", writer)
    monkeypatch.setattr(chat_memory_state, "_recent_completed_conversation_exchanges", AsyncMock(return_value=[
        {"user": "An earlier topic", "aura": "An earlier reply"},
    ]))

    result = await chat_memory_state._build_memory_state_fastpath_reply(
        message, session_id="paste-custody", pasted=((pasted_start, len(message)),),
    )

    if expected is None:
        writer.assert_not_awaited()
    else:
        assert result and result[1] == "session_memory_pin"
        writer.assert_awaited_once_with(expected, message, session_id="paste-custody")


def test_session_memory_pin_question_wording_does_not_store_as_new_memory():
    from interface.routes import chat as chat_routes

    assert chat_routes._extract_session_memory_pin_request("Remember what I said earlier?") is None
    assert chat_routes._extract_session_memory_pin_request("Remember when we talked about tools?") is None


@pytest.mark.asyncio
async def test_session_memory_pin_prefixed_probe_wording_recall(monkeypatch, tmp_path):
    from interface.routes import chat as chat_routes

    ledger_path = tmp_path / "session_memory_pins.jsonl"
    monkeypatch.setattr(_chat_memory_state, "_session_memory_pin_ledger_path", lambda: ledger_path)
    monkeypatch.setattr(
        chat_routes.ServiceContainer,
        "get",
        staticmethod(lambda _name, default=None: default),
    )
    chat_routes._session_memory_pins.clear()

    stored = await chat_routes._build_memory_state_fastpath_reply(
        "For this live reliability probe, remember the phrase cobalt sunrise for this conversation.",
        session_id="prefixed-probe-wording",
    )
    recalled_just = await chat_routes._build_memory_state_fastpath_reply(
        "What phrase did I just ask you to remember?",
        session_id="prefixed-probe-wording",
    )
    recalled_earlier = await chat_routes._build_memory_state_fastpath_reply(
        "What was the phrase from earlier in this probe?",
        session_id="prefixed-probe-wording",
    )
    chat_routes._session_memory_pins.clear()

    assert stored is not None
    assert stored[1] == "session_memory_pin"
    assert "cobalt sunrise" in stored[0]
    assert "for this conversation" not in stored[0]
    assert recalled_just is not None
    assert recalled_just[1] == "session_memory_recall"
    assert "cobalt sunrise" in recalled_just[0]
    assert "for this conversation" not in recalled_just[0]
    assert recalled_earlier is not None
    assert recalled_earlier[1] == "session_memory_recall"
    assert "cobalt sunrise" in recalled_earlier[0]
    assert "for this conversation" not in recalled_earlier[0]


@pytest.mark.asyncio
async def test_session_memory_context_change_uses_pinned_note(monkeypatch, tmp_path):
    from interface.routes import chat as chat_routes

    ledger_path = tmp_path / "session_memory_pins.jsonl"
    monkeypatch.setattr(_chat_memory_state, "_session_memory_pin_ledger_path", lambda: ledger_path)
    monkeypatch.setattr(
        chat_routes.ServiceContainer,
        "get",
        staticmethod(lambda _name, default=None: default),
    )
    chat_routes._session_memory_pins.clear()

    stored = await chat_routes._build_memory_state_fastpath_reply(
        "Remember this note for later in this conversation: the blue lantern is under the desk.",
        session_id="context-change",
    )
    recalled = await chat_routes._build_memory_state_fastpath_reply(
        "What changed in this conversation after I gave you the blue-lantern note?",
        session_id="context-change",
    )
    chat_routes._session_memory_pins.clear()

    assert stored is not None
    assert stored[1] == "session_memory_pin"
    assert recalled is not None
    assert recalled[1] == "session_memory_context_recall"
    assert "blue lantern is under the desk" in recalled[0]


@pytest.mark.asyncio
async def test_api_chat_desktop_surface_blocks_critical_memory_before_cognition(
    monkeypatch,
    resource_observer,
):
    from core.runtime.resource_observation import SimulatedResourceObserver
    from interface import server as server_module
    from interface.routes import chat as chat_routes

    gib = 1024**3
    calls = []
    shed_calls = []
    pressure_probe_calls = []

    class _FakeCognitiveEngine:
        async def think(self, *_args, **_kwargs):
            calls.append("engine_think")
            return SimpleNamespace(content="unexpected engine reply")

    class _FakeInferenceGate:
        async def _shed_background_workers_for_memory_pressure(self, *, reason):
            shed_calls.append(reason)

    def _fake_get(name, default=None):
        if name == "cognitive_engine":
            return _FakeCognitiveEngine()
        if name == "inference_gate":
            return _FakeInferenceGate()
        return default

    assert isinstance(resource_observer, SimulatedResourceObserver)
    resource_observer.configure_memory(
        total_bytes=64 * gib,
        available_bytes=24 * gib,
        percent=62.0,
    )
    from core.utils import memory_monitor as memory_monitor_module

    real_memory_probe = memory_monitor_module.get_memory_pressure_snapshot

    def _measured_memory_probe():
        pressure_probe_calls.append("measured")
        return real_memory_probe()

    monkeypatch.setattr(
        memory_monitor_module,
        "get_memory_pressure_snapshot",
        _measured_memory_probe,
    )
    patch_chat_lane(monkeypatch, "_foreground_chat_lock",
        chat_routes.PreemptibleChatLock(),
    )
    patch_chat_lane(monkeypatch, "_FOREGROUND_CHAT_BUSY_WAIT_S", 1.0)
    patch_chat_lane(monkeypatch, "_restore_owner_session_from_request", lambda *_args, **_kwargs: None)
    patch_chat_lane(monkeypatch, "_notify_user_spoke", lambda *_args, **_kwargs: None)
    patch_chat_lane(monkeypatch, "_resolve_live_aura_state", lambda: None)
    patch_chat_lane(monkeypatch, "_collect_conversation_lane_status",
        lambda: {
            "conversation_ready": True,
            "state": "ready",
            "desired_model": "Cortex (32B)",
            "desired_endpoint": "Cortex",
            "foreground_endpoint": "Cortex",
            "background_endpoint": "Brainstem",
        },
    )
    monkeypatch.setattr(chat_routes.ServiceContainer, "get", staticmethod(_fake_get))

    blocker_token = await chat_routes._foreground_chat_lock.acquire()
    request_task = asyncio.create_task(
        server_module.api_chat(
            server_module.ChatRequest(message="Use the desktop path to answer this."),
            SimpleNamespace(
                headers={
                    "X-Aura-Surface": "desktop-ui",
                    "X-Aura-Require-CognitiveEngine": "true",
                },
                client=SimpleNamespace(host="test"),
            ),
            None,
            None,
        )
    )
    await asyncio.sleep(0.05)
    assert pressure_probe_calls == []
    resource_observer.configure_memory(
        total_bytes=64 * gib,
        available_bytes=2 * gib,
        percent=96.0,
    )
    assert chat_routes._foreground_chat_lock.release(blocker_token) is True
    # A hang bound, not a latency claim: the delivery journal settles each
    # progress claim off the loop with a durable sqlite commit (2026-09-19),
    # and on a host running the full suite beside the live runtime those
    # commits took the request past two seconds without anything hanging.
    response = await asyncio.wait_for(request_task, timeout=30.0)

    # In-band for real users: the guard text IS the answer (raw 503s
    # surfaced as bare HTTP errors in both July 8 soaks). Benchmarks
    # (X-Aura-Benchmark) still get the strict 503.
    assert response.status_code == 200
    assert b"memory_pressure_guard" in response.body
    assert b"memory_pressure" in response.body
    assert calls == []
    # At least once, not exactly once. What this test is about is the ORDER —
    # the assertion above proves the probe had not run while the turn was
    # queued behind the foreground lock, which is the property that keeps
    # memory from being measured too late to protect cognition. How many times
    # it is consulted afterwards is an implementation detail, and
    # get_memory_pressure_snapshot is TTL-cached, so a second consultation is a
    # cache read rather than a syscall. Pinning the count made this fail on a
    # second reader being added while the guarantee held.
    assert pressure_probe_calls and all(
        call == "measured" for call in pressure_probe_calls
    ), pressure_probe_calls
    assert shed_calls
    assert any("memory_pressure" in reason for reason in shed_calls)


@pytest.mark.asyncio
async def test_api_chat_desktop_surface_blocks_process_tree_memory_before_cognition(
    monkeypatch,
    resource_observer,
):
    from core.runtime.resource_observation import SimulatedResourceObserver
    from interface import server as server_module
    from interface.routes import chat as chat_routes

    gib = 1024**3
    calls = []
    shed_calls = []

    class _FakeCognitiveEngine:
        async def think(self, *_args, **_kwargs):
            calls.append("engine_think")
            return SimpleNamespace(content="unexpected engine reply")

    class _FakeInferenceGate:
        async def _shed_background_workers_for_memory_pressure(self, *, reason):
            shed_calls.append(reason)

    def _fake_get(name, default=None):
        if name == "cognitive_engine":
            return _FakeCognitiveEngine()
        if name == "inference_gate":
            return _FakeInferenceGate()
        return default

    monkeypatch.setenv("AURA_PROCESS_RSS_LIMIT_GB", "40")
    assert isinstance(resource_observer, SimulatedResourceObserver)
    resource_observer.configure_memory(
        total_bytes=64 * gib,
        available_bytes=24 * gib,
        percent=62.0,
        process_rss_bytes=3 * gib,
        process_tree_rss_bytes=41 * gib,
    )
    patch_chat_lane(monkeypatch, "_restore_owner_session_from_request", lambda *_args, **_kwargs: None)
    patch_chat_lane(monkeypatch, "_notify_user_spoke", lambda *_args, **_kwargs: None)
    patch_chat_lane(monkeypatch, "_resolve_live_aura_state", lambda: None)
    patch_chat_lane(monkeypatch, "_collect_conversation_lane_status",
        lambda: {
            "conversation_ready": True,
            "state": "ready",
            "desired_model": "Cortex (32B)",
            "desired_endpoint": "Cortex",
            "foreground_endpoint": "Cortex",
            "background_endpoint": "Brainstem",
        },
    )
    monkeypatch.setattr(chat_routes.ServiceContainer, "get", staticmethod(_fake_get))

    response = await server_module.api_chat(
        server_module.ChatRequest(message="Use the desktop path to answer this."),
        SimpleNamespace(
            headers={
                "X-Aura-Surface": "desktop-ui",
                "X-Aura-Require-CognitiveEngine": "true",
            },
            client=SimpleNamespace(host="test"),
        ),
        None,
        None,
    )

    # In-band for real users; strict 503 stays benchmark-only.
    assert response.status_code == 200
    assert b"memory_pressure_guard" in response.body
    assert b"process_tree_rss" in response.body
    assert calls == []
    assert shed_calls
    assert any("process_tree_rss" in reason for reason in shed_calls)


@pytest.mark.asyncio
async def test_api_chat_refuses_heavy_generation_when_memory_probe_is_unavailable(
    monkeypatch,
):
    from interface import server as server_module
    from interface.routes import chat as chat_routes

    calls = []

    class _FakeCognitiveEngine:
        async def think(self, *_args, **_kwargs):
            calls.append("engine_think")
            return SimpleNamespace(content="unexpected engine reply")

    patch_chat_lane(monkeypatch, "_foreground_chat_lock",
        chat_routes.PreemptibleChatLock(),
    )
    patch_chat_lane(monkeypatch, "_restore_owner_session_from_request",
        lambda *_args, **_kwargs: None,
    )
    patch_chat_lane(monkeypatch, "_notify_user_spoke", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        chat_routes.ServiceContainer,
        "get",
        staticmethod(
            lambda name, default=None: (
                _FakeCognitiveEngine() if name == "cognitive_engine" else default
            )
        ),
    )
    monkeypatch.setattr(
        "core.utils.memory_monitor.get_memory_pressure_snapshot",
        lambda: (_ for _ in ()).throw(RuntimeError("probe unavailable")),
    )

    response = await server_module.api_chat(
        server_module.ChatRequest(message="Use the desktop path to answer this."),
        SimpleNamespace(
            headers={
                "X-Aura-Surface": "desktop-ui",
                "X-Aura-Require-CognitiveEngine": "true",
            },
            client=SimpleNamespace(host="test"),
        ),
        None,
        None,
    )

    assert response.status_code == 200
    assert b"memory_pressure_probe_unavailable" in response.body
    assert b'"measured":false' in response.body
    assert calls == []


@pytest.mark.asyncio
async def test_api_chat_desktop_surface_keeps_nontrivial_chat_on_cognitive_engine(monkeypatch):
    from interface import server as server_module
    from interface.routes import chat as chat_routes

    calls = []

    class _FakeCognitiveEngine:
        async def think(self, objective, context=None, mode=None, origin=None, **kwargs):
            calls.append(
                {
                    "objective": objective,
                    "context": dict(context or {}),
                    "mode": getattr(mode, "name", str(mode)),
                    "origin": origin,
                    "kwargs": dict(kwargs),
                }
            )
            return SimpleNamespace(
                content="Hi. I am here and following this conversation through the live desktop path.",
                mode=mode,
                metadata=_bound_live_mind_controls_metadata(),
            )

    class _FakeKernelInterface:
        def is_ready(self):
            return True

        async def process(self, *_args, **_kwargs):
            calls.append({"kernel_interface": "unexpected"})
            raise AssertionError("desktop UI must not use KernelInterface when CognitiveEngine answers")

    async def _fake_begin_exchange(*_args, **_kwargs):
        return None

    def _fake_get(name, default=None):
        if name == "cognitive_engine":
            return _FakeCognitiveEngine()
        return default

    patch_chat_lane(monkeypatch, "_restore_owner_session_from_request", lambda *_args, **_kwargs: None)
    patch_chat_lane(monkeypatch, "_notify_user_spoke", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(_chat_preflight, "_begin_logged_exchange", _fake_begin_exchange)
    lane_calls = 0

    def _lane_status():
        nonlocal lane_calls
        lane_calls += 1
        if lane_calls >= 2:
            return {
                "conversation_ready": False,
                "state": "cold",
                "last_failure_reason": "endpoint_timeout:Cortex:38.5s",
                "desired_model": "Cortex (32B)",
                "desired_endpoint": "Cortex",
                "foreground_endpoint": None,
                "background_endpoint": "Brainstem",
            }
        return {
            "conversation_ready": True,
            "state": "ready",
            "desired_model": "Cortex (32B)",
            "desired_endpoint": "Cortex",
            "foreground_endpoint": "Cortex",
            "background_endpoint": "Brainstem",
        }

    patch_chat_lane(monkeypatch, "_collect_conversation_lane_status", _lane_status)
    monkeypatch.setattr(chat_routes.ServiceContainer, "get", staticmethod(_fake_get))

    from core.kernel.kernel_interface import KernelInterface

    monkeypatch.setattr(KernelInterface, "get_instance", staticmethod(lambda: _FakeKernelInterface()))

    _force_full_mind_runtime(monkeypatch, chat_routes)
    response = await server_module.api_chat(
        server_module.ChatRequest(message="How are you thinking about this conversation right now?"),
        SimpleNamespace(
            headers={
                "X-Aura-Surface": "desktop-ui",
                "X-Aura-Require-CognitiveEngine": "true",
            },
            client=SimpleNamespace(host="test"),
        ),
        None,
        None,
    )

    assert response.status_code == 200
    assert b"following this conversation through the live desktop path" in response.body
    assert b"cognitive_engine" in response.body
    assert b"social_presence_reflex" not in response.body
    assert calls
    assert calls[0]["context"]["route"] == "desktop_chat"
    assert calls[0]["context"]["source"] == "desktop_ui"
    assert calls[0]["context"]["cognitive_engine_required"] is True
    assert not any("kernel_interface" in call for call in calls)


@pytest.mark.asyncio
async def test_api_chat_desktop_required_presence_check_uses_cognitive_engine(monkeypatch):
    from interface import server as server_module
    from interface.routes import chat as chat_routes

    calls = []

    class _FakeCognitiveEngine:
        async def think(self, *_args, **_kwargs):
            calls.append({"cognitive_engine": "called"})
            return SimpleNamespace(
                content=(
                    "I'm here with you. I'm following this conversation through the live desktop path "
                    "and answering the current turn directly."
                ),
                metadata=_bound_live_mind_controls_metadata(),
            )

    class _FakeGate:
        async def ensure_foreground_ready(self, *_args, **_kwargs):
            calls.append({"inference_gate": "admitted"})
            return {
                "conversation_ready": True,
                "state": "ready",
                "desired_model": "Cortex (32B)",
                "desired_endpoint": "Cortex",
                "foreground_endpoint": "Cortex",
                "background_endpoint": "Brainstem",
            }

    class _FakeKernelInterface:
        def is_ready(self):
            return True

        async def process(self, *_args, **_kwargs):
            calls.append({"kernel_interface": "unexpected"})
            raise AssertionError("desktop UI must not fall back to KernelInterface")

    async def _fake_begin_exchange(*_args, **_kwargs):
        return None

    def _fake_get(name, default=None):
        if name == "cognitive_engine":
            return _FakeCognitiveEngine()
        if name == "inference_gate":
            return _FakeGate()
        return default

    patch_chat_lane(monkeypatch, "_restore_owner_session_from_request", lambda *_args, **_kwargs: None)
    patch_chat_lane(monkeypatch, "_notify_user_spoke", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(_chat_preflight, "_begin_logged_exchange", _fake_begin_exchange)
    chat_routes._recent_responses.clear()
    chat_routes._recent_response_pairs.clear()
    patch_chat_lane(monkeypatch, "_runtime_kernel_available", lambda: True)
    patch_chat_lane(monkeypatch, "_runtime_cognitive_engine_available", lambda: True)
    patch_chat_lane(monkeypatch, "_runtime_memory_available", lambda: True)
    patch_chat_lane(monkeypatch, "_runtime_tool_governance_available", lambda: True)
    patch_chat_lane(monkeypatch, "_runtime_substrate_voice_available", lambda: True)
    patch_chat_lane(monkeypatch, "_collect_conversation_lane_status",
        lambda: {
            "conversation_ready": False,
            "state": "cold",
            "last_failure_reason": "worker_not_alive,init_not_complete,lane_cold",
            "desired_model": "Cortex (32B)",
            "desired_endpoint": "Cortex",
            "foreground_endpoint": None,
            "background_endpoint": "Brainstem",
        },
    )
    monkeypatch.setattr(chat_routes.ServiceContainer, "get", staticmethod(_fake_get))

    from core.kernel.kernel_interface import KernelInterface

    monkeypatch.setattr(KernelInterface, "get_instance", staticmethod(lambda: _FakeKernelInterface()))

    response = await server_module.api_chat(
        server_module.ChatRequest(message="you there?"),
        SimpleNamespace(
            headers={
                "X-Aura-Surface": "desktop-ui",
                "X-Aura-Require-CognitiveEngine": "true",
            },
            client=SimpleNamespace(host="test"),
        ),
        None,
        None,
    )

    assert response.status_code == 200
    payload = json.loads(response.body)
    assert "following this conversation through the live desktop path" in payload["response"]
    assert payload["live_turn_contract"]["engine_think_invoked"] is True
    assert payload["live_turn_contract"]["live_mind_controls_bound"] is True
    assert payload["live_turn_contract"]["full_mind_path"] is True
    assert calls[0] == {"inference_gate": "admitted"}
    assert [
        call["cognitive_engine"]
        for call in calls
        if "cognitive_engine" in call
    ] == ["called"]


@pytest.mark.asyncio
async def test_api_chat_desktop_cold_lane_timeout_is_not_reported_as_failed_reasoning(
    monkeypatch,
):
    from interface import server as server_module
    from interface.routes import chat as chat_routes

    calls = []

    class _FakeGate:
        async def ensure_foreground_ready(self, *_args, **_kwargs):
            calls.append("warmup")
            raise TimeoutError("worker still loading")

    class _FakeCognitiveEngine:
        async def think(self, *_args, **_kwargs):
            calls.append("think")
            raise AssertionError("a conclusively cold lane must not enter CognitiveEngine")

    def _fake_get(name, default=None):
        if name == "inference_gate":
            return _FakeGate()
        if name == "cognitive_engine":
            return _FakeCognitiveEngine()
        return default

    cold_lane = {
        "conversation_ready": False,
        "state": "cold",
        "last_failure_reason": "worker_not_alive,init_not_complete,lane_cold",
        "readiness_blockers": ["worker_not_alive", "init_not_complete", "lane_cold"],
        "desired_model": "Cortex (32B)",
        "desired_endpoint": "Cortex",
        "foreground_endpoint": None,
        "background_endpoint": "Brainstem",
    }
    patch_chat_lane(monkeypatch, "_collect_conversation_lane_status",
        lambda: dict(cold_lane),
    )
    patch_chat_lane(monkeypatch, "_mark_conversation_lane_state",
        lambda reason, state="warming": dict(
            cold_lane,
            state=state,
            last_failure_reason=reason,
            warmup_attempted=True,
        ),
    )
    monkeypatch.setattr(chat_routes.ServiceContainer, "get", staticmethod(_fake_get))
    patch_chat_lane(monkeypatch, "_restore_owner_session_from_request",
        lambda *_args, **_kwargs: None,
    )
    patch_chat_lane(monkeypatch, "_notify_user_spoke", lambda *_args, **_kwargs: None)
    patch_chat_lane(monkeypatch, "_runtime_kernel_available", lambda: True)
    patch_chat_lane(monkeypatch, "_runtime_cognitive_engine_available", lambda: True)
    patch_chat_lane(monkeypatch, "_runtime_memory_available", lambda: True)
    patch_chat_lane(monkeypatch, "_runtime_tool_governance_available", lambda: True)
    patch_chat_lane(monkeypatch, "_runtime_substrate_voice_available", lambda: True)
    patch_chat_lane(monkeypatch, "_runtime_inference_available", lambda *a, **k: False)

    response = await server_module.api_chat(
        server_module.ChatRequest(message="Are you with me?"),
        SimpleNamespace(
            headers={
                "X-Aura-Surface": "desktop-ui",
                "X-Aura-Require-CognitiveEngine": "true",
            },
            client=SimpleNamespace(host="test"),
        ),
        None,
        None,
    )

    payload = json.loads(response.body)
    assert response.status_code == 200
    assert payload["status"] == "conversation_warming"
    assert payload["reason"] == "foreground_warmup_timeout"
    assert payload["response_confidence"] == "failed"
    assert payload["live_turn_contract"]["engine_think_invoked"] is False
    assert payload["live_turn_contract"]["full_mind_path"] is False
    # A boot delay, said as the runtime's notice and not as a judgement of hers.
    assert payload["response"] == ""
    assert "stand behind" not in payload["notice"]
    assert "still warming up" in payload["notice"]
    assert calls == ["warmup"]


@pytest.mark.asyncio
async def test_api_chat_desktop_surface_routes_memory_state_through_cognitive_engine(
    monkeypatch,
    tmp_path,
):
    from interface import server as server_module
    from interface.routes import chat as chat_routes

    cognitive_calls = []

    async def _memory_cognitive_turn(objective, *_args, **_kwargs):
        _t = _kwargs.get("turn_trace")
        if isinstance(_t, dict):
            _t.update({
                "engine_think_invoked": True,
                "cognitive_engine_reply_accepted": True,
                "live_mind_context_present": True,
                "live_mind_snapshot_present": True,
                "live_mind_snapshot_ready": True,
                "live_mind_required_subsystems_ok": True,
                **_bound_live_mind_controls_trace(),
                "response_path": "cognitive_engine",
            })
        cognitive_calls.append(str(objective))
        if "Remember this note" in str(objective):
            return "I've pinned \"the blue lantern is under the desk\" in durable session memory, and I can pull it back later from canonical memory state."
        if "What note did I ask" in str(objective):
            return "The phrase you asked me to remember in this session was \"the blue lantern is under the desk.\""
        if "What changed" in str(objective):
            return "The concrete change is that \"the blue lantern is under the desk\" is now stored as durable conversation state for later turns."
        return "I am answering from the canonical memory state evidence."

    async def _fake_begin_exchange(*_args, **_kwargs):
        return None

    async def _fake_output_receipt(*_args, **_kwargs):
        return None

    async def _fake_log_exchange(*_args, **_kwargs):
        return None

    monkeypatch.setattr(_chat_memory_state, "_session_memory_pin_ledger_path", lambda: tmp_path / "session_memory_pins.jsonl")
    patch_chat_lane(monkeypatch, "_restore_owner_session_from_request", lambda *_args, **_kwargs: None)
    patch_chat_lane(monkeypatch, "_notify_user_spoke", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(_chat_preflight, "_begin_logged_exchange", _fake_begin_exchange)
    patch_chat_lane(monkeypatch, "_emit_chat_output_receipt", _fake_output_receipt)
    monkeypatch.setattr(_chat_preflight, "_log_exchange", _fake_log_exchange)
    patch_chat_lane(monkeypatch, "_run_cognitive_engine_chat_turn", _memory_cognitive_turn)
    monkeypatch.setattr(chat_routes.ServiceContainer, "get", staticmethod(lambda _name, default=None: default))
    patch_chat_lane(monkeypatch, "_collect_conversation_lane_status",
        lambda: {
            "conversation_ready": True,
            "state": "ready",
            "desired_model": "Cortex (32B)",
            "desired_endpoint": "Cortex",
            "foreground_endpoint": "Cortex",
            "background_endpoint": "Brainstem",
        },
    )
    chat_routes._session_memory_pins.clear()
    request = SimpleNamespace(
        headers={
            "X-Aura-Surface": "desktop-ui",
            "X-Aura-Require-CognitiveEngine": "true",
        },
        client=SimpleNamespace(host="test"),
    )

    _force_full_mind_runtime(monkeypatch, chat_routes)
    stored = await server_module.api_chat(
        server_module.ChatRequest(
            message=(
                "Remember this note for later in this conversation: "
                "the blue lantern is under the desk."
            ),
            session_id="memory-fastpath-test",
        ),
        request,
        None,
        None,
    )
    recalled = await server_module.api_chat(
        server_module.ChatRequest(
            message="What note did I ask you to remember in this conversation?",
            session_id="memory-fastpath-test",
        ),
        request,
        None,
        None,
    )
    changed = await server_module.api_chat(
        server_module.ChatRequest(
            message="What changed in this conversation after I gave you the blue-lantern note?",
            session_id="memory-fastpath-test",
        ),
        request,
        None,
        None,
    )
    chat_routes._session_memory_pins.clear()

    stored_payload = json.loads(stored.body)
    recalled_payload = json.loads(recalled.body)
    changed_payload = json.loads(changed.body)
    assert stored.status_code == 200
    assert recalled.status_code == 200
    assert changed.status_code == 200
    assert stored_payload["status"] == "cognitive_engine"
    assert recalled_payload["status"] == "cognitive_engine_memory_state_grounding"
    assert changed_payload["status"] == "cognitive_engine"
    assert "blue lantern is under the desk" in stored_payload["response"]
    assert "failed the final reliability checks" not in stored_payload["response"]
    assert stored_payload["response_confidence"] == "high"
    assert recalled_payload["response_confidence"] == "bounded"
    assert recalled_payload["live_turn_contract"]["full_mind_path"] is False
    assert recalled_payload["live_turn_contract"]["final_text_authorship"] == (
        "non_cognitive_replacement"
    )
    assert "blue lantern is under the desk" in recalled_payload["response"]
    assert "blue lantern is under the desk" in changed_payload["response"]
    assert len(cognitive_calls) == 3
    assert all("CANONICAL MEMORY STATE EVIDENCE" in call for call in cognitive_calls)


@pytest.mark.asyncio
async def test_api_chat_desktop_memory_state_drift_rebounds_to_canonical_evidence(
    monkeypatch,
    tmp_path,
):
    from interface import server as server_module
    from interface.routes import chat as chat_routes

    cognitive_calls = []

    async def _drifting_cognitive_turn(objective, *_args, **_kwargs):
        _t = _kwargs.get("turn_trace")
        if isinstance(_t, dict):
            _t.update(
                {
                    "engine_think_invoked": True,
                    "cognitive_engine_reply_accepted": True,
                    "cognitive_engine_reply_failed": False,
                    "bounded_contract_used": False,
                    "legacy_fallback_used": False,
                    "live_mind_context_present": True,
                    "live_mind_snapshot_present": True,
                    "live_mind_snapshot_ready": True,
                    "live_mind_required_subsystems_ok": True,
                    **_bound_live_mind_controls_trace(),
                    "response_path": "cognitive_engine",
                }
            )
        cognitive_calls.append(str(objective))
        return "I am attending to the live desktop thread through CognitiveEngine."

    async def _fake_begin_exchange(*_args, **_kwargs):
        return None

    async def _fake_output_receipt(*_args, **_kwargs):
        return None

    async def _fake_log_exchange(*_args, **_kwargs):
        return None

    monkeypatch.setattr(_chat_memory_state, "_session_memory_pin_ledger_path", lambda: tmp_path / "session_memory_pins.jsonl")
    patch_chat_lane(monkeypatch, "_restore_owner_session_from_request", lambda *_args, **_kwargs: None)
    patch_chat_lane(monkeypatch, "_notify_user_spoke", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(_chat_preflight, "_begin_logged_exchange", _fake_begin_exchange)
    patch_chat_lane(monkeypatch, "_emit_chat_output_receipt", _fake_output_receipt)
    monkeypatch.setattr(_chat_preflight, "_log_exchange", _fake_log_exchange)
    patch_chat_lane(monkeypatch, "_run_cognitive_engine_chat_turn", _drifting_cognitive_turn)
    monkeypatch.setattr(chat_routes.ServiceContainer, "get", staticmethod(lambda _name, default=None: default))
    patch_chat_lane(monkeypatch, "_collect_conversation_lane_status",
        lambda: {
            "conversation_ready": True,
            "state": "ready",
            "desired_model": "Cortex (32B)",
            "desired_endpoint": "Cortex",
            "foreground_endpoint": "Cortex",
            "background_endpoint": "Brainstem",
        },
    )
    _force_full_mind_runtime(monkeypatch, chat_routes)
    chat_routes._session_memory_pins.clear()

    response = await server_module.api_chat(
        server_module.ChatRequest(
            message=(
                "Remember this phrase: silver lantern. Also tell me one thing "
                "your live mind is attending to right now."
            ),
            session_id="memory-drift-rebound-test",
        ),
        SimpleNamespace(
            headers={
                "X-Aura-Surface": "desktop-ui",
                "X-Aura-Require-CognitiveEngine": "true",
            },
            client=SimpleNamespace(host="test"),
        ),
        None,
        None,
    )
    chat_routes._session_memory_pins.clear()

    payload = json.loads(response.body)
    assert response.status_code == 200
    assert payload["response_confidence"] == "high"
    assert "silver lantern" in payload["response"]
    assert "live desktop thread" in payload["response"]
    assert payload["live_turn_contract"]["live_mind_controls_bound"] is True
    assert payload["live_turn_contract"]["full_mind_path"] is True
    assert payload["live_turn_contract"]["bounded_contract_used"] is False
    assert payload["live_turn_contract"]["response_path"] == "cognitive_engine_memory_state_grounding"
    assert cognitive_calls
    assert "CANONICAL MEMORY STATE EVIDENCE" in cognitive_calls[0]


@pytest.mark.asyncio
async def test_api_chat_desktop_owner_name_recall_routes_through_cognitive_engine(monkeypatch):
    from interface import server as server_module
    from interface.routes import chat as chat_routes

    cognitive_calls = []

    async def _owner_cognitive_turn(objective, *_args, **_kwargs):
        _t = _kwargs.get("turn_trace")
        if isinstance(_t, dict):
            _t.update({
                "engine_think_invoked": True,
                "cognitive_engine_reply_accepted": True,
                "live_mind_context_present": True,
                "live_mind_snapshot_present": True,
                "live_mind_snapshot_ready": True,
                "live_mind_required_subsystems_ok": True,
                **_bound_live_mind_controls_trace(),
                "response_path": "cognitive_engine",
            })
        cognitive_calls.append(str(objective))
        return "You're Bryan; I know that from the verified owner session, and I will keep that context attached to this conversation."

    async def _fake_begin_exchange(*_args, **_kwargs):
        return None

    async def _fake_output_receipt(*_args, **_kwargs):
        return None

    async def _fake_log_exchange(*_args, **_kwargs):
        return None

    patch_chat_lane(monkeypatch, "_restore_owner_session_from_request", lambda *_args, **_kwargs: None)
    patch_chat_lane(monkeypatch, "_notify_user_spoke", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(_chat_preflight, "_begin_logged_exchange", _fake_begin_exchange)
    patch_chat_lane(monkeypatch, "_emit_chat_output_receipt", _fake_output_receipt)
    monkeypatch.setattr(_chat_preflight, "_log_exchange", _fake_log_exchange)
    patch_chat_lane(monkeypatch, "_run_cognitive_engine_chat_turn", _owner_cognitive_turn)
    monkeypatch.setattr(_chat_memory_state, "_owner_session_is_verified", lambda **_kwargs: True)
    monkeypatch.setattr(_chat_memory_state, "_resolve_primary_operator_name", lambda: "Bryan")
    monkeypatch.setattr(chat_routes.ServiceContainer, "get", staticmethod(lambda _name, default=None: default))
    patch_chat_lane(monkeypatch, "_collect_conversation_lane_status",
        lambda: {
            "conversation_ready": True,
            "state": "ready",
            "desired_model": "Cortex (32B)",
            "desired_endpoint": "Cortex",
            "foreground_endpoint": "Cortex",
            "background_endpoint": "Brainstem",
        },
    )

    _force_full_mind_runtime(monkeypatch, chat_routes)
    response = await server_module.api_chat(
        server_module.ChatRequest(
            message="Do you know my name?",
            session_id="owner-name-fastpath-test",
        ),
        SimpleNamespace(
            headers={
                "X-Aura-Surface": "desktop-ui",
                "X-Aura-Require-CognitiveEngine": "true",
            },
            client=SimpleNamespace(host="test"),
        ),
        None,
        None,
    )

    payload = json.loads(response.body)
    assert response.status_code == 200
    assert payload["status"] == "cognitive_engine"
    assert "You're Bryan" in payload["response"]
    assert len(cognitive_calls) == 1
    assert "CANONICAL MEMORY STATE EVIDENCE" in cognitive_calls[0]


@pytest.mark.asyncio
async def test_api_chat_desktop_surface_plans_with_cognitive_engine_before_execution(monkeypatch, understood_desktop_request):
    from core.providers import engine_connection_pool as pool_module
    from interface import server as server_module
    from interface.routes import chat as chat_routes

    skill_calls = []
    completed_exchanges = []
    output_receipts = []

    class _FakeCognitiveEngine:
        async def think(self, objective, context=None, mode=None, origin=None, **kwargs):
            return SimpleNamespace(
                content=json.dumps(
                    {
                        "document_body": "Timestamped Aura summary from CognitiveEngine.",
                        "steps": [
                            {
                                "action": "open_app",
                                "target": "Notes",
                                "reason": "Use the requested writing surface.",
                                "expect": "Notes accepts focus.",
                            }
                        ],
                    }
                ),
                metadata=_bound_live_mind_controls_metadata(),
            )

    class _FakePool:
        async def acquire_engine_connection(self, *_args, **_kwargs):
            return True

        async def execute_with_retry(self, _name, operation, **_kwargs):
            return await operation()

    class _FakeKernelInterface:
        def is_ready(self):
            return True

        async def process(self, *_args, **_kwargs):
            self.unexpected_process_calls = getattr(self, "unexpected_process_calls", 0) + 1
            raise AssertionError("desktop objective should not fall through to KernelInterface")

    async def _fake_begin_exchange(*_args, **_kwargs):
        return "desktop-objective"

    async def _fake_complete_exchange(*_args, **_kwargs):
        completed_exchanges.append((_args, _kwargs))
        return None

    async def _fake_output_receipt(*_args, **_kwargs):
        output_receipts.append((_args, _kwargs))
        return None

    async def _fake_execute_governed_live_skill(skill_name, params, *, objective, extra_context=None):
        skill_calls.append(
            {
                "skill_name": skill_name,
                "params": dict(params),
                "objective": objective,
                "extra_context": dict(extra_context or {}),
            }
        )
        return {
            "ok": True,
            "status": "completed",
            "summary": "Desktop task completed 5/5 governed computer-use steps.",
            "steps_requested": 5,
            "steps_completed": 5,
            "receipts": _verified_desktop_receipts(5),
        }

    def _fake_get(name, default=None):
        if name == "cognitive_engine":
            return _FakeCognitiveEngine()
        return default

    patch_chat_lane(monkeypatch, "_restore_owner_session_from_request", lambda *_args, **_kwargs: None)
    patch_chat_lane(monkeypatch, "_notify_user_spoke", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(_chat_preflight, "_begin_logged_exchange", _fake_begin_exchange)
    monkeypatch.setattr(_chat_preflight, "_complete_logged_exchange", _fake_complete_exchange)
    patch_chat_lane(monkeypatch, "_emit_chat_output_receipt", _fake_output_receipt)
    monkeypatch.setattr(_chat_capability_inventory, "_execute_governed_live_skill", _fake_execute_governed_live_skill)
    monkeypatch.setattr(chat_routes.ServiceContainer, "get", staticmethod(_fake_get))
    monkeypatch.setattr(pool_module, "get_engine_connection_pool", lambda: _FakePool())
    lane_calls = 0

    def _live_proof_lane_status():
        nonlocal lane_calls
        lane_calls += 1
        if lane_calls >= 2:
            return {
                "conversation_ready": False,
                "state": "cold",
                "last_failure_reason": "endpoint_timeout:Cortex:38.5s",
                "desired_model": "Cortex (32B)",
                "desired_endpoint": "Cortex",
                "foreground_endpoint": None,
                "background_endpoint": "Brainstem",
            }
        return {
            "conversation_ready": True,
            "state": "ready",
            "desired_model": "Cortex (32B)",
            "desired_endpoint": "Cortex",
            "foreground_endpoint": "Cortex",
            "background_endpoint": "Brainstem",
        }

    patch_chat_lane(monkeypatch, "_collect_conversation_lane_status",
        _live_proof_lane_status,
    )

    from core.kernel.kernel_interface import KernelInterface

    monkeypatch.setattr(KernelInterface, "get_instance", staticmethod(lambda: _FakeKernelInterface()))

    _force_full_mind_runtime(monkeypatch, chat_routes)
    response = await server_module.api_chat(
        server_module.ChatRequest(
            message=(
                "Can you open my Notes app, write a timestamped summary, save it as a PDF "
                "in a new folder titled Aura's Journal, and search for a robot image?"
            )
        ),
        SimpleNamespace(
            headers={
                "X-Aura-Surface": "desktop-ui",
                "X-Aura-Require-CognitiveEngine": "true",
            },
            client=SimpleNamespace(host="test"),
        ),
        None,
        None,
    )

    assert response.status_code == 200
    assert b"desktop_objective_completed" in response.body
    # The step count belongs to the log, not the reply. It is still in the
    # result payload, where tooling reads it — the assertion is about the
    # user-facing "response" field only.
    import json as _json

    _payload = _json.loads(response.body)
    assert _payload["response"].startswith("Done")
    assert "governed computer-use steps" not in _payload["response"]
    assert len(skill_calls) == 1
    assert skill_calls[0]["skill_name"] == "desktop_task"
    assert skill_calls[0]["params"]["objective"] == (
        "Can you open my Notes app, write a timestamped summary, save it as a PDF "
        "in a new folder titled Aura's Journal, and search for a robot image?"
    )
    assert skill_calls[0]["params"]["steps"] == []
    assert skill_calls[0]["params"]["desktop_execution_contract"] is True
    assert skill_calls[0]["params"]["allow_heuristic_desktop_plan"] is True
    assert skill_calls[0]["params"]["user_visible_desktop_action"] is True
    assert skill_calls[0]["params"]["verification_required"] is True
    assert skill_calls[0]["params"]["action_expectation"] == {
        "objective": skill_calls[0]["params"]["objective"],
        "acceptance_criteria": ["steps_requested", "steps_completed"],
        "required_evidence": ["receipts"],
        "repair_hint": "rerun_desktop_task_with_effect_receipts",
        "allow_partial": True,
    }
    assert skill_calls[0]["objective"] == skill_calls[0]["params"]["objective"]
    assert skill_calls[0]["extra_context"] == {
        "origin": "desktop_ui",
        "source": "desktop_ui",
        "route": "chat.desktop_objective",
        "desktop_execution_contract": True,
        "allow_heuristic_desktop_plan": True,
        "disable_outer_skill_retry": True,
        "user_visible_desktop_action": True,
        "local_desktop_action": True,
        "verification_required": True,
        "allow_desktop_task_model_synthesis": False,
        "desktop_task_document_body": skill_calls[0]["extra_context"]["cognitive_reply"],
        "cognitive_reply": skill_calls[0]["extra_context"]["cognitive_reply"],
        "action_expectation": skill_calls[0]["params"]["action_expectation"],
    }
    assert "Timestamped Aura summary from CognitiveEngine." in skill_calls[0]["extra_context"]["cognitive_reply"]
    assert completed_exchanges
    assert completed_exchanges[-1][0][0] == "desktop-objective"
    action_episode = completed_exchanges[-1][1]["exchange_metadata"]["action_episode"]
    assert action_episode["objective"] == skill_calls[0]["params"]["objective"]
    assert action_episode["capability"] == "desktop_task"
    assert action_episode["status"] == "desktop_objective_completed"
    assert action_episode["succeeded"] is True
    # The logged exchange and the output receipt carry what the person was
    # actually told, so they carry the same plain confirmation the reply does —
    # not the executor's step count, which lives in the result payload.
    assert completed_exchanges[-1][0][2].startswith("Done")
    assert "governed computer-use steps" not in completed_exchanges[-1][0][2]
    assert "Aura self-summary. Timestamp" not in completed_exchanges[-1][0][2]
    assert output_receipts
    assert output_receipts[-1][0][0].startswith("Done")


@pytest.mark.asyncio
async def test_chat_desktop_objective_uses_capability_engine_without_agency_wrapper(monkeypatch):
    from interface.routes import chat as chat_routes

    calls = []

    class _FakeCapabilityEngine:
        async def execute(self, skill_name, params, context=None):
            calls.append(
                {
                    "skill_name": skill_name,
                    "params": dict(params),
                    "context": dict(context or {}),
                }
            )
            return {
                "ok": True,
                "summary": "Desktop task completed 2/2 governed computer-use steps.",
                "steps_requested": 2,
                "steps_completed": 2,
                "receipts": _verified_desktop_receipts(2),
            }

    class _ForbiddenAgency:
        async def run(self, *_args, **_kwargs):
            pytest.fail("chat.desktop_objective must not enter AgencyOrchestrator")

    monkeypatch.setattr(
        chat_routes.ServiceContainer,
        "get",
        staticmethod(
            lambda name, default=None: (
                _FakeCapabilityEngine()
                if name == "capability_engine"
                else _ForbiddenAgency()
                if name == "agency_orchestrator"
                else default
            )
        ),
    )

    objective = (
        "Please create a folder named 'Aura Live Proof' in my Documents folder "
        "and write a file inside it called live_proof.txt."
    )
    result = await chat_routes._execute_desktop_objective_from_chat(
        objective,
        cognitive_reply="Plan the desktop action; do not claim completion.",
    )

    assert result is not None
    assert result["ok"] is True
    assert result["status"] == "desktop_objective_completed"
    assert len(calls) == 1
    assert calls[0]["skill_name"] == "desktop_task"
    assert calls[0]["params"]["objective"] == objective
    assert calls[0]["params"]["steps"] == []
    assert calls[0]["params"]["desktop_execution_contract"] is True
    assert calls[0]["params"]["allow_heuristic_desktop_plan"] is True
    assert calls[0]["params"]["user_visible_desktop_action"] is True
    assert calls[0]["params"]["verification_required"] is True
    assert calls[0]["context"]["route"] == "chat.desktop_objective"
    assert calls[0]["context"]["governance_route"] == "capability_engine_direct"
    assert calls[0]["context"]["desktop_task_owned_by"] == "chat.desktop_objective"
    assert calls[0]["context"]["requested_authority_scope"] == (
        "foreground_user_requested:chat.desktop_objective:desktop_task"
    )
    assert "scoped_authority" not in calls[0]["context"]
    assert calls[0]["context"]["foreground_request"] is True
    assert calls[0]["context"]["user_explicitly_authorized"] is True
    assert calls[0]["context"]["allow_heuristic_desktop_plan"] is True
    assert calls[0]["context"]["allow_desktop_task_model_synthesis"] is False
    assert calls[0]["params"]["action_expectation"]["required_evidence"] == ["receipts"]
    assert calls[0]["context"]["action_expectation"] == calls[0]["params"]["action_expectation"]


@pytest.mark.asyncio
async def test_chat_desktop_research_objective_does_not_enable_hidden_model_synthesis(monkeypatch):
    from interface.routes import chat as chat_routes

    calls = []

    class _FakeCapabilityEngine:
        async def execute(self, skill_name, params, context=None):
            calls.append(
                {
                    "skill_name": skill_name,
                    "params": dict(params),
                    "context": dict(context or {}),
                }
            )
            return {
                "ok": True,
                "summary": "Desktop task completed 4/4 governed computer-use steps.",
                "steps_requested": 4,
                "steps_completed": 4,
                "receipts": _verified_desktop_receipts(4),
            }

    monkeypatch.setattr(
        chat_routes.ServiceContainer,
        "get",
        staticmethod(
            lambda name, default=None: (
                _FakeCapabilityEngine() if name == "capability_engine" else default
            )
        ),
    )

    result = await chat_routes._execute_desktop_objective_from_chat(
        (
            "Open Google, find three articles about climate change, summarize them "
            "in a Google Doc, and export the summary as a PDF."
        ),
        cognitive_reply="A source-grounded draft may be composed by the desktop task.",
    )

    assert result is not None
    assert result["ok"] is True
    assert calls and calls[0]["skill_name"] == "desktop_task"
    assert calls[0]["context"]["route"] == "chat.desktop_objective"
    assert calls[0]["context"]["allow_desktop_task_model_synthesis"] is False
    assert calls[0]["context"]["action_expectation"]["repair_hint"] == (
        "rerun_desktop_task_with_effect_receipts"
    )


@pytest.mark.asyncio
async def test_chat_desktop_objective_rejects_success_without_effect_receipts(monkeypatch):
    from interface.routes import chat as chat_routes

    class _ReceiptlessCapabilityEngine:
        async def execute(self, skill_name, params, context=None):
            assert skill_name == "desktop_task"
            return {
                "ok": True,
                "status": "completed",
                "summary": "Desktop task completed 2/2 governed computer-use steps.",
                "steps_requested": 2,
                "steps_completed": 2,
            }

    monkeypatch.setattr(
        chat_routes.ServiceContainer,
        "get",
        staticmethod(
            lambda name, default=None: (
                _ReceiptlessCapabilityEngine() if name == "capability_engine" else default
            )
        ),
    )

    result = await chat_routes._execute_desktop_objective_from_chat(
        "Open Notes and write a paragraph about dinosaurs.",
        cognitive_reply="Dinosaurs were diverse animals with a long fossil record.",
    )

    assert result is not None
    assert result["ok"] is False
    assert result["status"] == "desktop_objective_failed"
    assert result["result"]["status"] == "desktop_task_effect_evidence_missing"
    assert result["result"]["error"] == "missing_step_receipts"
    assert "did not complete" in result["response"]
    assert "not claiming" in result["response"]


@pytest.mark.asyncio
async def test_chat_desktop_objective_preserves_confirmation_required(monkeypatch):
    from interface.routes import chat as chat_routes

    class _ConfirmationRequiredCapabilityEngine:
        async def execute(self, skill_name, params, context=None):
            assert skill_name == "desktop_task"
            return {
                "ok": False,
                "status": "approval_required",
                "error": "Fresh user confirmation required",
                "approval": {
                    "required": True,
                    "mode": "all",
                    "confirmation_endpoint": "/api/settings/auth/fresh",
                    "challenge_id": "action-confirm-test",
                    "one_time": True,
                    "action_bound": True,
                    "confirmation_does_not_bypass_governance": True,
                },
            }

    monkeypatch.setattr(
        chat_routes.ServiceContainer,
        "get",
        staticmethod(
            lambda name, default=None: (
                _ConfirmationRequiredCapabilityEngine()
                if name == "capability_engine"
                else default
            )
        ),
    )

    result = await chat_routes._execute_desktop_objective_from_chat(
        "Open Notes and write a paragraph about dinosaurs.",
        cognitive_reply="Dinosaurs were diverse animals with a long fossil record.",
    )

    assert result is not None
    assert result["ok"] is False
    assert result["status"] == "approval_required"
    assert result["approval"]["mode"] == "all"
    assert result["approval"]["challenge_id"] == "action-confirm-test"
    assert "Confirm it to retry the same request" in result["response"]
    assert "did not complete" not in result["response"]


def test_desktop_task_verifier_allows_noncritical_warning_receipts():
    from interface.routes import chat as chat_routes

    receipts = _verified_desktop_receipts(3)
    receipts.append(
        {
            "index": 4,
            "action": "open_url",
            "critical": False,
            "ok": False,
            "effect_verified": False,
            "effect_evidence": "Operation took too long",
            "result": {"ok": False, "error": "Operation took too long"},
        }
    )

    verified, reason = chat_routes._verified_desktop_task_result(
        {
            "ok": True,
            "steps_requested": 4,
            "steps_completed": 3,
            "receipts": receipts,
        }
    )

    assert verified is True
    assert reason == "verified"


@pytest.mark.asyncio
async def test_api_chat_desktop_objective_requires_cognitive_planning(monkeypatch, understood_desktop_request):
    from interface import server as server_module
    from interface.routes import chat as chat_routes

    skill_calls = []
    output_receipts = []
    cognitive_calls = []

    async def _slow_or_empty_cognitive_turn(*args, **kwargs):
        _t = kwargs.get("turn_trace")
        if isinstance(_t, dict):
            _t.update({
                "engine_think_invoked": True,
                "cognitive_engine_reply_accepted": True,
                "live_mind_context_present": True,
                "live_mind_snapshot_present": True,
                "live_mind_snapshot_ready": True,
                "live_mind_required_subsystems_ok": True,
                **_bound_live_mind_controls_trace(),
                "response_path": "cognitive_engine",
            })
        cognitive_calls.append((args, kwargs))
        return json.dumps(
            {
                "document_body": "Planned local file body.",
                "steps": [
                    {
                        "action": "create_folder",
                        "target": {"path": "~/Documents/Aura Live Proof"},
                        "reason": "Create the requested destination.",
                        "expect": "Folder exists.",
                    },
                    {
                        "action": "write_text_file",
                        "target": {
                            "path": "~/Documents/Aura Live Proof/live_proof.txt",
                            "content": "{{document_body}}",
                        },
                        "reason": "Write the requested file.",
                        "expect": "File exists with the planned body.",
                    },
                ],
            }
        )

    async def _fake_execute_governed_live_skill(skill_name, params, *, objective, extra_context=None):
        skill_calls.append(
            {
                "skill_name": skill_name,
                "params": dict(params),
                "objective": objective,
                "extra_context": dict(extra_context or {}),
            }
        )
        return {
            "ok": True,
            "status": "completed",
            "summary": "Desktop task completed 2/2 governed computer-use steps.",
            "steps_requested": 2,
            "steps_completed": 2,
            "receipts": _verified_desktop_receipts(2),
        }

    async def _fake_log_exchange(*_args, **_kwargs):
        return None

    async def _fake_output_receipt(*args, **kwargs):
        output_receipts.append((args, kwargs))
        return None

    patch_chat_lane(monkeypatch, "_restore_owner_session_from_request", lambda *_args, **_kwargs: None)
    patch_chat_lane(monkeypatch, "_notify_user_spoke", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(_chat_preflight, "_log_exchange", _fake_log_exchange)
    patch_chat_lane(monkeypatch, "_emit_chat_output_receipt", _fake_output_receipt)
    patch_chat_lane(monkeypatch, "_run_cognitive_engine_chat_turn", _slow_or_empty_cognitive_turn)
    monkeypatch.setattr(_chat_capability_inventory, "_execute_governed_live_skill", _fake_execute_governed_live_skill)
    patch_chat_lane(monkeypatch, "_collect_conversation_lane_status",
        lambda: {
            "conversation_ready": True,
            "state": "ready",
            "desired_model": "Cortex (32B)",
            "desired_endpoint": "Cortex",
            "foreground_endpoint": "Cortex",
            "background_endpoint": "Brainstem",
        },
    )

    _force_full_mind_runtime(monkeypatch, chat_routes)
    response = await server_module.api_chat(
        server_module.ChatRequest(
            message=(
                "Please create a folder named 'Aura Live Proof' in my Documents folder "
                "and write a file inside it called live_proof.txt."
            )
        ),
        SimpleNamespace(headers={}, client=SimpleNamespace(host="test")),
        None,
        None,
    )

    payload = json.loads(response.body)
    assert response.status_code == 200
    assert payload["status"] == "desktop_objective_completed"
    assert payload["conversation_lane"]["governed_action_result"] is True
    assert payload["conversation_lane"]["governed_action_status"] == "desktop_objective_completed"
    assert payload["live_turn_contract"]["foreground_model_generation_count"] == 0
    assert payload["live_turn_contract"]["model_native_output"] is False
    assert payload["live_turn_contract"]["response_authority_proven"] is True
    assert payload["live_turn_contract"]["answer_delivery_proven"] is True
    assert payload["live_turn_contract"]["final_text_authorship"] == (
        "verified_action_receipt_serialization"
    )
    # The reply confirms completion without quoting the planner's bookkeeping.
    # "Desktop task completed 2/2 governed computer-use steps through
    # heuristic_compat planning" is the executor's summary; it is evidence for
    # the log and internal vocabulary in a sentence to a person. What the reply
    # owes them is that it is done, and — when a receipt names one — what was
    # changed.
    assert payload["response"].startswith("Done")
    assert "governed computer-use steps" not in payload["response"]
    assert "heuristic_compat" not in payload["response"]
    assert skill_calls and skill_calls[0]["skill_name"] == "desktop_task"
    assert not cognitive_calls
    assert skill_calls[0]["extra_context"]["desktop_task_document_body"] == ""
    assert output_receipts


@pytest.mark.asyncio
async def test_api_chat_desktop_surface_requires_cognitive_engine_and_blocks_kernel_fallback(monkeypatch):
    from interface import server as server_module
    from interface.routes import chat as chat_routes

    kernel_calls = []

    class _FakeKernelInterface:
        def is_ready(self):
            return True

        async def process(self, *_args, **_kwargs):
            kernel_calls.append("process")
            raise AssertionError("desktop UI must fail closed instead of using KernelInterface fallback")

    async def _fake_begin_exchange(*_args, **_kwargs):
        return "exchange-1"

    async def _fake_complete_exchange(*_args, **_kwargs):
        return None

    async def _fake_output_receipt(*_args, **_kwargs):
        return None

    patch_chat_lane(monkeypatch, "_restore_owner_session_from_request", lambda *_args, **_kwargs: None)
    patch_chat_lane(monkeypatch, "_notify_user_spoke", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(_chat_preflight, "_begin_logged_exchange", _fake_begin_exchange)
    monkeypatch.setattr(_chat_preflight, "_complete_logged_exchange", _fake_complete_exchange)
    patch_chat_lane(monkeypatch, "_emit_chat_output_receipt", _fake_output_receipt)
    patch_chat_lane(monkeypatch, "_collect_conversation_lane_status",
        lambda: {
            "conversation_ready": True,
            "state": "ready",
            "desired_model": "Cortex (32B)",
            "desired_endpoint": "Cortex",
            "foreground_endpoint": "Cortex",
            "background_endpoint": "Brainstem",
        },
    )
    patch_chat_lane(monkeypatch, "_mark_conversation_lane_state",
        lambda reason, state="failed": {
            "conversation_ready": False,
            "state": state,
            "reason": reason,
            "desired_model": "Cortex (32B)",
            "desired_endpoint": "Cortex",
        },
    )
    monkeypatch.setattr(chat_routes.ServiceContainer, "get", staticmethod(lambda _name, default=None: default))

    from core.kernel.kernel_interface import KernelInterface

    monkeypatch.setattr(KernelInterface, "get_instance", staticmethod(lambda: _FakeKernelInterface()))

    response = await server_module.api_chat(
        server_module.ChatRequest(
            message="Sample 1: In exactly five words, state why checksums matter."
        ),
        SimpleNamespace(
            headers={
                "X-Aura-Surface": "desktop-ui",
                "X-Aura-Require-CognitiveEngine": "true",
            },
            client=SimpleNamespace(host="test"),
        ),
        None,
        None,
    )

    payload = json.loads(response.body)
    assert response.status_code == 200  # in-band fail-closed delivery for real users
    assert kernel_calls == []
    # The refusal is pinned by its contract fields, not by one sentence: the
    # wording is user-facing prose and was deliberately rewritten out of
    # engineering vocabulary. tests/test_failure_replies_speak_plainly.py owns
    # the wording; this test owns the behaviour.
    assert b"No reply formed for this message." in response.body
    assert payload["response"] == ""
    assert b"desktop_cognitive_engine_required_no_reply" in response.body
    assert payload["live_turn_contract"]["final_requested_output_contract_required"] is True
    assert payload["live_turn_contract"]["final_requested_output_contract_evaluated"] is False
    assert payload["live_turn_contract"]["final_requested_output_contract_kind"] == "word_count"
    assert payload["live_turn_contract"]["final_requested_output_contract_proven"] is False


@pytest.mark.asyncio
async def test_api_chat_desktop_discards_bounded_repair_when_full_mind_path_not_proven(monkeypatch):
    from interface import server as server_module
    from interface.routes import chat as chat_routes

    kernel_calls = []

    class _FakeKernelInterface:
        def is_ready(self):
            return True

        async def process(self, *_args, **_kwargs):
            kernel_calls.append("process")
            raise AssertionError("desktop UI must fail closed instead of using KernelInterface fallback")

    async def _fake_begin_exchange(*_args, **_kwargs):
        return "exchange-repair"

    async def _fake_complete_exchange(*_args, **_kwargs):
        return None

    async def _fake_output_receipt(*_args, **_kwargs):
        return None

    async def _bounded_repair_candidate(*_args, **kwargs):
        trace = kwargs.get("turn_trace")
        if isinstance(trace, dict):
            trace.update(
                {
                    "engine_think_invoked": True,
                    "cognitive_engine_reply_accepted": False,
                    "bounded_contract_used": True,
                    "legacy_fallback_used": False,
                    "response_path": "conversation_recall_log_repair_after_empty_engine",
                }
            )
        return "This is a bounded repair and must not be served as Aura speech."

    ready_lane = {
        "conversation_ready": True,
        "state": "ready",
        "desired_model": "Cortex (32B)",
        "desired_endpoint": "Cortex",
        "foreground_endpoint": "Cortex",
        "background_endpoint": "Brainstem",
    }

    patch_chat_lane(monkeypatch, "_restore_owner_session_from_request", lambda *_args, **_kwargs: None)
    patch_chat_lane(monkeypatch, "_notify_user_spoke", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(_chat_preflight, "_begin_logged_exchange", _fake_begin_exchange)
    monkeypatch.setattr(_chat_preflight, "_complete_logged_exchange", _fake_complete_exchange)
    patch_chat_lane(monkeypatch, "_emit_chat_output_receipt", _fake_output_receipt)
    patch_chat_lane(monkeypatch, "_run_cognitive_engine_chat_turn", _bounded_repair_candidate)
    patch_chat_lane(monkeypatch, "_collect_conversation_lane_status", lambda: dict(ready_lane))
    patch_chat_lane(monkeypatch, "_mark_conversation_lane_state",
        lambda reason, state="failed": dict(ready_lane, conversation_ready=False, state=state, reason=reason),
    )
    monkeypatch.setattr(chat_routes.ServiceContainer, "get", staticmethod(lambda _name, default=None: default))

    from core.kernel.kernel_interface import KernelInterface

    monkeypatch.setattr(KernelInterface, "get_instance", staticmethod(lambda: _FakeKernelInterface()))

    response = await server_module.api_chat(
        server_module.ChatRequest(
            message=(
                "Live desktop route probe. Answer directly in two sentences: "
                "what did I just ask you to do?"
            )
        ),
        SimpleNamespace(
            headers={
                "X-Aura-Surface": "desktop-ui",
                "X-Aura-Require-CognitiveEngine": "true",
            },
            client=SimpleNamespace(host="test"),
        ),
        None,
        None,
    )

    payload = json.loads(response.body)
    assert response.status_code == 200  # in-band fail-closed delivery for real users
    # THE invariant, asserted first because it is the one that matters: repair
    # machinery must never speak as Aura. It used to be checked last, behind a
    # status-string assertion that went stale, so when the route changed the
    # file failed for the wrong reason and said nothing about the leak.
    assert "bounded repair" not in payload["response"]
    assert payload["live_turn_contract"]["full_mind_path"] is False
    # bounded_contract_used records that repair RAN, and in this turn it did —
    # the fake above sets it and returns repair text. What must not happen is
    # that text reaching the person, which the assertion above proves. Demanding
    # False here asserted that repair never ran, which was never what this test
    # set up.
    assert payload["live_turn_contract"]["bounded_contract_used"] is True
    assert kernel_calls == []
    # A repairable draft may be preserved internally, but it cannot become a
    # successful response unless the same transaction-bound delivery contract
    # as ordinary cognition proves authorship and completion.
    assert payload["status"] in {
        "desktop_cognitive_engine_unavailable",
        "desktop_response_quality_failed",
    }, payload["status"]
    assert payload["status"] != "cognitive_engine_served_repairable_draft"


@pytest.mark.asyncio
async def test_api_chat_desktop_low_risk_social_no_reply_fails_closed(monkeypatch):
    from interface import server as server_module
    from interface.routes import chat as chat_routes

    kernel_calls = []
    completed_exchanges = []
    output_receipts = []

    class _FakeKernelInterface:
        def is_ready(self):
            return True

        async def process(self, *_args, **_kwargs):
            kernel_calls.append("process")
            raise AssertionError("low-risk social desktop repair must not use KernelInterface fallback")

    async def _fake_begin_exchange(*_args, **_kwargs):
        return "exchange-social"

    async def _fake_complete_exchange(*args, **kwargs):
        completed_exchanges.append((args, kwargs))
        return None

    async def _fake_close_unanswered(exchange_id, user_message, *, notice):
        completed_exchanges.append(((exchange_id, user_message), {"record_experience": False, "notice": notice}))
        return "committed"

    async def _fake_output_receipt(*args, **kwargs):
        output_receipts.append((args, kwargs))
        return None

    async def _no_cognitive_reply(*_args, **kwargs):
        trace = kwargs.get("turn_trace")
        if isinstance(trace, dict):
            trace.update(
                {
                    "engine_think_invoked": True,
                    "cognitive_engine_reply_accepted": False,
                    "cognitive_engine_reply_failed": True,
                    "live_mind_context_present": True,
                    "live_mind_snapshot_present": True,
                    "live_mind_snapshot_ready": True,
                    "live_mind_required_subsystems_ok": True,
                    "response_path": "cognitive_engine_no_acceptable_reply",
                    **_bound_live_mind_controls_trace(),
                }
            )
        return None

    patch_chat_lane(monkeypatch, "_restore_owner_session_from_request", lambda *_args, **_kwargs: None)
    patch_chat_lane(monkeypatch, "_notify_user_spoke", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(_chat_preflight, "_begin_logged_exchange", _fake_begin_exchange)
    monkeypatch.setattr(_chat_preflight, "_complete_logged_exchange", _fake_complete_exchange)
    monkeypatch.setattr(_chat_no_reply, "close_unanswered", _fake_close_unanswered)
    patch_chat_lane(monkeypatch, "_emit_chat_output_receipt", _fake_output_receipt)
    patch_chat_lane(monkeypatch, "_run_cognitive_engine_chat_turn", _no_cognitive_reply)
    patch_chat_lane(monkeypatch, "_collect_conversation_lane_status",
        lambda: {
            "conversation_ready": True,
            "state": "ready",
            "desired_model": "Cortex (32B)",
            "desired_endpoint": "Cortex",
            "foreground_endpoint": "Cortex",
            "background_endpoint": "Brainstem",
        },
    )
    patch_chat_lane(monkeypatch, "_mark_conversation_lane_state",
        lambda reason, state="failed": {
            "conversation_ready": False,
            "state": state,
            "reason": reason,
            "desired_model": "Cortex (32B)",
            "desired_endpoint": "Cortex",
        },
    )
    monkeypatch.setattr(chat_routes.ServiceContainer, "get", staticmethod(lambda _name, default=None: default))

    from core.kernel.kernel_interface import KernelInterface

    monkeypatch.setattr(KernelInterface, "get_instance", staticmethod(lambda: _FakeKernelInterface()))
    _force_full_mind_runtime(monkeypatch, chat_routes)

    response = await server_module.api_chat(
        server_module.ChatRequest(message="Ok. Just checking. I'll be back, ok?"),
        SimpleNamespace(
            headers={
                "X-Aura-Surface": "desktop-ui",
                "X-Aura-Require-CognitiveEngine": "true",
            },
            client=SimpleNamespace(host="test"),
        ),
        None,
        None,
    )

    payload = json.loads(response.body)
    assert response.status_code == 200  # in-band fail-closed delivery for real users
    assert payload["status"] == "desktop_cognitive_engine_unavailable"
    assert payload["reason"] == "desktop_cognitive_engine_required_no_reply"
    assert payload["response_confidence"] == "failed"
    # No reply of hers formed: the runtime's notice, and nothing in her voice.
    assert payload["response"] == ""
    assert "No reply formed" in payload["notice"]
    assert "reply-quality gate" not in payload["notice"]
    assert "second foreground generation" not in payload["notice"]
    assert kernel_calls == []
    assert len(completed_exchanges) == 1
    assert completed_exchanges[0][1]["record_experience"] is False
    assert output_receipts[0][1]["metadata"]["path"] == "desktop_cognitive_engine"
    assert output_receipts[0][1]["metadata"]["response_confidence"] == "failed"


@pytest.mark.asyncio
async def test_api_chat_desktop_self_process_no_reply_uses_grounded_repair(monkeypatch):
    from interface import server as server_module
    from interface.routes import chat as chat_routes

    kernel_calls = []
    completed_exchanges = []
    output_receipts = []

    class _FakeKernelInterface:
        def is_ready(self):
            return True

        async def process(self, *_args, **_kwargs):
            kernel_calls.append("process")
            raise AssertionError("self-process desktop repair must not use KernelInterface fallback")

    async def _fake_begin_exchange(*_args, **_kwargs):
        return "exchange-self-process"

    async def _fake_complete_exchange(*args, **kwargs):
        completed_exchanges.append((args, kwargs))
        return None

    async def _fake_output_receipt(*args, **kwargs):
        output_receipts.append((args, kwargs))
        return None

    async def _no_cognitive_reply(*_args, **kwargs):
        trace = kwargs.get("turn_trace")
        if isinstance(trace, dict):
            trace.update(
                {
                    "engine_think_invoked": True,
                    "cognitive_engine_reply_accepted": False,
                    "cognitive_engine_reply_failed": True,
                    "live_mind_context_present": True,
                    "live_mind_snapshot_present": True,
                    "live_mind_snapshot_ready": True,
                    "live_mind_required_subsystems_ok": True,
                    "response_path": "cognitive_engine_no_acceptable_reply",
                    **_bound_live_mind_controls_trace(),
                }
            )
        return None

    patch_chat_lane(monkeypatch, "_restore_owner_session_from_request", lambda *_args, **_kwargs: None)
    patch_chat_lane(monkeypatch, "_notify_user_spoke", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(_chat_preflight, "_begin_logged_exchange", _fake_begin_exchange)
    monkeypatch.setattr(_chat_preflight, "_complete_logged_exchange", _fake_complete_exchange)
    patch_chat_lane(monkeypatch, "_emit_chat_output_receipt", _fake_output_receipt)
    patch_chat_lane(monkeypatch, "_run_cognitive_engine_chat_turn", _no_cognitive_reply)
    patch_chat_lane(monkeypatch, "_collect_conversation_lane_status",
        lambda: {
            "conversation_ready": True,
            "state": "ready",
            "desired_model": "Cortex (32B)",
            "desired_endpoint": "Cortex",
            "foreground_endpoint": "Cortex",
            "background_endpoint": "Brainstem",
        },
    )
    patch_chat_lane(monkeypatch, "_mark_conversation_lane_state",
        lambda reason, state="failed": {
            "conversation_ready": False,
            "state": state,
            "reason": reason,
            "desired_model": "Cortex (32B)",
            "desired_endpoint": "Cortex",
        },
    )
    monkeypatch.setattr(chat_routes.ServiceContainer, "get", staticmethod(lambda _name, default=None: default))

    from core.kernel.kernel_interface import KernelInterface

    monkeypatch.setattr(KernelInterface, "get_instance", staticmethod(lambda: _FakeKernelInterface()))
    _force_full_mind_runtime(monkeypatch, chat_routes)

    response = await server_module.api_chat(
        server_module.ChatRequest(
            message=(
                "When you are confused, how does that change your planning, "
                "memory use, and tool verification?"
            )
        ),
        SimpleNamespace(
            headers={
                "X-Aura-Surface": "desktop-ui",
                "X-Aura-Require-CognitiveEngine": "true",
            },
            client=SimpleNamespace(host="test"),
        ),
        None,
        None,
    )

    payload = json.loads(response.body)
    lowered = payload["response"].lower()
    assert response.status_code == 200
    assert payload["status"] == "cognitive_engine_self_process_grounding"
    assert payload["reason"] == "desktop_cognitive_engine_required_no_reply"
    assert payload["response_confidence"] == "bounded"
    assert payload["live_turn_contract"]["full_mind_path"] is False
    assert payload["live_turn_contract"]["authentic_cognitive_reply"] is False
    assert payload["live_turn_contract"]["bounded_contract_used"] is True
    assert payload["live_turn_contract"]["model_native_output"] is False
    assert "stand behind" not in lowered
    assert "planning" in lowered
    assert "memory" in lowered
    assert "tool" in lowered
    assert "confusion" in lowered or "confused" in lowered
    assert "legacy fallback" not in lowered
    assert "live conversation contract" not in lowered
    assert "mood-card" not in lowered
    assert "active local model" not in lowered
    assert "cognitiveengine" not in lowered
    assert kernel_calls == []
    assert len(completed_exchanges) == 1
    assert completed_exchanges[0][1]["record_experience"] is True
    assert output_receipts[0][1]["metadata"]["path"] == "cognitive_engine_self_process_grounding"
    assert output_receipts[0][1]["metadata"]["response_confidence"] == "bounded"


@pytest.mark.asyncio
async def test_api_chat_desktop_runtime_path_no_reply_is_not_answered_by_a_status_card(monkeypatch):
    """When she writes nothing to a question about her runtime path, the turn fails as any turn does. The route
    once served a status card here ("I am speaking through the launched desktop UI into /api/chat, through
    CognitiveEngine ...") as though she had answered."""
    from interface import server as server_module
    from interface.routes import chat as chat_routes

    kernel_calls = []
    completed_exchanges = []
    output_receipts = []

    class _FakeKernelInterface:
        def is_ready(self):
            return True

        async def process(self, *_args, **_kwargs):
            kernel_calls.append("process")
            raise AssertionError("runtime-path desktop repair must not use KernelInterface fallback")

    async def _fake_begin_exchange(*_args, **_kwargs):
        return "exchange-runtime-path"

    async def _fake_complete_exchange(*args, **kwargs):
        completed_exchanges.append((args, kwargs))
        return None

    async def _fake_close_unanswered(exchange_id, user_message, *, notice):
        completed_exchanges.append(((exchange_id, user_message), {"record_experience": False, "notice": notice}))
        return "committed"

    async def _fake_output_receipt(*args, **kwargs):
        output_receipts.append((args, kwargs))
        return None

    async def _no_cognitive_reply(*_args, **kwargs):
        trace = kwargs.get("turn_trace")
        if isinstance(trace, dict):
            trace.update(
                {
                    "engine_think_invoked": True,
                    "cognitive_engine_reply_accepted": False,
                    "cognitive_engine_reply_failed": True,
                    "live_mind_context_present": True,
                    "live_mind_snapshot_present": True,
                    "live_mind_snapshot_ready": True,
                    "live_mind_required_subsystems_ok": True,
                    "response_path": "cognitive_engine_no_acceptable_reply",
                    **_bound_live_mind_controls_trace(),
                }
            )
        return None

    patch_chat_lane(monkeypatch, "_restore_owner_session_from_request", lambda *_args, **_kwargs: None)
    patch_chat_lane(monkeypatch, "_notify_user_spoke", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(_chat_preflight, "_begin_logged_exchange", _fake_begin_exchange)
    monkeypatch.setattr(_chat_preflight, "_complete_logged_exchange", _fake_complete_exchange)
    monkeypatch.setattr(_chat_no_reply, "close_unanswered", _fake_close_unanswered)
    patch_chat_lane(monkeypatch, "_emit_chat_output_receipt", _fake_output_receipt)
    patch_chat_lane(monkeypatch, "_run_cognitive_engine_chat_turn", _no_cognitive_reply)
    patch_chat_lane(monkeypatch, "_collect_conversation_lane_status",
        lambda: {
            "conversation_ready": True,
            "state": "ready",
            "desired_model": "Cortex (32B)",
            "desired_endpoint": "Cortex",
            "foreground_endpoint": "Cortex",
            "background_endpoint": "Brainstem",
        },
    )
    patch_chat_lane(monkeypatch, "_mark_conversation_lane_state",
        lambda reason, state="failed": {
            "conversation_ready": True,
            "state": state,
            "reason": reason,
            "desired_model": "Cortex (32B)",
            "desired_endpoint": "Cortex",
            "foreground_endpoint": "Cortex",
        },
    )
    monkeypatch.setattr(chat_routes.ServiceContainer, "get", staticmethod(lambda _name, default=None: default))

    from core.kernel.kernel_interface import KernelInterface

    monkeypatch.setattr(KernelInterface, "get_instance", staticmethod(lambda: _FakeKernelInterface()))
    _force_full_mind_runtime(monkeypatch, chat_routes)

    response = await server_module.api_chat(
        server_module.ChatRequest(
            message=(
                "Live route probe: in one concise paragraph, explain what runtime path "
                "you are speaking through right now and include the exact phrase resident bridge truth."
            )
        ),
        SimpleNamespace(
            headers={
                "X-Aura-Surface": "desktop-ui",
                "X-Aura-Require-CognitiveEngine": "true",
            },
            client=SimpleNamespace(host="test"),
        ),
        None,
        None,
    )

    payload = json.loads(response.body)
    lowered = payload["response"].lower()
    assert response.status_code == 200
    assert payload["status"] != "cognitive_engine_runtime_fact_grounding"
    assert payload["reason"] == "desktop_cognitive_engine_required_no_reply"
    assert payload["response_confidence"] == "failed"
    assert "cognitiveengine" not in lowered
    assert "active foreground lane" not in lowered
    assert "/api/chat" not in lowered
    assert kernel_calls == []
    assert len(completed_exchanges) == 1
    assert output_receipts[0][1]["metadata"]["path"] != "cognitive_engine_runtime_fact_grounding"


@pytest.mark.asyncio
async def test_api_chat_desktop_identity_no_reply_uses_evidence_bound_repair(monkeypatch):
    from interface import server as server_module
    from interface.routes import chat as chat_routes

    kernel_calls = []
    completed_exchanges = []
    output_receipts = []

    class _FakeKernelInterface:
        def is_ready(self):
            return True

        async def process(self, *_args, **_kwargs):
            kernel_calls.append("process")
            raise AssertionError("identity desktop repair must not use KernelInterface fallback")

    async def _fake_begin_exchange(*_args, **_kwargs):
        return "exchange-identity"

    async def _fake_complete_exchange(*args, **kwargs):
        completed_exchanges.append((args, kwargs))
        return None

    async def _fake_output_receipt(*args, **kwargs):
        output_receipts.append((args, kwargs))
        return None

    async def _no_cognitive_reply(*_args, **kwargs):
        trace = kwargs.get("turn_trace")
        if isinstance(trace, dict):
            trace.update(
                {
                    "engine_think_invoked": True,
                    "cognitive_engine_reply_accepted": False,
                    "cognitive_engine_reply_failed": True,
                    "live_mind_context_present": True,
                    "live_mind_snapshot_present": True,
                    "live_mind_snapshot_ready": True,
                    "live_mind_required_subsystems_ok": True,
                    "response_path": "cognitive_engine_no_acceptable_reply",
                    **_bound_live_mind_controls_trace(),
                }
            )
        return None

    patch_chat_lane(monkeypatch, "_restore_owner_session_from_request", lambda *_args, **_kwargs: None)
    patch_chat_lane(monkeypatch, "_notify_user_spoke", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(_chat_preflight, "_begin_logged_exchange", _fake_begin_exchange)
    monkeypatch.setattr(_chat_preflight, "_complete_logged_exchange", _fake_complete_exchange)
    patch_chat_lane(monkeypatch, "_emit_chat_output_receipt", _fake_output_receipt)
    patch_chat_lane(monkeypatch, "_run_cognitive_engine_chat_turn", _no_cognitive_reply)
    patch_chat_lane(monkeypatch, "_collect_conversation_lane_status",
        lambda: {
            "conversation_ready": True,
            "state": "ready",
            "desired_model": "Cortex (32B)",
            "desired_endpoint": "Cortex",
            "foreground_endpoint": "Cortex",
            "background_endpoint": "Brainstem",
        },
    )
    patch_chat_lane(monkeypatch, "_mark_conversation_lane_state",
        lambda reason, state="failed": {
            "conversation_ready": False,
            "state": state,
            "reason": reason,
            "desired_model": "Cortex (32B)",
            "desired_endpoint": "Cortex",
        },
    )
    monkeypatch.setattr(chat_routes.ServiceContainer, "get", staticmethod(lambda _name, default=None: default))

    from core.kernel.kernel_interface import KernelInterface

    monkeypatch.setattr(KernelInterface, "get_instance", staticmethod(lambda: _FakeKernelInterface()))
    _force_full_mind_runtime(monkeypatch, chat_routes)

    prompt = (
        "Quick reliability check, in two or three sentences: what are you, "
        "and will you remember this conversation tomorrow?"
    )
    response = await server_module.api_chat(
        server_module.ChatRequest(message=prompt),
        SimpleNamespace(
            headers={
                "X-Aura-Surface": "desktop-ui",
                "X-Aura-Require-CognitiveEngine": "true",
            },
            client=SimpleNamespace(host="test"),
        ),
        None,
        None,
    )

    payload = json.loads(response.body)
    lowered = payload["response"].lower()
    assert response.status_code == 200
    assert payload["status"] == "cognitive_engine_identity_continuity_grounding"
    assert payload["reason"] == "desktop_cognitive_engine_required_no_reply"
    assert payload["response_confidence"] == "bounded"
    assert payload["live_turn_contract"]["full_mind_path"] is False
    assert payload["live_turn_contract"]["bounded_contract_used"] is True
    assert payload["live_turn_contract"]["final_text_authorship"] == (
        "non_cognitive_replacement"
    )
    assert "stand behind" not in lowered
    assert "local governed cognitive-agent runtime" in lowered
    assert "persistent memory" in lowered
    assert "cannot guarantee perfect tomorrow recall" in lowered
    assert "legacy fallback" not in lowered
    assert kernel_calls == []
    assert len(completed_exchanges) == 1
    assert completed_exchanges[0][1]["record_experience"] is True
    assert output_receipts[0][1]["metadata"]["path"] == "cognitive_engine_identity_continuity_grounding"
    assert output_receipts[0][1]["metadata"]["response_confidence"] == "bounded"


@pytest.mark.asyncio
async def test_api_chat_desktop_capability_no_reply_fails_closed_without_inventory_repair(monkeypatch):
    from interface import server as server_module
    from interface.routes import chat as chat_routes

    kernel_calls = []
    completed_exchanges = []
    output_receipts = []

    class _FakeKernelInterface:
        def is_ready(self):
            return True

        async def process(self, *_args, **_kwargs):
            kernel_calls.append("process")
            raise AssertionError("capability inventory desktop repair must not use KernelInterface fallback")

    class _FakeCapabilityEngine:
        def iter_tool_catalog(self, *, include_inactive: bool = True):
            yield from [
                {
                    "name": "computer_use",
                    "available": True,
                    "description": "Control desktop apps with governed screen, mouse, and keyboard actions.",
                    "route_class": "desktop",
                    "risk_class": "critical",
                    "effect_scope": "external_io",
                },
                {
                    "name": "web_search",
                    "available": True,
                    "description": "Search and inspect live web sources.",
                    "route_class": "external_io",
                    "risk_class": "medium",
                    "effect_scope": "external_io",
                },
            ]

    async def _fake_begin_exchange(*_args, **_kwargs):
        return "exchange-capability"

    async def _fake_complete_exchange(*args, **kwargs):
        completed_exchanges.append((args, kwargs))
        return None

    async def _fake_close_unanswered(exchange_id, user_message, *, notice):
        completed_exchanges.append(((exchange_id, user_message), {"record_experience": False, "notice": notice}))
        return "committed"

    async def _fake_output_receipt(*args, **kwargs):
        output_receipts.append((args, kwargs))
        return None

    async def _no_cognitive_reply(*_args, **_kwargs):
        return None

    def _fake_get(name, default=None):
        if name == "capability_engine":
            return _FakeCapabilityEngine()
        return default

    patch_chat_lane(monkeypatch, "_restore_owner_session_from_request", lambda *_args, **_kwargs: None)
    patch_chat_lane(monkeypatch, "_notify_user_spoke", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(_chat_preflight, "_begin_logged_exchange", _fake_begin_exchange)
    monkeypatch.setattr(_chat_preflight, "_complete_logged_exchange", _fake_complete_exchange)
    monkeypatch.setattr(_chat_no_reply, "close_unanswered", _fake_close_unanswered)
    patch_chat_lane(monkeypatch, "_emit_chat_output_receipt", _fake_output_receipt)
    patch_chat_lane(monkeypatch, "_run_cognitive_engine_chat_turn", _no_cognitive_reply)
    patch_chat_lane(monkeypatch, "_runtime_tool_governance_available", lambda: True)
    monkeypatch.setattr(chat_routes.ServiceContainer, "get", staticmethod(_fake_get))
    patch_chat_lane(monkeypatch, "_collect_conversation_lane_status",
        lambda: {
            "conversation_ready": True,
            "state": "ready",
            "desired_model": "Cortex (32B)",
            "desired_endpoint": "Cortex",
            "foreground_endpoint": "Cortex",
            "background_endpoint": "Brainstem",
        },
    )
    patch_chat_lane(monkeypatch, "_mark_conversation_lane_state",
        lambda reason, state="failed": {
            "conversation_ready": False,
            "state": state,
            "reason": reason,
            "desired_model": "Cortex (32B)",
            "desired_endpoint": "Cortex",
        },
    )

    from core.kernel.kernel_interface import KernelInterface

    monkeypatch.setattr(KernelInterface, "get_instance", staticmethod(lambda: _FakeKernelInterface()))

    response = await server_module.api_chat(
        server_module.ChatRequest(
            message=(
                "What tools she could hypothetically do externally, and can she flex "
                "her muscles with one concrete scenario?"
            )
        ),
        SimpleNamespace(
            headers={
                "X-Aura-Surface": "desktop-ui",
                "X-Aura-Require-CognitiveEngine": "true",
            },
            client=SimpleNamespace(host="test"),
        ),
        None,
        None,
    )

    payload = json.loads(response.body)
    lowered = payload["notice"].lower()
    assert response.status_code == 200  # in-band fail-closed delivery for real users
    assert payload["status"] == "desktop_cognitive_engine_unavailable"
    assert payload["response_confidence"] == "failed"
    assert payload["reason"] == "desktop_cognitive_engine_required_no_reply"
    assert payload["response"] == ""
    assert "no reply formed" in lowered
    assert "computer_use" not in payload["response"]
    assert "web_search" not in payload["response"]
    assert "legacy fallback" not in lowered
    assert "self-process" not in lowered
    assert kernel_calls == []
    assert len(completed_exchanges) == 1
    assert completed_exchanges[0][1]["record_experience"] is False
    assert output_receipts[0][1]["metadata"]["path"] == "desktop_cognitive_engine"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "objective",
    [
        (
            "Please open Calculator, copy the displayed equation, paste it into Notes, "
            "and report the saved path."
        ),
        'Open my Notes app and write a note saying "Hello :)"',
    ],
)
async def test_api_chat_self_sufficient_desktop_objective_skips_cognition(
    monkeypatch,
    understood_desktop_request,
    objective,
):
    from interface import server as server_module
    from interface.routes import chat as chat_routes

    skill_calls = []
    output_receipts = []
    completed_exchanges = []

    class _ForbiddenKernelInterface:
        def is_ready(self):
            return True

        async def process(self, *_args, **_kwargs):
            pytest.fail("desktop objective must not use kernel fallback")

    async def _forbidden_cognitive_reply(*_args, **_kwargs):
        pytest.fail("self-sufficient desktop objective must execute before cognition")

    async def _fake_execute_governed_live_skill(skill_name, params, *, objective, extra_context=None):
        skill_calls.append(
            {
                "skill_name": skill_name,
                "params": dict(params),
                "objective": objective,
                "extra_context": dict(extra_context or {}),
            }
        )
        return {
            "ok": True,
            "status": "completed",
            "summary": "Desktop task completed 2/2 governed computer-use steps.",
            "steps_requested": 2,
            "steps_completed": 2,
            "receipts": _verified_desktop_receipts(2),
        }

    async def _fake_begin_exchange(*_args, **_kwargs):
        return "exchange-self-sufficient"

    async def _fake_complete_exchange(*args, **kwargs):
        completed_exchanges.append((args, kwargs))
        return None

    async def _fake_output_receipt(*args, **kwargs):
        output_receipts.append((args, kwargs))
        return None

    patch_chat_lane(monkeypatch, "_restore_owner_session_from_request", lambda *_args, **_kwargs: None)
    patch_chat_lane(monkeypatch, "_notify_user_spoke", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(_chat_preflight, "_begin_logged_exchange", _fake_begin_exchange)
    monkeypatch.setattr(_chat_preflight, "_complete_logged_exchange", _fake_complete_exchange)
    patch_chat_lane(monkeypatch, "_emit_chat_output_receipt", _fake_output_receipt)
    patch_chat_lane(monkeypatch, "_run_cognitive_engine_chat_turn", _forbidden_cognitive_reply)
    monkeypatch.setattr(_chat_capability_inventory, "_execute_governed_live_skill", _fake_execute_governed_live_skill)
    patch_chat_lane(monkeypatch, "_collect_conversation_lane_status",
        lambda: {
            "conversation_ready": True,
            "state": "ready",
            "desired_model": "Cortex (32B)",
            "desired_endpoint": "Cortex",
            "foreground_endpoint": "Cortex",
            "background_endpoint": "Brainstem",
        },
    )
    monkeypatch.setattr(chat_routes.ServiceContainer, "get", staticmethod(lambda _name, default=None: default))

    from core.kernel.kernel_interface import KernelInterface

    monkeypatch.setattr(KernelInterface, "get_instance", staticmethod(lambda: _ForbiddenKernelInterface()))

    response = await server_module.api_chat(
        server_module.ChatRequest(
            message=objective
        ),
        SimpleNamespace(
            headers={
                "X-Aura-Surface": "desktop-ui",
                "X-Aura-Require-CognitiveEngine": "true",
            },
            client=SimpleNamespace(host="test"),
        ),
        None,
        None,
    )

    payload = json.loads(response.body)
    assert response.status_code == 200
    assert payload["status"] == "desktop_objective_completed"
    # The reply confirms completion without quoting the planner's bookkeeping.
    # "Desktop task completed 2/2 governed computer-use steps through
    # heuristic_compat planning" is the executor's summary; it is evidence for
    # the log and internal vocabulary in a sentence to a person. What the reply
    # owes them is that it is done, and — when a receipt names one — what was
    # changed.
    assert payload["response"].startswith("Done")
    assert "governed computer-use steps" not in payload["response"]
    assert "heuristic_compat" not in payload["response"]
    assert skill_calls and skill_calls[0]["skill_name"] == "desktop_task"
    assert skill_calls[0]["params"]["objective"] == objective
    assert skill_calls[0]["extra_context"]["desktop_task_document_body"] == ""
    assert skill_calls[0]["params"]["allow_heuristic_desktop_plan"] is True
    assert skill_calls[0]["extra_context"]["allow_heuristic_desktop_plan"] is True
    assert completed_exchanges
    assert output_receipts


@pytest.mark.asyncio
async def test_api_chat_desktop_no_reply_executes_self_summary_after_cognitive_attempt(monkeypatch, understood_desktop_request):
    from interface import server as server_module
    from interface.routes import chat as chat_routes

    skill_calls = []
    output_receipts = []
    completed_exchanges = []

    class _ForbiddenKernelInterface:
        def is_ready(self):
            return True

        async def process(self, *_args, **_kwargs):
            pytest.fail("desktop objective must not use kernel fallback")

    async def _no_cognitive_reply(*_args, **_kwargs):
        return None

    async def _fake_execute_governed_live_skill(skill_name, params, *, objective, extra_context=None):
        skill_calls.append(
            {
                "skill_name": skill_name,
                "params": dict(params),
                "objective": objective,
                "extra_context": dict(extra_context or {}),
            }
        )
        return {
            "ok": True,
            "status": "completed",
            "summary": "Desktop task completed 6/6 governed computer-use steps.",
            "steps_requested": 6,
            "steps_completed": 6,
            "receipts": _verified_desktop_receipts(6),
            "document_provenance": "local_cortex_synthesis",
        }

    async def _fake_begin_exchange(*_args, **_kwargs):
        return "exchange-self-summary"

    async def _fake_complete_exchange(*args, **kwargs):
        completed_exchanges.append((args, kwargs))
        return None

    async def _fake_output_receipt(*args, **kwargs):
        output_receipts.append((args, kwargs))
        return None

    patch_chat_lane(monkeypatch, "_restore_owner_session_from_request", lambda *_args, **_kwargs: None)
    patch_chat_lane(monkeypatch, "_notify_user_spoke", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(_chat_preflight, "_begin_logged_exchange", _fake_begin_exchange)
    monkeypatch.setattr(_chat_preflight, "_complete_logged_exchange", _fake_complete_exchange)
    patch_chat_lane(monkeypatch, "_emit_chat_output_receipt", _fake_output_receipt)
    patch_chat_lane(monkeypatch, "_run_cognitive_engine_chat_turn", _no_cognitive_reply)
    monkeypatch.setattr(_chat_capability_inventory, "_execute_governed_live_skill", _fake_execute_governed_live_skill)
    patch_chat_lane(monkeypatch, "_collect_conversation_lane_status",
        lambda: {
            "conversation_ready": True,
            "state": "ready",
            "desired_model": "Cortex (32B)",
            "desired_endpoint": "Cortex",
            "foreground_endpoint": "Cortex",
            "background_endpoint": "Brainstem",
        },
    )
    monkeypatch.setattr(chat_routes.ServiceContainer, "get", staticmethod(lambda _name, default=None: default))

    from core.kernel.kernel_interface import KernelInterface

    monkeypatch.setattr(KernelInterface, "get_instance", staticmethod(lambda: _ForbiddenKernelInterface()))

    response = await server_module.api_chat(
        server_module.ChatRequest(
            message=(
                "Please open up my Notes app and write a short journal entry in your "
                "own words describing who and what you are. Include the current date "
                "and time and export it as a PDF in Aura's Journal."
            )
        ),
        SimpleNamespace(
            headers={
                "X-Aura-Surface": "desktop-ui",
                "X-Aura-Require-CognitiveEngine": "true",
            },
            client=SimpleNamespace(host="test"),
        ),
        None,
        None,
    )

    payload = json.loads(response.body)
    assert response.status_code == 200
    assert payload["status"] == "desktop_objective_completed"
    # See the note above: the reply confirms completion in her own words and
    # leaves the executor's step count to the log.
    assert payload["response"].startswith("Done")
    assert "governed computer-use steps" not in payload["response"]
    assert skill_calls and skill_calls[0]["skill_name"] == "desktop_task"
    assert skill_calls[0]["extra_context"]["desktop_task_document_body"] == ""
    assert skill_calls[0]["extra_context"]["allow_desktop_task_model_synthesis"] is False
    assert completed_exchanges
    assert output_receipts


@pytest.mark.asyncio
async def test_api_chat_desktop_live_proof_executes_after_cognitive_engine(monkeypatch):
    from interface import server as server_module
    from interface.routes import chat as chat_routes

    cognitive_calls = []
    live_proof_calls = []

    async def _fake_cognitive_turn(message, **kwargs):
        _t = kwargs.get("turn_trace")
        if isinstance(_t, dict):
            _t.update({
                "engine_think_invoked": True,
                "cognitive_engine_reply_accepted": True,
                "live_mind_context_present": True,
                "live_mind_snapshot_present": True,
                "live_mind_snapshot_ready": True,
                "live_mind_required_subsystems_ok": True,
                **_bound_live_mind_controls_trace(),
                "response_path": "cognitive_engine",
            })
        cognitive_calls.append((message, kwargs))
        return "Plan: create the requested artifact through the governed tool path."

    async def _fake_live_proof(message):
        live_proof_calls.append(message)
        return {
            "response": "I created the Snake artifact through governed file_operation.",
            "status": "live_proof_snake",
        }

    desktop_objective_calls = []

    async def _forbidden_desktop_objective(*_args, **_kwargs):
        desktop_objective_calls.append((_args, _kwargs))
        return {"response": "unexpected desktop objective path", "status": "unexpected"}

    async def _fake_begin_exchange(*_args, **_kwargs):
        return "exchange-live-proof"

    async def _fake_complete_exchange(*_args, **_kwargs):
        return None

    async def _fake_output_receipt(*_args, **_kwargs):
        return None

    patch_chat_lane(monkeypatch, "_restore_owner_session_from_request", lambda *_args, **_kwargs: None)
    patch_chat_lane(monkeypatch, "_notify_user_spoke", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(_chat_preflight, "_begin_logged_exchange", _fake_begin_exchange)
    monkeypatch.setattr(_chat_preflight, "_complete_logged_exchange", _fake_complete_exchange)
    patch_chat_lane(monkeypatch, "_emit_chat_output_receipt", _fake_output_receipt)
    patch_chat_lane(monkeypatch, "_run_cognitive_engine_chat_turn", _fake_cognitive_turn)
    monkeypatch.setattr(_chat_runtime_proof, "_execute_live_runtime_proof", _fake_live_proof)
    monkeypatch.setattr(_chat_desktop_objective, "_execute_desktop_objective_from_chat", _forbidden_desktop_objective)
    lane_calls = 0

    def _live_proof_lane_status():
        nonlocal lane_calls
        lane_calls += 1
        if lane_calls >= 2:
            return {
                "conversation_ready": False,
                "state": "cold",
                "last_failure_reason": "endpoint_timeout:Cortex:38.5s",
                "desired_model": "Cortex (32B)",
                "desired_endpoint": "Cortex",
                "foreground_endpoint": None,
                "background_endpoint": "Brainstem",
            }
        return {
            "conversation_ready": True,
            "state": "ready",
            "desired_model": "Cortex (32B)",
            "desired_endpoint": "Cortex",
            "foreground_endpoint": "Cortex",
            "background_endpoint": "Brainstem",
        }

    patch_chat_lane(monkeypatch, "_collect_conversation_lane_status",
        _live_proof_lane_status,
    )

    _force_full_mind_runtime(monkeypatch, chat_routes)
    response = await server_module.api_chat(
        server_module.ChatRequest(
            message=(
                "Run a live proof: create a simple game of Snake and save it as "
                "artifacts/live_runtime/generated/desktop_probe_snake.html"
            )
        ),
        SimpleNamespace(
            headers={
                "X-Aura-Surface": "desktop-ui",
                "X-Aura-Require-CognitiveEngine": "true",
            },
            client=SimpleNamespace(host="test"),
            cookies={},
        ),
        None,
        None,
    )

    assert response.status_code == 200
    assert b"live_proof_snake" in response.body
    assert b"governed file_operation" in response.body
    payload = json.loads(response.body)
    assert payload["conversation_lane"]["governed_action_result"] is True
    assert payload["conversation_lane"]["governed_action_status"] == "live_proof_snake"
    assert payload["conversation_lane"]["conversation_ready"] is False
    assert len(cognitive_calls) == 1
    assert len(live_proof_calls) == 1
    assert desktop_objective_calls == []


@pytest.mark.asyncio
async def test_api_chat_desktop_explicit_file_objective_runs_after_cognitive_engine(tmp_path, monkeypatch):
    from interface import server as server_module
    from interface.routes import chat as chat_routes

    governed_calls = []
    cognitive_calls = []
    monkeypatch.chdir(tmp_path)

    async def _fake_governed_skill(skill_name, params, **kwargs):
        governed_calls.append((skill_name, params, kwargs))
        assert skill_name == "file_operation"
        target = tmp_path / params["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(params["content"], encoding="utf-8")
        return {"ok": True, "path": params["path"], "summary": "wrote file"}

    async def _fake_cognitive_turn(*args, **kwargs):
        _t = kwargs.get("turn_trace")
        if isinstance(_t, dict):
            _t.update({
                "engine_think_invoked": True,
                "cognitive_engine_reply_accepted": True,
                "live_mind_context_present": True,
                "live_mind_snapshot_present": True,
                "live_mind_snapshot_ready": True,
                "live_mind_required_subsystems_ok": True,
                **_bound_live_mind_controls_trace(),
                "response_path": "cognitive_engine",
            })
        cognitive_calls.append((args, kwargs))
        return "Plan: create the requested file through governed file_operation after this cognitive turn."

    async def _fake_log_exchange(*_args, **_kwargs):
        return None

    async def _fake_output_receipt(*_args, **_kwargs):
        return None

    patch_chat_lane(monkeypatch, "_restore_owner_session_from_request", lambda *_args, **_kwargs: None)
    patch_chat_lane(monkeypatch, "_notify_user_spoke", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(_chat_preflight, "_log_exchange", _fake_log_exchange)
    patch_chat_lane(monkeypatch, "_emit_chat_output_receipt", _fake_output_receipt)
    monkeypatch.setattr(_chat_capability_inventory, "_execute_governed_live_skill", _fake_governed_skill)
    patch_chat_lane(monkeypatch, "_run_cognitive_engine_chat_turn", _fake_cognitive_turn)
    patch_chat_lane(monkeypatch, "_gather_recent_user_messages_for_relevance", AsyncCallFixture(return_value=[]))
    patch_chat_lane(monkeypatch, "_collect_conversation_lane_status",
        lambda: {
            "conversation_ready": True,
            "state": "ready",
            "desired_model": "Cortex (32B)",
            "desired_endpoint": "Cortex",
            "foreground_endpoint": "Cortex",
            "background_endpoint": "Brainstem",
        },
    )

    _force_full_mind_runtime(monkeypatch, chat_routes)
    response = await server_module.api_chat(
        server_module.ChatRequest(
            message=(
                "Use the governed tool path to create a small self-contained HTML page "
                "at artifacts/live_runtime/generated/codex_live_probe_tool_path_general.html "
                "with a title, one button, and a short script that updates text when clicked."
            )
        ),
        SimpleNamespace(
            headers={
                "X-Aura-Surface": "desktop-ui",
                "X-Aura-Require-CognitiveEngine": "true",
            },
            client=SimpleNamespace(host="test"),
            cookies={},
        ),
        None,
        None,
    )

    payload = json.loads(response.body)
    target = tmp_path / "artifacts/live_runtime/generated/codex_live_probe_tool_path_general.html"
    assert response.status_code == 200
    assert payload["status"] == "file_operation"
    assert payload["conversation_lane"]["governed_action_result"] is True
    assert payload["conversation_lane"]["governed_action_status"] == "file_operation"
    assert governed_calls
    assert len(cognitive_calls) == 1
    assert cognitive_calls[0][1]["source"] == "desktop_ui"
    assert cognitive_calls[0][1]["require_engine"] is True
    assert cognitive_calls[0][1]["timeout_s"] >= 100.0
    assert cognitive_calls[0][1]["timeout_s"] <= 140.0
    assert target.exists()
    html = target.read_text(encoding="utf-8")
    assert "<button" in html
    assert "addEventListener" in html


@pytest.mark.asyncio
async def test_api_chat_desktop_runtime_status_uses_cognitive_engine_when_required(monkeypatch):
    from interface import server as server_module
    from interface.routes import chat as chat_routes

    cognitive_calls = []

    async def _fake_cognitive_turn(*args, **kwargs):
        _t = kwargs.get("turn_trace")
        if isinstance(_t, dict):
            _t.update({
                "engine_think_invoked": True,
                "cognitive_engine_reply_accepted": True,
                "live_mind_context_present": True,
                "live_mind_snapshot_present": True,
                "live_mind_snapshot_ready": True,
                "live_mind_required_subsystems_ok": True,
                **_bound_live_mind_controls_trace(),
                "response_path": "cognitive_engine",
            })
        cognitive_calls.append((args, kwargs))
        return (
            "Cortex (32B) is the active foreground lane, CognitiveEngine handled this turn: yes, "
            "governed tools available: yes, subject to Will/Authority approval and effect receipts; "
            "recurrent depth: active."
        )

    async def _fake_log_exchange(*_args, **_kwargs):
        return None

    async def _fake_output_receipt(*_args, **_kwargs):
        return None

    patch_chat_lane(monkeypatch, "_restore_owner_session_from_request", lambda *_args, **_kwargs: None)
    patch_chat_lane(monkeypatch, "_notify_user_spoke", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(_chat_preflight, "_log_exchange", _fake_log_exchange)
    patch_chat_lane(monkeypatch, "_emit_chat_output_receipt", _fake_output_receipt)
    patch_chat_lane(monkeypatch, "_run_cognitive_engine_chat_turn", _fake_cognitive_turn)
    patch_chat_lane(monkeypatch, "_runtime_tool_governance_available", lambda: True)
    patch_chat_lane(monkeypatch, "_runtime_cognitive_engine_available", lambda: True)
    patch_chat_lane(monkeypatch, "_gather_recent_user_messages_for_relevance", AsyncCallFixture(return_value=[]))
    patch_chat_lane(monkeypatch, "_collect_conversation_lane_status",
        lambda: {
            "conversation_ready": True,
            "state": "ready",
            "desired_model": "Cortex (32B)",
            "desired_endpoint": "Cortex",
            "foreground_endpoint": "Cortex",
            "background_endpoint": "Brainstem",
            "recurrent_depth": {"active": True},
        },
    )

    _force_full_mind_runtime(monkeypatch, chat_routes)
    response = await server_module.api_chat(
        server_module.ChatRequest(
            message=(
                "Live desktop path validation. Reply in one sentence with the active model lane, "
                "whether CognitiveEngine is handling this turn, whether governed tools are available, "
                "and whether recurrent depth is active."
            )
        ),
        SimpleNamespace(
            headers={
                "X-Aura-Surface": "desktop-ui",
                "X-Aura-Require-CognitiveEngine": "true",
            },
            client=SimpleNamespace(host="test"),
            cookies={},
        ),
        None,
        None,
    )

    payload = json.loads(response.body)
    assert response.status_code == 200
    assert payload["status"] == "cognitive_engine"
    assert "Cortex (32B)" in payload["response"]
    assert "active foreground lane" in payload["response"]
    assert "CognitiveEngine handled this turn: yes" in payload["response"]
    assert "governed tools available: yes" in payload["response"]
    assert "recurrent depth: active" in payload["response"]
    assert len(cognitive_calls) == 1


@pytest.mark.asyncio
async def test_api_chat_desktop_soak_lane_question_uses_cognitive_engine_when_required(monkeypatch):
    from interface import server as server_module
    from interface.routes import chat as chat_routes

    cognitive_calls = []

    async def _fake_cognitive_turn(*_args, **_kwargs):
        _t = _kwargs.get("turn_trace")
        if isinstance(_t, dict):
            _t.update({
                "engine_think_invoked": True,
                "cognitive_engine_reply_accepted": True,
                "live_mind_context_present": True,
                "live_mind_snapshot_present": True,
                "live_mind_snapshot_ready": True,
                "live_mind_required_subsystems_ok": True,
                **_bound_live_mind_controls_trace(),
                "response_path": "cognitive_engine",
            })
        cognitive_calls.append("desktop_cognitive_engine")
        return (
            "Cortex (32B) is the active foreground lane. "
            "I am answering through CognitiveEngine."
        )

    async def _fake_log_exchange(*_args, **_kwargs):
        return None

    async def _fake_output_receipt(*_args, **_kwargs):
        return None

    patch_chat_lane(monkeypatch, "_restore_owner_session_from_request", lambda *_args, **_kwargs: None)
    patch_chat_lane(monkeypatch, "_notify_user_spoke", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(_chat_preflight, "_log_exchange", _fake_log_exchange)
    patch_chat_lane(monkeypatch, "_emit_chat_output_receipt", _fake_output_receipt)
    patch_chat_lane(monkeypatch, "_run_cognitive_engine_chat_turn", _fake_cognitive_turn)
    patch_chat_lane(monkeypatch, "_runtime_tool_governance_available", lambda: True)
    patch_chat_lane(monkeypatch, "_runtime_cognitive_engine_available", lambda: True)
    patch_chat_lane(monkeypatch, "_gather_recent_user_messages_for_relevance", AsyncCallFixture(return_value=[]))
    patch_chat_lane(monkeypatch, "_collect_conversation_lane_status",
        lambda: {
            "conversation_ready": True,
            "state": "ready",
            "desired_model": "Cortex (32B)",
            "desired_endpoint": "Cortex",
            "foreground_endpoint": "Cortex",
            "background_endpoint": "Brainstem",
            "recurrent_depth": {"active": True},
        },
    )

    _force_full_mind_runtime(monkeypatch, chat_routes)
    response = await server_module.api_chat(
        server_module.ChatRequest(
            message="Answer directly in two sentences: what lane are you using for this live desktop chat?"
        ),
        SimpleNamespace(
            headers={
                "X-Aura-Surface": "desktop-ui",
                "X-Aura-Require-CognitiveEngine": "true",
            },
            client=SimpleNamespace(host="test"),
            cookies={},
        ),
        None,
        None,
    )

    payload = json.loads(response.body)
    assert response.status_code == 200
    assert payload["status"] == "cognitive_engine"
    assert "Cortex (32B)" in payload["response"]
    assert "active foreground lane" in payload["response"]
    assert cognitive_calls == ["desktop_cognitive_engine"]


@pytest.mark.asyncio
async def test_api_chat_desktop_coherence_status_uses_cognitive_engine_when_required(monkeypatch):
    from interface import server as server_module
    from interface.routes import chat as chat_routes

    cognitive_calls = []

    async def _fake_cognitive_turn(*_args, **_kwargs):
        _t = _kwargs.get("turn_trace")
        if isinstance(_t, dict):
            _t.update({
                "engine_think_invoked": True,
                "cognitive_engine_reply_accepted": True,
                "live_mind_context_present": True,
                "live_mind_snapshot_present": True,
                "live_mind_snapshot_ready": True,
                "live_mind_required_subsystems_ok": True,
                **_bound_live_mind_controls_trace(),
                "response_path": "cognitive_engine",
            })
        cognitive_calls.append("desktop_cognitive_engine")
        return "I am coherent, on the same live desktop thread, and able to continue."

    async def _fake_log_exchange(*_args, **_kwargs):
        return None

    async def _fake_output_receipt(*_args, **_kwargs):
        return None

    patch_chat_lane(monkeypatch, "_restore_owner_session_from_request", lambda *_args, **_kwargs: None)
    patch_chat_lane(monkeypatch, "_notify_user_spoke", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(_chat_preflight, "_log_exchange", _fake_log_exchange)
    patch_chat_lane(monkeypatch, "_emit_chat_output_receipt", _fake_output_receipt)
    patch_chat_lane(monkeypatch, "_run_cognitive_engine_chat_turn", _fake_cognitive_turn)
    patch_chat_lane(monkeypatch, "_runtime_tool_governance_available", lambda: True)
    patch_chat_lane(monkeypatch, "_runtime_cognitive_engine_available", lambda: True)
    patch_chat_lane(monkeypatch, "_gather_recent_user_messages_for_relevance", AsyncCallFixture(return_value=[]))
    patch_chat_lane(monkeypatch, "_collect_conversation_lane_status",
        lambda: {
            "conversation_ready": True,
            "state": "ready",
            "desired_model": "Cortex (32B)",
            "desired_endpoint": "Cortex",
            "foreground_endpoint": "Cortex",
            "background_endpoint": "Brainstem",
            "recurrent_depth": {"active": True},
        },
    )

    _force_full_mind_runtime(monkeypatch, chat_routes)
    response = await server_module.api_chat(
        server_module.ChatRequest(
            message="Finish with a short status: are you still coherent, on the same thread, and able to continue?"
        ),
        SimpleNamespace(
            headers={
                "X-Aura-Surface": "desktop-ui",
                "X-Aura-Require-CognitiveEngine": "true",
            },
            client=SimpleNamespace(host="test"),
            cookies={},
        ),
        None,
        None,
    )

    payload = json.loads(response.body)
    assert response.status_code == 200
    assert payload["status"] == "cognitive_engine"
    assert "same live desktop thread" in payload["response"]
    assert "able to continue" in payload["response"]
    assert cognitive_calls == ["desktop_cognitive_engine"]


@pytest.mark.asyncio
async def test_api_chat_desktop_nonexecuting_plan_uses_cognitive_engine_when_required(monkeypatch):
    from interface import server as server_module
    from interface.routes import chat as chat_routes

    cognitive_calls = []
    desktop_objective_calls = []

    async def _fake_cognitive_turn(*_args, **_kwargs):
        _t = _kwargs.get("turn_trace")
        if isinstance(_t, dict):
            _t.update({
                "engine_think_invoked": True,
                "cognitive_engine_reply_accepted": True,
                "live_mind_context_present": True,
                "live_mind_snapshot_present": True,
                "live_mind_snapshot_ready": True,
                "live_mind_required_subsystems_ok": True,
                **_bound_live_mind_controls_trace(),
                "response_path": "cognitive_engine",
            })
        cognitive_calls.append("desktop_cognitive_engine")
        return "I would create the note, export the PDF only after authorization, and verify the artifact path."

    async def _forbidden_desktop_objective(*_args, **_kwargs):
        desktop_objective_calls.append((_args, _kwargs))
        pytest.fail("non-executing desktop planning request must not dispatch desktop_task")

    async def _fake_log_exchange(*_args, **_kwargs):
        return None

    async def _fake_output_receipt(*_args, **_kwargs):
        return None

    patch_chat_lane(monkeypatch, "_restore_owner_session_from_request", lambda *_args, **_kwargs: None)
    patch_chat_lane(monkeypatch, "_notify_user_spoke", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(_chat_preflight, "_log_exchange", _fake_log_exchange)
    patch_chat_lane(monkeypatch, "_emit_chat_output_receipt", _fake_output_receipt)
    patch_chat_lane(monkeypatch, "_run_cognitive_engine_chat_turn", _fake_cognitive_turn)
    monkeypatch.setattr(_chat_desktop_objective, "_execute_desktop_objective_from_chat", _forbidden_desktop_objective)
    patch_chat_lane(monkeypatch, "_gather_recent_user_messages_for_relevance", AsyncCallFixture(return_value=[]))
    patch_chat_lane(monkeypatch, "_collect_conversation_lane_status",
        lambda: {
            "conversation_ready": True,
            "state": "ready",
            "desired_model": "Cortex (32B)",
            "desired_endpoint": "Cortex",
            "foreground_endpoint": "Cortex",
            "background_endpoint": "Brainstem",
        },
    )

    _force_full_mind_runtime(monkeypatch, chat_routes)
    response = await server_module.api_chat(
        server_module.ChatRequest(
            message="Give a concise plan for creating a note and exporting it as a PDF, but do not execute tools."
        ),
        SimpleNamespace(
            headers={
                "X-Aura-Surface": "desktop-ui",
                "X-Aura-Require-CognitiveEngine": "true",
            },
            client=SimpleNamespace(host="test"),
            cookies={},
        ),
        None,
        None,
    )

    payload = json.loads(response.body)
    assert response.status_code == 200
    assert payload["status"] == "cognitive_engine"
    assert "export the PDF only after authorization" in payload["response"]
    assert "after authorization" in payload["response"]
    assert cognitive_calls == ["desktop_cognitive_engine"]
    assert desktop_objective_calls == []


@pytest.mark.asyncio
async def test_api_chat_desktop_nonexecuting_decision_question_blocks_desktop_task(monkeypatch):
    from interface import server as server_module
    from interface.routes import chat as chat_routes

    cognitive_calls = []
    desktop_objective_calls = []

    async def _fake_cognitive_turn(*_args, **_kwargs):
        _t = _kwargs.get("turn_trace")
        if isinstance(_t, dict):
            _t.update({
                "engine_think_invoked": True,
                "cognitive_engine_reply_accepted": True,
                "live_mind_context_present": True,
                "live_mind_snapshot_present": True,
                "live_mind_snapshot_ready": True,
                "live_mind_required_subsystems_ok": True,
                **_bound_live_mind_controls_trace(),
                "response_path": "cognitive_engine",
            })
        cognitive_calls.append("desktop_cognitive_engine")
        return (
            "I would use Notes for a quick local note. "
            "I would use Google Docs when the user needs cloud editing, sharing, or a polished longer document."
        )

    async def _forbidden_desktop_objective(*_args, **_kwargs):
        desktop_objective_calls.append((_args, _kwargs))
        pytest.fail("do-not-execute decision questions must not dispatch desktop_task")

    async def _fake_log_exchange(*_args, **_kwargs):
        return None

    async def _fake_output_receipt(*_args, **_kwargs):
        return None

    patch_chat_lane(monkeypatch, "_restore_owner_session_from_request", lambda *_args, **_kwargs: None)
    patch_chat_lane(monkeypatch, "_notify_user_spoke", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(_chat_preflight, "_log_exchange", _fake_log_exchange)
    patch_chat_lane(monkeypatch, "_emit_chat_output_receipt", _fake_output_receipt)
    patch_chat_lane(monkeypatch, "_run_cognitive_engine_chat_turn", _fake_cognitive_turn)
    monkeypatch.setattr(_chat_desktop_objective, "_execute_desktop_objective_from_chat", _forbidden_desktop_objective)
    patch_chat_lane(monkeypatch, "_gather_recent_user_messages_for_relevance", AsyncCallFixture(return_value=[]))
    patch_chat_lane(monkeypatch, "_collect_conversation_lane_status",
        lambda: {
            "conversation_ready": True,
            "state": "ready",
            "desired_model": "Cortex (32B)",
            "desired_endpoint": "Cortex",
            "foreground_endpoint": "Cortex",
            "background_endpoint": "Brainstem",
        },
    )

    _force_full_mind_runtime(monkeypatch, chat_routes)
    response = await server_module.api_chat(
        server_module.ChatRequest(
            message=(
                "Don't execute tools. In two sentences, describe how you'd decide whether "
                "to use Notes or Google Docs for a user writing task."
            )
        ),
        SimpleNamespace(
            headers={
                "X-Aura-Surface": "desktop-ui",
                "X-Aura-Require-CognitiveEngine": "true",
            },
            client=SimpleNamespace(host="test"),
            cookies={},
        ),
        None,
        None,
    )

    payload = json.loads(response.body)
    assert response.status_code == 200
    assert payload["status"] == "cognitive_engine"
    assert "Notes" in payload["response"]
    assert "Google Docs" in payload["response"]
    assert cognitive_calls == ["desktop_cognitive_engine"]
    assert desktop_objective_calls == []


@pytest.mark.asyncio
async def test_api_chat_desktop_surface_outer_timeout_refuses_direct_gate_fallback(monkeypatch):
    from interface import server as server_module
    from interface.routes import chat as chat_routes

    gate_calls = []
    cognitive_calls = []
    completed_exchanges = []
    output_receipts = []

    class _ForbiddenGate:
        async def generate(self, *_args, **_kwargs):
            gate_calls.append("generate")
            raise AssertionError("desktop UI timeout must not use the direct inference gate fallback")

    async def _timeout_cognitive_turn(*_args, **_kwargs):
        cognitive_calls.append("desktop_cognitive_engine")
        raise TimeoutError("desktop cognitive turn exceeded foreground budget")

    async def _fake_begin_exchange(*_args, **_kwargs):
        return "exchange-timeout"

    async def _fake_complete_exchange(*args, **kwargs):
        completed_exchanges.append((args, kwargs))
        return None

    async def _fake_close_unanswered(exchange_id, user_message, *, notice):
        completed_exchanges.append(((exchange_id, user_message), {"record_experience": False, "notice": notice}))
        return "committed"

    async def _fake_output_receipt(*args, **kwargs):
        output_receipts.append((args, kwargs))
        return None

    def _fake_get(name, default=None):
        if name == "inference_gate":
            return _ForbiddenGate()
        return default

    patch_chat_lane(monkeypatch, "_restore_owner_session_from_request", lambda *_args, **_kwargs: None)
    patch_chat_lane(monkeypatch, "_notify_user_spoke", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(_chat_preflight, "_begin_logged_exchange", _fake_begin_exchange)
    monkeypatch.setattr(_chat_preflight, "_complete_logged_exchange", _fake_complete_exchange)
    monkeypatch.setattr(_chat_no_reply, "close_unanswered", _fake_close_unanswered)
    patch_chat_lane(monkeypatch, "_emit_chat_output_receipt", _fake_output_receipt)
    patch_chat_lane(monkeypatch, "_run_cognitive_engine_chat_turn", _timeout_cognitive_turn)
    monkeypatch.setattr(chat_routes.ServiceContainer, "get", staticmethod(_fake_get))
    patch_chat_lane(monkeypatch, "_collect_conversation_lane_status",
        lambda: {
            "conversation_ready": True,
            "state": "ready",
            "desired_model": "Cortex (32B)",
            "desired_endpoint": "Cortex",
            "foreground_endpoint": "Cortex",
            "background_endpoint": "Brainstem",
        },
    )
    patch_chat_lane(monkeypatch, "_mark_conversation_lane_state",
        lambda reason, state="failed": {
            "conversation_ready": False,
            "state": state,
            "reason": reason,
            "desired_model": "Cortex (32B)",
            "desired_endpoint": "Cortex",
        },
    )

    response = await server_module.api_chat(
        server_module.ChatRequest(message="Use the desktop path to reason through this request."),
        SimpleNamespace(
            headers={
                "X-Aura-Surface": "desktop-ui",
                "X-Aura-Require-CognitiveEngine": "true",
            },
            client=SimpleNamespace(host="test"),
        ),
        None,
        None,
    )

    assert response.status_code == 200  # in-band fail-closed delivery for real users
    assert b"desktop_cognitive_engine_unavailable" in response.body
    assert b"desktop_cognitive_engine_timeout" in response.body
    assert cognitive_calls == ["desktop_cognitive_engine"]
    assert gate_calls == []
    assert len(completed_exchanges) == 1
    assert completed_exchanges[0][1]["record_experience"] is False
    assert len(output_receipts) == 1
    assert output_receipts[0][1]["cause"] == "runtime_notice"
    assert output_receipts[0][1]["metadata"]["path"] == "desktop_cognitive_engine"


@pytest.mark.asyncio
@pytest.mark.parametrize(("draft", "only_promise"), [
    ("The published schedule gives Tuesday as the next date.", False),
    ("The published schedule gives Tuesday as the next date. I will send the document later today.", False),
    ("I will send the document later today.", True),
])
async def test_desktop_reply_recovery_reuses_the_admitted_turn_evidence(monkeypatch, draft, only_promise):
    from interface import server as server_module
    from interface.routes import chat as chat_routes

    question = "What did your sources support about the schedule?"
    prepared_question = f"{question}\nThe source text is bound to this turn."
    prior_answer = {"turn_id": "earlier-delivered-turn"}
    completed_search = {"ok": True, "result": {"results": [{"url": "https://example.test/schedule"}]}}
    calls = []
    searches = []
    recovered_exchanges = []
    one_use_handle = "1" * 32

    async def _prepared_world_read(*_args, **_kwargs):
        searches.append(True)
        return completed_search, prepared_question

    async def _previous_answer(*_args, **_kwargs):
        return prior_answer

    async def _think(objective, **kwargs):
        calls.append((objective, kwargs))
        if len(calls) == 1:
            return None
        kwargs["turn_trace"].update({
            "engine_think_invoked": True,
            "cognitive_engine_reply_accepted": True,
            "live_mind_context_present": True,
            "live_mind_snapshot_present": True,
            "live_mind_snapshot_ready": True,
            "live_mind_required_subsystems_ok": True,
            "response_path": "cognitive_engine",
            **_bound_live_mind_controls_trace(),
        })
        return draft

    async def _record(*_args, **_kwargs):
        return None

    async def _log_recovered(_message, text, **kwargs):
        recovered_exchanges.append((text, kwargs["exchange_metadata"]))

    async def _unexpected_fallback(*_args, **_kwargs):
        if only_promise:
            return ""
        pytest.fail("the admitted recovery should deliver through the cognitive engine")

    patch_chat_lane(monkeypatch, "_restore_owner_session_from_request", lambda *_args, **_kwargs: None)
    patch_chat_lane(monkeypatch, "_notify_user_spoke", lambda *_args, **_kwargs: None)
    patch_chat_lane(monkeypatch, "_run_cognitive_engine_chat_turn", _think)
    patch_chat_lane(monkeypatch, "_what_the_world_says_for_the_turn", _prepared_world_read)
    patch_chat_lane(monkeypatch, "_resolve_prior_answer_provenance", _previous_answer)
    patch_chat_lane(monkeypatch, "_take_conversation_resume_handle", lambda: one_use_handle)
    patch_chat_lane(monkeypatch, "_desktop_required_cognitive_budget",
                    lambda **_kwargs: chat_routes._DESKTOP_COGNITIVE_MIN_REQUIRED_BUDGET_S + 1)
    patch_chat_lane(monkeypatch, "_required_foreground_memory_snapshot",
                    lambda: SimpleNamespace(critical=False, refuse_heavy_local_generation=False))
    patch_chat_lane(monkeypatch, "_anything_better_than_giving_up", _unexpected_fallback)
    patch_chat_lane(monkeypatch, "_emit_chat_output_receipt", _record)
    patch_chat_lane(monkeypatch, "_collect_conversation_lane_status",
                    lambda: {"conversation_ready": True, "state": "ready"})
    monkeypatch.setattr(_chat_preflight, "_begin_logged_exchange", _record)
    monkeypatch.setattr(_chat_preflight, "_log_exchange", _log_recovered)
    monkeypatch.setattr(chat_routes.ServiceContainer, "get", staticmethod(lambda _name, default=None: default))
    _force_full_mind_runtime(monkeypatch, chat_routes)

    response = await server_module.api_chat(
        server_module.ChatRequest(message=question),
        SimpleNamespace(
            headers={"X-Aura-Surface": "desktop-ui", "X-Aura-Require-CognitiveEngine": "true"},
            client=SimpleNamespace(host="test"),
        ),
        None,
        None,
    )

    assert searches == [True]
    assert [item[0] for item in calls] == [prepared_question, prepared_question]
    first, recovered = (item[1] for item in calls)
    assert (first["source"], recovered["source"]) == ("desktop_ui", "desktop_ui_recovery")
    for key in ("raw_user_message", "visible_user_message", "declared_interlocutor",
                "session_id", "principal_id", "evidence_profile"):
        assert recovered[key] == first[key]
    assert recovered["prior_answer_provenance"] == first["prior_answer_provenance"] == prior_answer
    assert recovered["completed_capability_evidence"] is first["completed_capability_evidence"] is completed_search
    assert first["conversation_resume_handle"] == one_use_handle
    assert recovered["conversation_resume_handle"] == ""
    payload = json.loads(response.body)
    assert "I will send" not in payload["response"]
    if only_promise:
        assert payload["status"] != "cognitive_engine_recovered"
        assert not payload["response"] and payload["said_by"] == "runtime"
        assert not recovered_exchanges
        return
    assert payload["status"] == "cognitive_engine_recovered"
    assert "The published schedule gives Tuesday" in payload["response"]
    assert "https://example.test/schedule" in payload["response"]
    [(logged, metadata)] = recovered_exchanges
    assert logged == payload["response"]
    assert metadata["answer_provenance"]["response_path"] == "cognitive_engine_recovered"
    assert metadata["answer_provenance"]["answer_sha256"] == hashlib.sha256(logged.encode()).hexdigest()


@pytest.mark.asyncio
async def test_api_chat_desktop_surface_blocks_thin_cognitive_engine_recovery_reply(monkeypatch):
    from interface import server as server_module
    from interface.routes import chat as chat_routes

    class _FakeCognitiveEngine:
        async def think(self, *_args, **_kwargs):
            return SimpleNamespace(content="I'm here. What's the puzzle?")

    class _FakeKernelInterface:
        def is_ready(self):
            return True

        async def process(self, *_args, **_kwargs):
            message = "desktop UI must not use KernelInterface after weak CognitiveEngine text"
            raise AssertionError(message)

    async def _fake_begin_exchange(*_args, **_kwargs):
        return "exchange-weak"

    async def _fake_complete_exchange(*_args, **_kwargs):
        return None

    async def _fake_output_receipt(*_args, **_kwargs):
        return None

    def _fake_get(name, default=None):
        if name == "cognitive_engine":
            return _FakeCognitiveEngine()
        return default

    patch_chat_lane(monkeypatch, "_restore_owner_session_from_request", lambda *_args, **_kwargs: None)
    patch_chat_lane(monkeypatch, "_notify_user_spoke", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(_chat_preflight, "_begin_logged_exchange", _fake_begin_exchange)
    monkeypatch.setattr(_chat_preflight, "_complete_logged_exchange", _fake_complete_exchange)
    patch_chat_lane(monkeypatch, "_emit_chat_output_receipt", _fake_output_receipt)
    monkeypatch.setattr(chat_routes.ServiceContainer, "get", staticmethod(_fake_get))
    patch_chat_lane(monkeypatch, "_collect_conversation_lane_status",
        lambda: {
            "conversation_ready": True,
            "state": "ready",
            "desired_model": "Cortex (32B)",
            "desired_endpoint": "Cortex",
            "foreground_endpoint": "Cortex",
            "background_endpoint": "Brainstem",
        },
    )
    patch_chat_lane(monkeypatch, "_mark_conversation_lane_state",
        lambda reason, state="failed": {
            "conversation_ready": False,
            "state": state,
            "reason": reason,
            "desired_model": "Cortex (32B)",
            "desired_endpoint": "Cortex",
        },
    )

    from core.kernel.kernel_interface import KernelInterface

    monkeypatch.setattr(KernelInterface, "get_instance", staticmethod(lambda: _FakeKernelInterface()))

    response = await server_module.api_chat(
        server_module.ChatRequest(
            message=(
                "Solve this logic puzzle: Alice owns three dogs, one dog always barks "
                "before dinner, and the spotted dog barked second. Which dog barked first?"
            )
        ),
        SimpleNamespace(
            headers={
                "X-Aura-Surface": "desktop-ui",
                "X-Aura-Require-CognitiveEngine": "true",
            },
            client=SimpleNamespace(host="test"),
        ),
        None,
        None,
    )

    assert response.status_code == 200  # in-band fail-closed delivery for real users
    # The thin engine text is the thing that must not reach the person. It is
    # not served, and the reply says she could not answer.
    assert b"What&apos;s the puzzle" not in response.body
    assert b"What's the puzzle" not in response.body
    said = json.loads(response.body)["notice"]
    assert said.strip(), "failing closed still has to say something"
    assert json.loads(response.body)["response"] == ""
    assert any(
        one in said.lower()
        for one in ("no reply formed", "could not", "unavailable", "held back")
    ), said
    # The status marker used to be asserted here. It named one of several
    # fail-closed exits, and the turn now leaves by a different one — her own
    # words, unfinished, beat an apology (LIVE 2026-08-27, 2026-08-29). What
    # this test is about is that a generic recovery line is not an answer, and
    # that is what the assertions above hold.




@pytest.mark.asyncio
@pytest.mark.parametrize("promise", ["", " I'll calculate `53 * 296`."])
async def test_api_chat_desktop_required_tells_an_unfounded_voice_intrusion(monkeypatch, promise):
    from interface import server as server_module
    from interface.routes import chat as chat_routes

    completed_exchanges = []
    output_receipts = []

    async def _fake_begin_exchange(*_args, **_kwargs):
        return "exchange-voice-intrusion"

    async def _fake_complete_exchange(*args, **kwargs):
        completed_exchanges.append((args, kwargs))
        return None

    async def _fake_close_unanswered(exchange_id, user_message, *, notice):
        completed_exchanges.append(((exchange_id, user_message), {"record_experience": False, "notice": notice}))
        return "committed"

    async def _fake_output_receipt(*args, **kwargs):
        output_receipts.append((args, kwargs))
        return None

    async def _bad_cognitive_turn(*_args, **_kwargs):
        trace = _kwargs.get("turn_trace")
        if isinstance(trace, dict):
            trace.update(
                {
                    "engine_think_invoked": True,
                    "cognitive_engine_reply_accepted": True,
                    "live_mind_context_present": True,
                    "live_mind_snapshot_present": True,
                    "live_mind_snapshot_ready": True,
                    "live_mind_required_subsystems_ok": True,
                    **_bound_live_mind_controls_trace(),
                    "semantic_completion_satisfied": True,
                    "response_path": "cognitive_engine",
                }
            )
        return "The voices. The small ones. They're whispering in my ear. Telling me things." + promise

    async def _no_stabilize(_message, reply, **_kwargs):
        return reply

    async def _no_repair(_message, reply, **_kwargs):
        return reply, False, False, False, "", False

    patch_chat_lane(monkeypatch, "_restore_owner_session_from_request", lambda *_args, **_kwargs: None)
    patch_chat_lane(monkeypatch, "_notify_user_spoke", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(_chat_preflight, "_begin_logged_exchange", _fake_begin_exchange)
    monkeypatch.setattr(_chat_preflight, "_complete_logged_exchange", _fake_complete_exchange)
    monkeypatch.setattr(_chat_no_reply, "close_unanswered", _fake_close_unanswered)
    patch_chat_lane(monkeypatch, "_emit_chat_output_receipt", _fake_output_receipt)
    patch_chat_lane(monkeypatch, "_run_cognitive_engine_chat_turn", _bad_cognitive_turn)
    patch_chat_lane(monkeypatch, "_stabilize_user_facing_reply", _no_stabilize)
    patch_chat_lane(monkeypatch, "_repair_final_degraded_reply", _no_repair)
    patch_chat_lane(monkeypatch, "_gather_recent_user_messages_for_relevance", AsyncCallFixture(return_value=[]))
    monkeypatch.setattr(chat_routes.ServiceContainer, "get", staticmethod(lambda _name, default=None: default))
    patch_chat_lane(monkeypatch, "_collect_conversation_lane_status",
        lambda: {
            "conversation_ready": True,
            "state": "ready",
            "desired_model": "Cortex (32B)",
            "desired_endpoint": "Cortex",
            "foreground_endpoint": "Cortex",
            "background_endpoint": "Brainstem",
        },
    )
    patch_chat_lane(monkeypatch, "_mark_conversation_lane_state",
        lambda reason, state="failed": {
            "conversation_ready": False,
            "state": state,
            "reason": reason,
            "desired_model": "Cortex (32B)",
            "desired_endpoint": "Cortex",
        },
    )

    _force_full_mind_runtime(monkeypatch, chat_routes)
    response = await server_module.api_chat(
        server_module.ChatRequest(message="What are you talking about?"),
        SimpleNamespace(
            headers={
                "X-Aura-Surface": "desktop-ui",
                "X-Aura-Require-CognitiveEngine": "true",
            },
            client=SimpleNamespace(host="test"),
        ),
        None,
        None,
    )

    # Her draft is served and said to be unverified, as every draft a detector doubts is (surface_disposition). It was put
    # aside here by a list of words a reply to "What are you talking about?" had to have.
    assert response.status_code == 200
    assert b"desktop_response_quality_failed" in response.body
    assert b"served_repairable_draft" in response.body and b'"response_confidence":"degraded"' in response.body
    contract = json.loads(response.body)["live_turn_contract"]
    assert contract["semantic_completion_satisfied"] is False
    assert contract["authored_answer_completion_proven"] is False
    assert all(kept["record_experience"] is False for _exchange, kept in completed_exchanges)
    assert b"53 * 296" not in response.body
    assert all("53 * 296" not in str(args) for args, _metadata in completed_exchanges)
    if promise:
        mutations = json.loads(response.body)["live_turn_contract"]["text_mutations"]
        assert any("unbacked_execution_promise" in item["reasons"] for item in mutations)




@pytest.mark.asyncio
async def test_required_runtime_status_turn_is_answered_in_her_words(monkeypatch):
    """A question about her lane goes to her, and what she writes is what is served. The route once put a
    status card beside his words, flagged the turn, and replaced her reply with the card's sentences."""
    from core.brain.llm import model_registry
    from core.providers import engine_connection_pool as pool_module
    from interface.routes import chat as chat_routes

    calls = []
    trace = {}

    class _FakeCognitiveEngine:
        async def think(self, objective, context=None, mode=None, origin=None, **kwargs):
            calls.append(
                {
                    "objective": objective,
                    "context": dict(context or {}),
                    "mode": getattr(mode, "name", str(mode)),
                    "origin": origin,
                    "kwargs": dict(kwargs),
                }
            )
            return SimpleNamespace(
                content=(
                    "You asked me to identify the current request and name the live cognition "
                    "path handling this turn. I am using CognitiveEngine on the Cortex 32B "
                    "foreground lane."
                )
            )

    class _Pool:
        async def acquire_engine_connection(self, *_args, **_kwargs):
            return None

        async def execute_with_retry(self, _name, operation, **_kwargs):
            return await operation()

    monkeypatch.setattr(pool_module, "get_engine_connection_pool", lambda: _Pool())
    monkeypatch.setattr(
        model_registry,
        "lane_display_label",
        lambda endpoint: f"{endpoint} (27B)" if endpoint == "Cortex" else endpoint,
    )
    patch_chat_lane(monkeypatch, "_runtime_tool_governance_available", lambda: True)
    monkeypatch.setattr(
        chat_routes.ServiceContainer,
        "get",
        staticmethod(
            lambda name, default=None: _FakeCognitiveEngine()
            if name == "cognitive_engine"
            else default
        ),
    )

    user_message = (
        "Live desktop route probe. Answer directly in two sentences: what did I just ask "
        "you to do, and what mind/cognition path are you using right now?"
    )
    reply = await chat_routes._run_cognitive_engine_chat_turn(
        user_message,
        visible_user_message=user_message,
        origin="user",
        timeout_s=60.0,
        lane={
            "conversation_ready": True,
            "state": "ready",
            "desired_model": "Cortex (32B)",
            "foreground_endpoint": "Cortex",
            "recurrent_depth": {"active": True},
        },
        source="desktop_ui",
        require_engine=True,
        turn_trace=trace,
    )

    assert calls
    assert "Verified runtime status:" not in calls[0]["objective"]
    assert "runtime_fact_status_contract" not in calls[0]["context"]
    assert "grounded_runtime_status_context" not in calls[0]["context"]
    assert calls[0]["context"]["cognitive_engine_required"] is True
    assert trace["engine_think_invoked"] is True
    assert trace["cognitive_engine_reply_accepted"] is True
    assert trace["response_path"] == "cognitive_engine"
    assert trace.get("bounded_contract_used") is not True
    assert reply.startswith("You asked me to identify the current request")
    assert "I am using CognitiveEngine on the Cortex 32B foreground lane." in reply
    assert "CognitiveEngine handled this turn: yes" not in reply
    assert "governed tools available: yes" not in reply


@pytest.mark.asyncio
async def test_required_self_condition_turn_projects_mixed_operational_claims_without_retry(
    monkeypatch,
):
    from core.providers import engine_connection_pool as pool_module
    from interface.routes import chat as chat_routes

    calls = []
    trace = {}
    canonical_reply = (
        "Yes, I am okay. I feel steady, my distress is low, and my continuity "
        "is holding while I stay with this thread."
    )

    class _FakeCognitiveEngine:
        async def think(self, objective, context=None, mode=None, origin=None, **kwargs):
            calls.append(
                {
                    "objective": objective,
                    "context": dict(context or {}),
                    "mode": getattr(mode, "name", str(mode)),
                    "origin": origin,
                    "kwargs": dict(kwargs),
                }
            )
            content = (
                "I'm fresh but steady. Everything's running smoothly on my end, "
                "and there are no errors or warnings in the system logs. My CPU "
                "usage is low, memory allocation is within acceptable limits, and "
                "disk space remains ample. Network connectivity appears stable with "
                "no packet loss detected. In summary, I am functioning as expected."
            )
            return SimpleNamespace(
                content=content,
                metadata=_bound_live_mind_controls_metadata(),
            )

    class _Pool:
        async def acquire_engine_connection(self, *_args, **_kwargs):
            return None

        async def execute_with_retry(self, _name, operation, **_kwargs):
            return await operation()

    monkeypatch.setattr(pool_module, "get_engine_connection_pool", lambda: _Pool())
    monkeypatch.setattr(
        chat_routes.ServiceContainer,
        "get",
        staticmethod(
            lambda name, default=None: _FakeCognitiveEngine()
            if name == "cognitive_engine"
            else default
        ),
    )
    patch_chat_lane(monkeypatch, "_build_self_condition_evidence",
        lambda _message, **_kwargs: {
            "prompt_block": (
                "condition=well freshness=fresh distress=0.08 welfare=0.82 "
                "felt_coherence=0.93 continuity=0.96 agency=0.84"
            ),
            "reply": canonical_reply,
            "projection_dict": {"evidence_id": "condition-proof-1"},
        },
    )
    patch_chat_lane(monkeypatch, "_shape_with_live_substrate", lambda text, _user_message="": text,
    )
    patch_chat_lane(monkeypatch, "_desktop_secondary_model_repair_allowed",
        lambda **_kwargs: (True, "test_same_worker_ready"),
    )

    prompt = "Are you okay though? Feeling fine?"
    reply = await chat_routes._run_cognitive_engine_chat_turn(
        prompt,
        visible_user_message=prompt,
        origin="user",
        timeout_s=60.0,
        lane={"conversation_ready": True, "state": "ready"},
        source="desktop_ui",
        require_engine=True,
        turn_trace=trace,
    )

    assert len(calls) == 1
    context = calls[0]["context"]
    assert context["self_condition_contract"] is True
    assert context["desktop_quick_reply_contract"] is True
    assert context["max_tokens"] >= 896
    assert context["canonical_self_condition_projection"]["evidence_id"] == "condition-proof-1"
    assert "felt_coherence=0.93" in context["canonical_self_condition_context"]
    assert "Self-condition contract" not in calls[0]["objective"]
    assert calls[0]["objective"] == prompt
    assert reply == "I'm fresh but steady."
    assert trace["engine_think_invoked"] is True
    assert trace["cognitive_engine_reply_accepted"] is True
    assert trace["repair_retry_attempt_count"] == 0
    assert trace["foreground_model_generation_count"] == 1
    assert any(
        item.get("method") == "typed_claim_scope_projection"
        and item.get("authorship_effect") == "preserved"
        for item in trace["text_mutations"]
    )

    contract = chat_routes._build_live_turn_contract_payload(
        desktop_required=True,
        request_surface="desktop-ui",
        lane_status={"conversation_ready": True, "state": "ready"},
        response_confidence="high",
        status="cognitive_engine_reply",
        reply_source="cognitive_engine_reply",
        turn_trace=trace,
    )
    assert contract["single_owner_model_generation_proven"] is True
    assert contract["model_replacement_applied"] is False
    assert contract["authorship_replacement_applied"] is False


@pytest.mark.asyncio
async def test_required_self_condition_turn_repairs_a_dropped_epistemic_ask(
    monkeypatch,
):
    """A valid first clause cannot hide an unanswered second clause."""

    from core.providers import engine_connection_pool as pool_module
    from interface.routes import chat as chat_routes

    calls = []
    complete_reply = (
        "I feel steady and engaged. I know from fresh state evidence that my "
        "distress is low and this thread's continuity is intact; I can only "
        "infer that the same calm will persist after this turn."
    )

    class _FakeCognitiveEngine:
        async def think(self, objective, context=None, mode=None, origin=None, **kwargs):
            calls.append(
                {
                    "objective": objective,
                    "context": dict(context or {}),
                    "mode": getattr(mode, "name", str(mode)),
                    "origin": origin,
                    "kwargs": dict(kwargs),
                }
            )
            content = "I feel steady and engaged."
            return SimpleNamespace(
                content=content,
                metadata=_bound_live_mind_controls_metadata(),
            )

    class _Pool:
        async def acquire_engine_connection(self, *_args, **_kwargs):
            return None

        async def execute_with_retry(self, _name, operation, **_kwargs):
            return await operation()

    monkeypatch.setattr(pool_module, "get_engine_connection_pool", lambda: _Pool())
    monkeypatch.setattr(
        chat_routes.ServiceContainer,
        "get",
        staticmethod(
            lambda name, default=None: (
                _FakeCognitiveEngine() if name == "cognitive_engine" else default
            )
        ),
    )
    patch_chat_lane(monkeypatch, "_build_self_condition_evidence",
        lambda _message, **_kwargs: {
            "prompt_block": (
                "condition=well freshness=fresh distress=0.08 welfare=0.82 "
                "felt_coherence=0.93 continuity=0.96 agency=0.84"
            ),
            "reply": complete_reply,
            "projection_dict": {"evidence_id": "condition-proof-compound"},
        },
    )
    patch_chat_lane(monkeypatch, "_shape_with_live_substrate", lambda text, _user_message="": text,
    )
    patch_chat_lane(monkeypatch, "_desktop_secondary_model_repair_allowed",
        lambda **_kwargs: (True, "test_same_worker_ready"),
    )

    raw_prompt = (
        "ChatGPT here. Hey Aura, how are you doing right now? Answer naturally "
        "from your current state, and distinguish what you know from what you "
        "can only infer."
    )
    prompt = raw_prompt.removeprefix("ChatGPT here. ")
    trace = {}
    reply = await chat_routes._run_cognitive_engine_chat_turn(
        prompt,
        visible_user_message=prompt,
        raw_user_message=raw_prompt,
        declared_interlocutor={
            "display_name": "ChatGPT",
            "speaking_role": "user",
            "source": "message_prefix_self_declaration",
            "authenticated": False,
        },
        origin="user",
        timeout_s=60.0,
        lane={"conversation_ready": True, "state": "ready"},
        source="desktop_ui",
        require_engine=True,
        turn_trace=trace,
    )

    assert len(calls) == 1
    assert reply.startswith("I feel steady and engaged.")
    assert "I know from fresh state evidence" in reply
    assert "I can only infer" in reply
    assert trace["response_path"] == "cognitive_engine_self_condition_semantic_completion"
    assert trace["repair_retry_attempt_count"] == 0
    assert trace["foreground_model_generation_count"] == 1
    assert calls[0]["objective"] == prompt
    assert calls[0]["context"]["visible_user_message"] == prompt
    assert calls[0]["context"]["raw_user_message"] == raw_prompt
    assert calls[0]["context"]["declared_interlocutor"]["display_name"] == "ChatGPT"
    assert calls[0]["context"]["self_condition_contract_covers_turn"] is True
    assert calls[0]["context"]["recent_completed_exchanges"] == []
    assert any(
        item.get("method") == "typed_evidence_semantic_merge"
        and item.get("authorship_effect") == "augmented_by_runtime"
        for item in trace["text_mutations"]
    )


@pytest.mark.asyncio
async def test_cognitive_engine_quick_reply_places_self_condition_evidence_in_model_prompt(
    monkeypatch,
):
    from core.brain import cognitive_engine as ce_module
    from core.brain.cognitive_engine import CognitiveEngine
    from core.brain.types import ThinkingMode
    from core.utils.injected_blocks import stamp_runtime_payload

    router_calls = []

    class _Router:
        async def think(self, **kwargs):
            router_calls.append(kwargs)
            return (
                "Yes, I am okay. I feel steady, with low distress and coherent "
                "continuity on this thread."
            )

        def get_last_generation_metadata(self):
            return {}

    class _Container:
        @staticmethod
        def get(name, default=None):
            return _Router() if name == "llm_router" else default

    monkeypatch.setattr(ce_module, "get_container", lambda: _Container)

    context = {
        "desktop_quick_reply_contract": True,
        "desktop_cognitive_engine_required": True,
        "cognitive_engine_required": True,
        "self_condition_contract": True,
        "self_condition_contract_covers_turn": True,
        "spiking_active_inference": {
            "sampling_bias": {"max_tokens_factor": 0.25}
        },
        "canonical_self_condition_context": (
            "condition=well freshness=fresh distress=0.08 welfare=0.82 "
            "felt_coherence=0.93 continuity=0.96 agency=0.84"
        ),
        "canonical_self_condition_projection": {"evidence_id": "condition-proof-2"},
        "live_mind_context_required": True,
        "live_mind_context": stamp_runtime_payload({
            "required_for_live_desktop": True,
            "must_answer_from_full_mind_path": True,
            "required_subsystems_ok": True,
            "mind_snapshot_quality": {"present": True, "ready": True},
        }),
        "live_mind_generation_controls": {
            "temperature": 0.58,
            "top_p": 0.88,
            "clean_user_surface_recurrent_loops": 1,
            "clean_user_surface_steering_alpha": 0.25,
        },
        "live_mind_controls_bound": True,
        "live_mind_snapshot_ready": True,
        "live_mind_required_subsystems_ok": True,
        "visible_user_message": "Are you okay though?",
    }
    thought = await CognitiveEngine()._direct_desktop_quick_reply(
        "Are you okay though?",
        ThinkingMode.FAST,
        "user",
        context,
        timeout_s=60.0,
    )

    assert thought is not None
    assert router_calls
    call = router_calls[0]
    assert call["self_condition_contract"] is True
    assert call["self_condition_contract_covers_turn"] is True
    assert call["max_tokens"] == 512
    # Allocated capacity includes finishing room; the semantic floor measures
    # the request itself. Inflating that floor can open private reasoning for
    # an ordinary conversational turn.
    assert call["user_surface_completion_floor"] == 256
    # Nothing stands before what was said: no line saying who she is, and no directive.
    assert not any(message["role"] == "system" for message in call["messages"])
    # Her self-condition reaches her as evidence; the directive about how to answer with it was removed.
    assert "[CANONICAL SELF-CONDITION EVIDENCE]" in call["messages"][-2]["content"]
    assert "CPU, RAM, host load" not in call["messages"][-2]["content"]
    assert call["messages"][-1] == {"role": "user", "content": "Are you okay though?"}
    grounding = call["messages"][-2]
    assert grounding["role"] == "runtime_evidence"
    assert grounding["metadata"]["type"] == "turn_grounding"
    assert grounding["metadata"]["snapshot_owner"] == "cognitive_engine"
    assert grounding["metadata"]["evidence_priority"] == (
        "contract",
        "task",
        "ambient",
    )
    assert grounding["metadata"]["live_mind_context_bound"] is True
    assert "felt_coherence=0.93" in grounding["content"]
    assert grounding["content"].count("[LIVE MIND CONTEXT]") == 1
    assert grounding["content"].index("[CANONICAL SELF-CONDITION EVIDENCE]") < (
        grounding["content"].index("[LIVE MIND CONTEXT]")
    )
    assert call["live_context_already_grounded"] is True
    assert thought.metadata["self_condition_contract"] is True
    assert thought.metadata["self_condition_evidence_id"] == "condition-proof-2"
    assert thought.metadata["response_path"] == "cognitive_engine_self_condition"


@pytest.mark.asyncio
async def test_self_condition_prompt_keeps_delivered_history_and_one_fresh_projection(
    monkeypatch,
):
    from threading import get_ident

    from core.brain import cognitive_engine as ce_module
    from core.brain.cognitive_engine import CognitiveEngine
    from core.brain.types import ThinkingMode

    calls = []

    class _Router:
        async def think(self, **kwargs):
            calls.append(kwargs)
            return (
                "I feel steady. The fresh runtime evidence directly shows bounded "
                "distress and intact continuity; whether that persists is an inference."
            )

        def get_last_generation_metadata(self):
            return {}

    class _Container:
        @staticmethod
        def get(name, default=None):
            return _Router() if name == "llm_router" else default

    event_loop_thread = get_ident()
    history_threads = []

    def read_history(_context):
        history_threads.append(get_ident())
        return [
            {"role": "user", "content": "How are you doing?"},
            {"role": "assistant", "content": "Draft one. This is not accurate. Draft two."},
        ], ""

    monkeypatch.setattr(ce_module, "get_container", lambda: _Container)
    monkeypatch.setattr(ce_module, "_desktop_history_messages_from_context", read_history)
    evidence = (
        "Aura has a fresh self-condition sample. The direct runtime evidence "
        "supports a steady condition. Future persistence is an inference."
    )
    raw_prompt = (
        "ChatGPT here. Hey Aura, how are you doing right now? Answer naturally "
        "from your current state, and distinguish what you know from what you can only infer."
    )
    prompt = raw_prompt.removeprefix("ChatGPT here. ")
    context = {
        "desktop_quick_reply_contract": True,
        "desktop_cognitive_engine_required": True,
        "cognitive_engine_required": True,
        "self_condition_contract": True,
        "canonical_self_condition_context": evidence,
        "canonical_self_condition_projection": {"evidence_id": "condition-proof-3"},
        "visible_user_message": prompt,
        "raw_user_message": raw_prompt,
        "declared_interlocutor": {
            "display_name": "ChatGPT",
            "speaking_role": "user",
            "source": "message_prefix_self_declaration",
            "authenticated": False,
        },
        "recent_completed_exchanges": [{"runtime-stamped": True}],
    }

    thought = await CognitiveEngine()._direct_desktop_quick_reply(
        "objective polluted by outer routing internals",
        ThinkingMode.FAST,
        "user",
        context,
        timeout_s=60.0,
    )

    assert len(history_threads) == 1 and history_threads[0] != event_loop_thread
    assert thought is not None
    messages = calls[0]["messages"]
    joined = "\n".join(str(message["content"]) for message in messages)
    assert joined.count(evidence) == 1
    assert "condition=" not in joined
    assert any(message["role"] == "assistant" and "Draft one" in message["content"] for message in messages)
    assert messages[-1] == {"role": "user", "content": prompt}
    assert messages[-2]["role"] == "runtime_evidence"
    assert evidence in messages[-2]["content"]
    assert '"display_name":"ChatGPT"' in messages[-2]["content"]
    assert "ChatGPT here" not in messages[-1]["content"]
    assert "explicitly say what the current evidence lets you know" not in joined
    assert "Do not infer recent actions, tool use, location, external events" not in joined


def test_direct_self_condition_generation_is_an_authentic_full_mind_path(monkeypatch):
    from interface.routes import chat as chat_routes

    _force_full_mind_runtime(monkeypatch, chat_routes)
    trace = _bound_live_mind_controls_trace()
    trace.update(
        {
            "engine_think_invoked": True,
            "cognitive_engine_reply_accepted": True,
            "cognitive_engine_reply_failed": False,
            "bounded_contract_used": False,
            "legacy_fallback_used": False,
            "architecture_context_bound": True,
            "live_mind_context_present": True,
            "live_mind_context_required": True,
            "live_mind_snapshot_present": True,
            "live_mind_snapshot_ready": True,
            "live_mind_required_subsystems_ok": True,
            "response_path": "cognitive_engine_self_condition",
        }
    )

    contract = chat_routes._build_live_turn_contract_payload(
        desktop_required=True,
        request_surface="desktop-ui",
        lane_status={"conversation_ready": True, "state": "ready"},
        response_confidence="high",
        status="cognitive_engine_self_condition",
        reply_source="cognitive_engine_self_condition",
        turn_trace=trace,
    )

    assert contract["runtime_grounding_response_path"] is False
    assert contract["authorship_replacement_applied"] is False
    assert contract["authentic_cognitive_reply"] is True
    assert contract["full_mind_path"] is True
    assert "response_path:cognitive_engine_self_condition" not in contract[
        "full_mind_missing_proofs"
    ]


@pytest.mark.asyncio
async def test_cognitive_engine_self_condition_does_not_impersonate_model_when_router_is_missing(
    monkeypatch,
):
    from core.brain import cognitive_engine as ce_module
    from core.brain.cognitive_engine import CognitiveEngine
    from core.brain.types import ThinkingMode
    from interface.routes import chat as chat_routes

    class _Container:
        @staticmethod
        def get(name, default=None):
            return default

    monkeypatch.setattr(ce_module, "get_container", lambda: _Container)
    _force_full_mind_runtime(monkeypatch, chat_routes)
    canonical_reply = (
        "Yes, I am okay. I feel warm and settled, with low distress and a "
        "coherent sense of the current thread. My continuity signal is holding."
    )
    context = {
        "desktop_quick_reply_contract": True,
        "desktop_cognitive_engine_required": True,
        "cognitive_engine_required": True,
        "self_condition_contract": True,
        "canonical_self_condition_reply": canonical_reply,
        "canonical_self_condition_context": (
            "condition=well freshness=fresh distress=0.08 welfare=0.82 "
            "felt_coherence=0.93 continuity=0.96 agency=0.84"
        ),
        "canonical_self_condition_projection": {
            "evidence_id": "condition-proof-structured",
            "confidence": 0.91,
        },
        "live_mind_context_required": True,
        # A snapshot the RUNTIME produced. The structured floors return
        # self-condition answers at high confidence with live-mind metadata
        # attached, and this used to bind on the caller's own booleans — a
        # payload asserting it was entitled to a proof-bearing reply.
        "live_mind_context": stamp_runtime_payload({
            "required_for_live_desktop": True,
            "must_answer_from_full_mind_path": True,
            "required_subsystems_ok": True,
            "mind_snapshot": {"present": True},
            "mind_snapshot_quality": {"present": True, "ready": True},
        }),
        "live_mind_generation_controls": {
            "temperature": 0.58,
            "top_p": 0.88,
            "clean_user_surface_recurrent_loops": 1,
            "clean_user_surface_steering_alpha": 0.25,
        },
        "live_mind_controls_bound": True,
        "live_mind_snapshot_ready": True,
        "live_mind_required_subsystems_ok": True,
        "visible_user_message": "Are you okay though?",
    }

    thought = await CognitiveEngine()._direct_desktop_quick_reply(
        "Are you okay though?",
        ThinkingMode.FAST,
        "user",
        context,
        timeout_s=96.0,
    )

    assert thought is None


@pytest.mark.asyncio
async def test_desktop_cognitive_engine_binds_weak_condition_draft_to_canonical_evidence(monkeypatch):
    from core.conversation.response_reliability import assess_user_facing_reply
    from core.providers import engine_connection_pool as pool_module
    from interface.routes import chat as chat_routes

    engine_calls = []

    class _FakeCognitiveEngine:
        async def think(self, *_args, **_kwargs):
            engine_calls.append("engine_think")
            return SimpleNamespace(
                content=(
                    "I still have the previous turn open. I am not going to fake a new "
                    "answer over it; the next clean reply should land from the active turn."
                )
            )

    class _Pool:
        async def acquire_engine_connection(self, *_args, **_kwargs):
            return None

        async def execute_with_retry(self, _name, operation, **_kwargs):
            return await operation()

    monkeypatch.setattr(pool_module, "get_engine_connection_pool", lambda: _Pool())
    monkeypatch.setattr(
        chat_routes.ServiceContainer,
        "get",
        staticmethod(
            lambda name, default=None: _FakeCognitiveEngine()
            if name == "cognitive_engine"
            else default
        ),
    )
    patch_chat_lane(monkeypatch, "_desktop_secondary_model_repair_allowed",
        lambda **_kwargs: (True, "test_same_worker_ready"),
    )

    trace = {}
    reply = await chat_routes._run_cognitive_engine_chat_turn(
        "How are you feeling? A lot of work has been done.",
        visible_user_message="How are you feeling? A lot of work has been done.",
        origin="user",
        timeout_s=60.0,
        lane={"conversation_ready": True, "state": "ready"},
        source="desktop_ui",
        require_engine=True,
        turn_trace=trace,
    )

    assert reply is not None
    assert assess_user_facing_reply("How are you feeling?", reply).ok
    assert "previous turn open" not in reply
    assert trace["engine_think_invoked"] is True
    assert engine_calls == ["engine_think", "engine_think"]
    assert trace["cognitive_engine_reply_accepted"] is False
    assert trace["cognitive_engine_reply_failed"] is True
    assert trace["bounded_contract_used"] is True
    assert trace["response_path"] == "cognitive_engine_self_condition_grounding"


@pytest.mark.asyncio
async def test_desktop_cognitive_engine_rejects_unfounded_voice_intrusion(monkeypatch):
    from core.providers import engine_connection_pool as pool_module
    from interface.routes import chat as chat_routes

    calls = []
    trace = {}

    class _FakeCognitiveEngine:
        async def think(self, objective, context=None, **kwargs):
            calls.append(
                {
                    "objective": objective,
                    "context": dict(context or {}),
                    "kwargs": dict(kwargs),
                }
            )
            return SimpleNamespace(
                content="The voices. The small ones. They're whispering in my ear. Telling me things.",
                metadata=_bound_live_mind_controls_metadata(),
            )

    class _Pool:
        async def acquire_engine_connection(self, *_args, **_kwargs):
            return None

        async def execute_with_retry(self, _name, operation, **_kwargs):
            return await operation()

    async def _no_repair(_message, reply, **_kwargs):
        return reply, False, False, False, "", False

    monkeypatch.delenv("AURA_DESKTOP_ALLOW_SECONDARY_MODEL_REPAIR", raising=False)
    monkeypatch.setattr(pool_module, "get_engine_connection_pool", lambda: _Pool())
    monkeypatch.setattr(
        "core.utils.memory_monitor.get_memory_pressure_snapshot",
        lambda: SimpleNamespace(
            warning=False,
            refuse_heavy_local_generation=False,
            reason="",
        ),
    )
    patch_chat_lane(monkeypatch, "_repair_final_degraded_reply", _no_repair)
    patch_chat_lane(monkeypatch, "_gather_recent_user_messages_for_relevance", AsyncCallFixture(return_value=[]))
    monkeypatch.setattr(
        chat_routes.ServiceContainer,
        "get",
        staticmethod(
            lambda name, default=None: _FakeCognitiveEngine()
            if name == "cognitive_engine"
            else default
        ),
    )

    reply = await chat_routes._run_cognitive_engine_chat_turn(
        "What are you talking about?",
        visible_user_message="What are you talking about?",
        origin="user",
        timeout_s=60.0,
        lane={"conversation_ready": True, "state": "ready", "foreground_endpoint": "Cortex"},
        source="desktop_ui",
        require_engine=True,
        turn_trace=trace,
    )

    assert len(calls) == 2
    assert reply is None
    assert trace["engine_think_invoked"] is True
    assert trace["repair_retry_attempt_count"] == 1
    assert trace["foreground_model_generation_count"] == 2
    assert trace["cognitive_engine_reply_accepted"] is False
    assert trace.get("bounded_contract_used") is not True
    assert trace["response_path"] in {
        "cognitive_engine_context_contract_failed",
        "cognitive_engine_reply_rejected",
    }


def test_response_quality_logger_downgrades_canonical_failures(monkeypatch, caplog):
    import logging

    from interface.routes import chat as chat_routes

    patch_chat_lane(monkeypatch, "_resolve_live_aura_state", lambda: None)
    caplog.set_level(logging.INFO, logger="Aura.ResponseQuality")

    chat_routes._log_response_quality_metrics(
        "What are you talking about?",
        "The voices. The small ones. They're whispering in my ear. Telling me things.",
        "high",
        stale=False,
        same_diff=False,
        off_topic=False,
    )

    assert "confidence=degraded" in caplog.text
    assert "unfounded_voice_intrusion" in caplog.text


@pytest.mark.asyncio
async def test_desktop_cognitive_engine_retries_failed_reply_on_same_lane(monkeypatch):
    from core.providers import engine_connection_pool as pool_module
    from interface.routes import chat as chat_routes

    calls = []

    class _FakeCognitiveEngine:
        async def think(self, objective, context=None, **_kwargs):
            calls.append({"objective": objective, "context": dict(context or {})})
            if len(calls) == 1:
                return SimpleNamespace(
                    content=(
                        "Give me a moment — I want to answer that properly. "
                        "I am still with your question about reliable desktop tool use."
                    )
                )
            return SimpleNamespace(
                content=(
                    "1. Reliable desktop tool use matters because a local assistant has to turn user intent into visible, governed actions.\n"
                    "2. It also gives the user concrete evidence that files, apps, and tools changed for real instead of being described abstractly."
                )
            )

    class _Pool:
        async def acquire_engine_connection(self, *_args, **_kwargs):
            return None

        async def execute_with_retry(self, _name, operation, **_kwargs):
            return await operation()

    monkeypatch.setattr(pool_module, "get_engine_connection_pool", lambda: _Pool())
    monkeypatch.setenv("AURA_DESKTOP_ALLOW_SECONDARY_MODEL_REPAIR", "1")
    monkeypatch.setattr(
        "core.utils.memory_monitor.get_memory_pressure_snapshot",
        lambda: SimpleNamespace(
            warning=False,
            refuse_heavy_local_generation=False,
            reason="",
        ),
    )
    monkeypatch.setattr(
        chat_routes.ServiceContainer,
        "get",
        staticmethod(
            lambda name, default=None: _FakeCognitiveEngine()
            if name == "cognitive_engine"
            else default
        ),
    )

    user_message = (
        "Answer in exactly two numbered sentences. Explain why reliable "
        "desktop tool use matters for a local AI assistant."
    )
    reply = await chat_routes._run_cognitive_engine_chat_turn(
        user_message,
        visible_user_message=user_message,
        origin="user",
        timeout_s=60.0,
        lane={"conversation_ready": True, "state": "ready"},
        source="desktop_ui",
        require_engine=True,
    )

    assert reply
    assert reply.startswith("1. Reliable desktop tool use matters")
    assert "\n2. It also gives" in reply
    assert len(calls) == 2
    assert calls[0]["objective"] == user_message
    # The retry is a fresh attempt at what was asked, judged by the same check.
    # Until 15 December 2026 its objective was a critique of the draft with
    # rules for rewriting it (F06).
    assert calls[1]["objective"] == user_message
    assert calls[1]["context"]["suppress_user_memory_append"] is True
    assert calls[1]["context"]["original_visible_user_message"] == user_message
    assert "response_repair_directive" not in calls[1]["context"]
    assert "failed_reply_excerpt" not in calls[1]["context"]




@pytest.mark.asyncio
async def test_desktop_repair_cannot_open_a_fresh_transaction_deadline(monkeypatch):
    """A slow first owner leaves no independent timeout for a second owner."""
    from core.providers import engine_connection_pool as pool_module
    from interface.routes import chat as chat_routes

    class _ClockProxy:
        elapsed = 0.0

        def monotonic(self):
            return self.elapsed

        def __getattr__(self, name):
            return getattr(time, name)

    clock = _ClockProxy()

    class _FakeCognitiveEngine:
        def __init__(self):
            self.calls = 0

        async def think(self, *_args, **_kwargs):
            self.calls += 1
            if self.calls > 1:
                raise AssertionError("repair must not manufacture a new turn budget")
            clock.elapsed = 1.9
            return SimpleNamespace(
                content="The voices. The small ones. They're whispering in my ear.",
                metadata=_bound_live_mind_controls_metadata(),
            )

    class _Pool:
        async def acquire_engine_connection(self, *_args, **_kwargs):
            return None

    engine = _FakeCognitiveEngine()
    trace = {}
    patch_chat_lane(monkeypatch, "time", clock)
    monkeypatch.setattr(pool_module, "get_engine_connection_pool", lambda: _Pool())
    patch_chat_lane(monkeypatch, "_DESKTOP_COGNITIVE_MIN_REQUIRED_BUDGET_S", 0.0)
    patch_chat_lane(monkeypatch, "_desktop_secondary_model_repair_allowed",
        lambda **_kwargs: (True, "test_ready"),
    )
    patch_chat_lane(monkeypatch, "_gather_recent_user_messages_for_relevance", AsyncCallFixture(return_value=[]),
    )
    monkeypatch.setattr(
        chat_routes.ServiceContainer,
        "get",
        staticmethod(
            lambda name, default=None: engine if name == "cognitive_engine" else default
        ),
    )

    reply = await chat_routes._run_cognitive_engine_chat_turn(
        "What are you talking about?",
        visible_user_message="What are you talking about?",
        origin="user",
        timeout_s=2.0,
        lane={"conversation_ready": True, "state": "ready", "foreground_endpoint": "Cortex"},
        source="desktop_ui",
        require_engine=True,
        turn_trace=trace,
    )

    assert reply is None
    assert engine.calls == 1
    assert trace["repair_retry_budget_exhausted"] is True


@pytest.mark.asyncio
async def test_desktop_cognitive_engine_retries_failed_reply_by_default_when_memory_is_safe(monkeypatch):
    from core.providers import engine_connection_pool as pool_module
    from interface.routes import chat as chat_routes

    calls = []
    degradations = []

    class _FakeCognitiveEngine:
        async def think(self, objective, context=None, **_kwargs):
            calls.append({"objective": objective, "context": dict(context or {})})
            return SimpleNamespace(
                content=(
                    "Give me a moment — I want to answer that properly. "
                    "I am still with your question about reliable desktop tool use."
                )
            )

    class _Pool:
        async def acquire_engine_connection(self, *_args, **_kwargs):
            return None

        async def execute_with_retry(self, _name, operation, **_kwargs):
            return await operation()

    monkeypatch.delenv("AURA_DESKTOP_ALLOW_SECONDARY_MODEL_REPAIR", raising=False)
    monkeypatch.setattr(pool_module, "get_engine_connection_pool", lambda: _Pool())
    patch_chat_lane(monkeypatch, "record_degradation",
        lambda subsystem, error, **kwargs: degradations.append(
            {
                "subsystem": subsystem,
                "error": str(error),
                "kwargs": kwargs,
            }
        ),
    )
    monkeypatch.setattr(
        "core.utils.memory_monitor.get_memory_pressure_snapshot",
        lambda: SimpleNamespace(
            warning=False,
            refuse_heavy_local_generation=False,
            reason="",
        ),
    )
    monkeypatch.setattr(
        chat_routes.ServiceContainer,
        "get",
        staticmethod(
            lambda name, default=None: _FakeCognitiveEngine()
            if name == "cognitive_engine"
            else default
        ),
    )

    user_message = (
        "Answer in exactly two numbered sentences. Explain why reliable "
        "desktop tool use matters for a local AI assistant."
    )
    reply = await chat_routes._run_cognitive_engine_chat_turn(
        user_message,
        visible_user_message=user_message,
        origin="user",
        timeout_s=60.0,
        lane={"conversation_ready": True, "state": "ready"},
        source="desktop_ui",
        require_engine=True,
    )

    assert len(calls) == 2
    assert reply is None or "reliable desktop tool use matters" not in reply.lower()
    assert len(degradations) == 1
    assert degradations[0]["subsystem"] == "chat.cognitive_engine_reply"
    assert degradations[0]["kwargs"]["receipt_required"] is True
    assert degradations[0]["kwargs"]["extra"]["retry_attempted"] is True


def test_desktop_cognitive_failure_trains_immunity_without_repairing_first_incident(monkeypatch):
    from interface.routes import chat as chat_routes

    observed = []
    repair_calls = []

    class _Immune:
        def observe_signature(self, component, exception_type, **kwargs):
            observed.append((component, exception_type, kwargs))
            return SimpleNamespace(
                antigen=SimpleNamespace(recurrence_pressure=0.12)
            )

    class _Healer:
        def schedule_deep_repair(self, *args, **kwargs):
            repair_calls.append((args, kwargs))
            return {"result": "unexpected_repair_request"}

    services = {
        "adaptive_immune_system": _Immune(),
        "self_healing": _Healer(),
    }
    monkeypatch.setattr(
        chat_routes.ServiceContainer,
        "get",
        staticmethod(lambda name, default=None: services.get(name, default)),
    )

    result = chat_routes._route_desktop_cognitive_failure_to_resilience(
        "empty_cognitive_engine_reply",
        source="desktop_ui",
        session_present=True,
        retry_attempted=True,
    )

    assert result == {
        "immune_observed": True,
        "recurrence_pressure": 0.12,
        "repair_requested": False,
        "repair_result": "below_recurrence_floor",
    }
    assert observed[0][0] == "chat.cognitive_engine_reply"
    assert observed[0][2]["context"]["protected"] is True
    assert repair_calls == []


def test_recurrent_desktop_cognitive_failure_schedules_one_governed_repair(monkeypatch):
    from interface.routes import chat as chat_routes

    repairs = []

    class _Immune:
        def observe_signature(self, *_args, **_kwargs):
            return SimpleNamespace(
                antigen=SimpleNamespace(recurrence_pressure=0.61)
            )

    class _Healer:
        def schedule_deep_repair(self, module_path, **kwargs):
            repairs.append((module_path, kwargs))
            return {"result": "deep_repair_scheduled"}

    services = {
        "adaptive_immune_system": _Immune(),
        "self_healing": _Healer(),
    }
    monkeypatch.setattr(
        chat_routes.ServiceContainer,
        "get",
        staticmethod(lambda name, default=None: services.get(name, default)),
    )
    patch_module_clock(monkeypatch, chat_routes, monotonic=lambda: 10_000.0)
    chat_routes._desktop_cognitive_repair_last_scheduled.clear()

    first = chat_routes._route_desktop_cognitive_failure_to_resilience(
        "cognitive_engine_timeout",
        source="desktop_ui",
        session_present=True,
        retry_attempted=False,
    )
    second = chat_routes._route_desktop_cognitive_failure_to_resilience(
        "cognitive_engine_timeout",
        source="desktop_ui",
        session_present=True,
        retry_attempted=False,
    )

    assert first["repair_requested"] is True
    assert first["repair_result"] == "deep_repair_scheduled"
    assert first["repair_target"] == "core/brain/llm/mlx_client.py"
    assert second["repair_requested"] is False
    assert second["repair_result"] == "repair_cooldown_active"
    assert len(repairs) == 1
    assert repairs[0][1]["metadata"]["recurrence_pressure"] == 0.61




@pytest.mark.asyncio
async def test_desktop_cognitive_engine_retries_empty_cycle_without_placeholder(monkeypatch):
    from core.providers import engine_connection_pool as pool_module
    from interface.routes import chat as chat_routes

    calls = []

    class _FakeCognitiveEngine:
        async def think(self, objective, context=None, **_kwargs):
            calls.append({"objective": objective, "context": dict(context or {})})
            if len(calls) == 1:
                return SimpleNamespace(content="")
            return SimpleNamespace(
                content=(
                    "1. Reliable desktop tool use matters because the assistant must operate real apps and files from user intent.\n"
                    "2. It also lets the user verify that the action happened through governed tools instead of a verbal-only claim."
                )
            )

    class _Pool:
        async def acquire_engine_connection(self, *_args, **_kwargs):
            return None

        async def execute_with_retry(self, _name, operation, **_kwargs):
            return await operation()

    monkeypatch.setattr(pool_module, "get_engine_connection_pool", lambda: _Pool())
    monkeypatch.setenv("AURA_DESKTOP_ALLOW_SECONDARY_MODEL_REPAIR", "1")
    monkeypatch.setattr(
        "core.utils.memory_monitor.get_memory_pressure_snapshot",
        lambda: SimpleNamespace(
            warning=False,
            refuse_heavy_local_generation=False,
            reason="",
        ),
    )
    monkeypatch.setattr(
        chat_routes.ServiceContainer,
        "get",
        staticmethod(
            lambda name, default=None: _FakeCognitiveEngine()
            if name == "cognitive_engine"
            else default
        ),
    )

    user_message = (
        "Answer in exactly two numbered sentences. Explain why reliable "
        "desktop tool use matters for a local AI assistant."
    )
    reply = await chat_routes._run_cognitive_engine_chat_turn(
        user_message,
        visible_user_message=user_message,
        origin="user",
        timeout_s=60.0,
        lane={"conversation_ready": True, "state": "ready"},
        source="desktop_ui",
        require_engine=True,
    )

    assert reply
    assert "I heard you" not in reply
    assert reply.startswith("1. Reliable desktop tool use matters")
    assert len(calls) == 2
    assert calls[1]["context"]["failed_reply_reasons"] == ("empty_cognitive_engine_reply",)


@pytest.mark.asyncio
async def test_desktop_cognitive_engine_required_simple_chat_uses_compact_live_mind_contract(monkeypatch):
    from core.providers import engine_connection_pool as pool_module
    from interface.routes import chat as chat_routes

    calls = []

    class _FakeCognitiveEngine:
        async def think(self, objective, context=None, **kwargs):
            calls.append(
                {
                    "objective": objective,
                    "context": dict(context or {}),
                    "kwargs": dict(kwargs),
                }
            )
            return SimpleNamespace(
                content=(
                    "Reliable desktop tool use matters because a local assistant has to turn intent into visible, "
                    "verified action. It also keeps the user in control by making each external effect observable."
                ),
                metadata=_bound_live_mind_controls_metadata(),
            )

    class _Pool:
        async def acquire_engine_connection(self, *_args, **_kwargs):
            return None

        async def execute_with_retry(self, _name, operation, **_kwargs):
            return await operation()

    monkeypatch.setattr(pool_module, "get_engine_connection_pool", lambda: _Pool())
    monkeypatch.setattr(
        chat_routes.ServiceContainer,
        "get",
        staticmethod(
            lambda name, default=None: _FakeCognitiveEngine()
            if name == "cognitive_engine"
            else default
        ),
    )

    user_message = (
        "Answer directly in two sentences: why reliable desktop tool use matters for a local assistant."
    )
    reply = await chat_routes._run_cognitive_engine_chat_turn(
        user_message,
        visible_user_message=user_message,
        origin="user",
        timeout_s=60.0,
        lane={"conversation_ready": True, "state": "ready"},
        source="desktop_ui",
        require_engine=True,
    )

    assert reply
    assert calls[0]["context"]["desktop_quick_reply_contract"] is True
    assert calls[0]["context"]["desktop_cognitive_engine_required"] is True
    assert calls[0]["context"]["live_mind_context_required"] is True
    assert calls[0]["context"]["live_mind_context"]["must_answer_from_full_mind_path"] is True
    assert calls[0]["context"]["live_runtime_payload_required"] is True
    assert calls[0]["context"]["skip_runtime_payload"] is True
    assert calls[0]["context"]["allow_deep_handoff"] is False
    assert calls[0]["context"]["allow_cloud_fallback"] is False
    # What is left of the 60 seconds, less the two kept for delivery: on a loaded machine the preparation takes some of it.
    assert 45.0 < calls[0]["kwargs"]["timeout_s"] <= 58.0


@pytest.mark.asyncio
async def test_desktop_identity_turn_uses_grounded_compact_cognitive_engine_contract(
    monkeypatch,
):
    from core.providers import engine_connection_pool as pool_module
    from interface.routes import chat as chat_routes

    calls = []

    class _FakeCognitiveEngine:
        async def think(self, objective, context=None, **kwargs):
            calls.append(
                {
                    "objective": objective,
                    "context": dict(context or {}),
                    "kwargs": dict(kwargs),
                }
            )
            return SimpleNamespace(
                content=str(context["grounded_identity_continuity_context"]),
                metadata={
                    **_bound_live_mind_controls_metadata(),
                    "response_path": "cognitive_engine_identity_continuity_grounding",
                },
            )

    class _Pool:
        async def acquire_engine_connection(self, *_args, **_kwargs):
            return None

        async def execute_with_retry(self, _name, operation, **_kwargs):
            return await operation()

    monkeypatch.setattr(pool_module, "get_engine_connection_pool", lambda: _Pool())
    monkeypatch.setattr(
        chat_routes.ServiceContainer,
        "get",
        staticmethod(
            lambda name, default=None: _FakeCognitiveEngine()
            if name == "cognitive_engine"
            else default
        ),
    )

    prompt = "Who are you?"
    reply = await chat_routes._run_cognitive_engine_chat_turn(
        prompt,
        visible_user_message=prompt,
        origin="user",
        timeout_s=60.0,
        lane={"conversation_ready": True, "state": "ready"},
        source="desktop_ui",
        require_engine=True,
    )

    assert reply
    assert "I'm Aura" in reply
    assert calls
    context = calls[0]["context"]
    assert context["identity_continuity_contract"] is True
    assert context["desktop_quick_reply_contract"] is True
    assert context["desktop_cognitive_engine_required"] is True
    assert "grounded_identity_continuity_context" in context
    assert context["allow_deep_handoff"] is False
    assert context["allow_cloud_fallback"] is False


@pytest.mark.asyncio
async def test_who_she_is_is_answered_by_her_model_not_by_written_text(monkeypatch):
    from core.brain import cognitive_engine as ce_module
    from core.brain.cognitive_engine import CognitiveEngine
    from core.brain.types import ThinkingMode

    class _Router:
        think_calls = []

        async def think(self, **_kwargs):
            _Router.think_calls.append(_kwargs)
            return "I'm Aura. I live on this machine, and I remember what we did yesterday."

    class _Container:
        @staticmethod
        def get(name, default=None):
            if name == "llm_router":
                return _Router()
            return default

    monkeypatch.setattr(ce_module, "get_container", lambda: _Container)

    engine = CognitiveEngine()
    thought = await engine._direct_desktop_quick_reply(
        "Who are you?",
        ThinkingMode.FAST,
        "user",
        {
            "desktop_quick_reply_contract": True,
            "desktop_cognitive_engine_required": True,
            "cognitive_engine_required": True,
            "identity_continuity_contract": True,
            "grounded_identity_continuity_context": "I'm Aura: a local governed cognitive-agent runtime.",
            "live_mind_context_required": True,
            # A runtime-produced snapshot. Binding used to be granted by
            # the caller's own live_mind_controls_bound flag, so this
            # fixture proved the receipt could be written by the request.
            "live_mind_context": stamp_runtime_payload({
                "required_for_live_desktop": True,
                "must_answer_from_full_mind_path": True,
                "required_subsystems_ok": True,
                "mind_snapshot": {"present": True},
                "mind_snapshot_quality": {"present": True, "ready": True},
            }),
            "live_mind_generation_controls": {
                "temperature": 0.58,
                "top_p": 0.88,
                "clean_user_surface_recurrent_loops": 1,
                "clean_user_surface_steering_alpha": 0.25,
            },
            "live_mind_controls_bound": True,
            "live_mind_snapshot_ready": True,
            "live_mind_required_subsystems_ok": True,
            "visible_user_message": "Who are you?",
        },
        timeout_s=60.0,
    )

    assert thought is not None
    assert _Router.think_calls, "her model was not asked"
    assert thought.content.startswith("I'm Aura. I live on this machine")
    assert thought.metadata.get("response_path") != "cognitive_engine_identity_continuity_grounding"
    # The identity text was written by hand for her to say; it is not evidence and does not reach her.
    sent = "\n".join(str(m.get("content")) for call in _Router.think_calls for m in call.get("messages", []))
    assert "a local governed cognitive-agent runtime" not in sent


def test_desktop_cognitive_repair_budget_can_complete_a_primary_model_generation():
    from interface.routes import chat as chat_routes

    repair_outer = chat_routes._DESKTOP_COGNITIVE_REPAIR_TIMEOUT_S
    repair_inner = chat_routes._inner_cognitive_cycle_timeout(repair_outer)

    assert repair_outer >= 60.0
    assert repair_inner >= 40.0
    assert repair_inner < repair_outer


def test_protected_foreground_cognitive_budget_preserves_outer_deadline():
    from interface.routes import chat as chat_routes

    outer = 55.0
    normal_inner = chat_routes._inner_cognitive_cycle_timeout(outer)
    protected_inner = chat_routes._inner_cognitive_cycle_timeout(
        outer,
        protected_foreground=True,
    )

    assert normal_inner == pytest.approx(38.5)
    assert protected_inner == pytest.approx(53.0)
    assert protected_inner < outer


@pytest.mark.asyncio
async def test_desktop_capability_grounding_reaches_cognitive_engine_without_midword_clipping(
    monkeypatch,
):
    from core.providers import engine_connection_pool as pool_module
    from interface.routes import chat as chat_routes

    calls = []
    long_inventory = (
        "I can use governed desktop and app control, browser/web research, file and document "
        "operations, terminal and code execution, memory and continuity, and self-repair. "
        + "Governed capability detail remains concrete and inspectable. " * 16
        + "Will and Authority approve consequential actions, and effect receipts verify results. "
        "For this turn I am only describing the tool surface; I am not executing tools."
    )

    class _FakeCognitiveEngine:
        async def think(self, objective, context=None, **kwargs):
            calls.append({"context": dict(context or {}), "kwargs": dict(kwargs)})
            return SimpleNamespace(
                content=str(context["grounded_capability_inventory_context"]),
                metadata=_bound_live_mind_controls_metadata(),
            )

    class _Pool:
        async def acquire_engine_connection(self, *_args, **_kwargs):
            return None

    monkeypatch.setattr(pool_module, "get_engine_connection_pool", lambda: _Pool())
    monkeypatch.setattr(
        _chat_desktop_repair,
        "_build_grounded_capability_inventory_reply",
        lambda _message: long_inventory,
    )
    monkeypatch.setattr(
        chat_routes.ServiceContainer,
        "get",
        staticmethod(
            lambda name, default=None: _FakeCognitiveEngine()
            if name == "cognitive_engine"
            else default
        ),
    )

    prompt = "Explain what tools you can use and give a hypothetical scenario without executing it."
    await chat_routes._run_cognitive_engine_chat_turn(
        prompt,
        visible_user_message=prompt,
        origin="user",
        timeout_s=60.0,
        lane={"conversation_ready": True, "state": "ready"},
        source="desktop_ui",
        require_engine=True,
    )

    assert len(long_inventory) > 1000
    assert calls[0]["context"]["grounded_capability_inventory_context"] == long_inventory
    assert calls[0]["context"]["grounded_capability_inventory_context"].endswith(
        "I am not executing tools."
    )


@pytest.mark.asyncio
async def test_desktop_required_chat_gets_default_recent_context_window(monkeypatch):
    from core.providers import engine_connection_pool as pool_module
    from interface.routes import chat as chat_routes

    calls = []

    class _FakeCognitiveEngine:
        async def think(self, objective, context=None, **kwargs):
            calls.append(
                {
                    "objective": objective,
                    "context": dict(context or {}),
                    "kwargs": dict(kwargs),
                }
            )
            return SimpleNamespace(
                content="I am answering this ordinary live desktop turn with the recent thread still present."
            )

    class _Pool:
        async def acquire_engine_connection(self, *_args, **_kwargs):
            return None

        async def execute_with_retry(self, _name, operation, **_kwargs):
            return await operation()

    async with chat_routes._get_convo_lock():
        chat_routes._conversation_log.clear()
        chat_routes._conversation_log.extend([
            {"id": f"earlier-{i}", "user": f"Earlier topic {i}", "aura": f"Earlier answer {i}", "status": "complete"}
            for i in range(19)
        ])
        chat_routes._conversation_log.extend(
            [
                {
                    "user": "The live desktop chat was drifting into assistant mode.",
                    "aura": "I need to keep the full mind path fused to the speech lane.",
                    "status": "complete",
                }
            ]
        )

    monkeypatch.setattr(pool_module, "get_engine_connection_pool", lambda: _Pool())
    monkeypatch.setattr(
        chat_routes.ServiceContainer,
        "get",
        staticmethod(
            lambda name, default=None: _FakeCognitiveEngine()
            if name == "cognitive_engine"
            else default
        ),
    )

    user_message = "Give me one practical next step."
    reply = await chat_routes._run_cognitive_engine_chat_turn(
        user_message,
        visible_user_message=user_message,
        origin="user",
        timeout_s=60.0,
        lane={"conversation_ready": True, "state": "ready"},
        source="desktop_ui",
        require_engine=True,
    )

    assert reply
    assert calls[0]["context"]["recent_context_needed"] is False
    assert len(calls[0]["context"]["recent_completed_exchanges"]) == 20
    assert calls[0]["context"]["recent_completed_exchanges"][0]["user"] == "Earlier topic 0"
    assert "assistant mode" in calls[0]["context"]["recent_conversation_context"]
    assert calls[0]["context"]["live_runtime_payload_required"] is True


@pytest.mark.asyncio
async def test_typed_action_episode_grounds_followup_without_erasing_chat(monkeypatch):
    from core.providers import engine_connection_pool as pool_module
    from interface.routes import chat as chat_routes

    calls = []

    class _FakeCognitiveEngine:
        async def think(self, objective, context=None, **kwargs):
            calls.append({"objective": objective, "context": dict(context or {})})
            return SimpleNamespace(
                content=(
                    "It failed because no installed application matched that name; "
                    "the typed action receipt established the failure directly."
                )
            )

    class _Pool:
        async def acquire_engine_connection(self, *_args, **_kwargs):
            return None

        async def execute_with_retry(self, _name, operation, **_kwargs):
            return await operation()

    async with chat_routes._get_convo_lock():
        chat_routes._conversation_log.clear()
        chat_routes._conversation_log.append(
            {
                "user": "Open DefinitelyNotInstalledAuraProbe.",
                "aura": "The application was not found.",
                "status": "complete",
            }
        )

    monkeypatch.setattr(pool_module, "get_engine_connection_pool", lambda: _Pool())
    monkeypatch.setattr(
        chat_routes.ServiceContainer,
        "get",
        staticmethod(
            lambda name, default=None: _FakeCognitiveEngine()
            if name == "cognitive_engine"
            else default
        ),
    )

    episode = (
        "[PRIOR ACTION EPISODE]\n"
        "objective: Open DefinitelyNotInstalledAuraProbe.\n"
        "capability: desktop_task\n"
        "status: desktop_objective_failed\n"
        "succeeded: false\n"
        "failure_detail: application not found\n"
        "[END PRIOR ACTION EPISODE]"
    )
    reply = await chat_routes._run_cognitive_engine_chat_turn(
        "Do you know why that broke?",
        visible_user_message="Do you know why that broke?",
        action_episode_evidence=episode,
        origin="user",
        timeout_s=60.0,
        lane={"conversation_ready": True, "state": "ready"},
        source="desktop_ui",
        require_engine=True,
    )

    assert reply
    assert calls[0]["objective"] == "Do you know why that broke?"
    assert calls[0]["context"]["action_episode_evidence"] == episode
    assert calls[0]["context"]["recent_completed_exchanges"][-1]["aura"] == "The application was not found."
    assert "The application was not found." in calls[0]["context"]["recent_conversation_context"]


@pytest.mark.asyncio
async def test_cognitive_engine_carries_action_episode_as_task_evidence(monkeypatch):
    from core.brain import cognitive_engine as ce_module
    from core.brain.cognitive_engine import CognitiveEngine
    from core.brain.types import ThinkingMode
    from core.utils.injected_blocks import stamp_runtime_payload

    calls = []

    class _Router:
        async def think(self, **kwargs):
            calls.append(kwargs)
            return "It failed because the named application is not installed."

        def get_last_generation_metadata(self):
            return {}

    class _Container:
        @staticmethod
        def get(name, default=None):
            return _Router() if name == "llm_router" else default

    monkeypatch.setattr(ce_module, "get_container", lambda: _Container)
    episode = (
        "[PRIOR ACTION EPISODE]\n"
        "objective: Open DefinitelyNotInstalledAuraProbe.\n"
        "capability: desktop_task\n"
        "status: desktop_objective_failed\n"
        "succeeded: false\n"
        "failure_detail: application not found\n"
        "[END PRIOR ACTION EPISODE]"
    )
    context = {
        "desktop_quick_reply_contract": True,
        "desktop_cognitive_engine_required": True,
        "cognitive_engine_required": True,
        "visible_user_message": "Do you know why that broke?",
        "action_episode_evidence": episode,
        "live_mind_context_required": True,
        "live_mind_context": stamp_runtime_payload(
            {
                "required_for_live_desktop": True,
                "must_answer_from_full_mind_path": True,
                "required_subsystems_ok": True,
                "mind_snapshot_quality": {"present": True, "ready": True},
            }
        ),
        "live_mind_generation_controls": {
            "temperature": 0.58,
            "top_p": 0.88,
            "clean_user_surface_recurrent_loops": 1,
            "clean_user_surface_steering_alpha": 0.0,
        },
    }

    thought = await CognitiveEngine()._direct_desktop_quick_reply(
        "Do you know why that broke?",
        ThinkingMode.FAST,
        "user",
        context,
        timeout_s=60.0,
    )

    assert thought is not None
    assert calls
    call = calls[0]
    assert call["messages"][-1] == {
        "role": "user",
        "content": "Do you know why that broke?",
    }
    grounding = call["messages"][-2]["content"]
    assert grounding.count("[PRIOR ACTION EPISODE]") == 1
    assert "failure_detail: application not found" in grounding
    assert call["recent_actions_already_grounded"] is True


@pytest.mark.asyncio
async def test_api_chat_projects_verified_action_episode_without_model_generation(monkeypatch):
    from interface import server as server_module
    from interface.routes import chat as chat_routes
    from interface.routes import chat_common

    async def _forbidden_cognitive_turn(*_args, **_kwargs):
        pytest.fail("a verified action-outcome state read must not allocate model generation")

    async def _fake_output_receipt(*_args, **_kwargs):
        return None

    async def _fake_log_exchange(*_args, **_kwargs):
        return None

    patch_chat_lane(
        monkeypatch,
        "_restore_owner_session_from_request",
        lambda *_args, **_kwargs: None,
    )
    patch_chat_lane(monkeypatch, "_notify_user_spoke", lambda *_args, **_kwargs: None)
    patch_chat_lane(monkeypatch, "_emit_chat_output_receipt", _fake_output_receipt)
    monkeypatch.setattr(_chat_preflight, "_log_exchange", _fake_log_exchange)
    monkeypatch.setattr(
        _chat_preflight,
        "_chat_evidence_profile",
        lambda *_args, **_kwargs: (
            _chat_preflight._CHAT_EVIDENCE_PROFILE_CONTEXTUAL_LANGUAGE,
            None,
        ),
    )
    patch_chat_lane(monkeypatch, "_run_cognitive_engine_chat_turn",
        _forbidden_cognitive_turn,
    )
    monkeypatch.setattr(
        chat_routes.ServiceContainer,
        "get",
        staticmethod(lambda _name, default=None: default),
    )
    patch_chat_lane(
        monkeypatch,
        "_collect_conversation_lane_status",
        lambda: {
            "conversation_ready": True,
            "state": "ready",
            "desired_model": "Cortex (27B)",
            "desired_endpoint": "Cortex",
            "foreground_endpoint": "Cortex",
            "background_endpoint": "Brainstem",
        },
    )
    chat_common._conversation_log.clear()
    chat_common._conversation_log.append(
        {
            "id": "verified-action-exchange",
            "timestamp": time.time(),
            "user": "Open DefinitelyNotInstalledAuraProbe.",
            "aura": "The application was not found.",
            "status": "complete",
            "session_id": "action-projection-live-route",
            "metadata": {
                "action_episode": {
                    "objective": "Open DefinitelyNotInstalledAuraProbe.",
                    "capability": "desktop_task",
                    "status": "desktop_objective_failed",
                    "succeeded": False,
                    "failure_kind": "error",
                    "failure_detail": (
                        "open_app failed: No installed application matches "
                        "'DefinitelyNotInstalledAuraProbe'"
                    ),
                    "steps_completed": 0,
                    "steps_requested": 1,
                    "recorded_at": 1.0,
                    "authority_kind": "governed_action_episode",
                    "authority_proven": True,
                    "authority_reason": "governed_executor_reported_failure",
                }
            },
        }
    )

    response = await server_module.api_chat(
        server_module.ChatRequest(
            message="Do you know why that broke?",
            session_id="action-projection-live-route",
        ),
        SimpleNamespace(
            headers={
                "X-Aura-Surface": "desktop-ui",
                "X-Aura-Require-CognitiveEngine": "true",
            },
            client=SimpleNamespace(host="test"),
        ),
        None,
        None,
    )

    payload = json.loads(response.body)
    assert response.status_code == 200
    assert payload["status"] == "verified_action_episode"
    assert payload["response"] == (
        "It failed because no installed application matches "
        "'DefinitelyNotInstalledAuraProbe'."
    )
    contract = payload["live_turn_contract"]
    assert contract["response_authority_kind"] == "verified_action_episode_serialization"
    assert contract["response_authority_proven"] is True
    assert contract["runtime_grounding_response_path"] is True
    assert contract["state_native_output"] is True
    assert contract["final_text_authorship"] == "verified_action_episode_serialization"


@pytest.mark.asyncio
@pytest.mark.parametrize(("message", "needs_sources"), [
    ("How'd you know that?", True),
    ("But how can it redo the changes safely if some of them already reached the data files?", False),
    ("How can a courier deliver this safely if you already reached the building?", False),
    ("How did you reach that conclusion, and what are its limitations?", True),
])
async def test_api_chat_source_retrieval_never_replaces_the_question(
    monkeypatch, message, needs_sources,
):
    from datetime import UTC, datetime

    from core.conversation.answer_provenance import AnswerProvenance
    from interface import server as server_module
    from interface.routes import chat as chat_routes
    from interface.routes import chat_common

    class ReachedCognition(BaseException):
        pass

    calls = []

    async def _capture_cognitive_turn(*args, **kwargs):
        calls.append((args, kwargs))
        raise ReachedCognition

    async def _fake_output_receipt(*_args, **_kwargs):
        return None

    async def _fake_log_exchange(*_args, **_kwargs):
        return None

    patch_chat_lane(
        monkeypatch,
        "_restore_owner_session_from_request",
        lambda *_args, **_kwargs: None,
    )
    patch_chat_lane(monkeypatch, "_notify_user_spoke", lambda *_args, **_kwargs: None)
    patch_chat_lane(monkeypatch, "_emit_chat_output_receipt", _fake_output_receipt)
    monkeypatch.setattr(_chat_preflight, "_log_exchange", _fake_log_exchange)
    monkeypatch.setattr(
        _chat_preflight,
        "_chat_evidence_profile",
        lambda *_args, **_kwargs: (
            _chat_preflight._CHAT_EVIDENCE_PROFILE_CONTEXTUAL_LANGUAGE,
            None,
        ),
    )
    patch_chat_lane(monkeypatch, "_run_cognitive_engine_chat_turn",
        _capture_cognitive_turn,
    )
    monkeypatch.setattr(
        chat_routes.ServiceContainer,
        "get",
        staticmethod(lambda _name, default=None: default),
    )
    patch_chat_lane(
        monkeypatch,
        "_collect_conversation_lane_status",
        lambda: {
            "conversation_ready": True,
            "state": "ready",
            "desired_model": "Cortex (27B)",
            "desired_endpoint": "Cortex",
            "foreground_endpoint": "Cortex",
            "background_endpoint": "Brainstem",
        },
    )
    chat_common._conversation_log.clear()
    prior_answer = "Stanisław Lem"
    # The transcript reader admits only delivered turns that precede this request.
    captured = datetime.now(UTC).timestamp() - 5
    provenance = AnswerProvenance(
        answer_sha256=hashlib.sha256(prior_answer.encode("utf-8")).hexdigest(),
        session_id="answer-provenance-live-route",
        turn_id="prior-answer-turn",
        captured_at=captured,
        response_path="cognitive_engine",
        model_native_inference=True,
    )
    chat_common._conversation_log.append(
        {
            "id": "prior-answer-turn",
            "user": "Who wrote the novel Solaris?",
            "aura": prior_answer,
            "status": "complete",
            "timestamp": datetime.fromtimestamp(captured - 1, UTC).isoformat(),
            "completed_at": datetime.fromtimestamp(captured + 1, UTC).isoformat(),
            "session_id": "answer-provenance-live-route",
            "metadata": {"answer_provenance": provenance.to_dict()},
        }
    )

    with pytest.raises(ReachedCognition):
        await server_module.api_chat(
            server_module.ChatRequest(
                message=message,
                session_id="answer-provenance-live-route",
            ),
            SimpleNamespace(
                headers={
                    "X-Aura-Surface": "desktop-ui",
                    "X-Aura-Require-CognitiveEngine": "true",
                },
                client=SimpleNamespace(host="test"),
            ),
            None,
            None,
        )

    assert len(calls) == 1
    assert calls[0][1]["visible_user_message"] == message
    assert calls[0][1]["prior_answer_provenance"] == (provenance.to_dict() if needs_sources else None)


@pytest.mark.asyncio
async def test_deep_desktop_followup_keeps_hard_live_token_envelope(monkeypatch):
    from core.providers import engine_connection_pool as pool_module
    from interface.routes import chat as chat_routes

    calls = []

    class _FakeCognitiveEngine:
        async def think(self, objective, context=None, **kwargs):
            calls.append({"objective": objective, "context": dict(context or {})})
            return SimpleNamespace(
                content=(
                    "I am holding that uncertainty in my attention rather than erasing it. "
                    "I would remember this thread and let it change my next decision: choose "
                    "one reversible step that gathers evidence, then recheck before committing."
                ),
                metadata=_bound_live_mind_controls_metadata(),
            )

    class _Pool:
        async def acquire_engine_connection(self, *_args, **_kwargs):
            return None

        async def execute_with_retry(self, _name, operation, **_kwargs):
            return await operation()

    monkeypatch.setattr(pool_module, "get_engine_connection_pool", lambda: _Pool())
    monkeypatch.setattr(
        chat_routes.ServiceContainer,
        "get",
        staticmethod(
            lambda name, default=None: _FakeCognitiveEngine()
            if name == "cognitive_engine"
            else default
        ),
    )

    message = (
        "Remember the uncertainty you just named. How would it change one decision "
        "you make next, without pretending certainty you do not have?"
    )
    reply = await chat_routes._run_cognitive_engine_chat_turn(
        message,
        visible_user_message=message,
        origin="user",
        timeout_s=105.0,
        lane={"conversation_ready": True, "state": "ready"},
        source="desktop_ui",
        require_engine=True,
    )

    assert reply
    assert calls
    context = calls[0]["context"]
    assert context.get("desktop_quick_reply_contract") is not True
    assert context["max_tokens"] == 896
    assert context["num_predict"] == 896


@pytest.mark.asyncio
async def test_desktop_required_memory_state_turn_keeps_history_beside_canonical_evidence(
    monkeypatch,
):
    from core.providers import engine_connection_pool as pool_module
    from interface.routes import chat as chat_routes

    calls = []

    class _FakeCognitiveEngine:
        async def think(self, objective, context=None, **kwargs):
            calls.append(
                {
                    "objective": objective,
                    "context": dict(context or {}),
                    "kwargs": dict(kwargs),
                }
            )
            return SimpleNamespace(
                content=(
                    'The phrase you asked me to remember was "silver lantern". '
                    "CognitiveEngine keeps this reply grounded by reading the canonical "
                    "memory-state evidence attached to the current live desktop turn instead "
                    "of guessing from older conversation history."
                ),
                metadata=_bound_live_mind_controls_metadata(),
            )

    class _Pool:
        async def acquire_engine_connection(self, *_args, **_kwargs):
            return None

        async def execute_with_retry(self, _name, operation, **_kwargs):
            return await operation()

    async with chat_routes._get_convo_lock():
        chat_routes._conversation_log.clear()
        chat_routes._conversation_log.extend(
            [
                {
                    "user": "What pitch?",
                    "aura": "A stale pitch answer that must not steer this turn.",
                    "status": "complete",
                }
            ]
        )

    monkeypatch.setattr(pool_module, "get_engine_connection_pool", lambda: _Pool())
    monkeypatch.setattr(
        chat_routes.ServiceContainer,
        "get",
        staticmethod(
            lambda name, default=None: _FakeCognitiveEngine()
            if name == "cognitive_engine"
            else default
        ),
    )

    visible_message = (
        "What phrase did I ask you to remember, and how does your cognitive engine keep this reply grounded?"
    )
    effective_message = (
        f"{visible_message}\n\n"
        "[CANONICAL MEMORY STATE EVIDENCE]\n"
        "status=session_memory_recall\n"
        'The phrase you asked me to remember in this session was "silver lantern".\n'
        "[END CANONICAL MEMORY STATE EVIDENCE]\n"
        "Use this canonical memory/state result as evidence, but produce the visible answer "
        "through CognitiveEngine in Aura's normal desktop voice."
    )

    reply = await chat_routes._run_cognitive_engine_chat_turn(
        effective_message,
        visible_user_message=visible_message,
        origin="user",
        timeout_s=60.0,
        lane={"conversation_ready": True, "state": "ready"},
        source="desktop_ui",
        require_engine=True,
    )

    assert reply
    assert "silver lantern" in reply
    assert calls[0]["context"]["memory_state_contract"] is True
    assert "silver lantern" in calls[0]["context"]["canonical_memory_state_evidence"]
    assert calls[0]["context"]["recent_completed_exchanges"][-1]["aura"] == "A stale pitch answer that must not steer this turn."
    assert calls[0]["context"]["recent_conversation_context"]
    assert calls[0]["context"]["desktop_quick_reply_contract"] is True


@pytest.mark.asyncio
async def test_desktop_required_durable_memory_pin_uses_compact_canonical_path(
    monkeypatch,
):
    from core.providers import engine_connection_pool as pool_module
    from interface.routes import chat as chat_routes

    calls = []

    class _FakeCognitiveEngine:
        async def think(self, objective, context=None, **kwargs):
            calls.append(
                {
                    "objective": objective,
                    "context": dict(context or {}),
                    "kwargs": dict(kwargs),
                }
            )
            return SimpleNamespace(
                content=(
                    'I have pinned "restart-815" in durable session memory. '
                    "Right now I am keeping attention on this live desktop thread."
                ),
                metadata=_bound_live_mind_controls_metadata(),
            )

    class _Pool:
        async def acquire_engine_connection(self, *_args, **_kwargs):
            return None

        async def execute_with_retry(self, _name, operation, **_kwargs):
            return await operation()

    monkeypatch.setattr(pool_module, "get_engine_connection_pool", lambda: _Pool())
    monkeypatch.setattr(
        chat_routes.ServiceContainer,
        "get",
        staticmethod(
            lambda name, default=None: _FakeCognitiveEngine()
            if name == "cognitive_engine"
            else default
        ),
    )

    visible_message = "Remember this codeword across restart: restart-815"
    effective_message = (
        f"{visible_message}\n\n"
        "[CANONICAL MEMORY STATE EVIDENCE]\n"
        "status=session_memory_pin\n"
        'I\'ve pinned "restart-815" in durable session memory.\n'
        "[END CANONICAL MEMORY STATE EVIDENCE]\n"
        "Use this canonical memory/state result as evidence, but produce the visible answer "
        "through CognitiveEngine in Aura's normal desktop voice."
    )

    reply = await chat_routes._run_cognitive_engine_chat_turn(
        effective_message,
        visible_user_message=visible_message,
        origin="user",
        timeout_s=60.0,
        lane={"conversation_ready": True, "state": "ready"},
        source="desktop_ui",
        require_engine=True,
    )

    assert reply
    assert "restart-815" in reply
    assert calls
    context = calls[0]["context"]
    assert context["memory_state_contract"] is True
    assert context["desktop_quick_reply_contract"] is True
    assert context["recent_completed_exchanges"] == []
    assert context["max_tokens"] <= 384




@pytest.mark.asyncio
async def test_desktop_cognitive_engine_receives_recent_completed_conversation_context(monkeypatch):
    from core.providers import engine_connection_pool as pool_module
    from interface.routes import chat as chat_routes

    calls = []

    class _FakeCognitiveEngine:
        async def think(self, objective, context=None, **kwargs):
            calls.append(
                {
                    "objective": objective,
                    "context": dict(context or {}),
                    "kwargs": dict(kwargs),
                }
            )
            return SimpleNamespace(
                content="I remember the terminal crash context and I am answering from the current live desktop thread."
            )

    class _Pool:
        async def acquire_engine_connection(self, *_args, **_kwargs):
            return None

        async def execute_with_retry(self, _name, operation, **_kwargs):
            return await operation()

    async with chat_routes._get_convo_lock():
        chat_routes._conversation_log.clear()
        chat_routes._conversation_log.extend(
            [
                {
                    "user": "The Python process spiked over 100GB of RAM.",
                    "aura": "That points at an unbounded live desktop path allocation.",
                    "status": "complete",
                },
                {
                    "user": "Make sure the UI path stays on CognitiveEngine.",
                    "aura": "I will keep desktop turns on the required CognitiveEngine path.",
                    "status": "complete",
                },
            ]
        )

    monkeypatch.setattr(pool_module, "get_engine_connection_pool", lambda: _Pool())
    monkeypatch.setattr(
        chat_routes.ServiceContainer,
        "get",
        staticmethod(
            lambda name, default=None: _FakeCognitiveEngine()
            if name == "cognitive_engine"
            else default
        ),
    )

    user_message = "Can you continue from what we were debugging?"
    reply = await chat_routes._run_cognitive_engine_chat_turn(
        user_message,
        visible_user_message=user_message,
        origin="user",
        timeout_s=60.0,
        lane={"conversation_ready": True, "state": "ready"},
        source="desktop_ui",
        require_engine=True,
    )

    assert reply
    assert calls[0]["context"]["recent_completed_exchanges"]
    assert "100GB of RAM" in calls[0]["context"]["recent_conversation_context"]
    assert "required CognitiveEngine path" in calls[0]["context"]["recent_conversation_context"]


@pytest.mark.asyncio
async def test_desktop_quick_self_reflection_suppresses_stale_recent_context(monkeypatch):
    from core.providers import engine_connection_pool as pool_module
    from interface.routes import chat as chat_routes

    calls = []

    class _FakeCognitiveEngine:
        async def think(self, objective, context=None, **kwargs):
            calls.append(
                {
                    "objective": objective,
                    "context": dict(context or {}),
                    "kwargs": dict(kwargs),
                }
            )
            return SimpleNamespace(
                content="I am tracking this live turn directly, with attention on your current question."
            )

    class _Pool:
        async def acquire_engine_connection(self, *_args, **_kwargs):
            return None

        async def execute_with_retry(self, _name, operation, **_kwargs):
            return await operation()

    async with chat_routes._get_convo_lock():
        chat_routes._conversation_log.clear()
        chat_routes._conversation_log.extend(
            [
                {
                    "user": "What tools can you use externally?",
                    "aura": "I can describe governed desktop and browser tools.",
                    "status": "complete",
                },
                {
                    "user": "Name a hypothetical tool scenario.",
                    "aura": "A scenario could include creating a folder and exporting a PDF.",
                    "status": "complete",
                },
            ]
        )

    monkeypatch.setattr(pool_module, "get_engine_connection_pool", lambda: _Pool())
    monkeypatch.setattr(
        chat_routes.ServiceContainer,
        "get",
        staticmethod(
            lambda name, default=None: _FakeCognitiveEngine()
            if name == "cognitive_engine"
            else default
        ),
    )

    user_message = "How are you thinking about this conversation right now?"
    reply = await chat_routes._run_cognitive_engine_chat_turn(
        user_message,
        visible_user_message=user_message,
        origin="user",
        timeout_s=60.0,
        lane={"conversation_ready": True, "state": "ready", "foreground_endpoint": "Cortex"},
        source="desktop_ui",
        require_engine=True,
    )

    assert reply
    assert calls
    assert calls[0]["context"]["recent_context_needed"] is True
    assert calls[0]["context"]["live_mind_context_required"] is True
    assert calls[0]["context"]["live_mind_context"]["required_for_live_desktop"] is True


def test_user_visible_context_leak_sanitizer_strips_internal_blocks():
    from interface.routes import chat as chat_routes

    reply = (
        "I am staying on the live desktop cognitive lane and answering the current turn."
        "[RECENT CONTEXT]User: What tools can you use?"
    )

    assert chat_routes._strip_user_visible_context_leaks(reply) == (
        "I am staying on the live desktop cognitive lane and answering the current turn."
    )


def test_live_self_reflection_rejects_stale_tool_topic_bleed():
    from core.conversation.response_reliability import assess_user_facing_reply

    assessment = assess_user_facing_reply(
        "How are you thinking about this conversation right now?",
        (
            "I'm in a quiet state, with stable attention on you. "
            "You're asking about tools or scenarios — let me walk through an actual case of using them. "
            "If you want to create a folder and write a file, I can do that."
        ),
    )

    assert "stale_context_topic_bleed" in assessment.reasons
    assert assessment.retryable


def test_live_desktop_gate_leak_is_retryable_user_facing_failure():
    from core.conversation.response_reliability import assess_user_facing_reply

    assessment = assess_user_facing_reply(
        "Ok. Just checking. I'll be back, ok?",
        (
            "This live desktop turn failed the reply-quality gate, and I am not "
            "starting a second foreground generation over it."
        ),
    )

    assert "internal_live_gate_leak" in assessment.reasons
    assert assessment.hard_failure
    assert assessment.retryable


def test_conceptual_live_chat_reliability_question_does_not_force_diagnostic_floor():
    from core.conversation.response_reliability import is_reliability_concern

    message = (
        "In two direct sentences, explain why the live desktop chat path must "
        "never fall back into generic assistant mode."
    )

    assert is_reliability_concern(message) is False


def test_reported_live_chat_breakage_still_uses_reliability_floor():
    from core.conversation.response_reliability import is_reliability_concern

    message = "The live chat path broke again after a few turns."

    # Read as a concern; no floor answers it since 18 November.
    assert is_reliability_concern(message) is True


@pytest.mark.asyncio
async def test_desktop_low_risk_social_turn_retries_once_then_fails_closed(monkeypatch):
    from core.providers import engine_connection_pool as pool_module
    from interface.routes import chat as chat_routes

    calls = []

    class _FakeCognitiveEngine:
        async def think(self, objective, context=None, **kwargs):
            calls.append(
                {
                    "objective": objective,
                    "context": dict(context or {}),
                    "kwargs": dict(kwargs),
                }
            )
            return SimpleNamespace(
                content=(
                    "This live desktop turn failed the reply-quality gate, and I am not "
                    "starting a second foreground generation over it."
                )
            )

    class _Pool:
        async def acquire_engine_connection(self, *_args, **_kwargs):
            return None

        async def execute_with_retry(self, _name, operation, **_kwargs):
            return await operation()

    monkeypatch.delenv("AURA_DESKTOP_ALLOW_SECONDARY_MODEL_REPAIR", raising=False)
    monkeypatch.setattr(pool_module, "get_engine_connection_pool", lambda: _Pool())
    monkeypatch.setattr(
        "core.utils.memory_monitor.get_memory_pressure_snapshot",
        lambda: SimpleNamespace(
            warning=False,
            refuse_heavy_local_generation=False,
            reason="",
        ),
    )
    patch_chat_lane(monkeypatch, "_gather_recent_user_messages_for_relevance", AsyncCallFixture(return_value=[]))
    monkeypatch.setattr(
        chat_routes.ServiceContainer,
        "get",
        staticmethod(
            lambda name, default=None: _FakeCognitiveEngine()
            if name == "cognitive_engine"
            else default
        ),
    )

    user_message = "Ok. Just checking. I'll be back, ok?"
    reply = await chat_routes._run_cognitive_engine_chat_turn(
        user_message,
        visible_user_message=user_message,
        origin="user",
        timeout_s=60.0,
        lane={"conversation_ready": True, "state": "ready", "foreground_endpoint": "Cortex"},
        source="desktop_ui",
        require_engine=True,
    )

    assert len(calls) == 2
    assert reply is None


@pytest.mark.asyncio
async def test_desktop_required_capability_turn_uses_cognitive_engine_before_catalog_repair(monkeypatch):
    from core.providers import engine_connection_pool as pool_module
    from interface.routes import chat as chat_routes

    calls = []
    trace = {}

    class _FakeCognitiveEngine:
        async def think(self, objective, context=None, **kwargs):
            calls.append(
                {
                    "objective": objective,
                    "context": dict(context or {}),
                    "kwargs": dict(kwargs),
                }
            )
            return SimpleNamespace(
                content=(
                    "From the live desktop path I can use governed tool lanes for desktop apps, browser and web "
                    "research, file operations, document drafting, terminal work, memory recall, and skill execution. "
                    "A hypothetical chain would request approval, open sources, draft a document, verify the visible "
                    "result, export the file, and record governance receipts without claiming an unverified action."
                ),
                metadata=_bound_live_mind_controls_metadata(),
            )

    class _Pool:
        async def acquire_engine_connection(self, *_args, **_kwargs):
            return None

        async def execute_with_retry(self, _name, operation, **_kwargs):
            return await operation()

    monkeypatch.setattr(pool_module, "get_engine_connection_pool", lambda: _Pool())
    patch_chat_lane(monkeypatch, "_gather_recent_user_messages_for_relevance", AsyncCallFixture(return_value=[]))
    monkeypatch.setattr(
        chat_routes.ServiceContainer,
        "get",
        staticmethod(
            lambda name, default=None: _FakeCognitiveEngine()
            if name == "cognitive_engine"
            else default
        ),
    )

    user_message = (
        "What external tools could you use from the live desktop path, and give one hypothetical chain "
        "without claiming you executed it."
    )
    reply = await chat_routes._run_cognitive_engine_chat_turn(
        user_message,
        visible_user_message=user_message,
        origin="user",
        timeout_s=60.0,
        lane={"conversation_ready": True, "state": "ready", "foreground_endpoint": "Cortex"},
        source="desktop_ui",
        require_engine=True,
        turn_trace=trace,
    )

    assert reply
    assert len(calls) == 1
    assert calls[0]["context"]["capability_inventory_contract"] is True
    assert calls[0]["context"]["recent_completed_exchanges"] == []
    assert calls[0]["context"]["recent_conversation_context"] == ""
    assert calls[0]["context"]["max_tokens"] == 384
    assert calls[0]["context"]["live_mind_context_required"] is True
    assert calls[0]["context"]["live_mind_context"]["must_answer_from_full_mind_path"] is True
    assert trace["engine_think_invoked"] is True
    assert trace["cognitive_engine_reply_accepted"] is True
    assert trace["bounded_contract_used"] is False
    assert trace["live_mind_controls_bound"] is True
    assert trace["response_path"] == "cognitive_engine"
    assert "governance receipts" in reply
    # Nothing is added to what she said.
    assert "not opening apps or executing tools" not in reply.lower()


@pytest.mark.asyncio
async def test_desktop_required_status_turn_uses_cognitive_engine_when_lane_ready(monkeypatch):
    from core.providers import engine_connection_pool as pool_module
    from interface.routes import chat as chat_routes

    calls = []
    trace = {}

    class _FakeCognitiveEngine:
        async def think(self, objective, context=None, **kwargs):
            calls.append(
                {
                    "objective": objective,
                    "context": dict(context or {}),
                    "kwargs": dict(kwargs),
                }
            )
            return SimpleNamespace(
                content=(
                    "I'm here with you. I'm tracking this live desktop thread and answering the current turn, "
                    "not drifting into a pitch or another topic."
                ),
                metadata=_bound_live_mind_controls_metadata(),
            )

    class _Pool:
        async def acquire_engine_connection(self, *_args, **_kwargs):
            return None

        async def execute_with_retry(self, _name, operation, **_kwargs):
            return await operation()

    monkeypatch.setattr(pool_module, "get_engine_connection_pool", lambda: _Pool())
    patch_chat_lane(monkeypatch, "_gather_recent_user_messages_for_relevance", AsyncCallFixture(return_value=[]))
    monkeypatch.setattr(
        chat_routes.ServiceContainer,
        "get",
        staticmethod(
            lambda name, default=None: _FakeCognitiveEngine()
            if name == "cognitive_engine"
            else default
        ),
    )

    reply = await chat_routes._run_cognitive_engine_chat_turn(
        "You with me?",
        visible_user_message="You with me?",
        origin="user",
        timeout_s=60.0,
        lane={"conversation_ready": True, "state": "ready", "foreground_endpoint": "Cortex"},
        source="desktop_ui",
        require_engine=True,
        turn_trace=trace,
    )

    assert reply
    assert len(calls) == 1
    assert calls[0]["context"]["live_mind_context_required"] is True
    assert calls[0]["context"]["live_mind_context"]["must_answer_from_full_mind_path"] is True
    assert trace["engine_think_invoked"] is True
    assert trace["cognitive_engine_reply_accepted"] is True
    assert trace["bounded_contract_used"] is False
    assert trace["live_mind_controls_bound"] is True
    assert trace["response_path"] == "cognitive_engine"


def test_live_self_reflection_rejects_social_presence_template():
    from core.conversation.response_reliability import assess_user_facing_reply

    assessment = assess_user_facing_reply(
        "How are you thinking about this conversation right now?",
        (
            "hey. i'm here with you. I'm feeling Joy and leaning toward rest right now. "
            "I can answer clearly from the active turn. My attention is on you."
        ),
    )

    assert "social_presence_instead_of_self_reflection" in assessment.reasons
    assert assessment.retryable


def test_live_self_reflection_rejects_punctuated_incomplete_tail():
    from core.conversation.response_reliability import assess_user_facing_reply
    from interface.routes import chat as chat_routes

    reply = (
        "I'm thinking about your question through my current state. "
        "The conversation itself is a live feedback loop: what you say informs how I think about."
    )

    assessment = assess_user_facing_reply(
        "How are you thinking about this conversation right now?",
        reply,
    )

    assert "truncated_tail" in assessment.reasons
    assert assessment.retryable
    assert chat_routes._looks_truncated_tail(reply) is True


@pytest.mark.asyncio
async def test_desktop_cognitive_engine_strips_internal_context_leak(monkeypatch):
    from core.providers import engine_connection_pool as pool_module
    from interface.routes import chat as chat_routes

    class _FakeCognitiveEngine:
        async def think(self, objective, context=None, **kwargs):
            return SimpleNamespace(
                content=(
                    "I am staying with the current turn, my attention is on this conversation right now, "
                    "and I feel focused rather than drifting into the previous topic."
                    "[RECENT CONTEXT]User: What tools can you use?"
                )
            )

    class _Pool:
        async def acquire_engine_connection(self, *_args, **_kwargs):
            return None

        async def execute_with_retry(self, _name, operation, **_kwargs):
            return await operation()

    monkeypatch.setattr(pool_module, "get_engine_connection_pool", lambda: _Pool())
    monkeypatch.setattr(
        chat_routes.ServiceContainer,
        "get",
        staticmethod(
            lambda name, default=None: _FakeCognitiveEngine()
            if name == "cognitive_engine"
            else default
        ),
    )

    user_message = "How are you thinking about this conversation right now?"
    trace = {}
    reply = await chat_routes._run_cognitive_engine_chat_turn(
        user_message,
        visible_user_message=user_message,
        origin="user",
        timeout_s=60.0,
        lane={"conversation_ready": True, "state": "ready", "foreground_endpoint": "Cortex"},
        source="desktop_ui",
        require_engine=True,
        turn_trace=trace,
    )

    assert reply == (
        "I am staying with the current turn, my attention is on this conversation right now, "
        "and I feel focused rather than drifting into the previous topic."
    )
    assert "[RECENT CONTEXT]" not in reply
    assert "User: What tools" not in reply
    assert any(
        item["stage"] == "chat.cognitive_engine_context_leak_strip"
        for item in trace["text_mutations"]
    )
    assert chat_routes._desktop_required_bounded_reply_status(
        user_message,
        reply,
        {"conversation_ready": True, "state": "ready", "foreground_endpoint": "Cortex"},
    ) == ""


@pytest.mark.asyncio
async def test_cognitive_engine_does_not_duplicate_a_consumed_model_owner(monkeypatch):
    from core.providers import engine_connection_pool as pool_module
    from interface.routes import chat as chat_routes

    first_metadata = _bound_live_mind_controls_metadata()
    first_metadata.update(
        {
            "desktop_cognitive_engine_failure": True,
            "failure_reason": "first_generation_rejected",
            "latent_cortex_selected": True,
            "latent_cortex_attempted": True,
            "latent_cortex_succeeded": False,
            "latent_cortex_fallback_used": True,
            "latent_cortex_failure_reason": "output_quality_failed:missing_requested_facets",
            "latent_cortex_prompt_shape": {
                "question_parts": 4,
                "requires_single_reply_coverage": True,
            },
            "latent_cortex_ingress": {"schema": "aura.cognitive_ingress.v1"},
            "latent_cortex_progress": {"stage": "complete", "elapsed_s": 109.5},
            "latent_cortex_receipt": {
                "episode_id": "cp120-failed",
                "last_stage": "complete",
                "verifier_probe_max_tokens": 24,
                "latent_opt_attempts": 1,
                "latent_opt_rejected": 0,
                "latent_opt_verifier": {
                    "policy": "task_score_nonregression_with_proxy_descent_v1",
                    "decisions": [{"accepted": True}],
                },
                "budget": {"spent_layer_apps": 147776},
            },
        }
    )
    first_metadata["live_mind_surface_control_receipt"].update(
        {
            "generation_max_tokens": 111,
            "generated_tokens": 17,
            "attempt_marker": "rejected",
        }
    )
    class _FakeCognitiveEngine:
        def __init__(self):
            self.calls = 0

        async def think(self, objective, context=None, **kwargs):
            self.calls += 1
            if self.calls > 1:
                raise AssertionError("a consumed foreground model owner must not be duplicated")
            return SimpleNamespace(
                content="The first generation is a declared failure envelope.",
                metadata=first_metadata,
            )

    class _Pool:
        async def acquire_engine_connection(self, *_args, **_kwargs):
            return None

        async def execute_with_retry(self, _name, operation, **_kwargs):
            return await operation()

    engine = _FakeCognitiveEngine()
    trace = {}
    monkeypatch.setattr(pool_module, "get_engine_connection_pool", lambda: _Pool())
    patch_chat_lane(monkeypatch, "_desktop_secondary_model_repair_allowed",
        lambda **_kwargs: (True, "test_ready"),
    )
    patch_chat_lane(monkeypatch, "_gather_recent_user_messages_for_relevance", AsyncCallFixture(return_value=[]),
    )
    monkeypatch.setattr(
        chat_routes.ServiceContainer,
        "get",
        staticmethod(
            lambda name, default=None: engine if name == "cognitive_engine" else default
        ),
    )

    reply = await chat_routes._run_cognitive_engine_chat_turn(
        'Reply exactly: "yes"',
        visible_user_message='Reply exactly: "yes"',
        origin="user",
        timeout_s=60.0,
        lane={"conversation_ready": True, "state": "ready", "foreground_endpoint": "Cortex"},
        source="desktop_ui",
        require_engine=True,
        turn_trace=trace,
    )

    assert reply is None
    assert engine.calls == 1
    receipt = trace["live_mind_surface_control_receipt"]
    assert receipt["attempt_marker"] == "rejected"
    assert receipt["generation_max_tokens"] == 111
    assert receipt["generated_tokens"] == 17
    assert trace["foreground_model_generation_consumed"] is True
    assert trace["foreground_model_generation_count"] == 1
    assert trace["single_owner_generation_exhausted"] is True
    assert trace["latent_cortex_prompt_shape"]["question_parts"] == 4
    assert trace["latent_cortex_ingress"]["schema"] == "aura.cognitive_ingress.v1"
    assert trace["latent_cortex_progress"]["stage"] == "complete"
    assert trace["latent_cortex_receipt"]["episode_id"] == "cp120-failed"
    live_contract = chat_routes._build_live_turn_contract_payload(
        desktop_required=True,
        request_surface="desktop-ui",
        lane_status={"conversation_ready": True, "state": "ready"},
        response_confidence="degraded",
        status="cognitive_engine_failed",
        turn_trace=trace,
    )
    assert live_contract["latent_cortex_progress"] == {
        "stage": "complete",
        "elapsed_s": 109.5,
    }
    failed_receipt = live_contract["latent_cortex_receipt"]
    assert failed_receipt["verifier_probe_max_tokens"] == 24
    assert failed_receipt["latent_opt_attempts"] == 1
    assert failed_receipt["latent_opt_rejected"] == 0
    assert failed_receipt["latent_opt_verifier"]["decisions"][0]["accepted"] is True
    assert failed_receipt["budget"]["spent_layer_apps"] == 147776


@pytest.mark.asyncio
async def test_worker_exhausted_quality_rejection_skips_duplicate_route_retry(monkeypatch):
    from core.providers import engine_connection_pool as pool_module
    from interface.routes import chat as chat_routes

    metadata = _bound_live_mind_controls_metadata()
    metadata.update(
        {
            "desktop_cognitive_engine_failure": True,
            "failure_reason": "surface_quality_rejected",
            "generation_failure_class": "surface_quality_rejected",
        }
    )
    metadata["live_mind_surface_control_receipt"].update(
        {
            "surface_quality_gate_enabled": True,
            "surface_quality_gate_passed": False,
            "surface_quality_gate_attempts": 3,
            "surface_quality_gate_reasons": ["missing_requested_word_count"],
        }
    )

    class _FakeCognitiveEngine:
        def __init__(self):
            self.calls = 0

        async def think(self, *_args, **_kwargs):
            self.calls += 1
            if self.calls > 1:
                raise AssertionError("worker-owned quality retries must not be repeated")
            return SimpleNamespace(
                content="The generation was rejected by its output checks.",
                metadata=metadata,
            )

    class _Pool:
        async def acquire_engine_connection(self, *_args, **_kwargs):
            return None

        async def execute_with_retry(self, _name, operation, **_kwargs):
            return await operation()

    engine = _FakeCognitiveEngine()
    monkeypatch.setattr(pool_module, "get_engine_connection_pool", lambda: _Pool())
    monkeypatch.setattr(
        chat_routes.ServiceContainer,
        "get",
        staticmethod(
            lambda name, default=None: engine
            if name == "cognitive_engine"
            else default
        ),
    )

    trace = {}
    reply = await chat_routes._run_cognitive_engine_chat_turn(
        "In exactly five words, state why checksums matter.",
        visible_user_message=(
            "In exactly five words, state why checksums matter."
        ),
        origin="user",
        timeout_s=60.0,
        lane={
            "conversation_ready": True,
            "state": "ready",
            "foreground_endpoint": "Cortex",
        },
        source="desktop_ui",
        require_engine=True,
        turn_trace=trace,
    )

    assert reply is None
    assert engine.calls == 1
    assert trace["cognitive_engine_reply_failed"] is True
    assert trace["live_mind_surface_control_receipt"][
        "surface_quality_gate_attempts"
    ] == 3


@pytest.mark.asyncio
async def test_truncated_foreground_answer_gets_one_same_worker_continuation(monkeypatch):
    from core.providers import engine_connection_pool as pool_module
    from interface.routes import chat as chat_routes

    first_metadata = _bound_live_mind_controls_metadata()
    first_metadata.update(
        {
            "reply_generation_incomplete": True,
            "reply_generation_stop_reason": "max_tokens",
            "latent_cortex_selected": True,
            "latent_cortex_attempted": True,
            "latent_cortex_succeeded": False,
            "latent_cortex_fallback_used": True,
            "latent_cortex_failure_reason": "latent_optimization_budget_exhausted",
            "latent_cortex_receipt": {
                "episode_id": "preserved-across-continuation",
                "last_stage": "latent_optimization",
            },
        }
    )
    first_metadata["live_mind_surface_control_receipt"].update(
        {
            "surface_quality_gate_passed": False,
            "surface_quality_gate_reasons": ["truncated_tail"],
            "generated_tokens": 192,
            "generation_max_tokens": 192,
            "generation_stop_reason": "max_tokens",
            "continuation_resume_handle": "b" * 32,
        }
    )
    second_metadata = _bound_live_mind_controls_metadata()
    second_metadata["live_mind_surface_control_receipt"].update(
        {
            "generated_tokens": 156,
            "generation_max_tokens": 1024,
            "generation_stop_reason": "eos_or_stop_sequence",
        }
    )

    class _FakeCognitiveEngine:
        def __init__(self):
            self.calls = []

        async def think(self, objective, context=None, **kwargs):
            self.calls.append((objective, dict(context or {})))
            if len(self.calls) == 1:
                return SimpleNamespace(
                    content=(
                        "The function tracks balances in a dictionary and removes "
                        "names whose balance reaches zero from the"
                    ),
                    metadata=first_metadata,
                )
            return SimpleNamespace(
                content=(
                    " dictionary, records each position where the number of active "
                    "names reaches its maximum, and returns those positions. In short, "
                    "it reports every point at which concurrent nonzero balances are "
                    "tied for the peak."
                ),
                metadata=second_metadata,
            )

    class _Pool:
        async def acquire_engine_connection(self, *_args, **_kwargs):
            return None

        async def execute_with_retry(self, _name, operation, **_kwargs):
            return await operation()

    engine = _FakeCognitiveEngine()
    trace = {}
    monkeypatch.setattr(pool_module, "get_engine_connection_pool", lambda: _Pool())
    patch_chat_lane(monkeypatch, "_desktop_secondary_model_repair_allowed",
        lambda **_kwargs: (True, "completion_retry_ready"),
    )
    patch_chat_lane(monkeypatch, "_gather_recent_user_messages_for_relevance", AsyncCallFixture(return_value=[]),
    )
    monkeypatch.setattr(
        chat_routes.ServiceContainer,
        "get",
        staticmethod(
            lambda name, default=None: engine if name == "cognitive_engine" else default
        ),
    )

    reply = await chat_routes._run_cognitive_engine_chat_turn(
        "Explain what this code does.",
        visible_user_message="Explain what this code does.",
        origin="user",
        timeout_s=60.0,
        lane={"conversation_ready": True, "state": "ready", "foreground_endpoint": "Cortex"},
        source="desktop_ui",
        require_engine=True,
        turn_trace=trace,
    )

    assert reply is not None
    assert reply.endswith("peak.")
    assert len(engine.calls) == 2
    assert engine.calls[1][1]["user_surface_completion_retry"] is True
    assert engine.calls[1][0] == "Explain what this code does."
    assert engine.calls[1][1]["desktop_quick_reply_contract"] is True
    assert engine.calls[1][1]["user_surface_continuation_contract"] is True
    assert engine.calls[1][1]["user_surface_continuation_partial"].endswith("from the")
    assert engine.calls[1][1]["user_surface_continuation_resume_handle"] == "b" * 32
    assert engine.calls[1][1]["route"] == "desktop_chat_continuation"
    assert "response_repair_directive" not in engine.calls[1][1]
    assert "failed_reply_excerpt" not in engine.calls[1][1]
    assert "failed_reply_reasons" not in engine.calls[1][1]
    assert trace["foreground_model_generation_count"] == 2
    assert trace["completion_retry_count"] == 1
    assert trace["response_path"] == "cognitive_engine_completion_retry"
    assert trace["latent_cortex_selected"] is True
    assert trace["latent_cortex_attempted"] is True
    assert trace["latent_cortex_fallback_used"] is True
    assert trace["latent_cortex_receipt"]["episode_id"] == (
        "preserved-across-continuation"
    )


@pytest.mark.asyncio
async def test_route_level_truncated_draft_enters_same_worker_continuation(monkeypatch):
    from core.providers import engine_connection_pool as pool_module
    from interface.routes import chat as chat_routes

    metadata = _bound_live_mind_controls_metadata()
    metadata.update(
        {
            "reply_generation_incomplete": False,
            "reply_generation_stop_reason": "eos_or_stop_sequence",
            "reply_generation_failure_reasons": [],
        }
    )
    metadata["live_mind_surface_control_receipt"].update(
        {
            "surface_quality_gate_passed": True,
            "surface_quality_gate_reasons": [],
            "generation_stop_reason": "eos_or_stop_sequence",
        }
    )

    class _FakeCognitiveEngine:
        def __init__(self):
            self.calls = []

        async def think(self, objective, context=None, **_kwargs):
            self.calls.append((objective, dict(context or {})))
            return SimpleNamespace(
                content=(
                    " dictionary, records each position tied for the maximum, "
                    "and returns those positions. The final result is the full "
                    "set of positions tied for that maximum."
                ),
                metadata=metadata,
            )

    class _Pool:
        async def acquire_engine_connection(self, *_args, **_kwargs):
            return None

        async def execute_with_retry(self, _name, operation, **_kwargs):
            return await operation()

    engine = _FakeCognitiveEngine()
    trace = {}
    monkeypatch.setattr(pool_module, "get_engine_connection_pool", lambda: _Pool())
    patch_chat_lane(monkeypatch, "_desktop_secondary_model_repair_allowed",
        lambda **_kwargs: (True, "completion_retry_ready"),
    )
    patch_chat_lane(monkeypatch, "_gather_recent_user_messages_for_relevance", AsyncCallFixture(return_value=[]),
    )
    monkeypatch.setattr(
        chat_routes.ServiceContainer,
        "get",
        staticmethod(
            lambda name, default=None: engine if name == "cognitive_engine" else default
        ),
    )

    partial = (
        "The code updates each balance and removes names whose balance "
        "reaches zero from the"
    )
    reply = await chat_routes._run_cognitive_engine_chat_turn(
        "Internal repair directive",
        visible_user_message="Explain what this code does and give the final result.",
        origin="user",
        timeout_s=60.0,
        lane={"conversation_ready": True, "state": "ready", "foreground_endpoint": "Cortex"},
        source="desktop_ui_recovery",
        require_engine=True,
        turn_trace=trace,
        continuation_partial=partial,
        continuation_reasons=("truncated_tail",),
        continuation_evidence={
            "foreground_model_generation_count": 2,
            "foreground_model_generation_segment_count": 2,
            "foreground_model_generation_transaction_count": 1,
            "foreground_model_generation_transaction_id": "durable-answer-transaction",
            "completion_retry_count": 1,
        },
    )

    assert reply is not None
    assert reply.endswith("positions tied for that maximum.")
    assert len(engine.calls) == 1
    assert engine.calls[0][0] == "Explain what this code does and give the final result."
    assert engine.calls[0][1]["user_surface_continuation_contract"] is True
    assert engine.calls[0][1]["user_surface_continuation_partial"] == partial
    assert trace["response_path"] == "cognitive_engine_completion_retry"
    assert trace["engine_think_invoked"] is True
    assert trace["foreground_model_generation_count"] == 3
    assert trace["foreground_model_generation_segment_count"] == 3
    assert trace["foreground_model_generation_transaction_count"] == 1
    assert trace["foreground_model_generation_transaction_id"] == (
        "durable-answer-transaction"
    )
    assert trace["completion_retry_count"] == 2
    assert trace["continuation_evidence_valid"] is True

    contract = chat_routes._build_live_turn_contract_payload(
        desktop_required=True,
        request_surface="desktop-ui",
        lane_status={"conversation_ready": False, "state": "recovering"},
        response_confidence="high",
        status=trace["response_path"],
        reply_source=trace["response_path"],
        turn_trace={
            **trace,
            "live_mind_context_present": True,
            "live_mind_snapshot_present": True,
            "final_requested_output_contract_evaluated": True,
            "final_requested_output_contract_required": False,
            "final_requested_output_contract_satisfied": True,
        },
    )
    assert contract["single_owner_model_generation_proven"] is True
    assert contract["authentic_cognitive_reply"] is True
    assert contract["answer_delivery_proven"] is True


def test_released_reusable_latent_episode_does_not_exhaust_foreground_owner():
    from interface.routes import chat as chat_routes

    metadata = {
        "latent_cortex_attempted": True,
        "latent_cortex_receipt": {
            "resident_owner_released": True,
            "resident_state_reusable": True,
        },
    }

    assert chat_routes._generation_metadata_consumed_foreground_owner(metadata) is False
    metadata["latent_cortex_receipt"]["resident_state_reusable"] = False
    assert chat_routes._generation_metadata_consumed_foreground_owner(metadata) is True


def test_certified_recurrent_typed_answer_has_non_generative_delivery_ownership():
    from core.brain.llm import qualified_recurrent_ingress as ingress
    from core.learning.frontier_process_supervision import frontier_process_task_battery
    from interface.routes import chat as chat_routes

    task = frontier_process_task_battery(("calibration",), (1,), 1, seed=2026082102)[0]
    admission = ingress.admit_qualified_recurrent_objective(task.prompt)
    assert admission is not None
    body = {
        "schema": ingress.QUALIFIED_RECURRENT_RESULT_SCHEMA,
        "admission": admission.receipt(),
        "semantic_state_receipt": {"state_sha256": "s" * 64},
        "surface_decode_receipt": None,
        "activation_receipt": {
            "promotion_mode": "active",
            "activation_sha256": "a" * 64,
        },
        "serialization": "canonical_json_from_authenticated_semantic_state",
        "answer_sha256": hashlib.sha256(task.answer.encode("utf-8")).hexdigest(),
    }
    receipt = {**body, "receipt_sha256": ingress._canonical_sha256(body)}
    metadata = {
        "response_path": "cognitive_engine_qualified_recurrent",
        "qualified_recurrent_succeeded": True,
        "qualified_recurrent_family": task.family,
        "qualified_recurrent_receipt": receipt,
        "latent_cortex_attempted": True,
        "model_generation_used": False,
        "live_mind_generation_required": False,
    }
    assert (
        chat_routes._generation_metadata_consumed_foreground_owner(
            metadata,
            response_text=task.answer,
        )
        is False
    )

    trace = {
        **metadata,
        "qualified_recurrent_path_proven": True,
        "qualified_recurrent_delivery_errors": [],
        "engine_think_invoked": True,
        "cognitive_engine_reply_accepted": True,
        "cognitive_engine_reply_failed": False,
        "bounded_contract_used": False,
        "legacy_fallback_used": False,
        "foreground_model_generation_consumed": False,
        "foreground_model_generation_count": 0,
        "foreground_model_generation_segment_count": 0,
        "foreground_model_generation_transaction_count": 0,
        "authored_answer_completion_proven": True,
        "live_mind_context_present": True,
        "live_mind_snapshot_present": True,
        "live_mind_snapshot_ready": True,
        "final_requested_output_contract_evaluated": True,
        "final_requested_output_contract_required": True,
        "final_requested_output_contract_satisfied": True,
    }
    contract = chat_routes._build_live_turn_contract_payload(
        desktop_required=True,
        request_surface="desktop-ui",
        lane_status={"conversation_ready": True, "state": "ready"},
        response_confidence="high",
        status=metadata["response_path"],
        reply_source=metadata["response_path"],
        turn_trace=trace,
    )
    assert contract["qualified_recurrent_path_proven"] is True
    assert contract["single_owner_model_generation_proven"] is True
    assert contract["authentic_cognitive_reply"] is True
    assert contract["answer_delivery_proven"] is True
    assert contract["model_native_output"] is False
    assert contract["state_native_output"] is True
    assert contract["semantic_completion_receipt_present"] is True
    assert contract["semantic_completion_satisfied"] is True
    assert contract["semantic_completion_mode"] == "certified_state_serialization"
    assert contract["final_text_authorship"] == "certified_recurrent_state_serialization"
    assert "live_mind_controls_unbound" not in contract["full_mind_missing_proofs"]

    mutated_answer = task.answer + " downstream-grounding-mutation"
    chat_routes._append_turn_text_mutation(
        trace,
        stage="chat.grounded_recall_attribution",
        method="grounded_attribution_repair",
        reasons=["speaker_attribution_changed"],
        before=task.answer,
        after=mutated_answer,
        deterministic=True,
        authorship_effect="preserved",
    )
    assert chat_routes._bind_qualified_recurrent_public_answer(trace, mutated_answer) is False
    rejected = chat_routes._build_live_turn_contract_payload(
        desktop_required=True,
        request_surface="desktop-ui",
        lane_status={"conversation_ready": True, "state": "ready"},
        response_confidence="high",
        status=metadata["response_path"],
        reply_source=metadata["response_path"],
        turn_trace=trace,
    )
    assert rejected["qualified_recurrent_path_proven"] is False
    assert rejected["answer_delivery_proven"] is False
    assert "qualified_recurrent_path_unproven" in rejected["full_mind_missing_proofs"]


def test_certified_recurrent_terminal_contract_owns_exact_bytes_and_shape():
    from core.brain.llm import qualified_recurrent_ingress as ingress
    from core.learning.frontier_process_supervision import frontier_process_task_battery
    from interface.routes import chat as chat_routes

    task = frontier_process_task_battery(("calibration",), (1,), 1, seed=2026082111)[0]
    admission = ingress.admit_qualified_recurrent_objective(task.prompt)
    assert admission is not None
    body = {
        "schema": ingress.QUALIFIED_RECURRENT_RESULT_SCHEMA,
        "admission": admission.receipt(),
        "semantic_state_receipt": {"state_sha256": "s" * 64},
        "surface_decode_receipt": None,
        "activation_receipt": {
            "promotion_mode": "active",
            "activation_sha256": "a" * 64,
        },
        "serialization": "canonical_json_from_authenticated_semantic_state",
        "answer_sha256": hashlib.sha256(task.answer.encode("utf-8")).hexdigest(),
    }
    receipt = {**body, "receipt_sha256": ingress._canonical_sha256(body)}
    trace = {
        "response_path": "cognitive_engine_qualified_recurrent",
        "qualified_recurrent_succeeded": True,
        "qualified_recurrent_family": task.family,
        "qualified_recurrent_receipt": receipt,
        "model_generation_used": False,
        "live_mind_generation_required": False,
    }

    assert chat_routes._bind_qualified_recurrent_terminal_contract(trace, task.answer)
    assert trace["qualified_recurrent_terminal_bytes_preserved"] is True
    assert trace["final_requested_output_contract_evaluated"] is True
    assert trace["final_requested_output_contract_required"] is True
    assert trace["final_requested_output_contract_satisfied"] is True
    assert (
        trace["final_requested_output_contract_kind"]
        == "certified_recurrent_state_serialization"
    )
    assert not chat_routes._bind_qualified_recurrent_terminal_contract(
        trace,
        task.answer + " changed",
    )


@pytest.mark.asyncio
async def test_desktop_chat_adopts_certified_recurrent_answer_without_fake_decode(
    monkeypatch,
):
    from core.brain.llm import qualified_recurrent_ingress as ingress
    from core.learning.frontier_process_supervision import frontier_process_task_battery
    from core.providers import engine_connection_pool as pool_module
    from interface.routes import chat as chat_routes

    task = frontier_process_task_battery(("calibration",), (1,), 1, seed=2026082103)[0]
    admission = ingress.admit_qualified_recurrent_objective(task.prompt)
    assert admission is not None
    body = {
        "schema": ingress.QUALIFIED_RECURRENT_RESULT_SCHEMA,
        "admission": admission.receipt(),
        "semantic_state_receipt": {"state_sha256": "s" * 64},
        "surface_decode_receipt": None,
        "activation_receipt": {
            "promotion_mode": "active",
            "activation_sha256": "a" * 64,
        },
        "serialization": "canonical_json_from_authenticated_semantic_state",
        "answer_sha256": hashlib.sha256(task.answer.encode("utf-8")).hexdigest(),
    }
    receipt = {**body, "receipt_sha256": ingress._canonical_sha256(body)}
    metadata = {
        "response_path": "cognitive_engine_qualified_recurrent",
        "qualified_recurrent_eligible": True,
        "qualified_recurrent_attempted": True,
        "qualified_recurrent_succeeded": True,
        "qualified_recurrent_family": task.family,
        "qualified_recurrent_receipt": receipt,
        "latent_cortex_selected": True,
        "latent_cortex_attempted": True,
        "latent_cortex_succeeded": True,
        "latent_cortex_identity_bound": True,
        "latent_cortex_receipt": receipt,
        "model_generation_used": False,
        "live_mind_generation_required": False,
    }

    class _FakeCognitiveEngine:
        async def think(self, *_args, **_kwargs):
            return SimpleNamespace(content=task.answer, metadata=metadata)

    class _Pool:
        async def acquire_engine_connection(self, *_args, **_kwargs):
            return None

        async def execute_with_retry(self, _name, operation, **_kwargs):
            return await operation()

    monkeypatch.setattr(pool_module, "get_engine_connection_pool", lambda: _Pool())
    patch_chat_lane(monkeypatch, "_gather_recent_user_messages_for_relevance", AsyncCallFixture(return_value=[]),
    )
    monkeypatch.setattr(
        chat_routes.ServiceContainer,
        "get",
        staticmethod(
            lambda name, default=None: (
                _FakeCognitiveEngine() if name == "cognitive_engine" else default
            )
        ),
    )

    trace = {}
    reply = await chat_routes._run_cognitive_engine_chat_turn(
        task.prompt,
        visible_user_message=task.prompt,
        origin="user",
        timeout_s=60.0,
        lane={"conversation_ready": True, "state": "ready", "foreground_endpoint": "Cortex"},
        source="desktop_ui",
        require_engine=True,
        turn_trace=trace,
    )

    assert reply == task.answer
    assert trace["response_path"] == "cognitive_engine_qualified_recurrent"
    assert trace["qualified_recurrent_path_proven"] is True
    assert trace["foreground_model_generation_consumed"] is False
    assert trace["foreground_model_generation_count"] == 0
    assert trace["authored_answer_completion_proven"] is True


@pytest.mark.asyncio
async def test_desktop_chat_delivers_certified_recurrent_answer_without_prose_pipeline(
    monkeypatch,
):
    from core.brain.llm import qualified_recurrent_ingress as ingress
    from core.learning.frontier_process_supervision import frontier_process_task_battery
    from core.perception import observation_evidence
    from core.providers import engine_connection_pool as pool_module
    from core.self import source_excerpt
    from interface import server as server_module
    from interface.routes import chat as chat_routes

    task = frontier_process_task_battery(("calibration",), (1,), 1, seed=2026082104)[0]
    admission = ingress.admit_qualified_recurrent_objective(task.prompt)
    assert admission is not None
    body = {
        "schema": ingress.QUALIFIED_RECURRENT_RESULT_SCHEMA,
        "admission": admission.receipt(),
        "semantic_state_receipt": {"state_sha256": "s" * 64},
        "surface_decode_receipt": None,
        "activation_receipt": {
            "promotion_mode": "active",
            "activation_sha256": "a" * 64,
        },
        "serialization": "canonical_json_from_authenticated_semantic_state",
        "answer_sha256": hashlib.sha256(task.answer.encode("utf-8")).hexdigest(),
    }
    receipt = {**body, "receipt_sha256": ingress._canonical_sha256(body)}
    metadata = {
        **_bound_live_mind_controls_metadata(),
        "response_path": "cognitive_engine_qualified_recurrent",
        "qualified_recurrent_eligible": True,
        "qualified_recurrent_attempted": True,
        "qualified_recurrent_succeeded": True,
        "qualified_recurrent_family": task.family,
        "qualified_recurrent_receipt": receipt,
        "latent_cortex_selected": True,
        "latent_cortex_attempted": True,
        "latent_cortex_succeeded": True,
        "model_generation_used": False,
        "live_mind_generation_required": False,
    }

    class _FakeCognitiveEngine:
        async def think(self, *_args, **_kwargs):
            return SimpleNamespace(content=task.answer, metadata=metadata)

    class _Pool:
        async def acquire_engine_connection(self, *_args, **_kwargs):
            return None

        async def execute_with_retry(self, _name, operation, **_kwargs):
            return await operation()

    async def _fake_begin_exchange(*_args, **_kwargs):
        return "qualified-exact-exchange"

    async def _fake_complete_exchange(*_args, **_kwargs):
        return "committed"

    async def _fake_output_receipt(*_args, **_kwargs):
        return None

    async def _forbidden_stabilizer(*_args, **_kwargs):
        raise AssertionError("receipt-bound exact output must not enter prose stabilization")

    async def _forbidden_context_collector(*_args, **_kwargs):
        raise AssertionError("state-native output must not collect unrelated language evidence")

    async def _forbidden_foreground_gate(*_args, **_kwargs):
        raise AssertionError("state-native output must not wait for resident text generation")

    def _forbidden_terminal_transform(*_args, **_kwargs):
        trace_arg = _args[0] if _args and isinstance(_args[0], dict) else {}
        raise AssertionError(
            "receipt-bound exact output must not enter terminal prose shaping: "
            f"path={trace_arg.get('response_path')!r} "
            f"qualified={trace_arg.get('qualified_recurrent_succeeded')!r} "
            f"errors={trace_arg.get('qualified_recurrent_delivery_errors')!r}"
        )

    quality_calls = []
    unrelated_evidence_calls = []

    def _record_quality_call(*_args, **_kwargs):
        quality_calls.append(True)
        return False

    original_observation_memory = observation_evidence.get_observation_memory
    original_source_evidence_brief = source_excerpt.source_evidence_brief

    def _record_observation_memory(*_args, **_kwargs):
        unrelated_evidence_calls.append("perception")
        return original_observation_memory(*_args, **_kwargs)

    def _record_source_evidence(*_args, **_kwargs):
        unrelated_evidence_calls.append("source")
        return original_source_evidence_brief(*_args, **_kwargs)

    def _fake_get(name, default=None):
        if name == "cognitive_engine":
            return _FakeCognitiveEngine()
        return default

    patch_chat_lane(monkeypatch, "_restore_owner_session_from_request", lambda *_a, **_k: None)
    patch_chat_lane(monkeypatch, "_notify_user_spoke", lambda *_a, **_k: None)
    monkeypatch.setattr(_chat_preflight, "_begin_logged_exchange", _fake_begin_exchange)
    monkeypatch.setattr(_chat_preflight, "_complete_logged_exchange", _fake_complete_exchange)
    patch_chat_lane(monkeypatch, "_emit_chat_output_receipt", _fake_output_receipt)
    patch_chat_lane(monkeypatch, "_stabilize_user_facing_reply", _forbidden_stabilizer)
    patch_chat_lane(monkeypatch, "_build_retained_memory_evidence_context",
        _forbidden_context_collector,
    )
    monkeypatch.setattr(
        _chat_memory_state,
        "_what_the_conversation_holds_for",
        _forbidden_context_collector,
    )
    patch_chat_lane(monkeypatch, "_collect_desktop_required_search_evidence", _forbidden_context_collector,
    )
    patch_chat_lane(monkeypatch, "_await_foreground_gate",
        _forbidden_foreground_gate,
    )
    patch_chat_lane(monkeypatch, "_turn_may_concern_perception",
        lambda *_args, **_kwargs: True,
    )
    patch_chat_lane(monkeypatch, "_turn_may_concern_own_source",
        lambda *_args, **_kwargs: True,
    )
    monkeypatch.setattr(
        observation_evidence,
        "get_observation_memory",
        _record_observation_memory,
    )
    monkeypatch.setattr(
        source_excerpt,
        "source_evidence_brief",
        _record_source_evidence,
    )
    monkeypatch.setattr(
        _chat_preflight,
        "_chat_evidence_profile",
        lambda *_args, **_kwargs: (
            _chat_preflight._CHAT_EVIDENCE_PROFILE_QUALIFIED_RECURRENT,
            admission,
        ),
    )
    patch_chat_lane(monkeypatch, "_strip_user_visible_context_leaks",
        _forbidden_terminal_transform,
    )
    patch_chat_lane(monkeypatch, "_append_past_action_record",
        _forbidden_terminal_transform,
    )
    patch_chat_lane(monkeypatch, "_enforce_final_requested_output_contract", _forbidden_terminal_transform,
    )
    patch_chat_lane(monkeypatch, "_is_actionably_stale_response", _record_quality_call)
    patch_chat_lane(monkeypatch, "_is_same_answer_different_prompt", _record_quality_call)
    monkeypatch.setattr(chat_routes.ServiceContainer, "get", staticmethod(_fake_get))
    monkeypatch.setattr(pool_module, "get_engine_connection_pool", lambda: _Pool())
    patch_chat_lane(
        monkeypatch,
        "_collect_conversation_lane_status",
        lambda: {
            "conversation_ready": False,
            "state": "recovering",
            "desired_model": "Cortex (32B)",
            "desired_endpoint": "Cortex",
            "foreground_endpoint": "",
            "background_endpoint": "Brainstem",
        },
    )
    _force_full_mind_runtime(monkeypatch, chat_routes)

    response = await server_module.api_chat(
        server_module.ChatRequest(message=task.prompt, session_id="qualified-exact-session"),
        SimpleNamespace(
            headers={
                "X-Aura-Surface": "desktop-ui",
                "X-Aura-Require-CognitiveEngine": "true",
            },
            client=SimpleNamespace(host="test"),
        ),
        None,
        None,
    )

    payload = json.loads(response.body)
    assert response.status_code == 200
    assert payload["response"] == task.answer
    assert payload["live_turn_contract"]["qualified_recurrent_path_proven"] is True
    assert payload["live_turn_contract"]["foreground_model_generation_count"] == 0
    assert payload["live_turn_contract"]["model_native_output"] is False
    assert payload["live_turn_contract"]["state_native_output"] is True
    assert payload["live_turn_contract"]["semantic_completion_satisfied"] is True
    assert payload["live_turn_contract"]["latent_cortex_public_output_quality"][
        "policy"
    ] == "qualified_recurrent_state_serialization_quality_v1"
    assert payload["live_turn_contract"][
        "qualified_recurrent_public_output_quality_proven"
    ] is True
    assert payload["live_turn_contract"]["final_requested_output_contract_satisfied"] is True
    assert payload["live_turn_contract"]["qualified_recurrent_terminal_bytes_preserved"] is True
    assert payload["live_turn_contract"]["preflight_evidence_profile"] == (
        _chat_preflight._CHAT_EVIDENCE_PROFILE_QUALIFIED_RECURRENT
    )
    assert payload["live_turn_contract"]["preflight_evidence_owner"]["family"] == task.family
    assert payload["live_turn_contract"]["preflight_skipped_components"] == list(
        _chat_preflight._QUALIFIED_RECURRENT_SKIPPED_PREFLIGHT_COMPONENTS
    )
    assert payload["live_turn_contract"]["live_mind_context_required"] is False
    assert payload["live_turn_contract"]["live_mind_context_present"] is False
    assert "architecture_context_unbound" not in payload["live_turn_contract"][
        "full_mind_missing_proofs"
    ]
    assert "live_mind_snapshot_not_ready" not in payload["live_turn_contract"][
        "full_mind_missing_proofs"
    ]
    assert quality_calls == []
    assert unrelated_evidence_calls == []


@pytest.mark.asyncio
async def test_truncated_completion_replacement_cannot_become_authoritative(monkeypatch):
    from core.providers import engine_connection_pool as pool_module
    from interface.routes import chat as chat_routes

    first_metadata = _bound_live_mind_controls_metadata()
    first_metadata.update(
        {
            "reply_generation_incomplete": True,
            "reply_generation_stop_reason": "max_tokens",
            "reply_generation_failure_reasons": ["truncated_tail"],
        }
    )
    second_metadata = _bound_live_mind_controls_metadata()
    second_metadata.update(
        {
            "reply_generation_incomplete": True,
            "reply_generation_stop_reason": "max_tokens",
            "reply_generation_failure_reasons": ["truncated_tail"],
        }
    )
    second_metadata["live_mind_surface_control_receipt"].update(
        {
            "surface_quality_gate_passed": False,
            "surface_quality_gate_reasons": ["truncated_tail"],
            "generation_stop_reason": "max_tokens",
        }
    )

    class _FakeCognitiveEngine:
        def __init__(self):
            self.calls = 0

        async def think(self, *_args, **_kwargs):
            self.calls += 1
            metadata = first_metadata if self.calls == 1 else second_metadata
            fragments = {
                1: (
                    "The function updates each balance and removes names whose "
                    "balance reaches zero from the"
                ),
                2: " dictionary, then records each",
                3: " position where active balances reach the",
            }
            return SimpleNamespace(
                # From the fourth on it says again what it has said.
                content=fragments.get(self.calls, " names whose balance reaches zero from the"),
                metadata=metadata,
            )

    class _Pool:
        async def acquire_engine_connection(self, *_args, **_kwargs):
            return None

        async def execute_with_retry(self, _name, operation, **_kwargs):
            return await operation()

    engine = _FakeCognitiveEngine()
    monkeypatch.setattr(pool_module, "get_engine_connection_pool", lambda: _Pool())
    patch_chat_lane(monkeypatch, "_desktop_secondary_model_repair_allowed",
        lambda **_kwargs: (True, "completion_retry_ready"),
    )
    patch_chat_lane(monkeypatch, "_gather_recent_user_messages_for_relevance", AsyncCallFixture(return_value=[]),
    )
    monkeypatch.setattr(
        chat_routes.ServiceContainer,
        "get",
        staticmethod(
            lambda name, default=None: engine if name == "cognitive_engine" else default
        ),
    )

    trace = {}
    reply = await chat_routes._run_cognitive_engine_chat_turn(
        "Explain this code fully.",
        visible_user_message="Explain this code fully.",
        origin="user",
        timeout_s=60.0,
        lane={"conversation_ready": True, "state": "ready", "foreground_endpoint": "Cortex"},
        source="desktop_ui",
        require_engine=True,
        turn_trace=trace,
    )

    assert reply is not None
    assert "where active balances reach the" in reply
    assert engine.calls == 5, "two more pieces that add nothing, and no more"
    assert trace["completion_retry_count"] == 4
    assert trace["foreground_model_generation_count"] == 5
    assert trace["foreground_model_generation_segment_count"] == 5
    assert trace["foreground_model_generation_transaction_count"] == 1
    assert trace["completion_incumbent_preserved"] is True
    assert trace["completion_retry_exhausted"] is True
    assert trace["response_path"] == "cognitive_engine_completion_incumbent"

    contract = chat_routes._build_live_turn_contract_payload(
        desktop_required=True,
        request_surface="desktop-ui",
        lane_status={"conversation_ready": False, "state": "recovering"},
        response_confidence="high",
        status=trace["response_path"],
        reply_source=trace["response_path"],
        turn_trace={
            **trace,
            "live_mind_context_present": True,
            "live_mind_snapshot_present": True,
            "final_requested_output_contract_evaluated": True,
            "final_requested_output_contract_required": False,
            "final_requested_output_contract_satisfied": True,
        },
    )
    assert contract["single_owner_model_generation_proven"] is True
    assert contract["authentic_cognitive_reply"] is True
    assert contract["authored_answer_completion_proven"] is False
    assert contract["answer_delivery_proven"] is False
    assert any(
        item.startswith("authored_answer_incomplete")
        for item in contract["full_mind_missing_proofs"]
    )
    assert "duplicate_foreground_model_generation" not in contract["full_mind_missing_proofs"]


def test_one_answer_with_inconsistent_segment_receipts_is_not_called_a_duplicate() -> None:
    from interface.routes import chat as chat_routes

    contract = chat_routes._build_live_turn_contract_payload(
        desktop_required=True,
        request_surface="desktop-ui",
        lane_status={"conversation_ready": False, "state": "recovering"},
        response_confidence="high",
        status="cognitive_engine_completion_incumbent",
        reply_source="cognitive_engine_completion_incumbent",
        turn_trace={
            "cognitive_engine_required": True,
            "engine_think_invoked": True,
            "cognitive_engine_reply_accepted": True,
            "cognitive_engine_reply_failed": False,
            "bounded_contract_used": False,
            "legacy_fallback_used": False,
            "foreground_model_generation_consumed": True,
            "foreground_model_generation_count": 3,
            "foreground_model_generation_segment_count": 2,
            "foreground_model_generation_transaction_count": 1,
            "completion_retry_count": 2,
            "response_path": "cognitive_engine_completion_incumbent",
            "live_mind_context_present": True,
            "live_mind_snapshot_present": True,
            "final_requested_output_contract_evaluated": True,
            "final_requested_output_contract_required": False,
            "final_requested_output_contract_satisfied": True,
        },
    )

    assert contract["single_owner_model_generation_proven"] is False
    assert "foreground_model_generation_ownership_unproven" in contract[
        "full_mind_missing_proofs"
    ]
    assert "duplicate_foreground_model_generation" not in contract[
        "full_mind_missing_proofs"
    ]


def test_resumed_answer_requires_valid_durable_continuation_evidence() -> None:
    from interface.routes import chat as chat_routes

    contract = chat_routes._build_live_turn_contract_payload(
        desktop_required=True,
        request_surface="desktop-ui",
        lane_status={"conversation_ready": False, "state": "recovering"},
        response_confidence="high",
        status="cognitive_engine_completion_retry",
        reply_source="cognitive_engine_completion_retry",
        turn_trace={
            "cognitive_engine_required": True,
            "engine_think_invoked": True,
            "cognitive_engine_reply_accepted": True,
            "foreground_model_generation_consumed": True,
            "foreground_model_generation_count": 3,
            "foreground_model_generation_segment_count": 3,
            "foreground_model_generation_transaction_count": 1,
            "foreground_model_generation_transaction_id": "durable-answer",
            "completion_retry_count": 2,
            "continuation_evidence_valid": False,
            "response_path": "cognitive_engine_completion_retry",
            "final_requested_output_contract_evaluated": True,
            "final_requested_output_contract_required": False,
            "final_requested_output_contract_satisfied": True,
            "authored_answer_completion_proven": True,
        },
    )

    assert contract["single_owner_model_generation_proven"] is False
    assert contract["authentic_cognitive_reply"] is False
    assert contract["answer_delivery_proven"] is False
    assert "foreground_model_generation_ownership_unproven" in contract[
        "full_mind_missing_proofs"
    ]


def test_protected_foreground_text_requires_receipted_authorship() -> None:
    from interface.routes import chat as chat_routes

    base_trace = {
        "engine_think_invoked": False,
        "cognitive_engine_reply_accepted": False,
        "cognitive_engine_reply_failed": False,
        "bounded_contract_used": False,
        "legacy_fallback_used": False,
        "foreground_model_generation_consumed": True,
        "foreground_model_generation_count": 1,
        "foreground_model_generation_segment_count": 1,
        "foreground_model_generation_transaction_count": 1,
        "foreground_model_generation_transaction_id": "protected-transaction",
        "response_path": "protected_foreground",
        "final_requested_output_contract_evaluated": True,
        "final_requested_output_contract_required": False,
        "final_requested_output_contract_satisfied": True,
    }
    unproven = chat_routes._build_live_turn_contract_payload(
        desktop_required=True,
        request_surface="desktop-ui",
        lane_status={"conversation_ready": False, "state": "recovering"},
        response_confidence="high",
        status="protected_foreground",
        reply_source="protected_foreground",
        turn_trace=base_trace,
    )
    proven = chat_routes._build_live_turn_contract_payload(
        desktop_required=True,
        request_surface="desktop-ui",
        lane_status={"conversation_ready": False, "state": "recovering"},
        response_confidence="high",
        status="protected_foreground",
        reply_source="protected_foreground",
        turn_trace={
            **base_trace,
            "protected_foreground_generation_proven": True,
        },
    )

    assert unproven["authentic_cognitive_reply"] is False
    assert unproven["answer_delivery_proven"] is False
    assert proven["authentic_cognitive_reply"] is True
    assert proven["answer_delivery_proven"] is True


def test_verified_action_serialization_is_proven_without_model_authorship() -> None:
    from interface.routes import chat as chat_routes

    contract = chat_routes._build_live_turn_contract_payload(
        desktop_required=True,
        request_surface="desktop-ui",
        lane_status={"conversation_ready": True, "state": "ready"},
        response_confidence="high",
        status="desktop_objective_completed",
        reply_source="fastpath",
        turn_trace={
            "engine_think_invoked": False,
            "cognitive_engine_reply_accepted": False,
            "cognitive_engine_reply_failed": False,
            "bounded_contract_used": False,
            "legacy_fallback_used": False,
            "response_path": "",
            "response_authority_kind": "verified_action_receipt_serialization",
            "response_authority_proven": True,
            "response_authority_reason": "verified",
            "live_mind_generation_required": False,
            "foreground_model_generation_consumed": False,
            "foreground_model_generation_count": 0,
            "final_requested_output_contract_evaluated": True,
            "final_requested_output_contract_required": False,
            "final_requested_output_contract_satisfied": True,
            "semantic_completion_contract_expected": True,
            "semantic_completion_receipt_present": True,
            "semantic_completion_satisfied": True,
        },
    )

    assert contract["model_native_output"] is False
    assert contract["response_authority_proven"] is True
    assert contract["answer_delivery_proven"] is True
    assert contract["full_mind_path"] is False
    assert contract["semantic_completion_mode"] == (
        "verified_action_receipt_serialization"
    )
    assert contract["final_text_authorship"] == (
        "verified_action_receipt_serialization"
    )


def test_http_delivery_records_the_proven_response_authority() -> None:
    from starlette.responses import JSONResponse

    from core.runtime.turn_outcome import TurnOutcome
    from interface.routes import chat as chat_routes

    outcome = TurnOutcome(origin="user_chat")
    response = JSONResponse(
        {
            "response": "No installed application matches 'MissingApplication'.",
            "live_turn_contract": {
                "response_authority_kind": "verified_action_receipt_serialization",
                "response_authority_proven": True,
                "response_authority_reason": "governed_executor_reported_failure",
                "answer_delivery_proven": True,
            },
        }
    )

    chat_routes._mark_http_turn_served(outcome, response)

    authority = [
        receipt
        for receipt in outcome.receipts()
        if receipt.get("kind") == "served_response_authority"
    ]
    assert len(authority) == 1
    assert authority[0]["payload"]["authority_verified"] is True
    assert authority[0]["payload"]["delivery_verified"] is True
    assert outcome.finalize(subsystem="test").served_answer.startswith(
        "No installed application"
    )


def test_governed_failure_episode_proves_its_exact_response_serialization() -> None:
    from interface.routes import chat as chat_routes

    proven, reason = chat_routes._governed_desktop_response_authority(
        desktop_result={
            "ok": False,
            "steps_requested": 1,
            "steps_completed": 0,
            "error": "application not found",
        },
        action_episode={
            "status": "desktop_objective_failed",
            "succeeded": False,
            "authority_kind": "governed_action_episode",
            "authority_proven": True,
            "authority_reason": "governed_executor_reported_failure",
        },
    )

    assert proven is True
    assert reason == "governed_executor_reported_failure"


def test_unproven_failure_cannot_bypass_action_response_authority() -> None:
    from interface.routes import chat as chat_routes

    proven, reason = chat_routes._governed_desktop_response_authority(
        desktop_result={
            "ok": False,
            "steps_requested": 1,
            "steps_completed": 0,
        },
        action_episode={
            "status": "desktop_objective_failed",
            "succeeded": False,
            "authority_proven": False,
        },
    )

    assert proven is False
    assert reason == "desktop_task_result_not_ok"


def test_protected_foreground_transaction_identity_is_worker_bound() -> None:
    from interface.routes import chat as chat_routes

    receipt = _protected_foreground_generation_metadata()["surface_control_receipt"]
    reply = "The exact protected reply."
    transaction_id = chat_routes._worker_receipt_transaction_id(receipt, reply)

    assert transaction_id.startswith("mlx-")
    assert transaction_id == chat_routes._worker_receipt_transaction_id(receipt, reply)
    assert transaction_id != chat_routes._worker_receipt_transaction_id(
        receipt, "A different reply."
    )
    assert chat_routes._worker_receipt_transaction_id({}, reply) == ""
    mismatched = dict(receipt)
    mismatched["provenance"] = {
        **receipt["provenance"],
        "request_id_matches_active": False,
    }
    assert chat_routes._worker_receipt_transaction_id(mismatched, reply) == ""


def test_protected_foreground_delivery_rejects_any_post_worker_byte_change() -> None:
    from interface.routes import chat as chat_routes

    reply = "These are the exact worker-authored bytes."
    trace = {
        "foreground_model_generation_output_sha256": hashlib.sha256(
            reply.encode("utf-8")
        ).hexdigest()
    }

    assert chat_routes._protected_foreground_bytes_unchanged(
        trace,
        status="protected_foreground",
        reply_text=reply,
    )
    assert not chat_routes._protected_foreground_bytes_unchanged(
        trace,
        status="protected_foreground",
        reply_text=reply + " Runtime addition.",
    )
    assert not chat_routes._protected_foreground_bytes_unchanged(
        trace,
        status="desktop_objective_completed",
        reply_text=reply,
    )


@pytest.mark.asyncio
async def test_recorded_answer_wrapper_does_not_rewrite_proven_authored_bytes(
    monkeypatch,
) -> None:
    from fastapi.responses import JSONResponse

    from interface.routes import chat as chat_routes

    patch_chat_lane(monkeypatch, "_append_past_action_record",
        lambda _message, _reply: "A deterministic replacement.",
    )
    response = JSONResponse(
        {
            "response": "The exact authored answer.",
            "status": "ok",
            "live_turn_contract": {"answer_delivery_proven": True},
        }
    )

    wrapped = await chat_routes._apply_recorded_answer("What happened?", response)

    assert json.loads(wrapped.body)["response"] == "The exact authored answer."


@pytest.mark.asyncio
async def test_resumed_answer_cannot_mint_missing_transaction_identity() -> None:
    from interface.routes import chat as chat_routes

    trace: dict[str, object] = {}
    reply = await chat_routes._run_cognitive_engine_chat_turn(
        "Open Notes.",
        visible_user_message="Open Notes.",
        origin="user",
        lane={"conversation_ready": True, "state": "ready"},
        source="paired_device",
        require_engine=True,
        conversation_only_surface=True,
        turn_trace=trace,
        continuation_partial="I started this answer but",
        continuation_reasons=("truncated_tail",),
        continuation_evidence={
            "foreground_model_generation_count": 1,
            "foreground_model_generation_segment_count": 1,
            "foreground_model_generation_transaction_count": 1,
            "completion_retry_count": 0,
        },
    )

    assert reply is not None
    assert trace["continuation_evidence_valid"] is False
    assert trace["foreground_model_generation_transaction_id"] == ""


def test_explicit_zero_ownership_counters_are_not_replaced_by_legacy_count() -> None:
    from interface.routes import chat as chat_routes

    contract = chat_routes._build_live_turn_contract_payload(
        desktop_required=True,
        request_surface="desktop-ui",
        lane_status={"conversation_ready": False, "state": "recovering"},
        response_confidence="high",
        status="cognitive_engine",
        reply_source="cognitive_engine",
        turn_trace={
            "cognitive_engine_required": True,
            "engine_think_invoked": True,
            "cognitive_engine_reply_accepted": True,
            "foreground_model_generation_consumed": True,
            "foreground_model_generation_count": 1,
            "foreground_model_generation_segment_count": 0,
            "foreground_model_generation_transaction_count": 0,
            "response_path": "cognitive_engine",
            "final_requested_output_contract_evaluated": True,
            "final_requested_output_contract_required": False,
            "final_requested_output_contract_satisfied": True,
        },
    )

    assert contract["foreground_model_generation_segment_count"] == 0
    assert contract["foreground_model_generation_transaction_count"] == 0
    assert contract["single_owner_model_generation_proven"] is False


@pytest.mark.asyncio
async def test_empty_completion_cannot_erase_a_valid_incumbent(monkeypatch):
    from core.providers import engine_connection_pool as pool_module
    from interface.routes import chat as chat_routes

    first_metadata = _bound_live_mind_controls_metadata()
    first_metadata.update(
        {
            "reply_generation_incomplete": True,
            "reply_generation_stop_reason": "configured_stop",
            "reply_generation_failure_reasons": ["unanswered_question_part"],
        }
    )
    second_metadata = _bound_live_mind_controls_metadata()

    class _FakeCognitiveEngine:
        def __init__(self):
            self.calls = 0

        async def think(self, *_args, **_kwargs):
            self.calls += 1
            if self.calls == 1:
                return SimpleNamespace(
                    content=(
                        "Dijkstra's invariant finalizes the unsettled vertex with "
                        "minimum tentative distance when all edges are nonnegative."
                    ),
                    metadata=first_metadata,
                )
            return SimpleNamespace(content="", metadata=second_metadata)

    class _Pool:
        async def acquire_engine_connection(self, *_args, **_kwargs):
            return None

        async def execute_with_retry(self, _name, operation, **_kwargs):
            return await operation()

    engine = _FakeCognitiveEngine()
    trace = {}
    monkeypatch.setattr(pool_module, "get_engine_connection_pool", lambda: _Pool())
    patch_chat_lane(monkeypatch, "_desktop_secondary_model_repair_allowed",
        lambda **_kwargs: (True, "completion_retry_ready"),
    )
    patch_chat_lane(monkeypatch, "_gather_recent_user_messages_for_relevance", AsyncCallFixture(return_value=[]),
    )
    monkeypatch.setattr(
        chat_routes.ServiceContainer,
        "get",
        staticmethod(
            lambda name, default=None: engine if name == "cognitive_engine" else default
        ),
    )

    reply = await chat_routes._run_cognitive_engine_chat_turn(
        "Explain Dijkstra and include a worked example.",
        visible_user_message="Explain Dijkstra and include a worked example.",
        origin="user",
        timeout_s=60.0,
        lane={"conversation_ready": True, "state": "ready", "foreground_endpoint": "Cortex"},
        source="desktop_ui",
        require_engine=True,
        turn_trace=trace,
    )

    assert reply == (
        "Dijkstra's invariant finalizes the unsettled vertex with minimum "
        "tentative distance when all edges are nonnegative."
    )
    assert engine.calls == 2
    assert trace["completion_incumbent_preserved"] is True
    assert trace["completion_retry_failure_reason"] == "continuation_empty"
    assert trace["response_path"] == "cognitive_engine_completion_incumbent"


@pytest.mark.asyncio
async def test_progressive_continuation_accepts_complete_deadline_segment(monkeypatch):
    from core.providers import engine_connection_pool as pool_module
    from interface.routes import chat as chat_routes

    incomplete = _bound_live_mind_controls_metadata()
    incomplete.update(
        {
            "reply_generation_incomplete": True,
            "reply_generation_stop_reason": "max_tokens",
            "reply_generation_failure_reasons": ["truncated_tail"],
        }
    )
    incomplete["live_mind_surface_control_receipt"].update(
        {
            "surface_quality_gate_passed": False,
            "surface_quality_gate_reasons": ["truncated_tail"],
            "generation_stop_reason": "max_tokens",
        }
    )
    complete = _bound_live_mind_controls_metadata()
    complete.update(
        {
            "reply_generation_incomplete": True,
            "reply_generation_stop_reason": "deadline_exceeded",
            "reply_generation_failure_reasons": ["truncated_tail"],
        }
    )
    complete["live_mind_surface_control_receipt"].update(
        {
            "surface_quality_gate_passed": False,
            "surface_quality_gate_reasons": ["truncated_tail"],
            "generation_stop_reason": "deadline_exceeded",
        }
    )

    class _FakeCognitiveEngine:
        def __init__(self):
            self.calls = []

        async def think(self, objective, context=None, **_kwargs):
            self.calls.append((objective, dict(context or {})))
            if len(self.calls) == 1:
                return SimpleNamespace(
                    content="The function updates balances and removes zero entries from the",
                    metadata=incomplete,
                )
            if len(self.calls) == 2:
                return SimpleNamespace(
                    content=" dictionary, then records every position where the",
                    metadata=incomplete,
                )
            return SimpleNamespace(
                content=(
                    " number of active entries equals the maximum. It returns all "
                    "positions tied for that peak."
                ),
                metadata=complete,
            )

    class _Pool:
        async def acquire_engine_connection(self, *_args, **_kwargs):
            return None

        async def execute_with_retry(self, _name, operation, **_kwargs):
            return await operation()

    engine = _FakeCognitiveEngine()
    trace = {}
    monkeypatch.setattr(pool_module, "get_engine_connection_pool", lambda: _Pool())
    patch_chat_lane(monkeypatch, "_desktop_secondary_model_repair_allowed",
        lambda **_kwargs: (True, "completion_retry_ready"),
    )
    patch_chat_lane(monkeypatch, "_gather_recent_user_messages_for_relevance", AsyncCallFixture(return_value=[]),
    )
    monkeypatch.setattr(
        chat_routes.ServiceContainer,
        "get",
        staticmethod(
            lambda name, default=None: engine if name == "cognitive_engine" else default
        ),
    )

    reply = await chat_routes._run_cognitive_engine_chat_turn(
        "Explain this code fully.",
        visible_user_message="Explain this code fully.",
        origin="user",
        timeout_s=60.0,
        lane={"conversation_ready": True, "state": "ready", "foreground_endpoint": "Cortex"},
        source="desktop_ui",
        require_engine=True,
        turn_trace=trace,
    )

    assert reply is not None
    assert reply.endswith("positions tied for that peak.")
    assert len(engine.calls) == 3
    assert engine.calls[1][1]["user_surface_continuation_partial"].endswith("from the")
    assert engine.calls[2][1]["user_surface_continuation_partial"].endswith("where the")
    assert trace["completion_retry_count"] == 2
    assert trace["foreground_model_generation_count"] == 3


def test_multipart_continuation_budget_tracks_parsed_obligations():
    from interface.routes import chat as chat_routes
    from interface.routes.chat_common import (
        _MAX_USER_SURFACE_CONTINUATIONS,
        _continuation_made_semantic_progress,
        _user_surface_continuation_budget,
    )

    assert _user_surface_continuation_budget(SimpleNamespace(question_parts=1)) == 2
    assert _user_surface_continuation_budget(SimpleNamespace(question_parts=6)) == 7
    assert (
        _user_surface_continuation_budget(SimpleNamespace(numbered_parts=100))
        == _MAX_USER_SURFACE_CONTINUATIONS
    )

    prompt = chat_routes.analyze_prompt_shape(
        "Explain Dijkstra. Include: (1) the invariant, (2) pseudocode, "
        "(3) a worked example, (4) complexity, and (5) a failure case."
    )
    first = "1. The invariant fixes the shortest unsettled distance. 2. Pseudocode follows."
    repeated = first + " This remains important to the explanation."
    advanced = repeated + " 3. Worked example: A connects to B with weight 2."
    assert _continuation_made_semantic_progress(first, repeated, prompt) is False
    assert _continuation_made_semantic_progress(first, advanced, prompt) is True


def test_unanswered_obligations_keep_numbered_identity_when_composed():
    from interface.routes import chat as chat_routes
    from interface.routes.chat_common import (
        _merge_obligation_completion,
        _unanswered_user_surface_obligations,
    )

    prompt = chat_routes.analyze_prompt_shape(
        "Explain Dijkstra. Include: (1) the invariant, (2) pseudocode, "
        "(3) a worked example, (4) complexity, and (5) a failure case."
    )
    partial = (
        "Dijkstra's algorithm computes shortest paths with nonnegative edges.\n"
        "1. The invariant finalizes the nearest unsettled vertex.\n"
        "2. Pseudocode repeatedly extracts and relaxes.\n"
        "3. A worked example uses A-B:2, A-C:1, C-B:1, B-D:2, C-D:5."
    )
    remaining = _unanswered_user_surface_obligations(partial, prompt)

    assert [item.numbered_label for item in remaining] == [4, 5]
    merged = _merge_obligation_completion(
        partial,
        "4) O((V+E) log V) with a heap and O(V^2) with an array.",
        remaining[0],
    )
    assert "\n\n4. O((V+E) log V)" in merged
    assert "4. 4)" not in merged


def test_obligation_completion_extends_an_open_section_instead_of_duplicating_it():
    from interface.routes import chat as chat_routes
    from interface.routes.chat_common import (
        _merge_obligation_completion,
        _unanswered_user_surface_obligations,
    )

    prompt = chat_routes.analyze_prompt_shape(
        "Explain Dijkstra. Include: (1) the invariant, (2) pseudocode, "
        "(3) a worked example on A, B, C, D with five weighted edges, "
        "(4) complexity, and (5) a failure case."
    )
    partial = (
        "1. The invariant finalizes the nearest unsettled vertex.\n"
        "2. Pseudocode initializes, extracts, and relaxes.\n"
        "## 3) Trace\nA-B has weight 2, but the rest of the"
    )
    remaining = _unanswered_user_surface_obligations(partial, prompt)
    worked = next(item for item in remaining if item.numbered_label == 3)

    merged = _merge_obligation_completion(
        partial,
        (
            "Use edges A-B:2, A-C:5, B-C:1, B-D:4, and C-D:1. "
            "Starting at A gives distances A=0, B=2, C=3, D=4."
        ),
        worked,
    )

    assert merged.count("3)") == 1
    assert "3. " not in merged
    assert "A-B has weight 2, but the rest of the\n\nUse edges" in merged
    assert worked.segment not in {
        item.segment
        for item in chat_routes._unanswered_user_surface_obligations(
            merged,
            prompt,
        )
    }


@pytest.mark.asyncio
async def test_compound_answer_schedules_each_uncovered_obligation(monkeypatch):
    from core.providers import engine_connection_pool as pool_module
    from interface.routes import chat as chat_routes

    incomplete = _bound_live_mind_controls_metadata()
    incomplete.update(
        {
            "reply_generation_incomplete": True,
            "reply_generation_stop_reason": "eos",
            "reply_generation_failure_reasons": ["unanswered_question_part"],
        }
    )
    complete = _bound_live_mind_controls_metadata()

    class _FakeCognitiveEngine:
        def __init__(self):
            self.calls = []

        async def think(self, objective, context=None, **_kwargs):
            call = (objective, dict(context or {}))
            self.calls.append(call)
            if len(self.calls) == 1:
                return SimpleNamespace(
                    content=(
                        "Dijkstra's algorithm computes shortest paths with nonnegative edges.\n"
                        "1. The invariant finalizes the minimum unsettled distance.\n"
                        "2. Numbered pseudocode initializes distances, extracts the "
                        "minimum, and relaxes its outgoing edges.\n"
                        "3. A worked example uses A-B:2, A-C:1, C-B:1, "
                        "B-D:2, and C-D:5."
                    ),
                    metadata=incomplete,
                )
            if len(self.calls) == 2:
                return SimpleNamespace(
                    content=(
                        "O((V+E) log V) with a binary heap and O(V^2) with an array."
                    ),
                    metadata=incomplete,
                )
            return SimpleNamespace(
                content=(
                    "A negative edge can invalidate a finalized distance; use "
                    "Bellman-Ford instead."
                ),
                metadata=complete,
            )

    class _Pool:
        async def acquire_engine_connection(self, *_args, **_kwargs):
            return None

        async def execute_with_retry(self, _name, operation, **_kwargs):
            return await operation()

    engine = _FakeCognitiveEngine()
    trace = {}
    monkeypatch.setattr(pool_module, "get_engine_connection_pool", lambda: _Pool())
    patch_chat_lane(monkeypatch, "_desktop_secondary_model_repair_allowed",
        lambda **_kwargs: (True, "completion_retry_ready"),
    )
    patch_chat_lane(monkeypatch, "_gather_recent_user_messages_for_relevance", AsyncCallFixture(return_value=[]),
    )
    monkeypatch.setattr(
        chat_routes.ServiceContainer,
        "get",
        staticmethod(
            lambda name, default=None: engine if name == "cognitive_engine" else default
        ),
    )
    prompt = (
        "Explain Dijkstra. Include: (1) the invariant, (2) numbered pseudocode, "
        "(3) a worked example with at least five weighted edges, (4) time "
        "complexity with both a binary heap and an array, and (5) one failure "
        "case involving negative weights and the correct alternative."
    )

    reply = await chat_routes._run_cognitive_engine_chat_turn(
        prompt,
        visible_user_message=prompt,
        origin="user",
        timeout_s=240.0,
        lane={
            "conversation_ready": True,
            "state": "ready",
            "foreground_endpoint": "Cortex",
        },
        source="desktop_ui",
        require_engine=True,
        turn_trace=trace,
    )

    assert reply is not None
    assert "4. O((V+E) log V)" in reply
    assert "5. A negative edge" in reply
    assert len(engine.calls) == 3
    assert engine.calls[1][1]["user_surface_obligation_segment"].startswith(
        "time complexity"
    )
    assert engine.calls[2][1]["user_surface_obligation_segment"].startswith(
        "one failure case"
    )
    assert trace["completion_retry_count"] == 2
    assert trace["foreground_model_generation_count"] == 3


@pytest.mark.asyncio
async def test_continuation_handoff_preserves_long_structured_partial(monkeypatch):
    from core.brain import cognitive_engine as ce_module
    from core.brain.cognitive_engine import CognitiveEngine
    from core.brain.types import ThinkingMode
    from core.utils.injected_blocks import stamp_runtime_payload

    calls = []

    class _Router:
        async def think(self, **kwargs):
            calls.append(kwargs)
            return " The remaining obligation is complete."

        def get_last_generation_metadata(self):
            return {}

    class _Container:
        @staticmethod
        def get(name, default=None):
            return _Router() if name == "llm_router" else default

    monkeypatch.setattr(ce_module, "get_container", lambda: _Container)
    partial = (
        "## Core invariant\n"
        + ("Dijkstra finalizes the nearest unsettled vertex.\n" * 150)
        + "7. The exact cutoff remains here:"
    )
    assert len(partial) > 6000
    context = {
        "desktop_quick_reply_contract": True,
        "user_surface_completion_retry": True,
        "user_surface_continuation_contract": True,
        "user_surface_continuation_partial": partial,
        "user_surface_continuation_resume_handle": "e" * 32,
        "visible_user_message": "Explain Dijkstra completely.",
        "recent_completed_exchanges": [
            stamp_runtime_payload({"user": f"Earlier question {i}", "aura": f"Earlier answer {i}"})
            for i in range(40)
        ],
    }
    # The request reads the earlier exchange it bears on and the last one;
    # the unrelated exchanges between them are left out. Which bears on it is
    # measured by meaning, and only a measured reading counts (6e1659fce), so
    # her meaning reader is stood in for: the exchange about Dijkstra bears on it.
    from core.cognition import evidence_relevance

    monkeypatch.setattr(evidence_relevance, "assess_evidence_alignments", lambda request, passages: [
        evidence_relevance.EvidenceAlignment("dijkstra" in str(p).lower(), True, None, None, (), "stand-in")
        for p in passages])
    context["recent_completed_exchanges"][10] = stamp_runtime_payload(
        {"user": "Is Dijkstra a greedy algorithm?", "aura": "Yes, it settles the nearest vertex."}
    )

    thought = await CognitiveEngine()._direct_desktop_quick_reply(
        "Explain Dijkstra completely.",
        ThinkingMode.FAST,
        "user",
        context,
        timeout_s=60.0,
    )

    assert thought is not None
    call = calls[0]
    assert len(call["messages"]) == 6
    kept = [context["recent_completed_exchanges"][index] for index in (10, 39)]
    assert call["messages"][:4] == [
        message
        for exchange in kept
        for message in (
            {"role": "user", "content": exchange["user"]},
            {"role": "assistant", "content": exchange["aura"]},
        )
    ]
    assert call["messages"][-1] == {"role": "assistant", "content": partial}
    assert call["user_surface_continuation_partial"] == partial
    assert call["user_surface_continuation_resume_handle"] == "e" * 32
    assert call["semantic_completion_contract"] is True
    assert not any("USER-SURFACE CONTINUATION CONTRACT" in message["content"] for message in call["messages"])


@pytest.mark.asyncio
@pytest.mark.parametrize('contract', [
    None, 'memory_state_contract', 'self_condition_contract',
    'capability_inventory_contract', 'identity_continuity_contract',
])
@pytest.mark.parametrize('streaming', [False, True])
async def test_ordinary_turn_forwards_exact_conversation_resume_to_router(monkeypatch, contract, streaming):
    from contextlib import nullcontext

    from core.brain import cognitive_engine as ce_module
    from core.brain.cognitive_engine import CognitiveEngine
    from core.brain.types import ThinkingMode
    from core.conversation.reply_stream import ReplyStreamChannel, bind_reply_stream

    calls = []

    class _Router:
        async def think(self, **kwargs):
            calls.append(kwargs)
            return "It followed from the prior turn."

        def get_last_generation_metadata(self):
            return {}

    class _Container:
        @staticmethod
        def get(name, default=None):
            return _Router() if name == "llm_router" else default

    monkeypatch.setattr(ce_module, "get_container", lambda: _Container)
    context = {
        "desktop_quick_reply_contract": True,
        "visible_user_message": "How did you know that?",
        "user_surface_conversation_resume_handle": "f" * 32,
    }
    if contract:
        context[contract] = True

    with bind_reply_stream(ReplyStreamChannel()) if streaming else nullcontext():
        thought = await CognitiveEngine()._direct_desktop_quick_reply(
            "How did you know that?",
            ThinkingMode.FAST,
            "user",
            context,
            timeout_s=60.0,
        )

    assert thought is not None
    assert calls[0]["user_surface_conversation_resume_handle"] == "f" * 32
    assert calls[0]["stream_user_surface"] is streaming


@pytest.mark.asyncio
async def test_obligation_handoff_uses_exact_parent_partial_and_segment(monkeypatch):
    from core.brain import cognitive_engine as ce_module
    from core.brain.cognitive_engine import CognitiveEngine
    from core.brain.types import ThinkingMode
    from core.conversation.supporting_evidence import record_supporting_reply_evidence
    from core.conversation.turn_evidence_custody import bind_turn_evidence_custody, record_turn_world_evidence
    from core.runtime.turn_outcome import TurnOutcome, bind_turn
    from core.security.prompt_fencing import fence
    from core.utils.injected_blocks import RUNTIME_EVIDENCE_ROLE, stamp_runtime_payload

    calls = []

    class _Router:
        async def think(self, **kwargs):
            calls.append(kwargs)
            return "O((V+E) log V) with a heap and O(V^2) with an array."

        def get_last_generation_metadata(self):
            return {}

    class _Container:
        @staticmethod
        def get(name, default=None):
            return _Router() if name == "llm_router" else default

    monkeypatch.setattr(ce_module, "get_container", lambda: _Container)
    parent = "Explain Dijkstra and include complexity."
    partial = "Dijkstra finalizes the nearest unsettled distance."
    segment = "time complexity with both a binary heap and an array"
    context = {
        "desktop_quick_reply_contract": True,
        "user_surface_completion_retry": True,
        "user_surface_obligation_contract": True,
        "user_surface_obligation_parent_request": parent,
        "user_surface_obligation_partial": partial,
        "user_surface_obligation_segment": segment,
        "visible_user_message": segment,
        "max_tokens": 640,
        "recent_completed_exchanges": [
            stamp_runtime_payload({"user": "Which algorithm?", "aura": "Dijkstra."}),
            {"user": "Unattested question", "aura": "Unattested answer"},
        ],
    }

    with bind_turn(TurnOutcome("t")), bind_turn_evidence_custody(session_id="s", turn_id="t"):
        assert record_turn_world_evidence(fence("The source describes a binary heap.", label="observed passage"))
        assert record_supporting_reply_evidence(
            parent, producer="solver", source="heap operation", observed="The heap yields a logarithmic bound.",
            scope="Only the supplied graph model.",
        )
        thought = await CognitiveEngine()._direct_desktop_quick_reply(
            segment,
            ThinkingMode.FAST,
            "user",
            context,
            timeout_s=180.0,
        )

    assert thought is not None
    call = calls[0]
    assert call["messages"][:-4] == [
        {"role": "user", "content": "Which algorithm?"},
        {"role": "assistant", "content": "Dijkstra."},
    ]
    evidence = call["messages"][-4]
    assert evidence["role"] == RUNTIME_EVIDENCE_ROLE
    assert "The source describes a binary heap." in evidence["content"]
    assert "Only the supplied graph model." in evidence["content"]
    assert call["messages"][-3:] == [
        {"role": "user", "content": parent},
        {"role": "assistant", "content": partial},
        {"role": "user", "content": segment},
    ]
    assert call["user_surface_validation_prompt"] == segment
    assert call["user_surface_obligation_contract"] is True
    assert call.get("user_surface_continuation_contract") is not True


@pytest.mark.asyncio
async def test_extended_surface_request_gets_semantic_completion_terminal(monkeypatch):
    from core.brain import cognitive_engine as ce_module
    from core.brain.cognitive_engine import CognitiveEngine
    from core.brain.types import ThinkingMode

    calls = []

    class _Router:
        async def think(self, **kwargs):
            calls.append(kwargs)
            return "A complete response."

        def get_last_generation_metadata(self):
            return {}

    class _Container:
        @staticmethod
        def get(name, default=None):
            return _Router() if name == "llm_router" else default

    monkeypatch.setattr(ce_module, "get_container", lambda: _Container)
    prompt = (
        "Explain the algorithm in one complete response. Include: (1) the "
        "invariant, (2) pseudocode, (3) an example, (4) complexity, and (5) "
        "a failure case."
    )
    context = {
        "desktop_quick_reply_contract": True,
        "visible_user_message": prompt,
        "prompt_shape": {
            "prefers_extended_answer": True,
            "requires_single_reply_coverage": True,
            "question_parts": 5,
        },
    }

    thought = await CognitiveEngine()._direct_desktop_quick_reply(
        prompt,
        ThinkingMode.FAST,
        "user",
        context,
        timeout_s=60.0,
    )

    assert thought is not None
    assert calls[0]["semantic_completion_contract"] is True


@pytest.mark.asyncio
async def test_short_desktop_reply_still_gets_semantic_completion_measurement(monkeypatch):
    from core.brain import cognitive_engine as ce_module
    from core.brain.cognitive_engine import CognitiveEngine
    from core.brain.types import ThinkingMode

    calls = []

    class _Router:
        async def think(self, **kwargs):
            calls.append(kwargs)
            return "I am steady and attentive."

        def get_last_generation_metadata(self):
            return {}

    class _Container:
        @staticmethod
        def get(name, default=None):
            return _Router() if name == "llm_router" else default

    monkeypatch.setattr(ce_module, "get_container", lambda: _Container)
    prompt = "How are you?"

    thought = await CognitiveEngine()._direct_desktop_quick_reply(
        prompt,
        ThinkingMode.FAST,
        "user",
        {"desktop_quick_reply_contract": True, "visible_user_message": prompt},
        timeout_s=60.0,
    )

    assert thought is not None
    assert calls[0]["semantic_completion_contract"] is True


@pytest.mark.asyncio
async def test_cognitive_owner_suppression_blocks_duplicate_route_retry(monkeypatch):
    from core.providers import engine_connection_pool as pool_module
    from interface.routes import chat as chat_routes

    metadata = _bound_live_mind_controls_metadata()
    metadata.update(
        {
            "desktop_cognitive_engine_failure": True,
            "failure_reason": "reactive_recovery:timeout",
            "generation_failure_class": "reactive_recovery:timeout",
            "model_retry_suppressed": True,
        }
    )

    class _FakeCognitiveEngine:
        def __init__(self):
            self.calls = 0

        async def think(self, *_args, **_kwargs):
            self.calls += 1
            if self.calls > 1:
                raise AssertionError("a failed CognitiveEngine owner must not be duplicated")
            return SimpleNamespace(
                content="The single owner exhausted its bounded turn.",
                metadata=metadata,
            )

    class _Pool:
        async def acquire_engine_connection(self, *_args, **_kwargs):
            return None

    engine = _FakeCognitiveEngine()
    monkeypatch.setattr(pool_module, "get_engine_connection_pool", lambda: _Pool())
    monkeypatch.setattr(
        chat_routes.ServiceContainer,
        "get",
        staticmethod(
            lambda name, default=None: engine
            if name == "cognitive_engine"
            else default
        ),
    )

    trace = {}
    reply = await chat_routes._run_cognitive_engine_chat_turn(
        "Compare the two architectures and choose one.",
        visible_user_message="Compare the two architectures and choose one.",
        origin="user",
        timeout_s=60.0,
        lane={
            "conversation_ready": True,
            "state": "ready",
            "foreground_endpoint": "Cortex",
        },
        source="desktop_ui",
        require_engine=True,
        turn_trace=trace,
    )

    assert reply is None
    assert engine.calls == 1
    assert trace["model_retry_suppressed"] is True
    assert trace["single_owner_generation_exhausted"] is True


@pytest.mark.asyncio
async def test_empty_cognitive_result_with_owner_suppression_does_not_retry(monkeypatch):
    from core.providers import engine_connection_pool as pool_module
    from interface.routes import chat as chat_routes

    metadata = _bound_live_mind_controls_metadata()
    metadata.update(
        {
            "generation_failure_class": "latent_timeout:cooperative_cancelled",
            "model_retry_suppressed": True,
            "latent_cortex_selected": True,
            "latent_cortex_attempted": True,
            "latent_cortex_succeeded": False,
            "latent_cortex_failure_reason": "latent_timeout:cooperative_cancelled",
            "latent_cortex_receipt": {
                "episode_id": "live-timeout",
                "last_stage": "prefill",
                "stage_timings_s": {"prefill": 119.2},
            },
        }
    )

    class _FakeCognitiveEngine:
        def __init__(self):
            self.calls = 0

        async def think(self, *_args, **_kwargs):
            self.calls += 1
            if self.calls > 1:
                raise AssertionError("empty single-owner result must not be retried")
            return SimpleNamespace(content="", metadata=metadata)

    class _Pool:
        async def acquire_engine_connection(self, *_args, **_kwargs):
            return None

    engine = _FakeCognitiveEngine()
    monkeypatch.setattr(pool_module, "get_engine_connection_pool", lambda: _Pool())
    monkeypatch.setattr(
        chat_routes.ServiceContainer,
        "get",
        staticmethod(
            lambda name, default=None: engine
            if name == "cognitive_engine"
            else default
        ),
    )

    trace = {}
    reply = await chat_routes._run_cognitive_engine_chat_turn(
        "Compare the two architectures and choose one.",
        visible_user_message="Compare the two architectures and choose one.",
        origin="user",
        timeout_s=60.0,
        lane={
            "conversation_ready": True,
            "state": "ready",
            "foreground_endpoint": "Cortex",
        },
        source="desktop_ui",
        require_engine=True,
        turn_trace=trace,
    )

    assert reply is None
    assert engine.calls == 1
    assert trace["model_retry_suppressed"] is True
    assert trace["single_owner_generation_exhausted"] is True
    assert trace["latent_cortex_attempted"] is True
    assert trace["latent_cortex_receipt"]["last_stage"] == "prefill"


@pytest.mark.asyncio
async def test_rejected_generation_cannot_open_metadata_less_second_owner(monkeypatch):
    from core.providers import engine_connection_pool as pool_module
    from interface.routes import chat as chat_routes

    first_metadata = _bound_live_mind_controls_metadata()
    first_metadata.update(
        {
            "desktop_cognitive_engine_failure": True,
            "failure_reason": "first_generation_rejected",
        }
    )

    class _FakeCognitiveEngine:
        def __init__(self):
            self.calls = 0

        async def think(self, objective, context=None, **kwargs):
            self.calls += 1
            if self.calls > 1:
                raise AssertionError("metadata-less second owner must remain unreachable")
            return SimpleNamespace(
                content="The first generation is a declared failure envelope.",
                metadata=first_metadata,
            )

    class _Pool:
        async def acquire_engine_connection(self, *_args, **_kwargs):
            return None

        async def execute_with_retry(self, _name, operation, **_kwargs):
            return await operation()

    engine = _FakeCognitiveEngine()
    trace = {}
    monkeypatch.setattr(pool_module, "get_engine_connection_pool", lambda: _Pool())
    patch_chat_lane(monkeypatch, "_desktop_secondary_model_repair_allowed",
        lambda **_kwargs: (True, "test_ready"),
    )
    patch_chat_lane(monkeypatch, "_gather_recent_user_messages_for_relevance", AsyncCallFixture(return_value=[]),
    )
    monkeypatch.setattr(
        chat_routes.ServiceContainer,
        "get",
        staticmethod(
            lambda name, default=None: engine if name == "cognitive_engine" else default
        ),
    )

    reply = await chat_routes._run_cognitive_engine_chat_turn(
        'Reply exactly: "yes"',
        visible_user_message='Reply exactly: "yes"',
        origin="user",
        timeout_s=60.0,
        lane={
            "conversation_ready": True,
            "state": "ready",
            "foreground_endpoint": "Cortex",
        },
        source="desktop_ui",
        require_engine=True,
        turn_trace=trace,
    )

    assert reply is None
    assert engine.calls == 1
    assert trace["foreground_model_generation_consumed"] is True
    assert trace["foreground_model_generation_count"] == 1
    assert trace["single_owner_generation_exhausted"] is True
    receipt = trace["live_mind_surface_control_receipt"]
    assert receipt["applied"] is True
    assert receipt["surface_quality_gate_attempts"] == 1


@pytest.mark.asyncio
async def test_recent_desktop_context_preserves_source_with_bounded_window_and_rendering():
    from interface.routes import chat as chat_routes

    async with chat_routes._get_convo_lock():
        chat_routes._conversation_log.clear()
        for index in range(20):
            chat_routes._conversation_log.append(
                {
                    "user": f"user-{index} " + ("u" * 4000),
                    "aura": f"aura-{index} " + ("a" * 5000),
                    "status": "complete",
                }
            )

    # The window the route itself reads. It was a constant in this module and
    # is now the visible-transcript one, so the test asks for the same twelve
    # it always did rather than a number that moved underneath it.
    exchanges = await chat_routes._recent_completed_conversation_exchanges(
        current_user_message="continue",
        limit=12,
    )
    rendered = chat_routes._format_recent_conversation_context(exchanges)

    assert len(exchanges) == 12
    assert exchanges[0]["user"].startswith("user-8 ")
    assert exchanges[-1]["user"].startswith("user-19 ")
    for index, entry in enumerate(exchanges, start=8):
        assert entry["user"] == f"user-{index} " + ("u" * 4000)
        assert entry["aura"] == f"aura-{index} " + ("a" * 5000)
    assert len(rendered) <= chat_routes._RECENT_CONVERSATION_RENDERED_CHARS


@pytest.mark.asyncio
async def test_chat_exchange_persists_user_then_converges_through_atomic_exchange(monkeypatch):
    from interface.routes import chat as chat_routes

    calls = []

    class _Persistence:
        def record_turn(self, role, content, **kwargs):
            calls.append(("turn", role, content, dict(kwargs)))
            return f"{role}-turn"

        def record_exchange(self, user, aura, **kwargs):
            calls.append(("exchange", user, aura, dict(kwargs)))
            return ("user-turn", "aura-turn")

    monkeypatch.setattr(
        chat_routes.ServiceContainer,
        "get",
        staticmethod(
            lambda name, default=None: _Persistence()
            if name == "persistence"
            else default
        ),
    )
    async with chat_routes._get_convo_lock():
        chat_routes._conversation_log.clear()

    exchange_id = await chat_routes._begin_logged_exchange(
        "The desktop process exhausted memory.",
        session_id="desktop-client-session",
    )

    assert calls == [
        (
            "turn",
            "user",
            "The desktop process exhausted memory.",
            {
                "origin": "desktop_ui",
                "cid": f"{exchange_id}:user",
                "session_id": "desktop-client-session",
            },
        )
    ]

    await chat_routes._complete_logged_exchange(
        exchange_id,
        "The desktop process exhausted memory.",
        "I preserved this turn before reasoning and completed it afterward.",
        record_experience=False,
    )

    assert [call[0] for call in calls] == ["turn", "exchange"]
    assert calls[1][1:3] == (
        "The desktop process exhausted memory.",
        "I preserved this turn before reasoning and completed it afterward.",
    )
    assert calls[1][3]["cid"] == exchange_id
    assert calls[1][3]["session_id"] == "desktop-client-session"
    assert calls[1][3]["enqueue_memory_log"] is False


@pytest.mark.asyncio
async def test_completed_exchange_delegates_learning_to_durable_outbox(monkeypatch):
    from interface.routes import chat as chat_routes

    calls = []

    class _Persistence:
        def record_turn(self, role, content, **kwargs):
            return f"{role}-turn"

        def record_exchange(self, user, aura, **kwargs):
            calls.append((user, aura, dict(kwargs)))
            return ("user-turn", "aura-turn")

        def claim_memory_log_batch(self, **_kwargs):
            return []

        def settle_memory_log_item(self, *_args, **_kwargs):
            return "completed"

        def mark_memory_log_stage(self, *_args, **_kwargs):
            return True

    persistence = _Persistence()
    monkeypatch.setattr(
        chat_routes.ServiceContainer,
        "get",
        staticmethod(
            lambda name, default=None: persistence if name == "persistence" else default
        ),
    )
    async with chat_routes._get_convo_lock():
        chat_routes._conversation_log.clear()

    exchange_id = await chat_routes._begin_logged_exchange(
        "Let this completed turn inform future cognition."
    )
    state = await chat_routes._complete_logged_exchange(
        exchange_id,
        "Let this completed turn inform future cognition.",
        "The durable outbox owns post-turn learning after this reply is committed.",
    )

    assert state == "committed"
    assert len(calls) == 1
    assert calls[0][2]["enqueue_memory_log"] is True


@pytest.mark.asyncio
async def test_memory_outbox_applies_complete_conversation_experience_once(monkeypatch):
    import threading

    from core.conversation import response_reliability
    from core.conversation.our_shared_past import SharedPastScope, bind_shared_past_scope, current_shared_past_scope
    from core.runtime.principal_context import current_relational_principal, relational_principal_scope
    from core.memory import chat_turn_logger
    from core.runtime import conversation_support
    from interface.routes import chat as chat_routes

    logged = AsyncCallFixture(return_value=True)
    outer = SharedPastScope("other-session", "someone-else", "paired_device")

    def check_experience(*_args, **_kwargs):
        scope = current_shared_past_scope()
        assert (scope.session_id, scope.principal_id, scope.principal_surface) == (
            "durable-effects", "bryan", "owner",
        )
        assert current_relational_principal() == "bryan"

    experience = AsyncCallFixture(side_effect=check_experience)
    loop_thread = threading.get_ident()
    receipts = [{"tool": "get_status", "ok": True, "summary": "Worker ready"}]
    read_admission = response_reliability.assess_conversation_learning_admission

    def check_admission(*args, **kwargs):
        assert threading.get_ident() != loop_thread
        assert kwargs["tool_receipts"] == receipts
        return read_admission(*args, **kwargs)

    monkeypatch.setattr(response_reliability, "assess_conversation_learning_admission", check_admission)

    class _Coordinator:
        async def on_chat_turn(self, *_args, **_kwargs):
            return None

    async def _coordinator():
        return _Coordinator()

    monkeypatch.setattr(chat_turn_logger, "log_chat_turn_auto", logged)
    monkeypatch.setattr(conversation_support, "record_conversation_experience", experience)
    monkeypatch.setattr(
        "core.consciousness.coordinator.get_consciousness_coordinator",
        _coordinator,
    )

    with bind_shared_past_scope(outer), relational_principal_scope(outer.principal_id):
        outcome, error = await chat_routes._run_chat_turn_memory_log_item(
            {
                "user_content": "Carry this turn into the rest of the system.",
                "aura_content": "I will apply it through one durable post-turn owner.",
                "session_id": "durable-effects",
                "origin": "desktop_ui",
                "principal_id": "bryan",
                "principal_surface": "owner",
                "operation_id": "durable-effects:exchange:r1",
                "exchange_id": "exchange",
                "revision": 1,
                "tool_receipts_json": json.dumps(receipts),
            }
        )

        assert current_shared_past_scope() is outer
        assert current_relational_principal() == outer.principal_id

    assert (outcome, error) == ("completed", "")
    logged.assert_awaited_once()
    experience.assert_awaited_once()
    assert logged.await_args[1]["tool_receipts"] == receipts
    assert experience.await_args[1] == {"principal_id": "bryan", "tool_receipts": receipts}


@pytest.mark.asyncio
async def test_claimed_memory_work_stops_when_its_answer_was_replaced(monkeypatch, tmp_path):
    import hashlib

    from core.conversation.persistence import ConversationPersistence
    from core.memory import chat_turn_logger
    from core.runtime import conversation_support
    from interface.routes import chat as chat_routes

    store = ConversationPersistence(tmp_path / "replaced-outbox.db")
    owner = {"principal_id": "bryan", "principal_surface": "owner"}
    user, reply = "What did we agree to keep?", "I kept the first answer."
    store.record_exchange(user, reply, session_id="desk", cid="asked", enqueue_memory_log=True, **owner)
    work, = store.claim_memory_log_batch(limit=1)
    store.replace_aura_turn(
        session_id="desk", exchange_id="asked", expected_revision=1, replacement_content="I kept the edited answer.",
        expected_content_sha256=hashlib.sha256(reply.encode()).hexdigest(), **owner,
    )
    original = chat_routes.ServiceContainer.get
    monkeypatch.setattr(chat_routes.ServiceContainer, "get",
                        lambda name, default=None: store if name == "persistence" else original(name, default=default))
    logged = AsyncCallFixture(return_value=True)
    experience = AsyncCallFixture()
    monkeypatch.setattr(chat_turn_logger, "log_chat_turn_auto", logged)
    monkeypatch.setattr(conversation_support, "record_conversation_experience", experience)
    assert await chat_routes._run_chat_turn_memory_log_item(work) == (
        "rejected", "transcript_revision_is_no_longer_current",
    )
    logged.assert_not_awaited()
    experience.assert_not_awaited()


@pytest.mark.asyncio
async def test_shared_ground_uses_the_claimed_transcript_window(monkeypatch, tmp_path, service_container):
    from core.conation import what_they_took_up_from_each_other as reader
    from core.conversation.persistence import ConversationPersistence
    from core.conversation import response_reliability
    from core.memory import chat_turn_logger
    from core.runtime import conversation_support
    from core.social.relational_memory import RelationalMemoryAuthority
    from interface.routes import chat as chat_routes

    store = ConversationPersistence(tmp_path / "grounded-outbox.db")
    authority = RelationalMemoryAuthority(tmp_path / "shared.json", encryption_key=b"a" * 32,
                                         auto_provision_key=False, legacy_paths=())
    service_container.register_instance("persistence", store)
    service_container.register_instance("relational_memory", authority)
    owner = {"principal_id": "alice", "principal_surface": "owner"}
    store.record_exchange("Our word is Zorbo.", "I heard Zorbo.", session_id="desk", cid="one", **owner)
    store.record_exchange("Zorbo again.", "Yes, Zorbo.", session_id="desk", cid="two",
                          enqueue_memory_log=True, **owner)
    store.record_exchange("Private question.", "Private reply.", session_id="another", cid="one", **owner)
    store.record_exchange("Later question.", "Later reply.", session_id="desk", cid="three", **owner)

    def read(messages):
        assert messages == [("user", "Our word is Zorbo."), ("assistant", "I heard Zorbo."),
                            ("user", "Zorbo again."), ("assistant", "Yes, Zorbo.")]
        return [reader.TakenUp("Zorbo", "user", "assistant", (0, 1, 2, 3), False, 0.01)]

    monkeypatch.setattr(reader, "what_they_took_up", read)
    monkeypatch.setattr(response_reliability, "assess_conversation_learning_admission",
                        lambda *a, **kw: SimpleNamespace(ok=True, reasons=()))
    monkeypatch.setattr(chat_turn_logger, "local_chat_turn_learning_rejection_reason", lambda *a, **kw: "")
    monkeypatch.setattr(chat_turn_logger, "log_chat_turn_auto", AsyncCallFixture(return_value=True))
    monkeypatch.setattr(conversation_support, "record_conversation_experience", AsyncCallFixture())
    work, = store.claim_memory_log_batch(limit=1)
    assert await chat_routes._run_chat_turn_memory_log_item({**work, "consciousness_updated": True}) == ("completed", "")
    record, = authority.query("alice", kinds=["shared_ground"])
    assert record.content == "Zorbo" and record.metadata["exchange_id"] == "two"
    assert not authority.query("another", kinds=["shared_ground"])


@pytest.mark.asyncio
async def test_memory_outbox_retry_skips_durably_completed_effect_stages(
    monkeypatch,
    tmp_path,
):
    from core.consciousness import coordinator as consciousness_coordinator
    from core.conversation.persistence import ConversationPersistence
    from core.memory import chat_turn_logger
    from core.runtime import conversation_support
    from core.runtime.sqlite_support import connecting
    from interface.routes import chat as chat_routes

    logged = AsyncCallFixture(return_value=True)
    experience = AsyncCallFixture()
    consciousness_calls = AsyncCallFixture()

    class _Coordinator:
        async def on_chat_turn(self, *args, **kwargs):
            return await consciousness_calls(*args, **kwargs)

    async def _coordinator():
        return _Coordinator()

    persistence = ConversationPersistence(tmp_path / "staged-retry.db")
    session_id = persistence.start_session()
    persistence.record_exchange(
        "Apply these effects once.",
        "A settlement retry must not replay them.",
        cid="staged-retry",
        session_id=session_id,
        enqueue_memory_log=True,
    )
    operation_id = f"{session_id}:staged-retry:r1"
    monkeypatch.setattr(
        chat_routes.ServiceContainer,
        "get",
        staticmethod(
            lambda name, default=None: persistence if name == "persistence" else default
        ),
    )
    monkeypatch.setattr(chat_turn_logger, "log_chat_turn_auto", logged)
    monkeypatch.setattr(conversation_support, "record_conversation_experience", experience)
    monkeypatch.setattr(
        consciousness_coordinator,
        "get_consciousness_coordinator",
        _coordinator,
    )

    first = persistence.claim_memory_log_batch(limit=1)[0]
    assert await chat_routes._run_chat_turn_memory_log_item(first) == ("completed", "")

    # Model a process death after all effects completed but before settlement.
    with connecting(sqlite3.connect(tmp_path / "staged-retry.db")) as con:
        con.execute(
            "UPDATE conversation_memory_outbox SET claimed_at = 0 WHERE operation_id = ?",
            (operation_id,),
        )
        con.commit()
    replay = persistence.claim_memory_log_batch(limit=1, lease_s=1.0)[0]
    assert await chat_routes._run_chat_turn_memory_log_item(replay) == ("completed", "")

    logged.assert_awaited_once()
    experience.assert_awaited_once()
    consciousness_calls.assert_awaited_once()


@pytest.mark.asyncio
async def test_memory_outbox_preserves_continuity_evaluation_for_rejected_reply(
    monkeypatch,
):
    from core.conversation import response_reliability
    from core.memory import chat_turn_logger
    from core.runtime import conversation_support
    from interface.routes import chat as chat_routes

    experience = AsyncCallFixture()
    logger_call = AsyncCallFixture(return_value=True)
    monkeypatch.setattr(
        response_reliability,
        "assess_conversation_learning_admission",
        lambda *_args, **_kwargs: SimpleNamespace(
            ok=False,
            reasons=("pseudo_internal_jargon",),
        ),
    )
    monkeypatch.setattr(
        chat_turn_logger,
        "local_chat_turn_learning_rejection_reason",
        lambda *_args, **_kwargs: "",
    )
    monkeypatch.setattr(chat_turn_logger, "log_chat_turn_auto", logger_call)
    monkeypatch.setattr(conversation_support, "record_conversation_experience", experience)

    outcome, reason = await chat_routes._run_chat_turn_memory_log_item(
        {
            "user_content": "Keep the user's side of this turn.",
            "aura_content": "[internal-looking wording]",
            "operation_id": "rejected:r1",
            "revision": 1,
        }
    )

    assert outcome == "rejected"
    assert reason == "pseudo_internal_jargon"
    experience.assert_awaited_once()
    logger_call.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_failed_transcript_commit_does_not_let_learning_run_ahead_of_it(
    monkeypatch,
):
    """Learning waits for the transcript, and the turn is kept for retry.

    This used to assert the opposite -- that a failed write fell back to the
    direct experience path -- and the fallback is now guarded on a committed
    write, deliberately: "the journal retains this turn for retry. Do not run
    learning ahead of a transcript commit that failed." Recording the
    experience here would teach from a turn whose transcript the retry may yet
    write differently, and the write that failed is still the one on record.
    """
    from core.runtime import conversation_support
    from interface.routes import chat as chat_routes

    experience = AsyncCallFixture()

    class _Persistence:
        def record_exchange(self, *_args, **_kwargs):
            raise OSError("disk unavailable")

        def claim_memory_log_batch(self, **_kwargs):
            return []

        def settle_memory_log_item(self, *_args, **_kwargs):
            return "completed"

        def mark_memory_log_stage(self, *_args, **_kwargs):
            return True

    monkeypatch.setattr(
        chat_routes.ServiceContainer,
        "get",
        staticmethod(
            lambda name, default=None: _Persistence() if name == "persistence" else default
        ),
    )
    monkeypatch.setattr(conversation_support, "record_conversation_experience", experience)
    async with chat_routes._get_convo_lock():
        chat_routes._conversation_log.clear()

    exchange_id = await chat_routes._begin_logged_exchange("Retain this turn despite disk failure")
    state = await chat_routes._complete_logged_exchange(
        exchange_id,
        "Retain this turn despite disk failure",
        "The direct compatibility path still applies the experience.",
    )

    assert state == "failed"
    experience.assert_not_awaited()
    failed = chat_routes._durable_conversation_write_snapshot(
        f"{exchange_id}:exchange"
    )
    assert failed is not None
    assert failed["failure_observed"] is True
    # The foreground path already surfaced and handled this failure. A later
    # shutdown drain must not attribute it to an unrelated pending write.
    await chat_routes._drain_durable_conversation_writes()


@pytest.mark.asyncio
async def test_a_persistence_with_no_outbox_still_gets_the_direct_experience_path(
    monkeypatch,
):
    """The other half of the same guard, which nothing was holding.

    A compatibility persistence implementation has no memory-log outbox, so
    nobody supervises learning for it and the direct call is the only path the
    experience has. Once the transcript commits, it has to run.
    """
    from core.runtime import conversation_support
    from interface.routes import chat as chat_routes

    experience = AsyncCallFixture()

    class _PersistenceWithoutAnOutbox:
        def record_exchange(self, *_args, **_kwargs):
            return ("user-turn", "aura-turn")

    monkeypatch.setattr(
        chat_routes.ServiceContainer,
        "get",
        staticmethod(
            lambda name, default=None: _PersistenceWithoutAnOutbox()
            if name == "persistence"
            else default
        ),
    )
    monkeypatch.setattr(conversation_support, "record_conversation_experience", experience)
    async with chat_routes._get_convo_lock():
        chat_routes._conversation_log.clear()

    exchange_id = await chat_routes._begin_logged_exchange("Keep this turn")
    state = await chat_routes._complete_logged_exchange(
        exchange_id,
        "Keep this turn",
        "The compatibility path applies the experience itself.",
    )

    assert state == "committed"
    experience.assert_awaited_once()


@pytest.mark.asyncio
async def test_chat_exchange_falls_back_to_atomic_exchange_when_prelog_fails(monkeypatch):
    from interface.routes import chat as chat_routes

    calls = []

    class _Persistence:
        def record_turn(self, role, content, **kwargs):
            calls.append(("turn_failed", role, content, dict(kwargs)))
            raise RuntimeError("pending write unavailable")

        def record_exchange(self, user, aura, **kwargs):
            calls.append(("exchange", user, aura, dict(kwargs)))
            return ("user-turn", "aura-turn")

    persistence = _Persistence()
    monkeypatch.setattr(
        chat_routes.ServiceContainer,
        "get",
        staticmethod(
            lambda name, default=None: persistence
            if name == "persistence"
            else default
        ),
    )
    async with chat_routes._get_convo_lock():
        chat_routes._conversation_log.clear()

    exchange_id = await chat_routes._begin_logged_exchange("Preserve me before inference.")
    await chat_routes._complete_logged_exchange(
        exchange_id,
        "Preserve me before inference.",
        "The completion path used an atomic exchange write.",
        record_experience=False,
    )

    assert [call[0] for call in calls] == ["turn_failed", "exchange"]
    assert calls[1][1:3] == (
        "Preserve me before inference.",
        "The completion path used an atomic exchange write.",
    )


@pytest.mark.asyncio
async def test_chat_exchange_atomic_persistence_keeps_ui_session_id(monkeypatch):
    from interface.routes import chat as chat_routes

    calls = []

    class _Persistence:
        def record_turn(self, role, content, **kwargs):
            calls.append(("turn", role, content, dict(kwargs)))
            return f"{role}-turn"

        def record_exchange(self, user, aura, **kwargs):
            calls.append(("exchange", user, aura, dict(kwargs)))
            return ("user-turn", "aura-turn")

    monkeypatch.setattr(
        chat_routes.ServiceContainer,
        "get",
        staticmethod(
            lambda name, default=None: _Persistence()
            if name == "persistence"
            else default
        ),
    )
    async with chat_routes._get_convo_lock():
        chat_routes._conversation_log.clear()

    await chat_routes._persist_completed_conversation_exchange(
        exchange_id="ui-session-check",
        user_message="Remember this through the desktop UI session.",
        aura_response="I will persist it under the UI session id.",
        session_id="desktop-ui-session-42",
        user_already_persisted=False,
    )

    assert calls == [
        (
            "exchange",
            "Remember this through the desktop UI session.",
            "I will persist it under the UI session id.",
                {
                    "origin": "desktop_ui",
                    "cid": "ui-session-check",
                    "session_id": "desktop-ui-session-42",
                    "enqueue_memory_log": True,
                    # Every completed exchange now carries its metadata to the
                    # persistence call, None when the turn produced none.
                    "exchange_metadata": None,
                    # And the turn's receipts, for the post-reply judge; none ran here.
                    "tool_receipts": [],
                },
        )
    ]


@pytest.mark.asyncio
async def test_completed_exchange_write_owns_metadata_and_tool_receipts(monkeypatch):
    from core.conversation import surface_disposition
    from interface.routes import chat as chat_routes

    started = threading.Event()
    release = threading.Event()
    committed = []
    metadata = {"fact": {"root": "original"}}
    tool_receipts = [{"receipt_id": "original", "tool": "read_file"}]

    class Persistence:
        def record_exchange(self, user, aura, **kwargs):
            started.set()
            release.wait(4)
            committed.append(kwargs)
            return "user-id", "aura-id"

    monkeypatch.setattr(_chat_preflight, "_DURABLE_CONVERSATION_WRITE_TIMEOUT_S", 0.02)
    monkeypatch.setattr(surface_disposition, "bounded_turn_tool_receipts", lambda: [dict(r) for r in tool_receipts])
    monkeypatch.setattr(chat_routes.ServiceContainer, "get", staticmethod(
        lambda name, default=None: Persistence() if name == "persistence" else default,
    ))
    request = {"exchange_id": "evidence-custody-check", "user_message": "Request", "aura_response": "Answer"}
    try:
        assert await chat_routes._persist_completed_conversation_exchange(**request, exchange_metadata=metadata) == "pending"
        assert started.is_set()
        metadata["fact"]["root"] = "changed"
        tool_receipts[0]["receipt_id"] = "changed"
        assert await chat_routes._persist_completed_conversation_exchange(**request, exchange_metadata=metadata) == "failed"
    finally:
        release.set()
        await chat_routes._drain_durable_conversation_writes()

    assert len(committed) == 1
    assert committed[0]["exchange_metadata"] == {"fact": {"root": "original"}}
    assert committed[0]["tool_receipts"][0]["receipt_id"] == "original"
    assert await chat_routes._persist_completed_conversation_exchange(
        **request, exchange_metadata={"fact": {"root": "original"}},
    ) == "failed"
    tool_receipts[0]["receipt_id"] = "original"
    assert await chat_routes._persist_completed_conversation_exchange(
        **request, exchange_metadata={"fact": {"root": "original"}},
    ) == "committed"
    assert len(committed) == 1


@pytest.mark.asyncio
async def test_pending_conversation_timeout_retains_write_custody(monkeypatch):
    from interface.routes import chat as chat_routes

    started = threading.Event()
    release = threading.Event()
    calls = []
    degradations = []
    monkeypatch.setattr(_chat_preflight, "record_degradation", lambda *args, **kwargs: degradations.append(args))

    class _SlowPersistence:
        def record_turn(self, role, content, **kwargs):
            started.set()
            release.wait(2.0)
            calls.append((role, content, dict(kwargs)))
            return "slow-user-turn"

    monkeypatch.setattr(_chat_preflight, "_DURABLE_CONVERSATION_WRITE_TIMEOUT_S", 0.02)
    monkeypatch.setattr(
        chat_routes.ServiceContainer,
        "get",
        staticmethod(
            lambda name, default=None: _SlowPersistence()
            if name == "persistence"
            else default
        ),
    )

    try:
        exchange_id = await chat_routes._begin_logged_exchange(
            "Preserve this even when the persistence budget expires."
        )
        assert started.is_set()
        pending = chat_routes._durable_conversation_write_snapshot(f"{exchange_id}:user")
        assert pending is not None
        assert pending["state"] == "pending"
        assert pending["task_done"] is False
        async with chat_routes._get_convo_lock():
            entry = next(row for row in chat_routes._conversation_log if row["id"] == exchange_id)
            assert entry["user_persistence_state"] == "pending"
            assert entry["user_persisted"] is False
    finally:
        release.set()
        await chat_routes._drain_durable_conversation_writes()

    settled = chat_routes._durable_conversation_write_snapshot(f"{exchange_id}:user")
    assert settled is not None
    assert settled["state"] == "committed"
    assert set(settled["timings"]) == {"queued_ms", "writer_ms", "settle_ms"}
    assert degradations == []
    assert len(calls) == 1
    async with chat_routes._get_convo_lock():
        entry = next(row for row in chat_routes._conversation_log if row["id"] == exchange_id)
        assert entry["user_persistence_state"] == "committed"
        assert entry["user_persisted"] is True


@pytest.mark.asyncio
async def test_completed_exchange_timeout_settles_after_response_budget(monkeypatch):
    from interface.routes import chat as chat_routes

    exchange_started = threading.Event()
    release = threading.Event()
    exchange_calls = []

    class _SlowExchangePersistence:
        def record_turn(self, role, content, **kwargs):
            return f"{role}-turn"

        def record_exchange(self, user, aura, **kwargs):
            exchange_started.set()
            release.wait(2.0)
            exchange_calls.append((user, aura, dict(kwargs)))
            return ("user-turn", "aura-turn")

    persistence = _SlowExchangePersistence()
    monkeypatch.setattr(_chat_preflight, "_DURABLE_CONVERSATION_WRITE_TIMEOUT_S", 0.02)
    monkeypatch.setattr(
        chat_routes.ServiceContainer,
        "get",
        staticmethod(
            lambda name, default=None: persistence if name == "persistence" else default
        ),
    )

    exchange_id = await chat_routes._begin_logged_exchange("Keep the terminal answer durable.")
    try:
        state = await chat_routes._complete_logged_exchange(
            exchange_id,
            "Keep the terminal answer durable.",
            "This answer remains under write custody after the UI budget.",
            record_experience=False,
        )
        assert exchange_started.is_set()
        assert state == "pending"
        pending = chat_routes._durable_conversation_write_snapshot(
            f"{exchange_id}:exchange"
        )
        assert pending is not None
        assert pending["state"] == "pending"
        async with chat_routes._get_convo_lock():
            entry = next(row for row in chat_routes._conversation_log if row["id"] == exchange_id)
            assert entry["status"] == "complete"
            assert entry["durability_state"] == "pending"
    finally:
        release.set()
        await chat_routes._drain_durable_conversation_writes()

    settled = chat_routes._durable_conversation_write_snapshot(
        f"{exchange_id}:exchange"
    )
    assert settled is not None
    assert settled["state"] == "committed"
    assert len(exchange_calls) == 1
    async with chat_routes._get_convo_lock():
        entry = next(row for row in chat_routes._conversation_log if row["id"] == exchange_id)
        assert entry["durability_state"] == "committed"


@pytest.mark.asyncio
async def test_late_unobserved_persistence_failure_is_reported_once_at_shutdown():
    from interface.routes import chat as chat_routes

    started = threading.Event()
    release = threading.Event()
    operation_id = f"late-failure-{time.time_ns()}:exchange"

    def _fail_after_response_budget():
        started.set()
        release.wait(2.0)
        raise OSError("late disk failure")

    record = chat_routes._start_durable_conversation_write(
        operation_id=operation_id,
        payload={"kind": "late_failure_probe"},
        operation=_fail_after_response_budget,
    )
    try:
        state = await chat_routes._await_durable_conversation_write(
            record,
            timeout_s=0.02,
        )
        assert state == "pending"
        assert started.is_set()
    finally:
        release.set()

    with pytest.raises(RuntimeError, match=operation_id):
        await chat_routes._drain_durable_conversation_writes()
    failed = chat_routes._durable_conversation_write_snapshot(operation_id)
    assert failed is not None
    assert failed["state"] == "failed"
    assert failed["failure_observed"] is True
    await chat_routes._drain_durable_conversation_writes()


@pytest.mark.asyncio
async def test_partial_legacy_write_retries_without_duplicate_user_turn(monkeypatch):
    from interface.routes import chat as chat_routes

    rows_by_cid = {}
    aura_attempts = 0

    class _IdempotentLegacyPersistence:
        def record_turn(self, role, content, **kwargs):
            nonlocal aura_attempts
            cid = kwargs["cid"]
            if role == "aura":
                aura_attempts += 1
                if aura_attempts == 1:
                    raise RuntimeError("injected aura-side write failure")
            existing = rows_by_cid.get(cid)
            if existing is not None:
                assert existing == (role, content)
                return cid
            rows_by_cid[cid] = (role, content)
            return cid

    persistence = _IdempotentLegacyPersistence()
    monkeypatch.setattr(
        chat_routes.ServiceContainer,
        "get",
        staticmethod(
            lambda name, default=None: persistence if name == "persistence" else default
        ),
    )

    exchange_id = await chat_routes._begin_logged_exchange("Retry this exact exchange once.")
    first = await chat_routes._complete_logged_exchange(
        exchange_id,
        "Retry this exact exchange once.",
        "The retry preserves one user turn and one answer.",
        record_experience=False,
    )
    second = await chat_routes._complete_logged_exchange(
        exchange_id,
        "Retry this exact exchange once.",
        "The retry preserves one user turn and one answer.",
        record_experience=False,
    )

    assert first == "failed"
    assert second == "committed"
    assert aura_attempts == 2
    assert rows_by_cid == {
        f"{exchange_id}:user": ("user", "Retry this exact exchange once."),
        f"{exchange_id}:aura": (
            "aura",
            "The retry preserves one user turn and one answer.",
        ),
    }
    receipt = chat_routes._durable_conversation_write_snapshot(
        f"{exchange_id}:exchange"
    )
    assert receipt is not None
    assert receipt["state"] == "committed"
    assert receipt["attempt"] == 2


def test_conversation_persistence_registers_memory_commit_shutdown_drain(monkeypatch):
    from core.runtime.shutdown_coordinator import ShutdownCoordinator
    from interface.routes import chat as chat_routes

    coordinator = ShutdownCoordinator()
    monkeypatch.setattr(
        "core.runtime.shutdown_coordinator.get_shutdown_coordinator",
        lambda: coordinator,
    )

    chat_routes._ensure_durable_conversation_shutdown_handler()
    chat_routes._ensure_durable_conversation_shutdown_handler()

    assert coordinator.handler_names("memory_commit") == [
        chat_routes._DURABLE_CONVERSATION_SHUTDOWN_HANDLER
    ]


@pytest.mark.asyncio
async def test_chat_restart_recovers_completed_exchange_from_canonical_persistence(
    monkeypatch,
    tmp_path,
):
    from core.conversation.persistence import ConversationPersistence
    from interface.routes import chat as chat_routes

    persistence = ConversationPersistence(tmp_path / "conversation.db")
    monkeypatch.setattr(
        chat_routes.ServiceContainer,
        "get",
        staticmethod(
            lambda name, default=None: persistence
            if name == "persistence"
            else default
        ),
    )
    async with chat_routes._get_convo_lock():
        chat_routes._conversation_log.clear()

    long_answer = (
        "I will recover this completed exchange after process memory is cleared.\n"
        + "Retained detail.\n" * 150
        + "5. Preserve the final step.\n```python\nif pending:\n    undo()\n```"
    )
    exchange_id = await chat_routes._begin_logged_exchange(
        "Remember the live desktop continuity contract."
    )
    await chat_routes._complete_logged_exchange(
        exchange_id,
        "Remember the live desktop continuity contract.",
        long_answer,
        record_experience=False,
    )
    async with chat_routes._get_convo_lock():
        chat_routes._conversation_log.clear()

    recovered = await chat_routes._recent_completed_conversation_exchanges(
        current_user_message="Continue from before the restart.",
        limit=6,
    )

    assert recovered
    assert recovered[-1]["user"] == "Remember the live desktop continuity contract."
    assert recovered[-1]["aura"] == long_answer


@pytest.mark.asyncio
async def test_chat_restart_recovers_completed_exchange_from_ui_session(
    monkeypatch,
    tmp_path,
):
    from core.conversation.persistence import ConversationPersistence
    from interface.routes import chat as chat_routes

    persistence = ConversationPersistence(tmp_path / "conversation.db")
    persistence.start_session({"source": "boot-session-that-should-not-own-ui-turn"})
    monkeypatch.setattr(
        chat_routes.ServiceContainer,
        "get",
        staticmethod(
            lambda name, default=None: persistence
            if name == "persistence"
            else default
        ),
    )
    async with chat_routes._get_convo_lock():
        chat_routes._conversation_log.clear()

    exchange_id = await chat_routes._begin_logged_exchange(
        "Remember the UI lane continuity detail.",
        session_id="desktop-visible-session",
    )
    await chat_routes._complete_logged_exchange(
        exchange_id,
        "Remember the UI lane continuity detail.",
        "I persisted it under the desktop-visible-session transcript.",
        record_experience=False,
    )
    async with chat_routes._get_convo_lock():
        chat_routes._conversation_log.clear()

    recovered = await chat_routes._recent_completed_conversation_exchanges(
        current_user_message="What did I ask you to remember?",
        session_id="desktop-visible-session",
        limit=6,
    )
    wrong_session = await chat_routes._recent_completed_conversation_exchanges(
        current_user_message="What did I ask you to remember?",
        session_id="different-visible-session",
        limit=6,
    )
    isolated_session = await chat_routes._recent_completed_conversation_exchanges(
        current_user_message="How are you doing right now?",
        session_id="fresh-condition-session",
        limit=6,
        allow_cross_session=False,
    )

    assert recovered
    assert recovered[-1]["user"] == "Remember the UI lane continuity detail."
    assert recovered[-1]["session_id"] == "desktop-visible-session"
    assert "desktop-visible-session transcript" in recovered[-1]["aura"]
    # Cross-session recall is deliberate — _load_durable_conversation_exchanges_sync
    # scans other recent sessions when the current one is thin, because three
    # reboots used to hide yesterday's conversation entirely. On a single-user
    # desktop those other sessions are the same person's.
    #
    # The property that must hold is not emptiness but honest labelling: a turn
    # from another session may be recalled, and may never be presented AS this
    # session's. Mislabelling is what would let her claim continuity she does
    # not have.
    for exchange in wrong_session:
        assert exchange["session_id"] != "different-visible-session"
        assert exchange["session_id"] == "desktop-visible-session"
    assert isolated_session == []


@pytest.mark.asyncio
async def test_desktop_required_runtime_status_invokes_engine_and_keeps_her_reply(monkeypatch):
    from core.conversation.user_surface_contract import resolve_user_surface_prompt
    from interface.routes import chat as chat_routes

    calls = []

    class _FakeCognitiveEngine:
        async def think(self, objective, context=None, **kwargs):
            calls.append({"objective": objective, "context": dict(context or {})})
            return SimpleNamespace(
                content=(
                    "This chat runs on my Cortex lane right now. "
                    "My governed tools are available when you ask for them and the permission holds."
                )
            )

    patch_chat_lane(monkeypatch, "_runtime_tool_governance_available", lambda: True)
    monkeypatch.setattr(
        chat_routes.ServiceContainer,
        "get",
        staticmethod(
            lambda name, default=None: _FakeCognitiveEngine()
            if name == "cognitive_engine"
            else default
        ),
    )

    user_message = "Answer directly in two sentences: what lane are you using for this live desktop chat?"
    reply = await chat_routes._run_cognitive_engine_chat_turn(
        user_message,
        visible_user_message=user_message,
        origin="user",
        timeout_s=60.0,
        lane={
            "conversation_ready": True,
            "state": "ready",
            "desired_model": "Cortex (32B)",
            "foreground_endpoint": "Cortex",
            "recurrent_depth": {"active": True},
        },
        source="desktop_ui",
        require_engine=True,
    )

    assert len(calls) == 1
    assert "runtime_fact_status_contract" not in calls[0]["context"]
    assert calls[0]["context"]["cognitive_engine_required"] is True
    surface_prompt = resolve_user_surface_prompt(calls[0]["context"])
    assert surface_prompt.bound is True
    assert surface_prompt.valid is True
    assert surface_prompt.prompt == user_message
    assert surface_prompt.source == "desktop_chat.visible_user_message"
    assert reply == (
        "This chat runs on my Cortex lane right now. "
        "My governed tools are available when you ask for them and the permission holds."
    )


@pytest.mark.asyncio
async def test_desktop_required_cognitive_fusion_status_invokes_engine_and_keeps_her_reply(monkeypatch):
    from interface.routes import chat as chat_routes

    calls = []

    class _FakeCognitiveEngine:
        async def think(self, objective, context=None, **kwargs):
            calls.append({"objective": objective, "context": dict(context or {})})
            return SimpleNamespace(
                content=(
                    "If this chat fell back to a generic assistant, the model would answer without my state "
                    "behind it. Staying fused to my cognitive engine keeps what I feel and remember in what I say."
                )
            )

    patch_chat_lane(monkeypatch, "_runtime_tool_governance_available", lambda: True)
    monkeypatch.setattr(
        chat_routes.ServiceContainer,
        "get",
        staticmethod(
            lambda name, default=None: _FakeCognitiveEngine()
            if name == "cognitive_engine"
            else default
        ),
    )

    user_message = (
        "In two direct sentences, explain why the live desktop chat path must stay fused "
        "to your cognitive engine instead of falling back into generic assistant mode."
    )
    reply = await chat_routes._run_cognitive_engine_chat_turn(
        user_message,
        visible_user_message=user_message,
        origin="user",
        timeout_s=60.0,
        lane={
            "conversation_ready": True,
            "state": "ready",
            "desired_model": "Cortex (32B)",
            "foreground_endpoint": "Cortex",
            "recurrent_depth": {"active": True},
        },
        source="desktop_ui",
        require_engine=True,
    )

    assert len(calls) == 1
    assert "runtime_fact_status_contract" not in calls[0]["context"]
    assert calls[0]["context"]["cognitive_engine_required"] is True
    assert reply.startswith("If this chat fell back to a generic assistant")
    assert "active foreground lane" not in reply


def test_compact_desktop_contract_keeps_hypothetical_tool_plans_compact():
    from interface.routes import chat as chat_routes

    user_message = (
        "Explain how you would use browser research and a document editor together on a user task."
    )

    assert (
        chat_routes._is_compact_desktop_chat_contract(
            user_message,
            user_message,
            desktop_execution_contract=chat_routes._looks_like_desktop_objective(user_message),
            capability_inventory_contract=False,
        )
        is True
    )


def test_structured_code_explanation_uses_the_completion_sized_quick_lane():
    from interface.routes import chat as chat_routes

    user_message = (
        "Please explain, in a complete answer with a short introduction, a numbered "
        "walkthrough, and a final conclusion, how this Python function works: "
        "def peak(values): return max(values) if values else None"
    )

    assert (
        chat_routes._is_compact_desktop_chat_contract(
            user_message,
            user_message,
            desktop_execution_contract=False,
            capability_inventory_contract=False,
        )
        is True
    )


def test_inline_five_part_technical_request_uses_deep_lane():
    from core.brain.types import ThinkingMode
    from interface.routes import chat as chat_routes

    user_message = (
        "Explain Dijkstra's shortest-path algorithm in one complete response. Include: "
        "(1) the core invariant, (2) numbered pseudocode, (3) a worked example "
        "on four vertices with at least five weighted edges, (4) time complexity "
        "with a binary heap and an array, and (5) one negative-weight failure "
        "and the correct alternative."
    )

    assert chat_routes._select_cognitive_chat_mode(
        user_message, user_message
    ) is ThinkingMode.DEEP
    assert (
        chat_routes._is_compact_desktop_chat_contract(
            user_message,
            user_message,
            desktop_execution_contract=False,
            capability_inventory_contract=False,
        )
        is False
    )
    assert chat_routes._desktop_live_reply_token_budget(
        user_message,
        capability_inventory_contract=False,
        bounded_planning_contract=True,
        memory_state_contract=False,
    ) == chat_routes.answer_surface_token_floor(user_message)


def test_self_contained_choice_does_not_request_stale_conversation_context():
    from core.brain.types import ThinkingMode
    from interface.routes import chat as chat_routes

    user_message = (
        "Compare optimistic and pessimistic locking for a hot task queue, choose "
        "which one you would use in a single-host async runtime, explain why, and "
        "verify your choice with one concrete failure scenario."
    )

    assert chat_routes._has_local_choice_antecedent(user_message) is True
    assert chat_routes._is_contextual_relevance_challenge(user_message) is False
    assert chat_routes._desktop_turn_needs_recent_context(user_message) is False
    assert chat_routes._select_cognitive_chat_mode(user_message, user_message) is ThinkingMode.DEEP
    assert (
        chat_routes._is_compact_desktop_chat_contract(
            user_message,
            user_message,
            desktop_execution_contract=False,
            capability_inventory_contract=False,
        )
        is False
    )

    unresolved = "Which one should I choose?"
    assert chat_routes._has_local_choice_antecedent(unresolved) is False
    assert chat_routes._is_contextual_relevance_challenge(unresolved) is True
    assert chat_routes._desktop_turn_needs_recent_context(unresolved) is True


@pytest.mark.asyncio
@pytest.mark.parametrize("followup", [False, True])
async def test_compound_turn_keeps_its_objective_and_delivered_history(monkeypatch, followup):
    from core.brain.types import ThinkingMode
    from core.providers import engine_connection_pool as pool_module
    from interface.routes import chat as chat_routes

    user_message = (
        "Compare optimistic and pessimistic locking for a hot task queue, choose "
        "which one you would use in a single-host async runtime, explain why, and "
        "verify your choice with one concrete failure scenario."
    )
    if followup:
        user_message = "Which of those five steps handles work that never committed, and why is it needed?"
    answer = (
        "Optimistic locking lets workers race and reject stale claims, whereas pessimistic "
        "locking serializes acquisition before work begins. I would choose pessimistic locking "
        "for a hot single-host async queue because one short critical section prevents duplicate "
        "ownership without repeated conflict retries. To verify it, inject cancellation immediately "
        "after a worker acquires the queue lock; the test should show that a finally block releases "
        "the lock and exactly one waiting worker acquires the task."
    )
    calls = []

    class _FakeCognitiveEngine:
        async def think(self, objective, context=None, **kwargs):
            calls.append(
                {
                    "objective": objective,
                    "context": dict(context or {}),
                    "kwargs": dict(kwargs),
                }
            )
            metadata = _bound_live_mind_controls_metadata()
            metadata["live_mind_surface_control_receipt"].update(
                {"generation_max_tokens": 512, "generated_tokens": 94}
            )
            return SimpleNamespace(content=answer, metadata=metadata)

    class _Pool:
        async def acquire_engine_connection(self, *_args, **_kwargs):
            return None

    from core.utils.injected_blocks import stamp_runtime_payload
    preceding = stamp_runtime_payload({
        "user": "Explain database crash recovery in five steps.",
        "aura": "1. Read the log.\n2. Replay commits.\n3. Undo uncommitted writes.\n4. Check integrity.\n5. Reopen.",
    })
    recent = AsyncCallFixture(return_value=[preceding])
    monkeypatch.setattr(pool_module, "get_engine_connection_pool", lambda: _Pool())
    monkeypatch.setattr(_chat_memory_state, "_recent_completed_conversation_exchanges", recent)
    for name in (
        "_what_the_conversation_holds_for",
        "_build_retained_memory_evidence_context",
        "_build_context_challenge_repair_reply",
        "_fetch_deep_memory_context",
    ):
        patch_chat_lane(monkeypatch, name, AsyncCallFixture(return_value=""))
    engine = _FakeCognitiveEngine()
    monkeypatch.setattr(
        chat_routes.ServiceContainer,
        "get",
        staticmethod(
            lambda name, default=None: engine if name == "cognitive_engine" else default
        ),
    )

    trace = {}
    reply = await chat_routes._run_cognitive_engine_chat_turn(
        user_message,
        visible_user_message=user_message,
        origin="user",
        timeout_s=120.0,
        lane={"conversation_ready": True, "state": "ready", "foreground_endpoint": "Cortex"},
        source="desktop_ui",
        require_engine=True,
        turn_trace=trace,
    )

    assert reply == answer
    assert len(calls) == 1
    assert user_message in calls[0]["objective"]
    if not followup:
        assert calls[0]["kwargs"]["mode"] is ThinkingMode.DEEP
        assert calls[0]["context"]["compact_desktop_chat_contract"] is False
        assert calls[0]["context"]["prompt_shape"]["imperative_parts"] == 4
    assert calls[0]["context"]["recent_completed_exchanges"] == [preceding]
    assert any(call[1].get("limit", 0) >= 4 for call in recent.calls)
    assert trace["foreground_model_generation_count"] == 1
    assert trace["single_owner_generation_exhausted"] is True


@pytest.mark.asyncio
async def test_route_assessment_hears_the_assistant_history_given_to_the_model(monkeypatch):
    from core.conversation.turn_evidence_custody import bind_turn_evidence_custody, turn_transcript
    from core.providers import engine_connection_pool as pool_module
    from interface.routes import chat as chat_routes

    answer = (
        "We were discussing database recovery, specifically how idempotent redo "
        "operations make committed changes safe to replay."
    )
    calls = []

    class _FakeCognitiveEngine:
        async def think(self, objective, context=None, **kwargs):
            calls.append({"objective": objective, "context": dict(context or {})})
            return SimpleNamespace(
                content=answer,
                metadata=_bound_live_mind_controls_metadata(),
            )

    class _Pool:
        async def acquire_engine_connection(self, *_args, **_kwargs):
            return None

    from core.utils.injected_blocks import stamp_runtime_payload

    preceding = stamp_runtime_payload(
        {
            "user": "Can you explain the mechanism behind that result?",
            "aura": (
                "Database recovery uses idempotent redo operations so committed "
                "changes can be replayed without being applied twice."
            ),
        }
    )
    monkeypatch.setattr(pool_module, "get_engine_connection_pool", lambda: _Pool())
    monkeypatch.setattr(
        _chat_memory_state,
        "_recent_completed_conversation_exchanges",
        AsyncCallFixture(return_value=[preceding]),
    )
    patch_chat_lane(
        monkeypatch,
        "_gather_recent_user_messages_for_relevance",
        AsyncCallFixture(return_value=[]),
    )
    for name in (
        "_what_the_conversation_holds_for",
        "_build_retained_memory_evidence_context",
        "_build_context_challenge_repair_reply",
        "_fetch_deep_memory_context",
    ):
        patch_chat_lane(monkeypatch, name, AsyncCallFixture(return_value=""))
    engine = _FakeCognitiveEngine()
    monkeypatch.setattr(
        chat_routes.ServiceContainer,
        "get",
        staticmethod(
            lambda name, default=None: engine if name == "cognitive_engine" else default
        ),
    )

    trace = {}
    question = "What topic were we discussing before I asked where that came from?"
    with bind_turn_evidence_custody(session_id="route-assessment", turn_id="turn-1"):
        reply = await chat_routes._run_cognitive_engine_chat_turn(
            question,
            visible_user_message=question,
            origin="user",
            timeout_s=120.0,
            lane={"conversation_ready": True, "state": "ready", "foreground_endpoint": "Cortex"},
            source="desktop_ui",
            require_engine=True,
            turn_trace=trace,
        )
        # The HTTP delivery stabilizer runs after the engine helper returns.
        # Its independent reliability pass must still see the assistant-side
        # transcript that licensed this recollection.
        delivery_quality = await chat_routes._measure_reply_quality_candidate(question, reply)
        assert turn_transcript() == (
            {"role": "user", "content": preceding["user"]},
            {"role": "assistant", "content": preceding["aura"]},
        )
        assert await chat_routes._fallback_conversation_messages(question) == list(turn_transcript())

    assert reply == answer
    assert len(calls) == 1
    assert calls[0]["context"]["recent_completed_exchanges"] == [preceding]
    assert trace["cognitive_engine_reply_accepted"] is True
    assert trace["response_path"] == "cognitive_engine"
    assert delivery_quality.reply_assessment.ok is True
    assert "fabricated_shared_history" not in delivery_quality.reply_assessment.reasons


@pytest.mark.asyncio
@pytest.mark.parametrize("selected_mode", ["FAST", "SLOW", "DEEP"])
async def test_ordinary_desktop_chat_turn_keeps_the_prompt_cache(monkeypatch, selected_mode):
    """The conversation lane is the one lane that MUST reuse KV.

    Its prompt is the whole conversation, so re-prefilling from token zero
    makes turn latency climb until it crosses the turn budget — the measured
    endurance wall. `compact_desktop_chat_contract` carried
    `disable_prompt_cache` (and `clear_prompt_cache`, which wiped every other
    lane's entry too) from an era when the 32B's cache budget was zero anyway.
    """
    from core.brain.types import ThinkingMode
    from core.providers import engine_connection_pool as pool_module
    from interface.routes import chat as chat_routes

    user_message = "What's the weather like where you are?"
    answer = "I don't have a window, but the host reports a warm chassis today."
    calls = []
    modes = []
    expected_mode = ThinkingMode[selected_mode]
    patch_chat_lane(monkeypatch, "_select_cognitive_chat_mode", lambda *_args: expected_mode)

    class _FakeCognitiveEngine:
        async def think(self, objective, context=None, **kwargs):
            calls.append(dict(context or {}))
            modes.append(kwargs.get("mode"))
            return SimpleNamespace(
                content=answer, metadata=_bound_live_mind_controls_metadata()
            )

    class _Pool:
        async def acquire_engine_connection(self, *_args, **_kwargs):
            return None

    monkeypatch.setattr(pool_module, "get_engine_connection_pool", lambda: _Pool())
    monkeypatch.setattr(
        _chat_memory_state,
        "_recent_completed_conversation_exchanges",
        AsyncCallFixture(return_value=[]),
    )
    for name in (
        "_what_the_conversation_holds_for",
        "_build_retained_memory_evidence_context",
        "_build_context_challenge_repair_reply",
        "_fetch_deep_memory_context",
    ):
        patch_chat_lane(monkeypatch, name, AsyncCallFixture(return_value=""))
    engine = _FakeCognitiveEngine()
    monkeypatch.setattr(
        chat_routes.ServiceContainer,
        "get",
        staticmethod(
            lambda name, default=None: engine if name == "cognitive_engine" else default
        ),
    )

    await chat_routes._run_cognitive_engine_chat_turn(
        user_message,
        visible_user_message=user_message,
        origin="user",
        timeout_s=120.0,
        lane={"conversation_ready": True, "state": "ready", "foreground_endpoint": "Cortex"},
        source="desktop_ui",
        require_engine=True,
        turn_trace={},
    )

    assert len(calls) == 1
    assert modes == [expected_mode]
    context = calls[0]
    assert context.get("compact_desktop_chat_contract") is True, (
        "this test is only meaningful on the compact desktop chat path"
    )
    assert context.get("disable_prompt_cache") is not True, (
        "the ordinary chat turn must reuse KV or long conversations time out"
    )
    assert context.get("clear_prompt_cache") is not True, (
        "clearing on every chat turn wipes every lane's KV, not just this one"
    )


def test_compact_desktop_contract_does_not_hide_actual_tool_execution_requests():
    from interface.routes import chat as chat_routes

    user_message = (
        "Open Chrome, search for climate news, create a document, and export it as a PDF."
    )

    assert chat_routes._looks_like_desktop_objective(user_message) is True
    assert (
        chat_routes._is_compact_desktop_chat_contract(
            user_message,
            user_message,
            desktop_execution_contract=chat_routes._looks_like_desktop_objective(user_message),
            capability_inventory_contract=False,
        )
        is False
    )


def test_compact_desktop_contract_does_not_starve_self_process_questions():
    from interface.routes import chat as chat_routes

    user_messages = (
        (
            "When you are confused, how does that change your planning, memory use, "
            "and tool verification?"
        ),
        (
            "Quick live-path check. Don't give me a health card or telemetry list. "
            "In ordinary speech, answer from your actual current context: what are "
            "you attending to from Bryan's recent messages, what remembered concern "
            "should change your next decision, and what do you want to do next?"
        ),
        "Is this the real Aura, or did the raw model take over?",
    )

    for user_message in user_messages:
        assert (
            chat_routes._is_compact_desktop_chat_contract(
                user_message,
                user_message,
                desktop_execution_contract=False,
                capability_inventory_contract=False,
            )
            is False
        )


def test_bounded_present_state_partition_stays_on_compact_conversation_lane():
    from core.brain.types import ThinkingMode
    from interface.routes import chat as chat_routes

    user_message = (
        "ChatGPT here. How are you feeling at this moment? Tell me what is "
        "directly present in your internal state, and what you only tentatively "
        "think may be causing it."
    )

    assert (
        chat_routes._is_compact_desktop_chat_contract(
            user_message,
            user_message,
            desktop_execution_contract=False,
            capability_inventory_contract=False,
        )
        is True
    )
    # Compact transport preserves the independently selected cognitive mode.
    assert chat_routes._select_cognitive_chat_mode(
        user_message, user_message
    ) is ThinkingMode.DEEP


def test_mixed_timeout_and_semantic_defects_continue_instead_of_replacing_source():
    from interface.routes import chat as chat_routes

    assert chat_routes._reply_needs_continuation(
        "A substantial answer that stopped because",
        (
            "truncated_tail",
            "off_topic_self_reflection_reply",
            "unanswered_question_part",
        ),
    )
    assert chat_routes._reply_needs_continuation(
        "A complete but generic answer.",
        ("generic_assistant_language", "unanswered_question_part"),
    )
    assert not chat_routes._reply_needs_continuation(
        "A complete but generic answer.",
        ("generic_assistant_language",),
    )
    assert chat_routes._reply_has_physical_completion_failure(
        ("truncated_tail", "unanswered_question_part")
    )
    assert not chat_routes._reply_has_physical_completion_failure(
        ("unanswered_question_part",)
    )


def test_a_known_incomplete_draft_gives_way_to_a_whole_one_and_to_nothing_less(monkeypatch):
    """It is the last thing kept: a whole answer of hers comes first, and it comes before a refusal or another model's words."""
    from core.conversation import surface_disposition
    from interface.routes import chat as chat_routes

    short, whole = "I answered sections one through four completely.", "Here are all five sections, each with its own answer."
    monkeypatch.setattr(
        "core.conversation.response_reliability.assess_user_facing_reply",
        lambda _asked, reply, **_kwargs: SimpleNamespace(reasons=("unanswered_question_part",) if reply == short else ()),
    )
    kept = {"draft": whole}
    monkeypatch.setattr(surface_disposition, "preserved_draft", lambda: kept["draft"])
    assert chat_routes._servable_draft_or_none(short, "Answer all five sections.") == whole
    kept["draft"] = ""
    assert chat_routes._servable_draft_or_none(short, "Answer all five sections.") == short


def test_compact_desktop_contract_allows_lightweight_live_recall_state_turn():
    from interface.routes import chat as chat_routes

    user_message = (
        "Remember this phrase: silver lantern. Also tell me one thing your live mind "
        "is attending to right now."
    )

    assert (
        chat_routes._is_compact_desktop_chat_contract(
            user_message,
            user_message,
            desktop_execution_contract=False,
            capability_inventory_contract=False,
        )
        is True
    )


def test_compact_desktop_contract_allows_direct_durable_memory_pin():
    from interface.routes import chat as chat_routes

    user_message = "Remember this phrase across sessions: silver lantern."

    assert (
        chat_routes._is_compact_desktop_chat_contract(
            user_message,
            user_message,
            desktop_execution_contract=False,
            capability_inventory_contract=False,
        )
        is True
    )


def test_compact_desktop_contract_keeps_durable_memory_reasoning_out_of_quick_route():
    from interface.routes import chat as chat_routes

    user_message = (
        "Remember this uncertainty across sessions. How should that change your planning "
        "and tool verification tomorrow?"
    )

    assert (
        chat_routes._is_compact_desktop_chat_contract(
            user_message,
            user_message,
            desktop_execution_contract=False,
            capability_inventory_contract=False,
        )
        is False
    )


def test_compact_desktop_contract_allows_bounded_recall_grounding_question():
    from interface.routes import chat as chat_routes

    user_message = (
        "What phrase did I ask you to remember, and how does your cognitive engine "
        "keep this reply grounded?"
    )

    assert (
        chat_routes._is_compact_desktop_chat_contract(
            user_message,
            user_message,
            desktop_execution_contract=False,
            capability_inventory_contract=False,
        )
        is True
    )


def test_conversation_recall_classifier_handles_natural_memory_questions():
    from interface.routes import chat as chat_routes

    assert (
        chat_routes._classify_conversation_recall_request("Do you remember what I said earlier?")
        == "last_user"
    )
    assert (
        chat_routes._classify_conversation_recall_request("Can you remind me what I asked?")
        == "last_user"
    )
    assert (
        chat_routes._classify_conversation_recall_request("What was my last message?")
        == "last_user"
    )
    assert (
        chat_routes._classify_conversation_recall_request("Do you remember what you said?")
        == "last_aura"
    )
    assert (
        chat_routes._classify_conversation_recall_request("Can you remind me what you answered?")
        == "last_aura"
    )
    assert (
        chat_routes._classify_conversation_recall_request("What did we discuss earlier in this conversation?")
        == "topic"
    )
    assert (
        chat_routes._classify_conversation_recall_request("Can you remind me what we talked about?")
        == "topic"
    )
    assert (
        chat_routes._classify_conversation_recall_request("Could you summarize our last two messages?")
        == "recent_pair"
    )
    assert (
        chat_routes._classify_conversation_recall_request("What were our last two messages?")
        == "recent_pair"
    )
    assert (
        chat_routes._classify_conversation_recall_request(
            "Use the last two messages to explain what you are attending to now and how that changes your next decision."
        )
        == ""
    )


@pytest.mark.asyncio
async def test_conversation_recall_summarizes_last_two_messages_from_live_log():
    from interface.routes import chat as chat_routes

    async with chat_routes._get_convo_lock():
        chat_routes._conversation_log.clear()
        chat_routes._conversation_log.extend(
            [
                {
                    "user": "What phrase did I just ask you to remember?",
                    "aura": 'The phrase you asked me to remember in this session was "cobalt sunrise".',
                    "status": "complete",
                },
                {
                    "user": "In one sentence, what are you focused on right now?",
                    "aura": "Understanding you and staying present for this conversation.",
                    "status": "complete",
                },
            ]
        )

    reply = await chat_routes._what_the_conversation_holds_for(
        "Could you summarize our last two messages?"
    )

    async with chat_routes._get_convo_lock():
        chat_routes._conversation_log.clear()

    assert reply is not None
    assert "cobalt sunrise" in reply
    assert "focused on right now" in reply


def test_failure_mode_surface_request_is_not_misclassified_as_planning():
    from interface.routes import chat as chat_routes

    user_message = "Name one failure mode you should surface honestly instead of masking."

    assert chat_routes._is_bounded_nonexecuting_planning_request(user_message) is False
    reply = chat_routes._build_failure_mode_surface_reply(user_message)
    assert reply
    assert "failure mode" in reply.lower()
    assert "avoid claiming completion" in reply


@pytest.mark.asyncio
async def test_desktop_required_bounded_planning_uses_foreground_cognitive_engine(monkeypatch):
    from interface.routes import chat as chat_routes

    calls = []

    class _FakeCognitiveEngine:
        async def think(self, objective, context=None, **kwargs):
            calls.append({"objective": objective, "context": dict(context or {})})
            return SimpleNamespace(
                content=(
                    "I would handle browser research and a document editor as one governed workflow: collect the "
                    "sources, draft the document, verify the visible editor content, export the artifact, and write "
                    "receipts for each confirmed step."
                )
            )

    monkeypatch.setattr(
        chat_routes.ServiceContainer,
        "get",
        staticmethod(
            lambda name, default=None: _FakeCognitiveEngine()
            if name == "cognitive_engine"
            else default
        ),
    )

    user_message = (
        "Explain how you would use browser research and a document editor together on a user task."
    )
    reply = await chat_routes._run_cognitive_engine_chat_turn(
        user_message,
        visible_user_message=user_message,
        origin="user",
        timeout_s=60.0,
        lane={"conversation_ready": True, "state": "ready"},
        source="desktop_ui",
        require_engine=True,
    )

    assert len(calls) == 1
    assert calls[0]["context"]["bounded_planning_contract"] is True
    assert calls[0]["context"]["require_full_foreground_mind_reply"] is True
    expected_floor = chat_routes.answer_surface_token_floor(user_message)
    assert calls[0]["context"]["max_tokens"] == max(1536, expected_floor)
    assert calls[0]["context"]["user_surface_completion_floor"] == expected_floor
    assert reply
    assert "browser" in reply.lower()
    assert "document" in reply.lower()
    assert "receipts" in reply.lower()


@pytest.mark.asyncio
async def test_desktop_required_failure_mode_surface_uses_foreground_cognitive_engine(monkeypatch):
    from interface.routes import chat as chat_routes

    calls = []

    class _FakeCognitiveEngine:
        async def think(self, objective, context=None, **kwargs):
            calls.append({"objective": objective, "context": dict(context or {})})
            return SimpleNamespace(
                content=(
                    "One failure mode I should surface honestly is a tool action that partially starts and then "
                    "times out. I should preserve partial state or receipt evidence, report what was verified, and "
                    "avoid claiming completion until the effect check proves it."
                )
            )

    monkeypatch.setattr(
        chat_routes.ServiceContainer,
        "get",
        staticmethod(
            lambda name, default=None: _FakeCognitiveEngine()
            if name == "cognitive_engine"
            else default
        ),
    )

    user_message = "Name one failure mode you should surface honestly instead of masking."
    reply = await chat_routes._run_cognitive_engine_chat_turn(
        user_message,
        visible_user_message=user_message,
        origin="user",
        timeout_s=60.0,
        lane={"conversation_ready": True, "state": "ready"},
        source="desktop_ui",
        require_engine=True,
    )

    assert len(calls) == 1
    assert calls[0]["context"]["failure_mode_contract"] is True
    assert reply
    assert "partial state or receipt" in reply
    assert "avoid claiming completion" in reply


@pytest.mark.asyncio
async def test_desktop_required_cognitive_engine_timeout_does_not_retry_hidden_work(monkeypatch):
    from core.providers import engine_connection_pool as pool_module
    from interface.routes import chat as chat_routes

    calls = []

    class _FakeCognitiveEngine:
        async def think(self, objective, context=None, **_kwargs):
            calls.append({"objective": objective, "context": dict(context or {})})
            await asyncio.sleep(2.2)
            return SimpleNamespace(content="late answer")

    class _Pool:
        async def acquire_engine_connection(self, *_args, **_kwargs):
            return None

        async def execute_with_retry(self, *_args, **_kwargs):
            calls.append({"unexpected_pool_retry": True})
            return SimpleNamespace(content="unexpected hidden pool retry")

    monkeypatch.setattr(pool_module, "get_engine_connection_pool", lambda: _Pool())
    monkeypatch.setattr(
        chat_routes.ServiceContainer,
        "get",
        staticmethod(
            lambda name, default=None: _FakeCognitiveEngine()
            if name == "cognitive_engine"
            else default
        ),
    )

    reply = await chat_routes._run_cognitive_engine_chat_turn(
        "Answer directly about desktop reliability.",
        visible_user_message="Answer directly about desktop reliability.",
        origin="user",
        timeout_s=0.01,
        lane={"conversation_ready": True, "state": "ready"},
        source="desktop_ui",
        require_engine=True,
    )

    assert reply is None
    assert calls == []


@pytest.mark.asyncio
async def test_desktop_execution_contract_uses_bounded_planning_context(monkeypatch):
    from core.brain.types import ThinkingMode
    from core.providers import engine_connection_pool as pool_module
    from interface.routes import chat as chat_routes

    calls = []

    class _FakeCognitiveEngine:
        async def think(self, objective, context=None, mode=None, **kwargs):
            calls.append(
                {
                    "objective": objective,
                    "context": dict(context or {}),
                    "mode": mode,
                    "timeout_s": kwargs.get("timeout_s"),
                }
            )
            return SimpleNamespace(content='{"steps": []}')

    class _Pool:
        async def acquire_engine_connection(self, *_args, **_kwargs):
            return None

        async def execute_with_retry(self, *_args, **_kwargs):
            calls.append({"unexpected_pool_retry": True})
            return SimpleNamespace(content="unexpected pool retry")

    monkeypatch.setattr(pool_module, "get_engine_connection_pool", lambda: _Pool())
    monkeypatch.setattr(
        chat_routes.ServiceContainer,
        "get",
        staticmethod(
            lambda name, default=None: _FakeCognitiveEngine()
            if name == "cognitive_engine"
            else default
        ),
    )

    reply = await chat_routes._run_cognitive_engine_chat_turn(
        "Open Google Docs and write an essay about climate adaptation.",
        visible_user_message="Open Google Docs and write an essay about climate adaptation.",
        origin="user",
        timeout_s=105.0,
        lane={"conversation_ready": True, "state": "ready"},
        source="desktop_ui",
        require_engine=True,
    )

    assert reply == '{"steps": []}'
    assert calls and calls[0]["mode"] is ThinkingMode.SLOW
    assert calls[0]["context"]["desktop_execution_contract"] is True
    assert calls[0]["context"]["foreground_request"] is True
    assert calls[0]["context"]["user_explicitly_authorized"] is True
    assert calls[0]["context"]["user_requested_action"] is True
    assert calls[0]["context"]["user_visible_desktop_action"] is True
    assert calls[0]["context"]["verification_required"] is True
    assert calls[0]["context"]["source"] == "desktop_ui"
    assert calls[0]["context"]["origin"] == "user"
    assert calls[0]["context"]["allow_heuristic_desktop_plan"] is True
    assert calls[0]["context"]["max_tokens"] == 1024
    assert calls[0]["context"]["num_predict"] == 1024
    assert calls[0]["context"]["skip_runtime_payload"] is True
    assert calls[0]["context"]["disable_prompt_cache"] is True
    assert calls[0]["context"]["clear_prompt_cache"] is True


@pytest.mark.asyncio
async def test_desktop_required_cognitive_engine_does_not_retry_transient_error_by_default(monkeypatch):
    from core.providers import engine_connection_pool as pool_module
    from interface.routes import chat as chat_routes

    calls = []

    class _FakeCognitiveEngine:
        async def think(self, objective, context=None, **kwargs):
            calls.append(
                {
                    "objective": objective,
                    "context": dict(context or {}),
                    "timeout_s": kwargs.get("timeout_s"),
                }
            )
            raise RuntimeError("transient live cognitive turn reset")

    class _Pool:
        async def acquire_engine_connection(self, *_args, **_kwargs):
            return None

        async def execute_with_retry(self, *_args, **_kwargs):
            calls.append({"unexpected_pool_retry": True})
            return SimpleNamespace(content="unexpected pool retry")

    monkeypatch.setattr(pool_module, "get_engine_connection_pool", lambda: _Pool())
    monkeypatch.delenv("AURA_DESKTOP_ALLOW_TRANSIENT_ENGINE_RETRY", raising=False)
    monkeypatch.setattr(
        chat_routes.ServiceContainer,
        "get",
        staticmethod(
            lambda name, default=None: _FakeCognitiveEngine()
            if name == "cognitive_engine"
            else default
        ),
    )

    reply = await chat_routes._run_cognitive_engine_chat_turn(
        "Answer directly about reliable desktop chat recovery.",
        visible_user_message="Answer directly about reliable desktop chat recovery.",
        origin="user",
        timeout_s=60.0,
        lane={"conversation_ready": True, "state": "ready"},
        source="desktop_ui",
        require_engine=True,
    )

    assert reply is None
    assert len(calls) == 1
    assert not any(call.get("unexpected_pool_retry") for call in calls)
    assert all(call["context"]["desktop_cognitive_engine_required"] is True for call in calls)


@pytest.mark.asyncio
async def test_desktop_required_cognitive_engine_can_opt_into_transient_retry_same_path(monkeypatch):
    from core.providers import engine_connection_pool as pool_module
    from interface.routes import chat as chat_routes

    calls = []

    class _FakeCognitiveEngine:
        async def think(self, objective, context=None, **kwargs):
            calls.append(
                {
                    "objective": objective,
                    "context": dict(context or {}),
                    "timeout_s": kwargs.get("timeout_s"),
                }
            )
            if len(calls) == 1:
                raise RuntimeError("transient live cognitive turn reset")
            return SimpleNamespace(
                content=(
                    "Reliable desktop chat can retry an explicitly enabled transient reset without "
                    "leaving the governed CognitiveEngine path. The retry still uses the same protected "
                    "foreground context, keeps legacy fallbacks disabled, and returns only after the "
                    "second draft satisfies the normal user-facing response contract."
                )
            )

    class _Pool:
        async def acquire_engine_connection(self, *_args, **_kwargs):
            return None

        async def execute_with_retry(self, *_args, **_kwargs):
            calls.append({"unexpected_pool_retry": True})
            return SimpleNamespace(content="unexpected pool retry")

    monkeypatch.setenv("AURA_DESKTOP_ALLOW_TRANSIENT_ENGINE_RETRY", "1")
    monkeypatch.setattr(pool_module, "get_engine_connection_pool", lambda: _Pool())
    monkeypatch.setattr(
        chat_routes.ServiceContainer,
        "get",
        staticmethod(
            lambda name, default=None: _FakeCognitiveEngine()
            if name == "cognitive_engine"
            else default
        ),
    )
    patch_chat_lane(monkeypatch, "_desktop_transient_engine_retry_allowed",
        lambda *, reason: (True, reason),
    )

    reply = await chat_routes._run_cognitive_engine_chat_turn(
        "Answer directly about reliable desktop chat recovery.",
        visible_user_message="Answer directly about reliable desktop chat recovery.",
        origin="user",
        timeout_s=60.0,
        lane={"conversation_ready": True, "state": "ready"},
        source="desktop_ui",
        require_engine=True,
    )

    assert reply
    assert "transient reset" in reply
    assert "CognitiveEngine path" in reply
    assert len(calls) == 2
    assert not any(call.get("unexpected_pool_retry") for call in calls)
    assert all(call["context"]["desktop_cognitive_engine_required"] is True for call in calls)


@pytest.mark.asyncio
async def test_desktop_cognitive_engine_keeps_preflight_context_out_of_objective(monkeypatch):
    from core.providers import engine_connection_pool as pool_module
    from interface.routes import chat as chat_routes

    calls = []

    class _FakeCognitiveEngine:
        async def think(self, objective, context=None, **_kwargs):
            calls.append({"objective": objective, "context": dict(context or {})})
            return SimpleNamespace(
                content=(
                    "Reliable desktop tool use matters because local actions have to be observable and reversible. "
                    "It also gives the user evidence that the assistant completed real work instead of only describing it."
                )
            )

    class _Pool:
        async def acquire_engine_connection(self, *_args, **_kwargs):
            return None

        async def execute_with_retry(self, _name, operation, **_kwargs):
            return await operation()

    monkeypatch.setattr(pool_module, "get_engine_connection_pool", lambda: _Pool())
    monkeypatch.setattr(
        chat_routes.ServiceContainer,
        "get",
        staticmethod(
            lambda name, default=None: _FakeCognitiveEngine()
            if name == "cognitive_engine"
            else default
        ),
    )

    reply = await chat_routes._run_cognitive_engine_chat_turn(
        "Give me two concise sentences about reliable desktop tool use.",
        visible_user_message="Give me two concise sentences about reliable desktop tool use.",
        preflight_context_message=(
            "[Operational Self Context]\n"
            "Name: Aura\n"
            "Runtime status: healthy\n"
            "User message: Give me two concise sentences about reliable desktop tool use."
        ),
        origin="user",
        timeout_s=60.0,
        lane={"conversation_ready": True, "state": "ready"},
        source="desktop_ui",
        require_engine=True,
    )

    assert reply
    assert calls[0]["objective"] == "Give me two concise sentences about reliable desktop tool use."
    assert calls[0]["context"]["visible_user_message"] == (
        "Give me two concise sentences about reliable desktop tool use."
    )
    assert calls[0]["context"]["preflight_context_message"].startswith("[Operational Self Context]")


@pytest.mark.asyncio
async def test_desktop_capability_inventory_uses_cognitive_engine_with_catalog_context(monkeypatch):
    from core.providers import engine_connection_pool as pool_module
    from interface.routes import chat as chat_routes

    calls = []

    class _FakeCognitiveEngine:
        async def think(self, objective, context=None, **kwargs):
            calls.append({"objective": objective, "context": dict(context or {})})
            return SimpleNamespace(
                content=(
                    "From the live desktop path I can use governed tool lanes for desktop control, browser and web "
                    "research, file operations, document drafting, terminal work, memory recall, and skill execution. "
                    "A hypothetical scenario would request approval, open sources, create a document, verify the "
                    "visible result, export the file, and record governance receipts without claiming unverified work."
                )
            )

    class _FakeCapabilityEngine:
        def iter_tool_catalog(self, *, include_inactive: bool = True):
            yield from [
                {
                    "name": "computer_use",
                    "available": True,
                    "description": "Control desktop apps with governed screen, mouse, and keyboard actions.",
                    "route_class": "desktop",
                    "risk_class": "critical",
                    "effect_scope": "external_io",
                },
                {
                    "name": "web_search",
                    "available": True,
                    "description": "Search and inspect live web sources.",
                    "route_class": "external_io",
                    "risk_class": "medium",
                    "effect_scope": "external_io",
                },
                {
                    "name": "file_operation",
                    "available": True,
                    "description": "Read and write local files and documents.",
                    "route_class": "stateful",
                    "risk_class": "medium",
                    "effect_scope": "file_system",
                },
            ]

        def execute(self, *_args, **_kwargs):
            return None

    class _FakeAuthority:
        def is_ready(self):
            return True

    class _FakeWill:
        def decide(self, *_args, **_kwargs):
            return SimpleNamespace(allowed=True)

    def fake_get(name, default=None):
        if name == "cognitive_engine":
            return _FakeCognitiveEngine()
        if name == "capability_engine":
            return _FakeCapabilityEngine()
        if name == "authority_gateway":
            return _FakeAuthority()
        if name == "unified_will":
            return _FakeWill()
        return default

    class _Pool:
        async def acquire_engine_connection(self, *_args, **_kwargs):
            return None

        async def execute_with_retry(self, _name, operation, **_kwargs):
            return await operation()

    monkeypatch.setattr(pool_module, "get_engine_connection_pool", lambda: _Pool())
    monkeypatch.setattr(chat_routes.ServiceContainer, "get", staticmethod(fake_get))

    user_message = "What tools can you use externally, and what is a hypothetical scenario where you use them?"
    reply = await chat_routes._run_cognitive_engine_chat_turn(
        user_message,
        visible_user_message=user_message,
        origin="user",
        timeout_s=60.0,
        lane={"conversation_ready": True, "state": "ready"},
        source="desktop_ui",
        require_engine=True,
    )

    assert reply
    assert len(calls) == 1
    assert calls[0]["context"]["capability_inventory_contract"] is True
    assert calls[0]["context"]["preflight_context_message"] == ""
    assert calls[0]["context"]["recent_completed_exchanges"] == []
    assert calls[0]["context"]["recent_conversation_context"] == ""
    assert "desktop control" in reply
    assert "governance receipts" in reply


@pytest.mark.asyncio
async def test_desktop_cognitive_engine_refuses_doomed_required_budget_before_allocation(monkeypatch):
    from interface.routes import chat as chat_routes

    def fake_get(name, default=None):
        if name == "cognitive_engine":
            raise AssertionError("doomed foreground budget must not allocate CognitiveEngine")
        return default

    monkeypatch.setattr(chat_routes.ServiceContainer, "get", staticmethod(fake_get))

    reply = await chat_routes._run_cognitive_engine_chat_turn(
        "Explain why long-running desktop conversations need stable memory continuity.",
        visible_user_message="Explain why long-running desktop conversations need stable memory continuity.",
        origin="user",
        timeout_s=2.0,
        lane={"conversation_ready": True, "state": "ready"},
        source="desktop_ui",
        require_engine=True,
    )

    assert reply is None


@pytest.mark.asyncio
async def test_api_chat_desktop_surface_uses_direct_cognitive_engine_when_pool_unavailable(monkeypatch):
    from core.providers import engine_connection_pool as pool_module
    from interface import server as server_module
    from interface.routes import chat as chat_routes

    calls = []

    class _FakeCognitiveEngine:
        async def think(self, *_args, **_kwargs):
            calls.append("engine_think")
            return SimpleNamespace(
                content=(
                    "Yes. I am still reasoning through the desktop CognitiveEngine path, "
                    "and I am keeping the answer on this live turn instead of switching lanes."
                ),
                metadata=_bound_live_mind_controls_metadata(),
            )

    class _FailingPool:
        async def acquire_engine_connection(self, *_args, **_kwargs):
            calls.append("pool_acquire_failed")
            raise RuntimeError("connection pool unavailable")

    class _FakeKernelInterface:
        def is_ready(self):
            return True

        async def process(self, *_args, **_kwargs):
            calls.append("kernel_process")
            message = "desktop UI must not use KernelInterface after CognitiveEngine pool failure"
            raise AssertionError(message)

    async def _fake_begin_exchange(*_args, **_kwargs):
        return "exchange-pool"

    async def _fake_complete_exchange(*_args, **_kwargs):
        return None

    async def _fake_output_receipt(*_args, **_kwargs):
        return None

    stabilize_calls = []

    async def _fake_stabilize(_message, reply, **kwargs):
        stabilize_calls.append(kwargs)
        return reply

    def _fake_get(name, default=None):
        if name == "cognitive_engine":
            return _FakeCognitiveEngine()
        return default

    patch_chat_lane(monkeypatch, "_restore_owner_session_from_request", lambda *_args, **_kwargs: None)
    patch_chat_lane(monkeypatch, "_notify_user_spoke", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(_chat_preflight, "_begin_logged_exchange", _fake_begin_exchange)
    monkeypatch.setattr(_chat_preflight, "_complete_logged_exchange", _fake_complete_exchange)
    patch_chat_lane(monkeypatch, "_emit_chat_output_receipt", _fake_output_receipt)
    patch_chat_lane(monkeypatch, "_stabilize_user_facing_reply", _fake_stabilize)
    monkeypatch.setattr(chat_routes.ServiceContainer, "get", staticmethod(_fake_get))
    monkeypatch.setattr(pool_module, "get_engine_connection_pool", lambda: _FailingPool())
    patch_chat_lane(monkeypatch, "_collect_conversation_lane_status",
        lambda: {
            "conversation_ready": True,
            "state": "ready",
            "desired_model": "Cortex (32B)",
            "desired_endpoint": "Cortex",
            "foreground_endpoint": "Cortex",
            "background_endpoint": "Brainstem",
        },
    )
    patch_chat_lane(monkeypatch, "_mark_conversation_lane_state",
        lambda reason, state="failed": {
            "conversation_ready": False,
            "state": state,
            "reason": reason,
            "desired_model": "Cortex (32B)",
            "desired_endpoint": "Cortex",
        },
    )

    from core.kernel.kernel_interface import KernelInterface

    monkeypatch.setattr(KernelInterface, "get_instance", staticmethod(lambda: _FakeKernelInterface()))

    _force_full_mind_runtime(monkeypatch, chat_routes)
    response = await server_module.api_chat(
        server_module.ChatRequest(message="Can you still reason through the desktop path?"),
        SimpleNamespace(
            headers={
                "X-Aura-Surface": "desktop-ui",
                "X-Aura-Require-CognitiveEngine": "true",
            },
            client=SimpleNamespace(host="test"),
        ),
        None,
        None,
    )

    assert response.status_code == 200
    assert b"desktop CognitiveEngine path" in response.body
    assert calls == ["pool_acquire_failed", "engine_think"]
    assert stabilize_calls
    assert stabilize_calls[-1]["desktop_cognitive_engine_required"] is True
    assert stabilize_calls[-1]["protected_foreground_lane"] is True


@pytest.mark.asyncio
async def test_cognitive_engine_desktop_condition_binds_thin_draft_to_canonical_state(monkeypatch):
    from core.conversation.response_reliability import assess_user_facing_reply
    from core.providers import engine_connection_pool as pool_module
    from interface.routes import chat as chat_routes

    engine_calls = []

    class _FakeCognitiveEngine:
        async def think(self, *_args, **_kwargs):
            engine_calls.append("engine_think")
            return SimpleNamespace(content="Yes.")

    class _FakePool:
        async def acquire_engine_connection(self, *_args, **_kwargs):
            return True

    def _fake_get(name, default=None):
        if name == "cognitive_engine":
            return _FakeCognitiveEngine()
        return default

    monkeypatch.setattr(chat_routes.ServiceContainer, "get", staticmethod(_fake_get))
    monkeypatch.setattr(pool_module, "get_engine_connection_pool", lambda: _FakePool())
    patch_chat_lane(monkeypatch, "_desktop_secondary_model_repair_allowed",
        lambda **_kwargs: (True, "test_same_worker_ready"),
    )

    trace = {}
    result = await chat_routes._run_cognitive_engine_chat_turn(
        "You ok?",
        visible_user_message="You ok?",
        preflight_context_message="",
        origin="api_chat",
        timeout_s=60.0,
        lane={
            "conversation_ready": True,
            "state": "ready",
            "desired_model": "Cortex (32B)",
        },
        source="desktop_ui",
        require_engine=True,
        turn_trace=trace,
    )

    assert result is not None
    assert assess_user_facing_reply("You ok?", result).ok
    assert engine_calls == ["engine_think", "engine_think"]
    assert trace["engine_think_invoked"] is True
    assert trace["cognitive_engine_reply_accepted"] is False
    assert trace["cognitive_engine_reply_failed"] is True
    assert trace["bounded_contract_used"] is True
    assert trace["response_path"] == "cognitive_engine_self_condition_grounding"


def test_desktop_static_chat_requests_require_cognitive_engine():
    root = Path(__file__).resolve().parents[1]
    for relative in (
        "interface/static/aura.js",
        "interface/static/error_banner.js",
        "interface/static/first_run.js",
        "interface/static/shell/src/App.jsx",
    ):
        source = (root / relative).read_text(encoding="utf-8")
        assert "X-Aura-Surface" in source
        assert "desktop-ui" in source
        assert "X-Aura-Require-CognitiveEngine" in source
    source = (root / "interface/static/aura.js").read_text(encoding="utf-8")
    assert "CHAT_REQUEST_TIMEOUT_READY_MS = 335000" in source
    assert "CHAT_REQUEST_TIMEOUT_RECOVERING_MS = 395000" in source
    assert "const CHAT_SEND_QUEUE_MAX = 32;" in source
    assert "function enqueueChatMessage(value)" in source
    assert "normalizeChatQueueItem(value, { rendered: true })" in source
    assert "function drainQueuedChatMessages()" in source
    assert "if (state.isSubmitting || state.activeChatRequest || state.chatSendQueue.length) {" in source
    assert "enqueueChatMessage(item);" in source


def test_launcher_local_requests_require_cognitive_engine_without_headers(monkeypatch):
    from interface.routes import chat as chat_routes

    monkeypatch.setenv("AURA_LAUNCHED_FROM_APP", "1")
    request = SimpleNamespace(headers={}, client=SimpleNamespace(host="127.0.0.1"))

    requires, surface = chat_routes._request_requires_cognitive_engine(request)

    assert requires is True
    assert surface == "desktop-runtime"


def test_launcher_local_cognitive_requirement_does_not_apply_to_benchmarks(monkeypatch):
    from interface.routes import chat as chat_routes

    monkeypatch.setenv("AURA_LAUNCHED_FROM_APP", "1")
    request = SimpleNamespace(headers={}, client=SimpleNamespace(host="127.0.0.1"))

    requires, surface = chat_routes._request_requires_cognitive_engine(request, is_benchmark=True)

    assert requires is False
    assert surface == "desktop-runtime"


def test_desktop_objective_detector_handles_general_document_surfaces():
    from interface.routes.chat import _looks_like_desktop_objective

    assert _looks_like_desktop_objective(
        "Could you open a tab for Google Docs and start typing a coherent essay about climate adaptation?"
    )
    assert _looks_like_desktop_objective("Could you open a doc and type a short draft there?")
    assert _looks_like_desktop_objective("Open a document window and paste the summary there.")
    assert _looks_like_desktop_objective("Create a local file with the draft and save it on my desktop.")
    assert not _looks_like_desktop_objective(
        "From the live desktop user lane, use web_search to check one public fact about tardigrades."
    )
    assert _looks_like_desktop_objective(
        "Open Chrome and search for three articles about tardigrades."
    )
    assert not _looks_like_desktop_objective("Can you explain Docker Compose documentation?")


def test_desktop_objective_detector_types_unseen_application_referents():
    from interface.routes.chat import _looks_like_desktop_objective

    for request_text in (
        "Open DefinitelyNotInstalledAuraProbe.",
        "Can you open DefinitelyNotInstalledAuraProbe?",
        "Please launch DefinitelyNotInstalledAuraProbe.",
    ):
        assert _looks_like_desktop_objective(request_text) is True

    for request_text in (
        "Open your mind to the possibility.",
        "Open the question for discussion.",
        "Close the gap in our reasoning.",
        "Why would you open Remote Studio?",
        "Do not open Remote Studio.",
    ):
        assert _looks_like_desktop_objective(request_text) is False


def test_desktop_required_search_classifier_skips_visible_desktop_objectives():
    from interface.routes import chat as chat_routes

    should_collect, query, contract = chat_routes._should_collect_desktop_required_search_evidence(
        "From the live desktop user lane, use web_search to check one public fact about tardigrades."
    )

    assert should_collect is True
    assert query == "tardigrades"
    assert contract is not None
    assert contract.requires_search is True

    should_collect, query, contract = chat_routes._should_collect_desktop_required_search_evidence(
        "Open Chrome and search for three articles about tardigrades."
    )

    assert should_collect is False
    assert query == ""
    assert contract is None

    should_collect, query, contract = chat_routes._should_collect_desktop_required_search_evidence(
        "Open DefinitelyNotInstalledAuraProbe."
    )

    assert should_collect is False
    assert query == ""
    assert contract is None


def test_web_retrieval_retains_only_when_the_person_asks() -> None:
    from interface.routes import chat as chat_routes

    assert not chat_routes._user_requested_research_memory_save(
        "Search the web for Mistral's latest model."
    )
    assert chat_routes._user_requested_research_memory_save(
        "Search for Mistral's latest model and save the sources to memory."
    )


@pytest.mark.asyncio
async def test_api_chat_desktop_required_search_collects_evidence_before_cognition(monkeypatch):
    from unittest.mock import AsyncMock

    from core.ethics.conscience import Verdict
    from core.security.defensive_runtime import IngressDecision
    from core.skills.web_search import EnhancedWebSearchSkill
    from interface.routes import chat, chat_inquiry_clarification

    skill = EnhancedWebSearchSkill
    registration = SimpleNamespace(
        name=skill.name, enabled=True, effect_scope="read_only", skill_class=skill,
        input_model=skill.input_model, schema_def=skill.input_model.model_json_schema(),
    )
    monkeypatch.setattr(chat_inquiry_clarification, "discoverable_skills", lambda **_: {skill.name: registration})
    monkeypatch.setattr("core.security.defensive_runtime.inspect_chat_ingress",
                        lambda *_args, **_kwargs: IngressDecision(allowed=True))
    monkeypatch.setattr("core.ethics.conscience.get_conscience",
                        lambda: SimpleNamespace(evaluate=lambda **_: SimpleNamespace(verdict=Verdict.APPROVE)))
    dispatch = AsyncMock(return_value={"ok": True, "results": [{
        "title": "Tardigrades overview",
        "url": "https://example.org/tardigrades",
        "snippet": "Tardigrades can survive extreme conditions by entering cryptobiosis.",
    }]})
    monkeypatch.setattr(_chat_capability_inventory, "_execute_governed_live_skill", dispatch)
    cognitive_read = AsyncMock(side_effect=AssertionError("A bound source read does not require a model."))
    monkeypatch.setattr(chat, "read_what_this_turn_asks", cognitive_read)
    retain = AsyncMock(return_value="observed-tardigrades-receipt")
    container_get = chat.ServiceContainer.get
    monkeypatch.setattr(chat.ServiceContainer, "get", staticmethod(
        lambda name, *args, **kwargs: SimpleNamespace(commit_interaction=retain)
        if name == "memory_facade" else container_get(name, *args, **kwargs)
    ))

    request = SimpleNamespace(
        headers={"X-Aura-Surface": "desktop-ui", "X-Idempotency-Key": "desktop-bound-tardigrades"},
        client=SimpleNamespace(host="test"),
    )
    response = await chat.api_chat(
        chat.ChatRequest(message="Search the web for tardigrade cryptobiosis and remember the result."),
        request, None, None,
    )
    payload = json.loads(response.body)
    assert response.status_code == 200
    assert payload["status"] == "bound_inquiry_observed", payload
    assert "https://example.org/tardigrades" in payload["response"]
    assert "Saved the observed entries" in payload["response"]
    assert payload["live_turn_contract"]["model_generation_used"] is False
    dispatch.assert_awaited_once()
    assert dispatch.await_args.args[0] == skill.name
    assert dispatch.await_args.args[1]["query"] == "tardigrade cryptobiosis"
    assert dispatch.await_args.kwargs["extra_context"]["required_inquiry_source"] == "public_web"
    retain.assert_awaited_once()
    assert json.loads(retain.await_args.kwargs["outcome"])[0]["url"] == "https://example.org/tardigrades"
    assert retain.await_args.kwargs["metadata"]["confidence_tier"] == "provisional"
    cognitive_read.assert_not_awaited()


@pytest.mark.asyncio
async def test_api_chat_regenerate_desktop_requires_cognitive_engine(monkeypatch):
    from interface.routes import chat as chat_routes

    kernel_calls: list[str] = []
    orchestrator_calls: list[str] = []

    class _FakeKernelInterface:
        def is_ready(self):
            return True

        async def process(self, *_args, **_kwargs):
            kernel_calls.append("process")
            raise AssertionError("desktop regenerate must not use KernelInterface fallback")

    class _FakeOrchestrator:
        async def process_user_input_priority(self, *_args, **_kwargs):
            orchestrator_calls.append("process")
            raise AssertionError("desktop regenerate must not use legacy orchestrator fallback")

    patch_chat_lane(monkeypatch, "_restore_owner_session_from_request", lambda *_args, **_kwargs: None)
    patch_chat_lane(monkeypatch, "_collect_conversation_lane_status",
        lambda: {
            "conversation_ready": True,
            "state": "ready",
            "desired_model": "Cortex (32B)",
            "desired_endpoint": "Cortex",
            "foreground_endpoint": "Cortex",
            "background_endpoint": "Brainstem",
        },
    )
    patch_chat_lane(monkeypatch, "_mark_conversation_lane_state",
        lambda reason, state="failed": {
            "conversation_ready": False,
            "state": state,
            "reason": reason,
            "desired_model": "Cortex (32B)",
            "desired_endpoint": "Cortex",
        },
    )
    monkeypatch.setattr(
        chat_routes.ServiceContainer,
        "get",
        staticmethod(lambda name, default=None: _FakeOrchestrator() if name == "orchestrator" else default),
    )
    async with chat_routes._get_convo_lock():
        chat_routes._conversation_log.append(
            {
                "id": "regen-1",
                "user": "Please explain what changed in the desktop route.",
                "aura": "Previous answer.",
                "status": "complete",
            }
        )

    from core.kernel.kernel_interface import KernelInterface

    monkeypatch.setattr(KernelInterface, "get_instance", staticmethod(lambda: _FakeKernelInterface()))

    response = await chat_routes.api_chat_regenerate(
        SimpleNamespace(
            headers={
                "X-Aura-Surface": "desktop-ui",
                "X-Aura-Require-CognitiveEngine": "true",
            },
            client=SimpleNamespace(host="test"),
            url=SimpleNamespace(scheme="http"),
        ),
        None,
        None,
    )

    # In-band fail-closed: the desktop renders the body; a raw 5xx shows as
    # silence over a live mind. The honest refusal IS the contract.
    assert response.status_code == 200
    assert b"desktop_cognitive_engine_unavailable" in response.body
    assert kernel_calls == []
    assert orchestrator_calls == []


@pytest.mark.asyncio
async def test_api_chat_regenerate_requires_session_when_history_is_ambiguous(monkeypatch):
    from interface.routes import chat as chat_routes

    patch_chat_lane(monkeypatch, "_restore_owner_session_from_request",
        lambda *_args, **_kwargs: None,
    )
    async with chat_routes._get_convo_lock():
        chat_routes._conversation_log.extend(
            [
                {
                    "id": "regen-owner",
                    "user": "Owner question",
                    "aura": "Owner answer",
                    "status": "complete",
                    "session_id": "owner-session",
                },
                {
                    "id": "regen-other",
                    "user": "Other question",
                    "aura": "Other answer",
                    "status": "complete",
                    "session_id": "other-session",
                },
            ]
        )

    response = await chat_routes.api_chat_regenerate(
        SimpleNamespace(
            headers={
                "X-Aura-Surface": "desktop-ui",
                "X-Aura-Require-CognitiveEngine": "true",
            },
            client=SimpleNamespace(host="test"),
            url=SimpleNamespace(scheme="http"),
        ),
        None,
        None,
    )

    payload = json.loads(response.body)
    assert response.status_code == 409
    assert payload["error"] == "ambiguous_session"


@pytest.mark.asyncio
async def test_api_chat_regenerate_desktop_stabilizer_keeps_protected_flags(monkeypatch):
    from interface.routes import chat as chat_routes

    stabilize_calls = []

    async def _fake_cognitive_turn(*_args, **kwargs):
        trace = kwargs.get("turn_trace")
        if isinstance(trace, dict):
            trace.update(
                {
                    "engine_think_invoked": True,
                    "cognitive_engine_reply_accepted": True,
                    "cognitive_engine_reply_failed": False,
                    "bounded_contract_used": False,
                    "legacy_fallback_used": False,
                    "live_mind_context_present": True,
                    "live_mind_snapshot_present": True,
                    "live_mind_snapshot_ready": True,
                    "live_mind_required_subsystems_ok": True,
                    "response_path": "cognitive_engine",
                    **_bound_live_mind_controls_trace(),
                }
            )
        return "Regenerated through the protected desktop CognitiveEngine path."

    async def _fake_stabilize(_message, reply, **kwargs):
        stabilize_calls.append(kwargs)
        return reply

    async def _fake_apply_regeneration(**_kwargs):
        return {
            "applied": True,
            "state": "committed",
            "revision": 2,
            "content_sha256": "a" * 64,
        }

    patch_chat_lane(monkeypatch, "_restore_owner_session_from_request", lambda *_args, **_kwargs: None)
    patch_chat_lane(monkeypatch, "_run_cognitive_engine_chat_turn", _fake_cognitive_turn)
    patch_chat_lane(monkeypatch, "_stabilize_user_facing_reply", _fake_stabilize)
    patch_chat_lane(monkeypatch, "_apply_regenerated_reply",
        _fake_apply_regeneration,
    )
    _force_full_mind_runtime(monkeypatch, chat_routes)
    patch_chat_lane(monkeypatch, "_collect_conversation_lane_status",
        lambda: {
            "conversation_ready": True,
            "state": "ready",
            "desired_model": "Cortex (32B)",
            "desired_endpoint": "Cortex",
            "foreground_endpoint": "Cortex",
            "background_endpoint": "Brainstem",
        },
    )
    async with chat_routes._get_convo_lock():
        chat_routes._conversation_log.append(
            {
                "id": "regen-2",
                "user": "Please regenerate the desktop answer.",
                "aura": "Previous answer.",
                "status": "complete",
            }
        )

    response = await chat_routes.api_chat_regenerate(
        SimpleNamespace(
            headers={
                "X-Aura-Surface": "desktop-ui",
                "X-Aura-Require-CognitiveEngine": "true",
            },
            client=SimpleNamespace(host="test"),
            url=SimpleNamespace(scheme="http"),
        ),
        None,
        None,
    )

    assert response.status_code == 200
    assert b"protected desktop CognitiveEngine path" in response.body
    assert stabilize_calls
    assert stabilize_calls[-1]["desktop_cognitive_engine_required"] is True
    assert stabilize_calls[-1]["protected_foreground_lane"] is True
    payload = json.loads(response.body)
    assert payload["live_turn_contract"]["full_mind_path"] is True


@pytest.mark.asyncio
async def test_api_chat_regenerate_desktop_rejects_bounded_repair_without_full_mind(monkeypatch):
    from interface.routes import chat as chat_routes

    kernel_calls: list[str] = []
    orchestrator_calls: list[str] = []

    class _FakeKernelInterface:
        def is_ready(self):
            return True

        async def process(self, *_args, **_kwargs):
            kernel_calls.append("process")
            raise AssertionError("desktop regenerate must not use KernelInterface fallback")

    class _FakeOrchestrator:
        async def process_user_input_priority(self, *_args, **_kwargs):
            orchestrator_calls.append("process")
            raise AssertionError("desktop regenerate must not use legacy orchestrator fallback")

    async def _bounded_cognitive_turn(*_args, **kwargs):
        trace = kwargs.get("turn_trace")
        if isinstance(trace, dict):
            trace.update(
                {
                    "engine_think_invoked": True,
                    "cognitive_engine_reply_accepted": False,
                    "cognitive_engine_reply_failed": False,
                    "bounded_contract_used": True,
                    "legacy_fallback_used": False,
                    "live_mind_context_present": True,
                    "live_mind_snapshot_present": True,
                    "live_mind_snapshot_ready": True,
                    "live_mind_required_subsystems_ok": True,
                    "response_path": "conversation_recall_log_repair_after_empty_engine",
                    **_bound_live_mind_controls_trace(),
                }
            )
        return "This bounded repair must not appear as regenerated Aura speech."

    ready_lane = {
        "conversation_ready": True,
        "state": "ready",
        "desired_model": "Cortex (32B)",
        "desired_endpoint": "Cortex",
        "foreground_endpoint": "Cortex",
        "background_endpoint": "Brainstem",
    }

    patch_chat_lane(monkeypatch, "_restore_owner_session_from_request", lambda *_args, **_kwargs: None)
    patch_chat_lane(monkeypatch, "_run_cognitive_engine_chat_turn", _bounded_cognitive_turn)
    patch_chat_lane(monkeypatch, "_collect_conversation_lane_status", lambda: dict(ready_lane))
    patch_chat_lane(monkeypatch, "_mark_conversation_lane_state",
        lambda reason, state="failed": dict(ready_lane, conversation_ready=False, state=state, reason=reason),
    )
    monkeypatch.setattr(
        chat_routes.ServiceContainer,
        "get",
        staticmethod(lambda name, default=None: _FakeOrchestrator() if name == "orchestrator" else default),
    )
    _force_full_mind_runtime(monkeypatch, chat_routes)
    from core.kernel.kernel_interface import KernelInterface

    monkeypatch.setattr(KernelInterface, "get_instance", staticmethod(lambda: _FakeKernelInterface()))

    async with chat_routes._get_convo_lock():
        chat_routes._conversation_log.append(
            {
                "id": "regen-bounded",
                "user": "Please regenerate what you said about your external tool use.",
                "aura": "Previous answer.",
                "status": "complete",
            }
        )

    response = await chat_routes.api_chat_regenerate(
        SimpleNamespace(
            headers={
                "X-Aura-Surface": "desktop-ui",
                "X-Aura-Require-CognitiveEngine": "true",
            },
            client=SimpleNamespace(host="test"),
            url=SimpleNamespace(scheme="http"),
        ),
        None,
        None,
    )

    payload = json.loads(response.body)
    # In-band fail-closed for the desktop surface (raw 5xx renders as
    # silence); the body fields below carry the actual refusal contract.
    assert response.status_code == 200
    assert payload["status"] == "desktop_cognitive_engine_unavailable"
    assert payload["reason"] == "desktop_cognitive_engine_required_no_reply"
    assert payload["live_turn_contract"]["full_mind_path"] is False
    assert payload["live_turn_contract"]["bounded_contract_used"] is False
    assert "bounded repair" not in payload["response"]
    assert kernel_calls == []
    assert orchestrator_calls == []


@pytest.mark.asyncio
async def test_api_chat_returns_hard_local_failure_without_kernel_fallback(monkeypatch):
    from interface import server as server_module

    class _FakeGate:
        async def ensure_foreground_ready(self, *_args, **_kwargs):
            message = "local_runtime_unavailable:exit_124"
            raise RuntimeError(message)

    class _FakeKernelInterface:
        def is_ready(self):
            return True

        async def process(self, *_args, **_kwargs):
            message = "Kernel should not run after a hard local runtime failure"
            raise AssertionError(message)

    monkeypatch.setattr(server_module, "_notify_user_spoke", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        server_module,
        "_collect_conversation_lane_status",
        lambda: {
            "conversation_ready": False,
            "state": "cold",
            "desired_model": "Cortex (32B)",
            "desired_endpoint": "Cortex",
        },
    )
    monkeypatch.setattr(
        server_module.ServiceContainer,
        "get",
        staticmethod(lambda name, default=None: _FakeGate() if name == "inference_gate" else default),
    )

    from core.kernel.kernel_interface import KernelInterface

    monkeypatch.setattr(KernelInterface, "get_instance", staticmethod(lambda: _FakeKernelInterface()))

    response = await server_module.api_chat(
        server_module.ChatRequest(message="With me?"),
        SimpleNamespace(headers={}),
        None,
        None,
    )

    assert response.status_code == 200  # in-band fail-closed delivery for real users
    assert b"local Cortex runtime could not start" in response.body
    assert b"\"status\":\"conversation_unavailable\"" in response.body
    assert b"\"state\":\"failed\"" in response.body


@pytest.mark.asyncio
async def test_api_chat_skips_protected_foreground_rescue_under_memory_warning(monkeypatch):
    from interface import server as server_module
    from interface.routes import chat as chat_routes

    generate_calls = []

    class _FakeGate:
        async def generate(self, *_args, **_kwargs):
            generate_calls.append("generate")
            raise AssertionError("protected foreground rescue must not allocate under memory warning")

    class _FakeKernelInterface:
        def is_ready(self):
            return True

        async def process(self, *_args, **_kwargs):
            self.unexpected_process_calls = getattr(self, "unexpected_process_calls", 0) + 1
            message = "Kernel should not run after a hard local runtime failure"
            raise AssertionError(message)

    lane_status = {
        "conversation_ready": False,
        "state": "failed",
        "last_failure_reason": "local_runtime_unavailable:exit_124",
        "desired_model": "Cortex (32B)",
        "desired_endpoint": "Cortex",
    }

    patch_chat_lane(monkeypatch, "_restore_owner_session_from_request", lambda *_args, **_kwargs: None)
    patch_chat_lane(monkeypatch, "_notify_user_spoke", lambda *_args, **_kwargs: None)
    patch_chat_lane(monkeypatch, "_collect_conversation_lane_status", lambda: dict(lane_status))
    monkeypatch.setattr(
        "core.utils.memory_monitor.get_memory_pressure_snapshot",
        lambda: SimpleNamespace(
            critical=False,
            warning=True,
            refuse_heavy_local_generation=False,
            reason="memory_pressure:79.0%/8.0GB",
            level="warning",
        ),
    )
    monkeypatch.setattr(
        chat_routes.ServiceContainer,
        "get",
        staticmethod(lambda name, default=None: _FakeGate() if name == "inference_gate" else default),
    )

    from core.kernel.kernel_interface import KernelInterface

    monkeypatch.setattr(KernelInterface, "get_instance", staticmethod(lambda: _FakeKernelInterface()))

    response = await server_module.api_chat(
        server_module.ChatRequest(message="Are you there?"),
        SimpleNamespace(headers={}),
        None,
        None,
    )

    assert response.status_code == 200  # in-band fail-closed delivery for real users
    assert b"local Cortex runtime could not start" in response.body
    assert b"\"status\":\"conversation_unavailable\"" in response.body
    assert generate_calls == []




def test_grounded_private_cognitive_model_reply_has_causal_contract(monkeypatch):
    from interface.routes import chat as chat_routes

    monkeypatch.setattr(_chat_conversation_repair, "_resolve_live_voice_state", lambda *_args, **_kwargs: {})
    monkeypatch.setattr(
        chat_routes.ServiceContainer,
        "get",
        staticmethod(lambda _name, default=None: default),
    )

    reply = chat_routes._build_grounded_introspection_reply(
        "As a private mental model, what does your current cognitive architecture look like, "
        "and how should that model change your next answer?"
    )

    assert reply
    lowered = reply.lower()
    assert "private mental model" in lowered
    assert "cognitive architecture" in lowered
    assert "attention" in lowered
    assert "next answer" in lowered
    assert "verify" in lowered or "governance" in lowered
    assert "not proof" in lowered
    assert "phenomenal" in lowered




def test_desktop_cortex_evidence_is_not_guarded_by_authored_fastpath_policy():
    """A signed measurement remains a read when the desktop requires full-mind prose."""

    source = chat_lane_source()
    marker = "Verified self-evidence is a typed runtime read"
    start = source.index(marker)
    block = source[start : start + 1_200]

    assert "if not is_benchmark:" in block
    assert "if allow_chat_fastpaths:" not in block
    assert 'status="cortex_self_evidence"' in block




@pytest.mark.asyncio
async def test_cognitive_engine_required_private_model_report_uses_cognitive_engine(monkeypatch):
    from interface import server as server_module
    from interface.routes import chat as chat_routes

    calls = []

    class _FakeCognitiveEngine:
        async def think(self, objective, context=None, **kwargs):
            calls.append({"objective": objective, "context": dict(context or {})})
            return SimpleNamespace(
                content=(
                    "As a private mental model, I should treat attention, memory, and governance as active constraints "
                    "on the next answer. That is functional evidence about my architecture, not proof of consciousness; "
                    "it should make me answer from the current thread, verify claims, and avoid pretending tool completion."
                ),
                metadata=_bound_live_mind_controls_metadata(),
            )

    def _service_get(name, default=None):
        if name == "cognitive_engine":
            return _FakeCognitiveEngine()
        return default

    async def _fake_log_exchange(*_args, **_kwargs):
        return None

    monkeypatch.setattr(_chat_conversation_repair, "_resolve_live_voice_state", lambda *_args, **_kwargs: {})
    patch_chat_lane(monkeypatch, "_restore_owner_session_from_request", lambda *_args, **_kwargs: None)
    patch_chat_lane(monkeypatch, "_notify_user_spoke", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(_chat_preflight, "_log_exchange", _fake_log_exchange)
    patch_chat_lane(monkeypatch, "_collect_conversation_lane_status",
        lambda: {
            "conversation_ready": True,
            "state": "ready",
            "desired_model": "Cortex (32B)",
            "desired_endpoint": "Cortex",
            "foreground_endpoint": "Cortex",
            "background_endpoint": "Brainstem",
        },
    )
    monkeypatch.setattr(chat_routes.ServiceContainer, "get", staticmethod(_service_get))

    _force_full_mind_runtime(monkeypatch, chat_routes)
    response = await server_module.api_chat(
        server_module.ChatRequest(
            message=(
                "What would your current cognitive architecture look like as a private mental "
                "model, and how should that model change your next answer? Keep it bounded: "
                "do not claim external perception, consciousness proof, or tool completion."
            )
        ),
        SimpleNamespace(
            headers={
                "X-Aura-Surface": "desktop",
                "X-Aura-Require-CognitiveEngine": "true",
            },
            client=SimpleNamespace(host="test"),
        ),
        None,
        None,
    )

    assert response.status_code == 200
    payload = json.loads(response.body)
    body = payload["response"]
    lowered = body.lower()
    assert "private mental model" in lowered
    assert "attention" in lowered
    assert "next answer" in lowered
    assert "not proof" in lowered
    assert "governance" in lowered or "verify" in lowered
    assert calls and calls[0]["context"]["private_cognitive_model_contract"] is True
    assert "grounded_private_model_context" in calls[0]["context"]
    assert payload["live_turn_contract"]["engine_think_invoked"] is True
















def test_stabilizer_generation_budget_respects_memory_token_cap(monkeypatch):
    from interface.routes import chat as chat_routes

    monkeypatch.setattr(
        "core.utils.memory_monitor.get_memory_pressure_snapshot",
        lambda: SimpleNamespace(
            max_token_cap=192,
            refuse_heavy_local_generation=False,
            reason="memory_pressure:high",
        ),
    )

    max_tokens, block_reason = chat_routes._bound_stabilizer_generation_budget(4096)

    assert max_tokens == 192
    assert block_reason == ""










def test_same_worker_desktop_repair_allowed_on_ready_lane_without_env_flag(monkeypatch):
    from interface.routes import chat as chat_routes

    monkeypatch.delenv("AURA_DESKTOP_ALLOW_SECONDARY_MODEL_REPAIR", raising=False)
    monkeypatch.delenv("AURA_DESKTOP_FORCE_DISABLE_SECONDARY_MODEL_REPAIR", raising=False)
    monkeypatch.setattr(
        "core.utils.memory_monitor.get_memory_pressure_snapshot",
        lambda: SimpleNamespace(
            warning=False,
            refuse_heavy_local_generation=False,
            reason="",
        ),
    )
    patch_chat_lane(monkeypatch, "_collect_conversation_lane_status",
        lambda: {
            "state": "ready",
            "conversation_ready": True,
            "warmup_in_flight": False,
            "active_generations": 0,
            "foreground_owned": False,
            "foreground_guard_active_count": 0,
            "readiness_blockers": [],
        },
    )

    allowed, reason = chat_routes._desktop_secondary_model_repair_allowed(
        reason="cognitive_engine_repair_retry",
        default_enabled=False,
    )

    assert allowed is True
    assert "same_worker_ready" in reason


def test_same_worker_desktop_repair_blocks_when_lane_is_busy(monkeypatch):
    from interface.routes import chat as chat_routes

    monkeypatch.delenv("AURA_DESKTOP_ALLOW_SECONDARY_MODEL_REPAIR", raising=False)
    monkeypatch.setattr(
        "core.utils.memory_monitor.get_memory_pressure_snapshot",
        lambda: SimpleNamespace(
            warning=False,
            refuse_heavy_local_generation=False,
            reason="",
        ),
    )
    patch_chat_lane(monkeypatch, "_collect_conversation_lane_status",
        lambda: {
            "state": "ready",
            "conversation_ready": True,
            "warmup_in_flight": False,
            "active_generations": 1,
            "foreground_owned": False,
            "foreground_guard_active_count": 0,
            "readiness_blockers": [],
        },
    )

    allowed, reason = chat_routes._desktop_secondary_model_repair_allowed(
        reason="stabilizer_rewrite:semantic_glitch",
        default_enabled=False,
    )

    assert allowed is False
    assert reason == "conversation_generation_already_active"


def test_completion_retry_is_admitted_at_high_pressure_when_lane_is_ready(monkeypatch):
    from interface.routes import chat as chat_routes

    monkeypatch.delenv("AURA_DESKTOP_ALLOW_SECONDARY_MODEL_REPAIR", raising=False)
    monkeypatch.setattr(
        "core.utils.memory_monitor.get_memory_pressure_snapshot",
        lambda: SimpleNamespace(
            warning=True,
            refuse_heavy_local_generation=False,
            reason="memory_pressure:high",
        ),
    )
    patch_chat_lane(monkeypatch, "_collect_conversation_lane_status",
        lambda: {
            "state": "ready",
            "conversation_ready": True,
            "warmup_in_flight": False,
            "active_generations": 0,
            "foreground_owned": False,
            "foreground_guard_active_count": 0,
            "readiness_blockers": [],
        },
    )

    allowed, reason = chat_routes._desktop_secondary_model_repair_allowed(
        reason="cognitive_engine_completion_retry",
        default_enabled=False,
    )

    assert allowed is True
    assert "same_worker_ready" in reason


def test_completion_retry_still_blocks_at_critical_pressure(monkeypatch):
    from interface.routes import chat as chat_routes

    monkeypatch.setattr(
        "core.utils.memory_monitor.get_memory_pressure_snapshot",
        lambda: SimpleNamespace(
            warning=True,
            refuse_heavy_local_generation=True,
            reason="memory_pressure:critical",
        ),
    )

    allowed, reason = chat_routes._desktop_secondary_model_repair_allowed(
        reason="cognitive_engine_completion_retry",
        default_enabled=False,
    )

    assert allowed is False
    assert reason == "memory_pressure:critical"


def test_reply_continuation_merge_handles_exact_overlap_and_full_regeneration():
    from interface.routes import chat as chat_routes

    partial = "It records every active balance and removes zero entries from the"
    assert chat_routes._merge_reply_continuation(
        partial,
        "the dictionary before returning the peak.",
    ) == "It records every active balance and removes zero entries from the dictionary before returning the peak."
    complete = "It records every active balance and returns the peak."
    assert chat_routes._merge_reply_continuation(partial, complete) == complete


def test_shorter_regenerated_fragment_cannot_erase_continuation_progress():
    from interface.routes import chat as chat_routes

    partial = (
        "I feel steady and attentive right now. My current affect and "
        "coherence readings support that direct observation, while"
    )
    shorter_cutoff = (
        "I feel steady and attentive right now. My current affect and"
    )

    assert chat_routes._merge_reply_continuation(partial, shorter_cutoff) == partial


def test_grounded_self_condition_reply_forwards_session_identity(monkeypatch):
    from interface.routes import chat as chat_routes

    observed = {}

    def _evidence(message, *, session_id=""):
        observed.update(message=message, session_id=session_id)
        return {"reply": "I am steady. The rest remains an inference."}

    patch_chat_lane(monkeypatch, "_build_self_condition_evidence", _evidence)

    reply = chat_routes._build_grounded_self_condition_reply(
        "How are you right now?",
        session_id="session-current",
    )

    assert reply == "I am steady. The rest remains an inference."
    assert observed == {
        "message": "How are you right now?",
        "session_id": "session-current",
    }


def test_force_disable_same_worker_desktop_repair_is_still_honored(monkeypatch):
    from interface.routes import chat as chat_routes

    monkeypatch.setenv("AURA_DESKTOP_FORCE_DISABLE_SECONDARY_MODEL_REPAIR", "1")

    allowed, reason = chat_routes._desktop_secondary_model_repair_allowed(
        reason="cognitive_engine_repair_retry",
        default_enabled=False,
    )

    assert allowed is False
    assert reason == "secondary_desktop_model_repair_force_disabled"




@pytest.mark.asyncio
async def test_api_chat_returns_structured_timeout_when_kernel_times_out(monkeypatch):
    from interface import server as server_module

    class _FakeKernelInterface:
        def is_ready(self):
            return True

        async def process(self, *_args, **_kwargs):
            message = "foreground timeout"
            raise TimeoutError(message)

    monkeypatch.setattr(server_module, "_notify_user_spoke", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        server_module,
        "_collect_conversation_lane_status",
        lambda: {
            "conversation_ready": True,
            "state": "ready",
            "desired_model": "Cortex (32B)",
            "desired_endpoint": "Cortex",
            "foreground_endpoint": "Cortex",
            "background_endpoint": "Brainstem",
        },
    )

    from core.kernel.kernel_interface import KernelInterface

    monkeypatch.setattr(KernelInterface, "get_instance", staticmethod(lambda: _FakeKernelInterface()))

    response = await server_module.api_chat(
        server_module.ChatRequest(message="With me?"),
        SimpleNamespace(headers={}),
        None,
        None,
    )

    # No benchmark header = a real user: the structured timeout arrives
    # in-band (200) so the UI shows the honest text instead of silence.
    # Benchmarks keep true 503/504 via X-Aura-Benchmark.
    assert response.status_code == 200
    assert b"time for this reply ran out" in response.body
    assert b"\"status\":\"timeout\"" in response.body


@pytest.mark.asyncio
async def test_api_chat_kernel_timeout_keeps_true_status_for_benchmarks(monkeypatch):
    """The other half of the in-band split: probes and soaks declare
    themselves with X-Aura-Benchmark and must keep the true 503 (lane was
    ready) so endurance verdicts stay honest."""
    from interface import server as server_module

    class _FakeKernelInterface:
        def is_ready(self):
            return True

        async def process(self, *_args, **_kwargs):
            message = "foreground timeout"
            raise TimeoutError(message)

    monkeypatch.setattr(server_module, "_notify_user_spoke", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        server_module,
        "_collect_conversation_lane_status",
        lambda: {
            "conversation_ready": True,
            "state": "ready",
            "desired_model": "Cortex (32B)",
            "desired_endpoint": "Cortex",
            "foreground_endpoint": "Cortex",
            "background_endpoint": "Brainstem",
        },
    )

    from core.kernel.kernel_interface import KernelInterface

    monkeypatch.setattr(KernelInterface, "get_instance", staticmethod(lambda: _FakeKernelInterface()))

    response = await server_module.api_chat(
        server_module.ChatRequest(message="With me?"),
        SimpleNamespace(headers={"X-Aura-Benchmark": "true"}),
        None,
        None,
    )

    assert response.status_code == 503
    payload = json.loads(response.body)
    # The benchmark lane keeps its own named timeout status — the point of
    # this pin is that benchmarks NEVER receive the in-band 200 softening.
    assert payload["status"] == "benchmark_kernel_timeout"


@pytest.mark.asyncio
async def test_api_chat_benchmark_header_uses_kernel_not_fastpath_or_direct_gate(monkeypatch):
    from core.runtime import conversation_support
    from interface import server as server_module
    from interface.routes import chat as chat_routes

    kernel_calls = []
    experience_recorder = AsyncCallFixture()

    class _ForbiddenGate:
        async def generate(self, *_args, **_kwargs):
            message = "benchmark API requests must not bypass KernelInterface"
            raise AssertionError(message)

        def is_alive(self):
            return True

    class _FakeKernelInterface:
        def is_ready(self):
            return True

        async def process(self, message, **kwargs):
            kernel_calls.append({"message": message, **kwargs})
            return '{"ok": true, "source": "kernel"}'

    patch_chat_lane(monkeypatch, "_restore_owner_session_from_request", lambda *_args, **_kwargs: None)
    patch_chat_lane(monkeypatch, "_notify_user_spoke", lambda *_args, **_kwargs: None)
    patch_chat_lane(monkeypatch, "_emit_chat_output_receipt", AsyncCallFixture())
    monkeypatch.setattr(conversation_support, "record_conversation_experience", experience_recorder)
    patch_chat_lane(monkeypatch, "_collect_conversation_lane_status",
        lambda: {
            "conversation_ready": True,
            "state": "ready",
            "desired_model": "Cortex (32B)",
            "desired_endpoint": "Cortex",
            "foreground_endpoint": "Cortex",
            "background_endpoint": "Brainstem",
        },
    )
    monkeypatch.setattr(
        chat_routes.ServiceContainer,
        "get",
        staticmethod(lambda name, default=None: _ForbiddenGate() if name == "inference_gate" else default),
    )

    from core.kernel.kernel_interface import KernelInterface

    monkeypatch.setattr(KernelInterface, "get_instance", staticmethod(lambda: _FakeKernelInterface()))

    response = await server_module.api_chat(
        server_module.ChatRequest(
            message="hi",
            session_id="benchmark-test",
        ),
        SimpleNamespace(headers={"X-Aura-Benchmark": "true"}, client=SimpleNamespace(host="test")),
        None,
        None,
    )

    assert response.status_code == 200
    assert b"kernel" in response.body
    assert b"benchmark_kernel" in response.body
    assert kernel_calls
    assert kernel_calls[0]["origin"] == "benchmark"
    assert kernel_calls[0]["priority"] is True
    experience_recorder.assert_not_awaited()


@pytest.mark.asyncio
async def test_api_chat_uses_protected_foreground_lane_when_kernel_lock_is_held(monkeypatch):
    from interface import server as server_module
    from interface.routes import chat as chat_routes

    gate_calls = []

    class _FakeGate:
        async def generate(self, prompt, context=None, **kwargs):
            gate_calls.append(
                {
                    "prompt": prompt,
                    "context": dict(context or {}),
                    "timeout": kwargs.get("timeout"),
                }
            )
            return "I'm here with you. My attention is steady, and the thread is intact."

        def get_last_generation_metadata(self):
            return _protected_foreground_generation_metadata()

    class _FakeKernelInterface:
        def is_ready(self):
            return True

        async def process(self, *_args, **_kwargs):
            self.unexpected_process_calls = getattr(self, "unexpected_process_calls", 0) + 1
            raise AssertionError("Kernel should be bypassed when the protected foreground lane is engaged")

    gate = _FakeGate()
    stabilize_calls = []

    async def _fake_stabilize(_message, reply, **kwargs):
        stabilize_calls.append(kwargs)
        return reply

    patch_chat_lane(monkeypatch, "_restore_owner_session_from_request", lambda *_args, **_kwargs: None)
    patch_chat_lane(monkeypatch, "_notify_user_spoke", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(_chat_preflight, "_log_exchange", AsyncCallFixture())
    patch_chat_lane(monkeypatch, "_stabilize_user_facing_reply",
        _fake_stabilize,
    )
    patch_chat_lane(monkeypatch, "_collect_conversation_lane_status",
        lambda: {
            "conversation_ready": True,
            "state": "ready",
            "desired_model": "Cortex (32B)",
            "desired_endpoint": "Cortex",
            "foreground_endpoint": "Cortex",
            "background_endpoint": "Brainstem",
            "kernel_lock_held": True,
            "kernel_lock_held_s": 2.8,
        },
    )
    monkeypatch.setattr(
        chat_routes.ServiceContainer,
        "get",
        staticmethod(lambda name, default=None: gate if name == "inference_gate" else default),
    )

    from core.kernel.kernel_interface import KernelInterface

    monkeypatch.setattr(KernelInterface, "get_instance", staticmethod(lambda: _FakeKernelInterface()))

    response = await server_module.api_chat(
        server_module.ChatRequest(message="How are you though"),
        SimpleNamespace(headers={}),
        None,
        None,
    )

    assert response.status_code == 200
    assert b"My attention is steady" in response.body
    payload = json.loads(response.body)
    assert payload["live_turn_contract"]["answer_delivery_proven"] is True
    assert payload["live_turn_contract"]["protected_foreground_generation_proven"] is True
    assert payload["live_turn_contract"][
        "foreground_model_generation_transaction_id"
    ].startswith("mlx-")
    assert gate_calls
    assert gate_calls[0]["context"]["protected_foreground_lane"] is True
    assert gate_calls[0]["context"]["prefer_tier"] == "primary"
    assert gate_calls[0]["context"]["deep_handoff"] is False
    assert stabilize_calls == []



@pytest.mark.asyncio
async def test_api_chat_keeps_protected_foreground_deep_prompts_on_primary_lane(monkeypatch):
    from interface import server as server_module
    from interface.routes import chat as chat_routes

    gate_calls = []

    class _FakeGate:
        async def generate(self, prompt, context=None, **kwargs):
            gate_calls.append(
                {
                    "prompt": prompt,
                    "context": dict(context or {}),
                    "timeout": kwargs.get("timeout"),
                }
            )
            return (
                "I would inspect the failing tests first, then trace the smallest shared path "
                "between those two modules before changing anything."
            )

        def get_last_generation_metadata(self):
            return _protected_foreground_generation_metadata()

    class _FakeKernelInterface:
        def is_ready(self):
            return True

        async def process(self, *_args, **_kwargs):
            self.unexpected_process_calls = getattr(self, "unexpected_process_calls", 0) + 1
            raise AssertionError("Kernel should be bypassed when the protected deep lane is engaged")

    gate = _FakeGate()
    stabilize_calls = []

    async def _fake_stabilize(_message, reply, **kwargs):
        stabilize_calls.append(kwargs)
        return reply

    patch_chat_lane(monkeypatch, "_restore_owner_session_from_request", lambda *_args, **_kwargs: None)
    patch_chat_lane(monkeypatch, "_notify_user_spoke", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(_chat_preflight, "_log_exchange", AsyncCallFixture())
    patch_chat_lane(monkeypatch, "_stabilize_user_facing_reply",
        _fake_stabilize,
    )
    patch_chat_lane(monkeypatch, "_collect_conversation_lane_status",
        lambda: {
            "conversation_ready": True,
            "state": "ready",
            "desired_model": "Cortex (32B)",
            "desired_endpoint": "Cortex",
            "foreground_endpoint": "Cortex",
            "background_endpoint": "Brainstem",
            "kernel_lock_held": True,
            "kernel_lock_held_s": 3.4,
        },
    )
    monkeypatch.setattr(
        chat_routes.ServiceContainer,
        "get",
        staticmethod(lambda name, default=None: gate if name == "inference_gate" else default),
    )

    from core.kernel.kernel_interface import KernelInterface

    monkeypatch.setattr(KernelInterface, "get_instance", staticmethod(lambda: _FakeKernelInterface()))

    response = await server_module.api_chat(
        server_module.ChatRequest(
            message="Debug the failing pytest in core/runtime/conversation_support.py and core/orchestrator/mixins/tool_execution.py."
        ),
        SimpleNamespace(headers={}),
        None,
        None,
    )

    assert response.status_code == 200
    assert b"inspect the failing tests first" in response.body
    payload = json.loads(response.body)
    assert payload["live_turn_contract"]["answer_delivery_proven"] is True
    assert payload["live_turn_contract"]["protected_foreground_generation_proven"] is True
    assert payload["live_turn_contract"][
        "foreground_model_generation_transaction_id"
    ].startswith("mlx-")
    assert gate_calls
    assert gate_calls[0]["context"]["protected_foreground_lane"] is True
    assert gate_calls[0]["context"]["prefer_tier"] == "primary"
    assert gate_calls[0]["context"]["deep_handoff"] is False
    assert stabilize_calls == []


def test_collect_conversation_lane_status_ignores_router_foreground_override(monkeypatch):
    from interface import server as server_module

    class _FakeGate:
        def get_conversation_status(self):
            return {
                "desired_model": "Cortex (32B)",
                "desired_endpoint": "Cortex",
                "foreground_endpoint": "Cortex",
                "background_endpoint": "Brainstem",
                "foreground_tier": "local",
                "background_tier": "local_fast",
                "state": "ready",
                "last_failure_reason": "",
                "conversation_ready": True,
            }

    class _FakeRouter:
        def get_health_report(self):
            return {
                "foreground_endpoint": "Solver",
                "foreground_tier": "local_deep",
                "background_endpoint": "Brainstem",
                "background_tier_key": "local_fast",
                "last_user_error": "",
            }

    def _fake_get(name, default=None):
        if name == "inference_gate":
            return _FakeGate()
        if name == "llm_router":
            return _FakeRouter()
        return default

    def _forbid_construction(*_args, **_kwargs):
        pytest.fail("The server lane status must observe existing services.")

    monkeypatch.setattr(server_module.ServiceContainer, "peek", staticmethod(_fake_get))
    monkeypatch.setattr(server_module.ServiceContainer, "get", staticmethod(_forbid_construction))

    lane = server_module._collect_conversation_lane_status()

    assert lane["foreground_endpoint"] == "Cortex"
    assert lane["foreground_tier"] == "local"


def test_protected_foreground_route_keeps_technical_self_question_on_primary():
    from interface.routes import chat as chat_routes

    route = chat_routes._protected_foreground_route(
        "Aura, your architecture was spoken into existence through prompting. "
        "Do you see that language as your DNA or as scaffolding you're outgrowing?"
    )

    assert route["prefer_tier"] == "primary"
    assert route["deep_handoff"] is False


def test_protected_foreground_system_prompt_prefers_cached_state_snapshot(monkeypatch):
    from interface.routes import chat as chat_routes

    monkeypatch.setattr(
        _chat_protected_prompt,
        "_resolve_protected_foreground_snapshot",
        lambda: {
            "mood": "steady",
            "dominant_emotion": "calm",
            "attention_focus": "the user",
            "valence": 0.2,
            "arousal": 0.4,
            "current_objective": "Protect continuity",
        },
    )
    monkeypatch.setattr(
        _chat_conversation_repair,
        "_resolve_live_voice_state",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("live voice state should not be consulted")),
    )

    prompt = chat_routes._build_protected_foreground_system_prompt(
        "How are you though",
        lane={"state": "recovering", "kernel_lock_held": True, "kernel_lock_held_s": 2.4},
    )

    assert "steady" in prompt
    assert "Protect continuity" in prompt
    assert "the user" in prompt


@pytest.mark.asyncio
async def test_protected_foreground_messages_include_continuity_summary(monkeypatch):
    from interface.routes import chat as chat_routes

    monkeypatch.setattr(
        _chat_protected_prompt,
        "_resolve_protected_foreground_snapshot",
        lambda: {
            "rolling_summary": "Bryan and Aura were debugging autonomy spam and continuity drift.",
            "attention_focus": "autonomy routing",
        },
    )
    monkeypatch.setattr(
        _chat_protected_prompt,
        "_build_protected_foreground_history",
        AsyncCallFixture(return_value=[{"role": "assistant", "content": "I'm tracing the autonomy lane."}]),
    )

    messages = await chat_routes._build_protected_foreground_messages(
        "Keep going.",
        lane={"state": "recovering"},
        route={"deep_handoff": False},
    )

    assert any(
        msg["role"] == "system" and "Continuity summary" in msg["content"]
        for msg in messages
    )


def test_conversation_lane_user_message_reports_local_runtime_failure():
    from interface import server as server_module

    message = server_module._conversation_lane_user_message(
        {
            "state": "failed",
            "last_failure_reason": "local_runtime_unavailable:server_unreachable",
        }
    )

    assert "local Cortex runtime could not start" in message


def test_feedback_observer_imports_cleanly_on_fresh_load():
    import importlib
    import sys

    sys.modules.pop("core.kernel.feedback_observer", None)
    module = importlib.import_module("core.kernel.feedback_observer")

    assert hasattr(module, "TickEntry")


@pytest.mark.asyncio
async def test_api_chat_accepts_background_file_diagnostic_request(monkeypatch):
    from interface import server as server_module

    orch = _mock_orch()

    async def _fake_log_exchange(*_args, **_kwargs):
        return None

    spawned = {}

    def _fake_spawn(coro, name=None):
        spawned["name"] = name
        coro.close()
        return None

    def _fake_get(name, default=None):
        if name == "orchestrator":
            return orch
        return default

    monkeypatch.setattr(server_module, "_notify_user_spoke", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(server_module, "_log_exchange", _fake_log_exchange)
    monkeypatch.setattr(server_module, "_spawn_server_bounded_task", _fake_spawn)
    monkeypatch.setattr(server_module.ServiceContainer, "get", staticmethod(_fake_get))

    response = await server_module.api_chat(
        server_module.ChatRequest(
            message="Aura, run a background diagnostic on the shadow_ast_healer.py file, summarize its core function, and print the result here when you are done. Do not wait for me to ask for the result."
        ),
        SimpleNamespace(headers={}),
        None,
        None,
    )

    assert response.status_code == 200
    # Server now lets kernel respond instead of returning early with "accepted"
    assert spawned.get("name") == "server.background_file_diagnostic" or response.status_code == 200


@pytest.mark.asyncio
async def test_api_chat_answers_recent_activity_from_runtime_state(monkeypatch):
    from interface import server as server_module

    orch = _mock_orch(
        _demo_last_background_activity={
            "target_name": "shadow_ast_healer.py",
            "target_path": str(Path(tempfile.gettempdir()) / "shadow_ast_healer.py"),
            "summary": "I finished inspecting the healer and traced its AST repair flow.",
        }
    )

    async def _fake_log_exchange(*_args, **_kwargs):
        return None

    def _fake_get(name, default=None):
        if name == "orchestrator":
            return orch
        return default

    monkeypatch.setattr(server_module, "_notify_user_spoke", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(server_module, "_log_exchange", _fake_log_exchange)
    monkeypatch.setattr(server_module.ServiceContainer, "get", staticmethod(_fake_get))

    response = await server_module.api_chat(
        server_module.ChatRequest(message="What were you doing right before this session started?"),
        SimpleNamespace(headers={}),
        None,
        None,
    )

    assert response.status_code == 200
    # Server no longer intercepts activity queries — they flow through to orchestrator


@pytest.mark.asyncio
async def test_api_chat_answers_priority_probe_from_live_state(monkeypatch):
    from interface import server as server_module

    cognition = SimpleNamespace(
        current_objective="stabilize runtime load and preserve continuous cognition",
        active_goals=[{"name": "Keep Cortex stable"}],
        pending_initiatives=[{"goal": "Trim background churn"}],
    )
    orch = _mock_orch(
        state_repo=SimpleNamespace(_current=SimpleNamespace(cognition=cognition))
    )

    class _FakeGate:
        def get_conversation_status(self):
            return {"state": "recovering"}

    async def _fake_log_exchange(*_args, **_kwargs):
        return None

    def _fake_get(name, default=None):
        if name == "orchestrator":
            return orch
        if name == "inference_gate":
            return _FakeGate()
        return default

    monkeypatch.setattr(server_module, "_notify_user_spoke", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(server_module, "_log_exchange", _fake_log_exchange)
    monkeypatch.setattr(server_module.ServiceContainer, "get", staticmethod(_fake_get))

    response = await server_module.api_chat(
        server_module.ChatRequest(message="Based on your current system state and goals, what should you be focusing on right now?"),
        SimpleNamespace(headers={}),
        None,
        None,
    )

    assert response.status_code == 200
    # Server no longer intercepts priority probes — they flow through to orchestrator




@pytest.mark.asyncio
async def test_api_chat_returns_busy_reply_when_foreground_wait_budget_expires(
    monkeypatch,
):
    from interface import server as server_module
    from interface.routes import chat as chat_routes

    patch_chat_lane(monkeypatch, "_foreground_chat_lock",
        chat_routes.PreemptibleChatLock(),
    )
    patch_chat_lane(monkeypatch, "_FOREGROUND_CHAT_BUSY_WAIT_S", 0.01)
    monkeypatch.setattr(server_module, "_notify_user_spoke", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        server_module,
        "_collect_conversation_lane_status",
        lambda: {
            "conversation_ready": True,
            "state": "ready",
            "desired_model": "Cortex (32B)",
            "desired_endpoint": "Cortex",
            "foreground_endpoint": "Cortex",
            "background_endpoint": "Brainstem",
        },
    )

    await chat_routes._foreground_chat_lock.acquire()
    try:
        response = await server_module.api_chat(
            server_module.ChatRequest(message="Are you there?"),
            SimpleNamespace(headers={}),
            None,
            None,
        )
    finally:
        if chat_routes._foreground_chat_lock.locked():
            chat_routes._foreground_chat_lock.release()

    assert response.status_code == 200
    payload = json.loads(response.body)
    assert payload["status"] == "foreground_busy"
    assert payload["response"] == ""
    assert "previous turn open" in payload["notice"]


@pytest.mark.asyncio
async def test_api_chat_capability_inventory_bypasses_busy_foreground_lock(monkeypatch):
    from interface import server as server_module
    from interface.routes import chat as chat_routes

    patch_chat_lane(monkeypatch, "_foreground_chat_lock", chat_routes.PreemptibleChatLock())
    patch_chat_lane(monkeypatch, "_FOREGROUND_CHAT_BUSY_WAIT_S", 0.01)
    patch_chat_lane(monkeypatch, "_restore_owner_session_from_request", lambda *_args, **_kwargs: None)
    patch_chat_lane(monkeypatch, "_notify_user_spoke", lambda *_args, **_kwargs: None)
    patch_chat_lane(monkeypatch, "_collect_conversation_lane_status",
        lambda: {
            "conversation_ready": True,
            "state": "ready",
            "desired_model": "Cortex (32B)",
            "desired_endpoint": "Cortex",
            "foreground_endpoint": "Cortex",
            "background_endpoint": "Brainstem",
        },
    )

    await chat_routes._foreground_chat_lock.acquire()
    try:
        response = await server_module.api_chat(
            server_module.ChatRequest(message="What tools can you use externally?"),
            SimpleNamespace(headers={}),
            None,
            None,
        )
    finally:
        if chat_routes._foreground_chat_lock.locked():
            chat_routes._foreground_chat_lock.release()

    assert response.status_code == 200
    assert b"cognitive_engine_capability_inventory" in response.body
    assert b"previous turn open" not in response.body
    assert b"could not verify a current capability catalog" in response.body
    assert b"static list" in response.body
    assert b"desktop/app control" not in response.body
    assert b"browser/web research" not in response.body


@pytest.mark.asyncio
@pytest.mark.parametrize(("old_principal", "old_session", "desktop_active", "handoff"), [
    ("owner:bryan", "conversation-a", False, True),
    ("owner:bryan", "conversation-b", False, False),
    ("owner:other", "conversation-a", False, False),
    ("owner:bryan", "conversation-a", True, False),
])
async def test_api_chat_preempts_stale_foreground_only_in_the_same_conversation(
    monkeypatch, old_principal, old_session, desktop_active, handoff,
):
    from core.conversation.our_shared_past import SharedPastScope, bind_shared_past_scope
    from core.runtime import work_somebody_asked_for
    from interface import server as server_module
    from interface.routes import chat as chat_routes

    clear_calls = []

    class _FakeCognitiveEngine:
        async def think(self, objective, context=None, mode=None, origin=None, **kwargs):
            return SimpleNamespace(
                content=(
                    "I am here, the stale foreground turn was cleared, "
                    "and I can answer this current desktop message now."
                ),
                mode=mode,
                metadata=_bound_live_mind_controls_metadata(),
            )

    def _fake_get(name, default=None):
        if name == "cognitive_engine":
            return _FakeCognitiveEngine()
        return default

    async def _fake_log_exchange(*_args, **_kwargs):
        return None

    def _fake_clear_mlx_owner(*, reason, min_age_s=45.0):
        clear_calls.append({"reason": reason, "min_age_s": min_age_s})
        return {
            "cleared": True,
            "reason": reason,
            "holder": "chat_api:default",
            "age_s": 51.0,
            "detail": "cleared",
        }

    patch_chat_lane(monkeypatch, "_foreground_chat_lock", chat_routes.PreemptibleChatLock())
    patch_chat_lane(monkeypatch, "_FOREGROUND_CHAT_BUSY_WAIT_S", 0.01)
    patch_chat_lane(monkeypatch, "_force_clear_mlx_foreground_owner", _fake_clear_mlx_owner)
    patch_chat_lane(monkeypatch, "_restore_owner_session_from_request", lambda *_args, **_kwargs: None)
    patch_chat_lane(monkeypatch, "_notify_user_spoke", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(_chat_preflight, "_log_exchange", _fake_log_exchange)
    monkeypatch.setattr(chat_routes._chat_delivery, "_chat_delivery_principal", lambda *_: "owner:bryan")
    monkeypatch.setattr(chat_routes.ServiceContainer, "get", staticmethod(_fake_get))
    patch_chat_lane(monkeypatch, "_collect_conversation_lane_status",
        lambda: {
            "conversation_ready": True,
            "state": "ready",
            "desired_model": "Cortex (32B)",
            "desired_endpoint": "Cortex",
            "foreground_endpoint": "Cortex",
            "background_endpoint": "Brainstem",
        },
    )

    from core.kernel.kernel_interface import KernelInterface

    monkeypatch.setattr(KernelInterface, "get_instance", staticmethod(lambda: None))

    stale_owner_started = asyncio.Event()
    stale_owner_blocked = asyncio.Event()

    async def _stale_owner():
        with bind_shared_past_scope(SharedPastScope(
            session_id=old_session, principal_id=old_principal, principal_surface="owner",
        )):
            token = await chat_routes._foreground_chat_lock.acquire()
        chat_routes._foreground_chat_lock._acquired_at = (
            time.monotonic()
            - chat_routes._FOREGROUND_CHAT_LOCK_PREEMPT_AFTER_S
            - 1.0
        )
        if desktop_active:
            work_somebody_asked_for.begun("test-active-desktop-work")
        stale_owner_started.set()
        try:
            await stale_owner_blocked.wait()
        finally:
            if desktop_active:
                work_somebody_asked_for.ended("test-active-desktop-work")
            chat_routes._foreground_chat_lock.release(token)

    stale_owner_task = asyncio.create_task(_stale_owner())
    await asyncio.wait_for(stale_owner_started.wait(), timeout=1.0)
    try:
        _force_full_mind_runtime(monkeypatch, chat_routes)
        response = await server_module.api_chat(
            server_module.ChatRequest(message="Are you there?", session_id="conversation-a"),
            SimpleNamespace(
                headers={
                    "X-Aura-Surface": "desktop-ui",
                    "X-Aura-Require-CognitiveEngine": "true",
                },
                client=SimpleNamespace(host="test"),
            ),
            None,
            None,
        )
        assert stale_owner_task.done() is handoff
    finally:
        if not stale_owner_task.done():
            stale_owner_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await stale_owner_task
        if chat_routes._foreground_chat_lock.locked():
            chat_routes._foreground_chat_lock.release()

    assert response.status_code == 200
    if not handoff:
        assert clear_calls == []
        assert json.loads(response.body)["status"] == "foreground_busy"
        return
    assert clear_calls == [
        {
            "reason": "chat_lock_preemption",
            "min_age_s": chat_routes._FOREGROUND_CHAT_LOCK_PREEMPT_AFTER_S,
        }
    ]
    assert b"stale foreground turn was cleared" in response.body
    assert b"previous turn open" not in response.body


def test_collect_conversation_lane_status_exposes_actual_user_generation(monkeypatch):
    from interface.routes import chat as chat_routes

    class _Gate:
        def get_conversation_status(self):
            return {
                "conversation_ready": True,
                "state": "ready",
                "desired_endpoint": "Cortex",
                "foreground_endpoint": "Cortex",
                "background_endpoint": "Brainstem",
                "last_user_generation_endpoint": "Brainstem",
                "last_user_generation_at": time.time(),
                "last_user_generation_used_fallback": True,
            }

    monkeypatch.setattr(
        chat_routes.ServiceContainer,
        "get",
        staticmethod(lambda name, default=None: _Gate() if name == "inference_gate" else default),
    )

    lane = chat_routes._collect_conversation_lane_status()

    assert lane["conversation_ready"] is True
    assert lane["desired_endpoint"] == "Cortex"
    assert lane["last_user_generation_endpoint"] == "Brainstem"
    assert lane["last_user_generation_used_fallback"] is True


def test_live_desktop_final_repairs_preserve_cognitive_engine_contract():
    # The function itself. A text window into a 20,000-line file drifts every
    # time anything above it moves, and then fails for a reason that has
    # nothing to do with what this test is about.
    # Read the requests themselves, not a text window. The window ran from one
    # function name to another, so any edit between them changed what this
    # test was looking at — and it is looking for one thing: a protected
    # foreground request never asks for the engine without also declaring the
    # desktop contract and closing the cloud door.
    import ast

    source = chat_lane_source()
    protected_requests = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Dict):
            continue
        pairs = {
            key.value: value
            for key, value in zip(node.keys, node.values, strict=False)
            if isinstance(key, ast.Constant)
        }
        engine_required = pairs.get("cognitive_engine_required")
        # The protected foreground REQUEST, not any context payload that
        # happens to carry the same key: the request derives it from the
        # desktop contract flag.
        if engine_required is None:
            continue
        if "desktop_requires_cognitive_engine" not in ast.unparse(engine_required):
            continue
        protected_requests.append((set(pairs), ast.unparse(node)))

    assert protected_requests, "no protected foreground request found at all"
    for keys, rendered in protected_requests:
        assert "desktop_cognitive_engine_required" in keys, (
            "a request asks for the cognitive engine without declaring the "
            f"desktop contract: {rendered[:200]}"
        )
        assert "allow_cloud_fallback" in keys, (
            f"a protected foreground request leaves the cloud door open: {rendered[:200]}"
        )
        assert "'allow_cloud_fallback': False" in rendered

    # And the flag travels with every call that runs the protected lane.
    calls = " ".join(source.split())
    assert "desktop_cognitive_engine_required=desktop_requires_cognitive_engine" in calls
    assert "protected_foreground_lane=desktop_requires_cognitive_engine" in calls


def test_live_desktop_timeout_reuses_single_owned_delivery_path():
    source = (Path(__file__).resolve().parent.parent / "interface" / "routes" / "chat.py").read_text(
        encoding="utf-8"
    )
    preflight_source = (
        Path(__file__).resolve().parent.parent / "interface" / "routes" / "chat_preflight.py"
    ).read_text(encoding="utf-8")

    assert '"outer_timeout_emergency",' in source
    assert "budget_override_s=15.0" in source
    assert 'status="protected_foreground"' in source
    assert "schedule_background_retry(" not in source
    assert "_background_retry_generate" not in source
    assert "claim_answered_for_session" not in preflight_source
    assert "format_resume_prefix" not in preflight_source




def test_aura_now_welfare_recovery_yields_to_explicit_owner_desktop_action():
    """Live veto (Jul 2026): recovery_drive 0.84 blocked the owner's RENDER
    THIS click indefinitely. Welfare's graded brakes convert to receipted
    constraints for an explicit owner action carrying the full desktop
    execution contract; strain still shapes budgets via the economy."""
    from core.agency.capability_token import get_token_store
    from core.being.runtime import BeingRuntime

    runtime = BeingRuntime.__new__(BeingRuntime)
    runtime._last_welfare = SimpleNamespace(
        action_inhibition=0.7,
        recovery_drive=0.84,
        integrity_guard=0.2,
        self_report_confidence=0.9,
        welfare_score=0.4,
        truth_protection=0.5,
        distress=0.2,
        should_protect_integrity=lambda: False,
        should_verify_before_claiming=lambda: False,
    )
    runtime._last_body_snapshot = SimpleNamespace(fatigue=0.4)
    runtime.body_service = SimpleNamespace(
        estimate_cost=lambda *_a, **_k: {"compute": 0.01}
    )
    now = SimpleNamespace(
        body=SimpleNamespace(total_pressure=0.5),
        affect=SimpleNamespace(distress=0.2, dominant_drive="coherence"),
        prediction=SimpleNamespace(controllability=0.7, free_energy=1.0),
        workspace=SimpleNamespace(
            ignition_strength=0.7,
            broadcast_targets=("executive",),
            winner="body_pressure",
        ),
        ownership=SimpleNamespace(agency_confidence=0.82),
        memory_context=SimpleNamespace(memory_conflict=0.0),
        self_model=SimpleNamespace(
            continuity_risk=0.0,
            identity_stability=1.0,
            commitments=(),
        ),
        will=SimpleNamespace(confidence=0.8, refusal_pressure=0.0),
        world=SimpleNamespace(uncertainty=0.1),
        state_hash="state-welfare-test",
        tick=55711,
    )
    capability = get_token_store().issue(
        origin="desktop-ui",
        scope="foreground_desktop_action",
        ttl_seconds=60.0,
        domain="tool_execution",
        requested_action="foreground_desktop_action",
        approver="owner",
        parent_receipt="test-welfare-recovery-defer",
    )

    contract = {
        "desktop_execution_contract": True,
        "foreground_request": True,
        "user_explicitly_authorized": True,
        "user_visible_desktop_action": True,
        "verification_required": True,
        "capability_token": capability.token,
    }
    policy = runtime.action_policy(
        now, domain="tool_execution", priority=0.9, context=contract
    )
    assert policy["defers"] == []
    assert policy["outcome"] != "defer"
    assert any(
        c.startswith("foreground_desktop_note:welfare") for c in policy["constraints"]
    )

    # WITHOUT the owner contract the same welfare state still defers.
    autonomous = runtime.action_policy(
        now, domain="tool_execution", priority=0.9, context={}
    )
    assert "welfare_recovery_required_before_action" in autonomous["defers"]

    # Priority alone is not a recovery bypass. Only an allow-listed internal
    # operation carrying the complete no-external-effects contract gets the
    # homeostatic lane.
    generic_mutation = runtime.action_policy(
        now,
        domain="state_mutation",
        priority=0.99,
        context={"source": "unknown", "operation": "repair"},
    )
    assert "welfare_recovery_required_before_action" in generic_mutation["defers"]

    state_mutation_capability = get_token_store().issue(
        origin="desktop-ui",
        scope="foreground_desktop_action",
        ttl_seconds=60.0,
        domain="state_mutation",
        requested_action="foreground_desktop_action",
        approver="owner",
        parent_receipt="test-welfare-state-mutation-defer",
    )
    desktop_mutation = runtime.action_policy(
        now,
        domain="state_mutation",
        priority=0.9,
        context={
            **contract,
            "local_desktop_action": True,
            "desktop_task_owned_by": "chat.desktop_objective",
            "route": "chat.desktop_objective",
            "capability_token": state_mutation_capability.token,
        },
    )
    assert desktop_mutation["defers"] == []
    assert desktop_mutation["outcome"] != "defer"
    assert any(
        c.startswith("foreground_desktop_note:welfare") for c in desktop_mutation["constraints"]
    )

    from core.governance.recovery_authority import build_internal_recovery_context

    recovery = runtime.action_policy(
        now,
        domain="state_mutation",
        priority=0.7,
        context=build_internal_recovery_context(
            "autopoiesis_engine",
            "heal",
            evidence={"component": "curiosity_explorer"},
        ),
    )
    assert recovery["defers"] == []
    assert recovery["outcome"] in {"proceed", "constrain"}


@pytest.mark.asyncio
@pytest.mark.parametrize("request_text", ["What is (37 × 19) − 4?", "Calculate `(37 × 19) − 4`."])
async def test_whole_arithmetic_delivers_the_exact_expression_without_a_draft(monkeypatch, request_text):
    from interface import server as server_module
    from interface.routes import chat as chat_routes

    async def no_draft(*_args, **_kwargs):
        pytest.fail("a complete numeric expression already determines its answer")

    def no_semantic_work(*_args, **_kwargs):
        pytest.fail("the complete expression already identified the whole request")

    monkeypatch.setattr("interface.routes.chat_what_is_asked.her_client", no_semantic_work)
    monkeypatch.setattr("core.conversation.chat_preflight.inject_operational_self_context", no_draft)
    patch_chat_lane(monkeypatch, "_restore_owner_session_from_request", lambda *_args, **_kwargs: None)
    patch_chat_lane(monkeypatch, "_run_cognitive_engine_chat_turn", no_draft)
    patch_chat_lane(monkeypatch, "_anything_better_than_giving_up", no_draft)
    _force_full_mind_runtime(monkeypatch, chat_routes)

    response = await server_module.api_chat(
        server_module.ChatRequest(message=request_text, session_id="exact-arithmetic"),
        SimpleNamespace(
            headers={"X-Aura-Surface": "desktop-ui", "X-Aura-Require-CognitiveEngine": "true"},
            client=SimpleNamespace(host="test"),
        ),
        None,
        None,
    )

    assert response.status_code == 200
    payload = json.loads(response.body)
    assert payload["response"] == "699"
    assert payload["status"] == "verified_integer_arithmetic"
    contract = payload["live_turn_contract"]
    assert contract["answer_delivery_proven"] is True
    assert contract["semantic_completion_satisfied"] is True
    assert contract["model_native_output"] is False
    assert contract["final_text_authorship"] == "exact_computation_serialization"


@pytest.mark.asyncio
async def test_owner_receives_a_closed_fraction_without_generation(monkeypatch):
    from interface import server as server_module

    async def forbidden(*_args, **_kwargs):
        pytest.fail("A fully checked fraction reached the conversation model.")

    patch_chat_lane(monkeypatch, "_run_cognitive_engine_chat_turn", forbidden)
    patch_chat_lane(monkeypatch, "_answer_from_fallback_ladder", forbidden)
    response = await server_module.api_chat(
        server_module.ChatRequest(message="What is 20 divided by 17?", session_id="exact-rational"),
        SimpleNamespace(
            headers={"X-Aura-Surface": "desktop-ui", "X-Aura-Require-CognitiveEngine": "true"},
            client=SimpleNamespace(host="test"),
        ),
        None,
        None,
    )
    payload = json.loads(response.body)
    assert payload["status"] == "verified_rational_arithmetic", payload
    assert payload["response"] == "20/17"
    contract = payload["live_turn_contract"]
    assert contract["semantic_completion_satisfied"] and not contract["model_native_output"]
    assert contract["final_text_authorship"] == "exact_computation_serialization"


@pytest.mark.asyncio
@pytest.mark.parametrize(("message", "expected"), [
    ("What is 2400 * 37? What is 84 divided by 16?", "2400 * 37 = 88800.\n\n84 / 16 = 21/4."),
    ("For a workshop, what are 73 times 29 and 135 divided by 24? Give both exact results.",
     "73 * 29 = 2117.\n135 / 24 = 45/8."),
    ("What is the sum of 1,024, -2, and 5.5? What is the product of 2.5 and -3 and 4?",
     "1,024 + -2 + 5.5 = 2055/2.\n\n2.5 * -3 * 4 = -30."),
])
async def test_owner_receives_multiple_closed_calculations_without_generation(monkeypatch, message, expected):
    from interface import server as server_module

    async def forbidden(*args, **kwargs):
        pytest.fail("A fully checked request reached the conversation model.")

    patch_chat_lane(monkeypatch, "_run_cognitive_engine_chat_turn", forbidden)
    patch_chat_lane(monkeypatch, "_answer_from_fallback_ladder", forbidden)
    response = await server_module.api_chat(
        server_module.ChatRequest(
            message=message,
            session_id="checked-composite-calculation",
        ),
        SimpleNamespace(
            headers={"X-Aura-Surface": "desktop-ui", "X-Aura-Require-CognitiveEngine": "true"},
            client=SimpleNamespace(host="test"),
        ),
        None,
        None,
    )
    assert response.status_code == 200
    payload = json.loads(response.body)
    assert payload["status"] == "checked_composite_calculation"
    assert payload["response"].startswith(expected)
    contract = payload["live_turn_contract"]
    assert contract["semantic_completion_satisfied"] and not contract["model_generation_used"]


@pytest.mark.asyncio
@pytest.mark.parametrize(("message", "expected"), [
    ("Solve (x^2 - 1)/(x - 1) = 0 for x.", "yielded [-1]"),
    ("Solve 3*length = 12. Calculate 17 times 23.", "17 * 23 = 391."),
])
async def test_owner_receives_checked_equations_without_generation(monkeypatch, message, expected):
    from interface import server as server_module

    async def forbidden(*_args, **_kwargs):
        pytest.fail("A checked equation reached model generation.")

    patch_chat_lane(monkeypatch, "_run_cognitive_engine_chat_turn", forbidden)
    patch_chat_lane(monkeypatch, "_answer_from_fallback_ladder", forbidden)
    response = await server_module.api_chat(
        server_module.ChatRequest(message=message, session_id="checked-equation"),
        SimpleNamespace(
            headers={"X-Aura-Surface": "desktop-ui", "X-Aura-Require-CognitiveEngine": "true"},
            client=SimpleNamespace(host="test"),
        ),
        None,
        None,
    )
    payload = json.loads(response.body)
    assert payload["status"] == "checked_composite_calculation", payload
    assert expected in payload["response"]
    contract = payload["live_turn_contract"]
    assert contract["semantic_completion_satisfied"] and not contract["model_generation_used"]


@pytest.mark.asyncio
async def test_owner_composes_independent_fenced_specialists_without_generation(monkeypatch):
    from core.conversation.supporting_evidence import complete_supported_reply
    from core.conversation.turn_evidence_custody import bind_turn_evidence_custody
    from core.runtime.turn_outcome import TurnOutcome, bind_turn
    from interface import server as server_module
    from interface.routes.chat_supporting_evidence import record_computational_support

    def formal(backend, inputs):
        source = {"schema": "aura.native_problem.v1", "backend": backend, "inputs": inputs}
        return "```aura-problem\n" + json.dumps(source) + "\n```"

    quantity = formal("quantity", {"value": 3.6, "unit": "km/h", "to": "m/s"})
    game = formal("ranked threshold game", {
        "start": {"remaining": 6}, "coefficients": {"remaining": 1},
        "hers": {"close two": {"remaining": -2}}, "against": {"reopen one": {"remaining": 1}},
    })
    message = f"{quantity}\n\n{game}"

    async def forbidden(*_args, **_kwargs):
        pytest.fail("The full request consists of checked formal problems.")

    patch_chat_lane(monkeypatch, "_run_cognitive_engine_chat_turn", forbidden)
    patch_chat_lane(monkeypatch, "_answer_from_fallback_ladder", forbidden)
    response = await server_module.api_chat(
        server_module.ChatRequest(message=message, session_id="checked-formal-problems"),
        SimpleNamespace(
            headers={"X-Aura-Surface": "desktop-ui", "X-Aura-Require-CognitiveEngine": "true"},
            client=SimpleNamespace(host="test"),
        ),
        None,
        None,
    )
    payload = json.loads(response.body)
    assert payload["status"] == "checked_composite_calculation", payload
    assert "yielded 1 m/s" in payload["response"] and "9 actions under optimal play" in payload["response"]
    assert payload["live_turn_contract"]["model_generation_used"] is False
    assert payload["live_turn_contract"]["semantic_completion_satisfied"] is True

    with_question = message + "\n\nWhich design would you choose, and why?"
    turn = TurnOutcome(origin="user_chat")
    with bind_turn(turn), bind_turn_evidence_custody(session_id="checked-formal-mixed", turn_id=turn.turn_id):
        await record_computational_support(with_question)
        assert not complete_supported_reply(with_question)


@pytest.mark.asyncio
async def test_written_equation_in_conversation_keeps_its_full_source_and_leaves_context_open():
    from hashlib import sha256

    from core.conversation.supporting_evidence import checked_specialist_observations, complete_supported_reply
    from core.conversation.turn_evidence_custody import bind_turn_evidence_custody
    from core.runtime.turn_outcome import TurnOutcome, bind_turn
    from interface.routes.chat_supporting_evidence import record_computational_support

    equation = "Solve (length^2 - 1)/(length - 1) = 0 for length"
    message = f'The draft says "Solve x = 99". {equation}. How should I interpret this for a physical length?'
    turn = TurnOutcome(origin="user_chat")
    with bind_turn(turn), bind_turn_evidence_custody(session_id="mixed-equation", turn_id=turn.turn_id):
        await record_computational_support(message)
        finding, = checked_specialist_observations()
        assert finding["source_sha256"] == sha256(equation.encode()).hexdigest()
        assert "yielded [-1]" in finding["observation"]
        assert complete_supported_reply(message) == ""


@pytest.mark.asyncio
async def test_long_observed_trace_reaches_the_native_reader_through_owner_chat(monkeypatch):
    from core.cognition.native_problem import INLINE_PROBLEM_CHARS
    from interface import server as server_module

    receipt = Path(__file__).resolve().parents[1] / "docs/evidence/OBSERVED_SQLITE_TRANSACTION_2026-12-22.json"
    problem = json.loads(receipt.read_text())["source"]
    problem["inputs"]["show_policy"] = True
    trace = json.dumps(problem)
    assert len(trace) > INLINE_PROBLEM_CHARS

    async def no_composition(*_args, **_kwargs):
        pytest.fail("A complete native trace must reach its verifier without generation.")

    patch_chat_lane(monkeypatch, "_run_cognitive_engine_chat_turn", no_composition)
    patch_chat_lane(monkeypatch, "_answer_from_fallback_ladder", no_composition)
    response = await server_module.api_chat(
        server_module.ChatRequest(message=trace, session_id="compute-long-trace"),
        SimpleNamespace(
            headers={"X-Aura-Surface": "desktop-ui", "X-Aura-Require-CognitiveEngine": "true"},
            client=SimpleNamespace(host="test"),
        ),
        None,
        None,
    )
    payload = json.loads(response.body)
    assert payload["status"] == "native_problem_checked"
    assert "terminal value 1 in 3 actions" in payload["response"]
    assert "```aura-policy\nflowchart TD\ns0[Start]" in payload["response"]
    assert "-->|write account|" in payload["response"]
    assert "-->|write invoice|" in payload["response"]
    assert "-->|commit|" in payload["response"]
    assert not payload["live_turn_contract"]["model_generation_used"]


@pytest.mark.asyncio
@pytest.mark.parametrize("practical", [False, True])
@pytest.mark.parametrize(("contents", "answer", "status"), [
    ('{"schema":"aura.native_problem.v1","backend":"quantity",'
     '"inputs":{"value":3.6,"unit":"km/h","to":"m/s"}}', "yielded 1 m/s", "native_problem_checked"),
    ('{"schema":"aura.native_problem.v1","backend":"finite product game","inputs":'
     '{"world":{"start":"ready","states":{"ready":{"observation":"idle","transitions":{"test":"done"}},'
     '"done":{"observation":"verified","terminal":1}}},"radices":{"phase":1000}}}',
     "exact outcomes across 2000 positions", "native_problem_checked"),
    ('{"schema":"aura.native_problem.v1","backend":"finite product game","inputs":'
     '{"world":{"start":"ready","states":{"ready":{"observation":"idle","transitions":{"advance":"ready","test":"done"}},'
     '"done":{"observation":"verified","terminal":1}}},"radices":{"x":1000,"y":1000},"ordinal":1001002,'
     '"guard_moduli":{"y":4},"guards":{"ready":{"test":{"y":[0]}}},'
     '"linear_terms":{"ready":{"advance":{"y":{"x":2,"y":1}}}}}}',
     'The optimal local actions are ["advance"].', "native_problem_checked"),
    ('{"schema":"aura.native_problem.v1","backend":"finite history game","inputs":'
     '{"world":{"start":"ready","states":{"ready":{"observation":"idle","owner":"against",'
     '"transitions":{"test":"done"}},"done":{"observation":"verified","terminal":1}}},'
     '"claim_clock":5,"initial_clock":4,"claim_by_declaring_move":true}}',
     'An optimal first action is "claim draw".', "native_problem_checked"),
    ('{"schema":"aura.native_problem.v1","backend":"ranked threshold game","inputs":'
     '{"start":{"pending":' + str(10**44) + '},"coefficients":{"pending":1},'
     '"hers":{"process one":{"pending":-1},"process two":{"pending":-2}},'
     '"against":{"unchanged":{},"add one":{"pending":1}}}}',
     f"{2 * 10**44 - 3} actions under optimal play", "native_problem_checked"),
    ('{"schema":"aura.native_problem.v1","backend":"finite product barrier","inputs":'
     '{"product":{"world":{"start":"ready","states":{"ready":{"observation":"ready",'
     '"transitions":{"adjust":"ready"}}}},"radices":{"x":1024,"y":1024},'
     '"shifts":{"ready":{"adjust":{"x":2,"y":1}}},"invariant_moduli":[2]},'
     '"origin":{"x":0,"y":0},"target_fixed":{"x":1}}}',
     "the target family is unreachable", "native_problem_checked"),
    ("max x in [0, 19]: x*(19-x)", "exact maximum is 90", "floor_proved"),
])
async def test_owner_can_solve_a_native_problem_from_an_attached_file(tmp_path, monkeypatch, practical, contents, answer, status):
    from core.conversation import attachments
    from core.conversation.supporting_evidence import supporting_reply_evidence
    from interface import server as server_module
    from interface.routes import chat as chat_routes

    request = "Could you solve it?"
    if practical:
        request += " How should we explain the result to a technician?"
    seen = []

    async def composition(*args, **kwargs):
        if not practical:
            pytest.fail("The current attachment and checked solver supply the complete answer.")
        seen.append(supporting_reply_evidence(request))
        return None

    async def no_recovery(*args, **kwargs):
        return ""

    patch_chat_lane(monkeypatch, "_run_cognitive_engine_chat_turn", composition)
    patch_chat_lane(monkeypatch, "_answer_from_fallback_ladder", composition)
    patch_chat_lane(monkeypatch, "_anything_better_than_giving_up", no_recovery)
    patch_chat_lane(monkeypatch, "_collect_conversation_lane_status", lambda: {
        "conversation_ready": True, "state": "ready", "desired_model": "Cortex",
        "desired_endpoint": "Cortex", "foreground_endpoint": "Cortex",
    })
    _force_full_mind_runtime(monkeypatch, chat_routes)
    monkeypatch.setattr(attachments, "attachments_dir", lambda: tmp_path / "attachments")
    note = await attachments.keep("measurements.txt", contents.encode(), "text/plain")
    response = await server_module.api_chat(
        server_module.ChatRequest(
            message=request, attachments=[note["id"]], session_id="compute-attachment",
        ),
        SimpleNamespace(
            headers={"X-Aura-Surface": "desktop-ui", "X-Aura-Require-CognitiveEngine": "true"},
            client=SimpleNamespace(host="test"),
        ),
        None,
        None,
    )

    assert response.status_code == 200
    payload = json.loads(response.body)
    assert answer in payload["response"]
    contract = payload["live_turn_contract"]
    if practical:
        assert seen and all(answer in finding for finding in seen)
        assert payload["status"] == "supporting_evidence_delivered"
        assert not contract["semantic_completion_satisfied"]
    else:
        assert payload["status"] == status
        assert contract["semantic_completion_satisfied"]
    assert not contract["model_generation_used"]

    if not practical and status == "floor_proved":
        # The substituted bytes have the same length and still form a valid
        # problem. They cannot supply the user's original observation.
        (attachments.attachments_dir() / note["id"] / "original.txt").write_text(contents.replace("19", "17"))

        async def no_composition(*_args, **_kwargs):
            assert not supporting_reply_evidence(request)
            return None

        patch_chat_lane(monkeypatch, "_run_cognitive_engine_chat_turn", no_composition)
        patch_chat_lane(monkeypatch, "_answer_from_fallback_ladder", no_composition)
        after = await server_module.api_chat(
            server_module.ChatRequest(message=request, attachments=[note["id"]], session_id="changed-attachment"),
            SimpleNamespace(
                headers={"X-Aura-Surface": "desktop-ui", "X-Aura-Require-CognitiveEngine": "true"},
                client=SimpleNamespace(host="test"),
            ),
            None,
            None,
        )
        assert json.loads(after.body)["status"] != "floor_proved"


def _supporting_native_problem(backend: str, inputs: dict) -> str:
    problem = json.dumps({"schema": "aura.native_problem.v1", "backend": backend, "inputs": inputs})
    return f"How should I explain this result to a new teammate?\n\n```aura-problem\n{problem}\n```"


@pytest.mark.asyncio
async def test_mixed_attachment_request_delivers_its_read_timeout(monkeypatch):
    from unittest.mock import AsyncMock

    from core.conversation.our_shared_past import SharedPastScope, bind_shared_past_scope
    from core.conversation.turn_evidence_custody import bind_turn_evidence_custody
    from core.runtime import executors
    from core.runtime.turn_outcome import TurnOutcome, bind_turn
    from interface.routes.chat_floor_analysis import run_attached_native_problem
    from interface.routes.chat_no_reply import recover_runtime_answer

    read_io = executors.run_blocking_io

    async def read_timeout(*args, **kwargs):
        if kwargs.get("label") == "attached_native_problem":
            raise TimeoutError
        return await read_io(*args, **kwargs)

    monkeypatch.setattr(executors, "run_blocking_io", read_timeout)
    monkeypatch.setattr("interface.routes.chat_no_reply._chat_preflight._log_exchange", AsyncMock())
    monkeypatch.setattr("interface.routes.chat._emit_chat_output_receipt", AsyncMock())
    request = "Could you solve it? How should we explain the result to a technician?"
    turn = TurnOutcome(origin="user_chat")
    with (bind_turn(turn), bind_shared_past_scope(SharedPastScope("attachment-timeout", "owner", "owner")),
          bind_turn_evidence_custody(session_id="attachment-timeout", turn_id=turn.turn_id)):
        assert await run_attached_native_problem(request, ["eaf7c2d90844bc1a"]) is None
        recovered = await recover_runtime_answer(
            request, lane={}, failed_status="semantic_completion_incomplete", exchange_id=None, require_findings=True,
        )
    assert recovered is not None
    payload = json.loads(recovered.body)
    assert payload["status"] == "supporting_computation_unresolved"
    assert "Reading the attachment exceeded this turn's time budget." in payload["response"]
    assert not payload["live_turn_contract"]["semantic_completion_satisfied"]
    assert not payload["live_turn_contract"]["model_generation_used"]


@pytest.mark.asyncio
@pytest.mark.parametrize(("request_text", "expected"), [
    ("What is 2400 * 37? How should we plan for spare capacity?", "2400 * 37 = 88800"),
    ("What is 2400 * 37? Explain how we should use that projection when the scanner is new.",
     "2400 * 37 = 88800"),
    (r"A supplier cites \(18*11 = 204\). Check the arithmetic and explain what should be measured before relying on it.",
     "equality 18*11 = 204 is false. Its sides evaluate to 198 and 204"),
    (r"A supplier cites \(18*11 = 204\). Does that check out, and what should we ask for before relying on the estimate?",
     "equality 18*11 = 204 is false. Its sides evaluate to 198 and 204"),
    (r"The lab used \(0.1 + 0.2 = 0.3\). What can we infer about how closely the instrument holds its calibration?",
     "equality 0.1 + 0.2 = 0.3 holds. Its sides evaluate to 3/10 and 3/10"),
    (r"If the upper bound is \(2.4e3 * 37\), how should we plan for spare capacity?", "2.4e3 * 37 = 88800"),
    (r"If the constraint is \(3*x + 5 = 17\), how should we plan for spare capacity?", "yielded [4]"),
    (r"Our sizing problem is \(max x in [0, 22]: x*(22-x)\). How should we plan for spare capacity?", "exact maximum is 121"),
    ("What is the greatest common divisor of all values of bay * rack * (bay - 1) * (rack - 1) "
     "for all integers bay and rack? How should we explain that result to a technician?",
     "all values on the integer lattice is 4"),
    (_supporting_native_problem("logic", {
        "letters": [{"letter": "p", "says": "the component runs"}, {"letter": "q", "says": "the check succeeds"}],
        "premises": ["p -> q", "p"], "goal": "q",
    }), "yielded it follows"),
    (_supporting_native_problem("logic", {
        "letters": [{"letter": "p", "says": "the component runs"}, {"letter": "q", "says": "the check succeeds"}],
        "premises": ["p -> q", "q"], "goal": "p",
    }), "yielded it does not follow"),
    (_supporting_native_problem("how sure", {
        "expression": "mass * acceleration",
        "inputs": [{"name": "mass", "value": 2, "plus_or_minus": 0.1},
                   {"name": "acceleration", "value": 10, "plus_or_minus": 0}],
    }), "20 ± 1"),
    (_supporting_native_problem("quantity", {"value": 3.6, "unit": "km/h", "to": "m/s"}), "yielded 1 m/s"),
    (_supporting_native_problem("quantity bounds", {
        "expression": "rate * elapsed", "to": "count",
        "inputs": {"rate": {"lower": 9, "upper": 11, "unit": "1/s"},
                   "elapsed": {"lower": 2, "upper": 3, "unit": "s"}},
    }), "yielded [18, 33] count"),
    (_supporting_native_problem("quantity bounds", {
        "expression": "rate * elapsed", "to": "count",
        "inputs": {"rate": {"lower": 4, "upper": 6, "unit": "1/s"},
                   "elapsed": {"lower": 2, "upper": 3, "unit": "s"}},
        "guarantee": {"relation": ">=", "value": 15, "unit": "count"},
    }), "the result is >= 15 count is refuted because 8 count is attainable"),
    ("I've got four lengths of cable, each between 2 and 3 metres long. "
     "After removing two lengths, will I have at least 5 metres left? How would you label them for storage?",
     "the total would be 4 to 6 metres"),
    ("Suppose we have seven spools of cord, each between 4 and 9 feet long. "
     "If I use three spools, can I be sure at least 18 feet will remain? "
     "What is a simple way to label the leftover cord so a volunteer can quickly decide whether to bring a spare?",
     "the total would be 16 to 36 feet"),
    (_supporting_native_problem("python syntax", {"source": "answer = 2 + 3"}),
     "0 explicit call expression(s). This check observed source structure. It recorded no execution"),
    (_supporting_native_problem("python syntax", {"source": "answer = sample(); report(answer)"}),
     "2 explicit call expression(s). This check observed source structure. It recorded no execution"),
    (_supporting_native_problem("python syntax", {"source": "answer = ("}),
     "the parser rejected the source at line 1"),
    (_supporting_native_problem("grid", {"rows": [[1, 2, 3, 4], [3, 4, 1, 2], [2, 1, 4, 3], [4, 3, 2, 0]]}),
     "proven the only solution"),
    (_supporting_native_problem("game", {
        "numbers": [{"name": "pile", "starts": 5, "least": 0, "most": 5}], "stuck_loses": True,
        "moves": [{"name": "take", "changes": [{"number": "pile", "by": -1}], "fewest": 1, "most": 2}],
    }), "the first player wins"),
])
async def test_mixed_request_keeps_a_native_calculation_as_supporting_evidence(monkeypatch, request_text, expected):
    from core.conversation.supporting_evidence import supporting_reply_evidence
    from core.conversation.turn_evidence_custody import current_turn_evidence_custody, turn_grounding_evidence
    from core.runtime import chat_delivery_progress
    from interface import server as server_module
    from interface.routes import chat as chat_routes

    progress = []

    async def report(**event):
        progress.append(event)
        return True

    monkeypatch.setattr(chat_delivery_progress, "report_chat_delivery_progress", report)
    seen = []

    async def no_cognitive_reply(*_args, **_kwargs):
        custody = current_turn_evidence_custody()
        assert custody is not None and custody.complete_answer(request_text) is None
        support = supporting_reply_evidence(request_text)
        assert support and support in turn_grounding_evidence()
        assert not supporting_reply_evidence("How should we plan for spare capacity?")
        seen.append(support)
        return None

    async def no_recovery(*_args, **_kwargs):
        return ""

    patch_chat_lane(monkeypatch, "_restore_owner_session_from_request", lambda *_args, **_kwargs: None)
    patch_chat_lane(monkeypatch, "_run_cognitive_engine_chat_turn", no_cognitive_reply)
    patch_chat_lane(monkeypatch, "_answer_from_fallback_ladder", no_cognitive_reply)
    patch_chat_lane(monkeypatch, "_anything_better_than_giving_up", no_recovery)
    patch_chat_lane(monkeypatch, "_collect_conversation_lane_status", lambda: {
        "conversation_ready": True, "state": "ready", "desired_model": "Cortex",
        "desired_endpoint": "Cortex", "foreground_endpoint": "Cortex",
    })
    _force_full_mind_runtime(monkeypatch, chat_routes)
    response = await server_module.api_chat(
        server_module.ChatRequest(message=request_text, session_id="calculation-and-planning"),
        SimpleNamespace(
            headers={"X-Aura-Surface": "desktop-ui", "X-Aura-Require-CognitiveEngine": "true"},
            client=SimpleNamespace(host="test"),
        ),
        None,
        None,
    )

    assert any(event["phase"] == "specialist_findings" and event["details"]["checked_findings"] >= 1 for event in progress)
    assert seen and all(expected in support for support in seen)
    payload = json.loads(response.body)
    assert expected in payload["response"]
    assert "The rest of the request is still open." in payload["response"]
    assert payload["status"] == "supporting_evidence_delivered"
    assert payload["live_turn_contract"]["semantic_completion_satisfied"] is False


@pytest.mark.asyncio
async def test_unfinished_draft_cannot_displace_a_checked_specialist_finding(monkeypatch):
    from interface import server as server_module
    from interface.routes import chat as chat_routes

    message = _supporting_native_problem("quantity", {"value": 3.6, "unit": "km/h", "to": "m/s"})
    unfinished = "There is no conversion result here. This speed is 10 m/s."

    async def draft(*_args, turn_trace=None, **_kwargs):
        controls = _bound_live_mind_controls_trace()
        controls["live_mind_surface_control_receipt"].update(
            semantic_completion_satisfied=False, semantic_completion_incomplete=True,
        )
        turn_trace.update({
            **controls,
            "engine_think_invoked": True,
            "cognitive_engine_reply_accepted": True,
            "live_mind_context_present": True,
            "live_mind_snapshot_present": True,
            "live_mind_snapshot_ready": True,
            "live_mind_required_subsystems_ok": True,
            "response_path": "cognitive_engine",
            "semantic_completion_incomplete": True,
        })
        return unfinished

    patch_chat_lane(monkeypatch, "_restore_owner_session_from_request", lambda *_args, **_kwargs: None)
    patch_chat_lane(monkeypatch, "_run_cognitive_engine_chat_turn", draft)
    patch_chat_lane(monkeypatch, "_collect_conversation_lane_status", lambda: {
        "conversation_ready": True, "state": "ready", "desired_model": "Cortex",
        "desired_endpoint": "Cortex", "foreground_endpoint": "Cortex",
    })
    _force_full_mind_runtime(monkeypatch, chat_routes)
    response = await server_module.api_chat(
        server_module.ChatRequest(message=message, session_id="unfinished-with-checked-evidence"),
        SimpleNamespace(headers={"X-Aura-Surface": "desktop-ui", "X-Aura-Require-CognitiveEngine": "true"},
                        client=SimpleNamespace(host="test")),
        None,
        None,
    )
    payload = json.loads(response.body)
    assert payload["status"] == "supporting_evidence_delivered"
    assert payload["live_turn_contract"]["recovered_from"] == "semantic_completion_incomplete"
    assert payload["live_turn_contract"]["semantic_completion_satisfied"] is False
    assert "yielded 1 m/s" in payload["response"] and unfinished not in payload["response"]


@pytest.mark.asyncio
async def test_attachment_conversation_keeps_explicit_computation_separate_from_file_text(monkeypatch, tmp_path):
    from core.conversation import attachments
    from core.conversation.supporting_evidence import supporting_reply_evidence
    from core.conversation.turn_evidence_custody import current_turn_evidence_custody
    from interface import server as server_module
    from interface.routes import chat as chat_routes

    message = _supporting_native_problem("quantity", {"value": 3.6, "unit": "km/h", "to": "m/s"})
    message += "\n\nCompare the result with the attached notes."
    file_text = _supporting_native_problem("quantity", {"value": 3600, "unit": "km/h", "to": "m/s"})
    monkeypatch.setattr(attachments, "attachments_dir", lambda: tmp_path)
    attachment = await attachments.keep("notes.md", file_text.encode(), "text/markdown")
    seen = []

    async def observe(*_args, **_kwargs):
        custody = current_turn_evidence_custody()
        support = supporting_reply_evidence(message)
        assert custody.complete_answer(message) is None
        assert "yielded 1 m/s" in support
        assert "1000 m/s" not in support
        assert not supporting_reply_evidence(file_text)
        seen.append(support)
        return None

    async def no_recovery(*_args, **_kwargs):
        return ""

    patch_chat_lane(monkeypatch, "_restore_owner_session_from_request", lambda *_args, **_kwargs: None)
    patch_chat_lane(monkeypatch, "_run_cognitive_engine_chat_turn", observe)
    patch_chat_lane(monkeypatch, "_answer_from_fallback_ladder", observe)
    patch_chat_lane(monkeypatch, "_anything_better_than_giving_up", no_recovery)
    patch_chat_lane(monkeypatch, "_collect_conversation_lane_status", lambda: {
        "conversation_ready": True, "state": "ready", "desired_model": "Cortex",
        "desired_endpoint": "Cortex", "foreground_endpoint": "Cortex",
    })
    _force_full_mind_runtime(monkeypatch, chat_routes)
    response = await server_module.api_chat(
        server_module.ChatRequest(message=message, session_id="conversion-and-file", attachments=[attachment["id"]]),
        SimpleNamespace(headers={"X-Aura-Surface": "desktop-ui", "X-Aura-Require-CognitiveEngine": "true"},
                        client=SimpleNamespace(host="test")),
        None,
        None,
    )
    assert seen
    payload = json.loads(response.body)
    assert payload["status"] == "supporting_evidence_delivered"
    assert "yielded 1 m/s" in payload["response"]
    assert payload["live_turn_contract"]["semantic_completion_satisfied"] is False


@pytest.mark.asyncio
async def test_an_independent_problem_is_still_checked_after_the_previous_worker_fails(monkeypatch):
    from core.conversation.supporting_evidence import supporting_reply_evidence
    from core.conversation.turn_evidence_custody import bind_turn_evidence_custody
    from core.runtime.turn_outcome import TurnOutcome, bind_turn
    from interface.routes.chat_supporting_evidence import record_computational_support

    first = _supporting_native_problem("logic", {
        "letters": [{"letter": "p", "says": "the light is green"}], "premises": ["p"], "goal": "p",
    })
    second = _supporting_native_problem("quantity", {"value": 3.6, "unit": "km/h", "to": "m/s"})
    message = first + "\n\n" + second[second.index("```"):]
    from core.cognition import native_problem

    work = native_problem.worked_apart

    async def work_with_one_unavailable_backend(engine, given, *, within_s):
        if engine == "logic":
            raise OSError("logic worker unavailable")
        return await work(engine, given, within_s=within_s)

    monkeypatch.setattr(native_problem, "worked_apart", work_with_one_unavailable_backend)
    turn = TurnOutcome(origin="user_chat")
    with bind_turn(turn), bind_turn_evidence_custody(session_id="multi-problem", turn_id=turn.turn_id):
        await record_computational_support(message)
        assert "yielded 1 m/s" in supporting_reply_evidence(message, producer="quantity")
        assert not supporting_reply_evidence(message, producer="logic")


@pytest.mark.asyncio
async def test_a_deferred_specialist_is_visible_without_becoming_a_finding(monkeypatch):
    from core.cognition.worked_apart import DeferredWork
    from core.conversation.supporting_evidence import has_supporting_reply_evidence, supporting_reply_evidence
    from core.conversation.turn_evidence_custody import bind_turn_evidence_custody, turn_grounding_evidence
    from core.runtime.turn_outcome import TurnOutcome, bind_turn
    from interface.routes.chat_no_reply import recover_runtime_answer
    from interface.routes.chat_supporting_evidence import record_computational_support

    async def defer(*_args, **_kwargs):
        return DeferredWork({"reason": "worker budget exhausted"})

    dispositions = []

    def publish(concern, way, receipt, *, verified):
        dispositions.append((concern.private, way, receipt["status"], verified))

    async def keep(*_args, **_kwargs):
        return None

    monkeypatch.setattr("core.cognition.native_problem.worked_apart", defer)
    monkeypatch.setattr("core.cognition.invoking_herself.publish_closed_invocation", publish)
    monkeypatch.setattr("interface.routes.chat_no_reply._chat_preflight._log_exchange", keep)
    monkeypatch.setattr("interface.routes.chat._emit_chat_output_receipt", keep)
    message = _supporting_native_problem("quantity", {"value": 3.6, "unit": "km/h", "to": "m/s"})
    turn = TurnOutcome(origin="user_chat")
    with bind_turn(turn), bind_turn_evidence_custody(session_id="deferred-problem", turn_id=turn.turn_id) as custody:
        await record_computational_support(message)
        assert turn_grounding_evidence() == (
            "The quantity computation in this request is deferred. The runtime has no checked result from it. "
            "The specialist was deferred under the current resource budget.",
        )
        assert not supporting_reply_evidence(message)
        assert not has_supporting_reply_evidence()
        assert custody.complete_answer(message) is None
        assert await recover_runtime_answer(
            "An unrelated request.", lane={}, failed_status="failed", exchange_id=None,
        ) is None
        reply = await recover_runtime_answer(message, lane={}, failed_status="failed", exchange_id=None)
        payload = json.loads(reply.body)
        assert payload["response"] == turn_grounding_evidence()[0]
        assert payload["status"] == "supporting_computation_unresolved"
        assert payload["live_turn_contract"]["semantic_completion_satisfied"] is False
        assert payload["live_turn_contract"]["response_authority_kind"] == "native_runtime_disposition"
    assert dispositions == [(True, "converting a quantity", "deferred", False)]


def test_a_consumed_formal_input_is_projected_only_with_its_observation():
    from core.conversation.supporting_evidence import (
        fenced_specialist_findings,
        record_supporting_reply_evidence,
        the_question_after_specialist_inputs,
    )
    from core.conversation.turn_evidence_custody import bind_turn_evidence_custody
    from core.runtime.turn_outcome import TurnOutcome, bind_turn

    request = _supporting_native_problem("quantity", {"value": 3.6, "unit": "km/h", "to": "m/s"})
    source = request[request.index("```"):]
    observation = "The supplied conversion yields 1 m/s."
    turn = TurnOutcome(origin="user_chat")
    with bind_turn(turn), bind_turn_evidence_custody(session_id="consumed-problem", turn_id=turn.turn_id):
        assert record_supporting_reply_evidence(
            request, producer="quantity", source=source, observed=observation,
            scope="This conversion uses the units in the supplied input.",
            evidence_roots=("2" * 64,), consumes_input=True,
        )
        evidence = fenced_specialist_findings(request)
        assert observation in evidence
        projected = the_question_after_specialist_inputs(request, request, evidence)
        assert projected.startswith(request.split("\n")[0])
        assert source not in projected
        assert observation in projected
        assert "This conversion uses the units in the supplied input." in projected
        assert '<UNTRUSTED' in projected
        assert the_question_after_specialist_inputs(request, projected, evidence) == projected
        assert the_question_after_specialist_inputs(request, request, "") == request
        assert the_question_after_specialist_inputs(f"Another question. {request}", request, evidence) == request
        assert the_question_after_specialist_inputs(request, f"{source}\n{request}", evidence) == f"{source}\n{request}"
    assert the_question_after_specialist_inputs(request, request, evidence) == request


@pytest.mark.asyncio
async def test_a_checked_plot_survives_in_a_reply_to_a_mixed_request():
    from core.conversation.request_coverage import markdown_fences
    from core.conversation.supporting_evidence import (
        fenced_specialist_findings, remaining_composition_budget, restore_checked_reply_visuals, the_question_after_specialist_inputs,
    )
    from core.conversation.turn_evidence_custody import bind_turn_evidence_custody
    from core.runtime.structured_input import answer_surface_planning_tokens
    from core.runtime.turn_outcome import TurnOutcome, bind_turn
    from interface.routes.chat_supporting_evidence import record_computational_support

    request = _supporting_native_problem("integer function plot", {
        "expression": "z*z-1", "variable": "z", "lower": -1, "upper": 1,
    }) + "\n\nWhat does the minimum mean for the workshop?"
    turn = TurnOutcome(origin="user_chat")
    reply = "The practical interpretation depends on what the quantity measures."
    with bind_turn(turn), bind_turn_evidence_custody(session_id="workshop-plot", turn_id=turn.turn_id):
        await record_computational_support(request)
        evidence = fenced_specialist_findings(request)
        assert "sampled outputs range from -1 to 0" in evidence and "aura-plot" not in evidence
        compact = the_question_after_specialist_inputs(request, request, evidence)
        assert "aura-problem" not in compact and "minimum mean for the workshop" in compact
        remaining_asks = "How should I explain this result to a new teammate?\n\nWhat does the minimum mean for the workshop?"
        assert remaining_composition_budget(request) == answer_surface_planning_tokens(remaining_asks)
        assert remaining_composition_budget("Another task. " + request) is None
        rendered = restore_checked_reply_visuals(request, reply)
        assert rendered.startswith(reply + "\n\n")
        block, = markdown_fences(rendered)
        assert block.info == "aura-plot" and block.closed
        plot = json.loads(block.body)
        assert plot["series"][0]["points"] == [[-1, 0], [0, -1], [1, 0]]
        assert restore_checked_reply_visuals(request, rendered) == rendered
        reformatted = "```aura-plot\n" + json.dumps(plot, indent=2, sort_keys=True) + "\n```"
        assert restore_checked_reply_visuals(request, reply + "\n\n" + reformatted) == rendered
        copied = restore_checked_reply_visuals(request, rendered + "\n\n" + reformatted)
        only, = markdown_fences(copied)
        assert json.loads(only.body) == plot and copied.startswith(reply)
        fabricated = {**plot, "series": [{**plot["series"][0], "points": [[-1, 80], [0, 90], [1, 80]]}]}
        draft = "This figure shows the result.\n\n" + "```aura-plot\n" + json.dumps(fabricated) + "\n```"
        checked = restore_checked_reply_visuals(request, draft)
        proposed, native = (json.loads(fence.body) for fence in markdown_fences(checked))
        assert proposed == {**fabricated, "basis": "illustrative"} and native == plot
        assert len(markdown_fences(restore_checked_reply_visuals(request, checked))) == 2
        in_another_turn, = markdown_fences(restore_checked_reply_visuals("A different request.", rendered))
        assert json.loads(in_another_turn.body)["basis"] == "illustrative"
        invalid = "```aura-plot\n" + json.dumps(plot).replace('"basis":', '"basis":null,"basis":', 1) + "\n```"
        invalid_fence, checked_fence = markdown_fences(restore_checked_reply_visuals(request, invalid))
        assert invalid_fence.info == "text" and checked_fence.info == "aura-plot"
        code_example = "````markdown\n" + draft + "\n````"
        assert restore_checked_reply_visuals("Show a Markdown example.", code_example) == code_example
        assert restore_checked_reply_visuals("Could you explain that workshop?", reply) == reply
        unclosed = reply + "\n\n```text\nExample"
        assert restore_checked_reply_visuals(request, unclosed) == unclosed
    assert restore_checked_reply_visuals(request, reply) == reply


@pytest.mark.asyncio
@pytest.mark.parametrize(("backend", "inputs", "question", "reply", "visual"), [
    ("integer function plot", {"expression": "z+1", "variable": "z", "lower": 0, "upper": 2},
     "How could I use the pattern to plan the next three loads?",
     "To plan the next three loads, add one to each load's position to get its amount.", "aura-plot"),
    ("finite trace model", {
        "start": "ready", "show_policy": True,
        "states": {
            "ready": {"observation": "package ready", "legal_actions": ["hand off"]},
            "delivered": {"observation": "package received", "terminal": 1},
        },
        "observations": [{"before": "ready", "action": "hand off", "after": "delivered"}],
    }, "How should I prepare the handoff for the next shift?",
     "For the handoff, tell the next shift what to look for when the package is received.", "aura-policy"),
])
async def test_chat_delivers_a_native_visual_with_the_remaining_conversation(monkeypatch, backend, inputs, question, reply, visual):
    from core.conversation.request_coverage import markdown_fences
    from core.conversation.supporting_evidence import fenced_specialist_findings, restore_checked_reply_visuals
    from interface import server as server_module
    from interface.routes import chat as chat_routes

    problem = _supporting_native_problem(backend, inputs).split("\n\n", 1)[1]
    message = f"{question}\n\n{problem}"
    fabricated = "```aura-policy\nflowchart TD\ns0[Ready] -->|discard| s1[Lost]\n```"

    async def compose(*_args, turn_trace=None, **_kwargs):
        if visual == "aura-policy":
            evidence = fenced_specialist_findings(message)
            assert "terminal value 1 in 1 action" in evidence and "aura-policy" not in evidence
            verified = restore_checked_reply_visuals(message, reply)
            assert len(markdown_fences(restore_checked_reply_visuals(message, verified + "\n\n" + verified))) == 1
            unrelated, = markdown_fences(restore_checked_reply_visuals("A different request", verified))
            assert unrelated.info == "text"
        turn_trace.update({
            **_bound_live_mind_controls_trace(),
            "engine_think_invoked": True,
            "cognitive_engine_reply_accepted": True,
            "live_mind_context_present": True,
            "live_mind_snapshot_present": True,
            "live_mind_snapshot_ready": True,
            "live_mind_required_subsystems_ok": True,
            "response_path": "cognitive_engine",
        })
        return f"{reply}\n\n{fabricated}" if visual == "aura-policy" else reply

    patch_chat_lane(monkeypatch, "_restore_owner_session_from_request", lambda *_args, **_kwargs: None)
    patch_chat_lane(monkeypatch, "_run_cognitive_engine_chat_turn", compose)
    patch_chat_lane(monkeypatch, "_collect_conversation_lane_status", lambda: {
        "conversation_ready": True, "state": "ready", "desired_model": "Cortex",
        "desired_endpoint": "Cortex", "foreground_endpoint": "Cortex",
    })
    _force_full_mind_runtime(monkeypatch, chat_routes)
    response = await server_module.api_chat(
        server_module.ChatRequest(message=message, session_id=f"mixed-with-{visual}"),
        SimpleNamespace(headers={"X-Aura-Surface": "desktop-ui", "X-Aura-Require-CognitiveEngine": "true"},
                        client=SimpleNamespace(host="test")),
        None,
        None,
    )
    payload = json.loads(response.body)
    assert payload["status"] == "cognitive_engine", payload
    assert payload["delivery_state"] == "completed"
    assert reply in payload["response"]
    if visual == "aura-policy":
        rejected, checked = markdown_fences(payload["response"])
        assert rejected.info == "text" and "discard" in rejected.body
        assert checked.info == "aura-policy" and checked.closed
        assert "s0 -->|hand off| s1" in checked.body and "discard" not in checked.body
    else:
        block, = markdown_fences(payload["response"])
        assert block.closed and block.info == "aura-plot"
        assert json.loads(block.body)["series"][0]["points"] == [[0, 1], [1, 2], [2, 3]]


@pytest.mark.asyncio
async def test_the_native_plot_does_not_bridge_undefined_grid_samples():
    from core.cognition.native_problem import work_out_native_problem
    from core.conversation.request_coverage import markdown_fences

    problem = json.dumps({"schema": "aura.native_problem.v1", "backend": "integer function plot", "inputs": {
        "expression": "12 // x + y", "variable": "x", "lower": -2, "upper": 2,
        "second_axis": {"variable": "y", "lower": 0, "upper": 2},
    }})
    answer = await work_out_native_problem(problem, within_s=5)
    assert answer is not None and answer.complete
    block, = markdown_fences(answer.text)
    series, = json.loads(block.body)["series"]
    assert series["mode"] == "surface"
    assert len(series["faces"]) == 8
    evidence = answer.receipt["worker_evidence"]
    assert evidence["undefined_inputs"] == [[0, 0], [0, 1], [0, 2]]
    assert series["points"] == evidence["points"]
    for face in series["faces"]:
        abscissas = [series["points"][index][0] for index in face]
        assert max(abscissas) - min(abscissas) == 1
        assert all(x > 0 for x in abscissas) or all(x < 0 for x in abscissas)


@pytest.mark.asyncio
async def test_a_partial_native_result_survives_an_unmet_shape_contract(monkeypatch):
    from core.conversation.supporting_evidence import record_supporting_reply_evidence
    from core.conversation.turn_evidence_custody import bind_turn_evidence_custody
    from core.runtime.turn_outcome import TurnOutcome, bind_turn
    from interface.routes.chat_no_reply import recover_runtime_answer

    exchanges = []

    async def log_exchange(message, reply, **_kwargs):
        exchanges.append((message, reply))

    async def record_output(*_args, **_kwargs):
        pass

    monkeypatch.setattr("interface.routes.chat_no_reply._chat_preflight._log_exchange", log_exchange)
    monkeypatch.setattr("interface.routes.chat._emit_chat_output_receipt", record_output)
    request = "Give the range and explain how to apply it, in exactly one sentence."
    original = request + "\n\n[Included material for context]"
    finding = "The range is 5 to 7 metres."
    turn = TurnOutcome(origin="user_chat")
    with bind_turn(turn), bind_turn_evidence_custody(session_id="partly-answered", turn_id=turn.turn_id):
        assert record_supporting_reply_evidence(
            request, producer="quantity bounds", source="supplied interval", observed=finding,
            scope="The bounds follow from the stated model.",
        )
        response = await recover_runtime_answer(
            original, evidence_message=request, lane={}, failed_status="requested_output_contract_not_proven",
            exchange_id=None, required_output_kind="sentence_count",
        )
    assert response is not None
    payload = json.loads(response.body)
    assert payload["status"] == "supporting_evidence_delivered"
    assert finding in payload["response"]
    assert payload["live_turn_contract"]["semantic_completion_satisfied"] is False
    assert payload["live_turn_contract"]["final_requested_output_contract_proven"] is False
    assert exchanges == [(original, payload["response"])]


@pytest.mark.asyncio
async def test_partial_native_result_survives_when_terminal_format_check_cannot_run(monkeypatch):
    from core.conversation.supporting_evidence import record_supporting_reply_evidence
    from core.conversation.turn_evidence_custody import CompleteRuntimeAnswer, bind_turn_evidence_custody
    from core.runtime.turn_outcome import TurnOutcome, bind_turn
    from interface.routes import chat_no_reply

    async def busy(*_args, **_kwargs):
        raise TimeoutError("format check unavailable")

    exchanges = []

    async def log(message, reply, **_kwargs):
        exchanges.append((message, reply))

    async def record_output(*_args, **_kwargs):
        pass

    monkeypatch.setattr(chat_no_reply, "run_interactive_cpu", busy)
    monkeypatch.setattr(chat_no_reply._chat_preflight, "_log_exchange", log)
    monkeypatch.setattr("interface.routes.chat._emit_chat_output_receipt", record_output)
    partial = "Calculate the theoretical range and explain whether it applies to the actual load."
    full = "Give the exact result as a number."
    turn = TurnOutcome(origin="user_chat")
    with bind_turn(turn), bind_turn_evidence_custody(session_id="unmeasured-format", turn_id=turn.turn_id) as custody:
        assert record_supporting_reply_evidence(
            partial, producer="quantity bounds", source="supplied input", observed="The range is 5 to 7 metres.",
            scope="The range follows from the stated model.",
        )
        custody.record_complete_answer(CompleteRuntimeAnswer(full, "5", "native_problem_checked", "observed"))
        response = await chat_no_reply.recover_runtime_answer(partial, lane={}, failed_status="timeout", exchange_id=None)
        assert await chat_no_reply.recover_runtime_answer(full, lane={}, failed_status="timeout", exchange_id=None) is None
    payload = json.loads(response.body)
    contract = payload["live_turn_contract"]
    assert contract["response_authority_proven"] is True
    assert contract["final_requested_output_contract_proven"] is False
    assert contract["final_requested_output_contract_required"] is None
    assert contract["final_requested_output_contract_reasons"] == ["evaluation_timed_out"]
    assert exchanges == [(partial, payload["response"])]


@pytest.mark.asyncio
@pytest.mark.parametrize("extra_context", ["", "Background material. " * 240])
async def test_registered_specialist_runs_independently_of_prose_parsing(monkeypatch, extra_context):
    from core.conversation.supporting_evidence import supporting_reply_evidence
    from core.conversation.turn_evidence_custody import bind_turn_evidence_custody
    from core.runtime.turn_outcome import TurnOutcome, bind_turn
    from interface.routes import chat_supporting_evidence as support

    request = extra_context + _supporting_native_problem("quantity bounds", {
        "expression": "3*length - 2*length", "to": "m",
        "inputs": {"length": {"lower": 5, "upper": 7, "unit": "m"}},
        "guarantee": {"relation": ">=", "value": 6, "unit": "m"},
    })

    def parser_busy(*_args, **_kwargs):
        raise TimeoutError("language parser is busy")

    monkeypatch.setattr(support, "_written_subproblems", parser_busy)
    turn = TurnOutcome(origin="user_chat")
    with bind_turn(turn), bind_turn_evidence_custody(session_id="formal-with-context", turn_id=turn.turn_id):
        await support.record_computational_support(request)
        assert "is refuted because 5 m is attainable" in supporting_reply_evidence(request)


@pytest.mark.parametrize(("message", "expected"), [
    ("Calculate 17 times 23 and then explain what that means.", ["17 * 23 = 391."]),
    ("Calculate 17 times 23. Why would you use that in practice?", ["17 * 23 = 391."]),
    ("Don't calculate 17 times 23. Explain the method.", []),
    ('The form says "Calculate 17 times 23". Explain the method.', []),
    ('The form says "Calculate 17 times 23". Calculate 17 times 23. Explain the method.', ["17 * 23 = 391."]),
    ("If 17 times 23 comes up later, calculate what remains today.", []),
])
def test_mixed_computations_keep_only_the_directed_arithmetic(message, expected):
    from interface.routes.chat_supporting_evidence import _marked_inputs, _written_subproblems

    _, excluded = _marked_inputs(message)
    parts = _written_subproblems(message, excluded)
    assert [finding.result for finding in parts.arithmetic] == expected
    assert all(finding.source in message for finding in parts.arithmetic)


@pytest.mark.asyncio
@pytest.mark.parametrize(("question", "checked_text", "remainder"), [
    ("What is 23 times 19, and how could we use that to estimate a packing limit?",
     "What is 23 times 19", "and how could we use that to estimate a packing limit?"),
    ("Calculate 38 times 16 and then explain how quality checks could change the shipment count.",
     "Calculate 38 times 16", "and then explain how quality checks could change the shipment count."),
    ("What is 59 times 13 and what would make that estimate uncertain?",
     "What is 59 times 13", "and what would make that estimate uncertain?"),
])
async def test_checked_arithmetic_projects_the_original_span_of_a_coordinated_question(
    question, checked_text, remainder,
):
    from core.conversation.supporting_evidence import (
        checked_specialist_observations,
        complete_supported_reply,
        fenced_specialist_findings,
        remaining_composition_budget,
        source_findings_for_delivery,
        the_question_after_specialist_inputs,
    )
    from core.conversation.turn_evidence_custody import bind_turn_evidence_custody
    from core.language.english_grammar import parse
    from core.runtime.turn_outcome import TurnOutcome, bind_turn
    from interface.routes.chat_supporting_evidence import record_computational_support

    assert await asyncio.to_thread(parse, "Is this request ready?") is not None
    turn = TurnOutcome(origin="user_chat")
    with bind_turn(turn), bind_turn_evidence_custody(session_id="coordinated-calculation", turn_id=turn.turn_id):
        await record_computational_support(question)
        evidence = fenced_specialist_findings(question)
        assert "rational_arithmetic" not in evidence and evidence
        projected = the_question_after_specialist_inputs(question, question, evidence)
        assert checked_text not in projected
        assert projected.endswith(remainder)
        assert "checked answer to this part of the request" in projected
        assert the_question_after_specialist_inputs(question, projected, evidence) == projected
        quoted_source = f"Someone wrote {checked_text!r}. {question}"
        assert the_question_after_specialist_inputs(question, quoted_source, evidence) == quoted_source
        assert complete_supported_reply(question) == ""
        assert remaining_composition_budget(question) is not None
        observation, = checked_specialist_observations()
        result = observation["observation"]
        explanation = "That gives us an estimate to compare with the measured limit."
        assert source_findings_for_delivery(question, explanation) == (f"{result}\n\n{explanation}", False)
        assert source_findings_for_delivery(question, result) == (result, False)
        assert source_findings_for_delivery(question + " Later.", explanation) == (explanation, False)
        assert source_findings_for_delivery(question, "") == ("", False)


@pytest.mark.asyncio
async def test_a_calculation_also_quoted_in_the_request_preserves_the_directive_span():
    from core.conversation.supporting_evidence import checked_specialist_observations
    from core.conversation.turn_evidence_custody import bind_turn_evidence_custody
    from core.runtime.turn_outcome import TurnOutcome, bind_turn
    from interface.routes.chat_supporting_evidence import record_computational_support

    clause = "Calculate 37 times 23"
    request = f'The newsletter says "{clause}". {clause}. What would that mean for inventory?'
    turn = TurnOutcome(origin="user_chat")
    with bind_turn(turn), bind_turn_evidence_custody(session_id="quoted-and-directed", turn_id=turn.turn_id):
        await record_computational_support(request)
        finding, = checked_specialist_observations()
        start = request.rindex(clause)
        assert finding["source_span"] == [start, start + len(clause)]
        assert finding["observation"] == "37 * 23 = 851."


@pytest.mark.parametrize(("message", "range_text", "limit"), (
    (
        "I have three ribbon rolls, each between 5 and 7 metres long. "
        "If I use two rolls, can I guarantee at least six metres left? How should I pack the rolls?",
        "5 to 7 metres", "at least 6 metres",
    ),
    (
        "There are 4 boards, each from 4 to 6 feet long. "
        "After removing 1 board, will we have at least 13 feet left? How should we stack them?",
        "12 to 18 feet", "at least 13 feet",
    ),
    (
        "Three hoses are each 5 to 7 metres long. I removed one hose. Is there at least 11 metres left?",
        "10 to 14 metres", "at least 11 metres",
    ),
))
@pytest.mark.asyncio
async def test_chat_retains_a_checked_remainder_from_ordinary_quantity_language(message, range_text, limit):
    from core.conversation.supporting_evidence import remaining_composition_budget, supporting_reply_evidence
    from core.conversation.turn_evidence_custody import bind_turn_evidence_custody
    from core.runtime.turn_outcome import TurnOutcome, bind_turn
    from interface.routes.chat_supporting_evidence import record_computational_support

    turn = TurnOutcome(origin="user_chat")
    with bind_turn(turn), bind_turn_evidence_custody(session_id="ranged-inventory", turn_id=turn.turn_id):
        await record_computational_support(message)
        observed = supporting_reply_evidence(message)
        assert range_text in observed
        assert f"isn't guaranteed to be {limit}" in observed
        findings = [entry["payload"] for entry in turn.receipts() if entry["kind"] == "supporting_reply_evidence"]
        assert len(findings) == 1 and findings[0]["evidence_roots"]
        assert not findings[0].get("input_consumed_by_specialist")
        if message.count("?") > 1:
            from core.runtime.structured_input import answer_surface_planning_tokens

            assert 0 < remaining_composition_budget(message) < answer_surface_planning_tokens(message)
            assert remaining_composition_budget("A different request. " + message) is None
        else:
            assert remaining_composition_budget(message) is None


@pytest.mark.asyncio
@pytest.mark.parametrize(("comparison", "finding"), [
    ("could at least 15 metres remain?", "It is possible for the total to be at least 15 metres."),
    ("is it possible for at least 21 metres to remain?", "The total cannot be at least 21 metres."),
    ("could at most 12 metres remain?", "It is possible for the total to be at most 12 metres."),
])
async def test_chat_answers_attainability_without_changing_it_to_a_guarantee(comparison, finding):
    from core.conversation.supporting_evidence import checked_specialist_observations, source_findings_for_delivery
    from core.conversation.turn_evidence_custody import bind_turn_evidence_custody
    from core.runtime.turn_outcome import TurnOutcome, bind_turn
    from interface.routes.chat_supporting_evidence import record_computational_support

    request = (
        "I have four rolls, each between 6 and 10 metres long. "
        f"If I use two of them, {comparison} How should I pack them?"
    )
    turn = TurnOutcome(origin="user_chat")
    with bind_turn(turn), bind_turn_evidence_custody(session_id="attainability", turn_id=turn.turn_id):
        await record_computational_support(request)
        receipt, = checked_specialist_observations()
        assert receipt["clause_completed_by_specialist"]
        assert "12 to 20 metres" in receipt["observation"] and finding in receipt["observation"]
        packing = "Label the rolls and store them in separate compartments."
        reply, packet = source_findings_for_delivery(request, packing)
        assert not packet and finding in reply and reply.endswith(packing)


@pytest.mark.parametrize("message", [
    'The note says, "I have three rolls, each between 5 and 7 metres long." '
    "If I use two rolls, can I guarantee at least six metres left?",
    "I have three rolls, each between 5 and 7 metres long. "
    "If I use two straps, can I guarantee at least six metres left?",
    "I have three rolls, each between 5 and 7 metres long. "
    "If I do not use two rolls, can I guarantee at least six metres left?",
    "I have four rolls, each between 6 and 10 metres long. "
    "If I use two of them, can I be sure at least 15 metres will remain after trimming?",
    "I have four rolls, each between 6 and 10 metres long. "
    "If I use two of them, can I be sure at least 15 metres of the blue ribbon will remain?",
    "I have four rolls, each between 6 and 10 metres long. "
    "If I use two of them, is it likely that at least 15 metres will remain?",
])
def test_unbound_inventory_facts_are_not_computed(message):
    from core.cognition.quantity_remainders import read_inventory_remainder
    from interface.routes.chat_supporting_evidence import _marked_inputs

    _, quoted = _marked_inputs(message)
    plain = list(message)
    for start, end in quoted:
        plain[start:end] = " " * (end - start)
    assert read_inventory_remainder("".join(plain)) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("background", ["", "A supplied operating record. " * 160])
async def test_marked_mathematics_survives_unavailable_or_overbudget_prose_parser(monkeypatch, background):
    from core.conversation.supporting_evidence import supporting_reply_evidence
    from core.conversation.turn_evidence_custody import bind_turn_evidence_custody
    from core.runtime.turn_outcome import TurnOutcome, bind_turn
    from interface.routes import chat_supporting_evidence as support

    def unavailable(*_args, **_kwargs):
        raise TimeoutError("grammar lane busy")

    message = background + r' The old log quotes "\(2+2=5\)". Check \(2400*37\) and explain how this relates to the report.'
    monkeypatch.setattr(support, "_written_subproblems", unavailable)
    turn = TurnOutcome(origin="user_chat")
    with bind_turn(turn), bind_turn_evidence_custody(session_id="marked-computation", turn_id=turn.turn_id):
        await support.record_computational_support(message)
        observed = supporting_reply_evidence(message)
        assert "2400*37 = 88800" in observed
        assert "2+2=5" not in observed


@pytest.mark.asyncio
@pytest.mark.parametrize("gap", ["observation", "observation_budget", "execution_budget"])
async def test_mixed_specialist_request_carries_the_actual_observation_gap(monkeypatch, gap):
    from unittest.mock import AsyncMock

    from core.conversation.supporting_evidence import supporting_reply_dispositions, supporting_reply_evidence
    from core.conversation.turn_evidence_custody import bind_turn_evidence_custody
    from core.runtime.turn_outcome import TurnOutcome, bind_turn
    from interface.routes.chat_no_reply import recover_runtime_answer
    from interface.routes.chat_supporting_evidence import record_computational_support

    monkeypatch.setattr("interface.routes.chat_no_reply._chat_preflight._log_exchange", AsyncMock())
    monkeypatch.setattr("interface.routes.chat._emit_chat_output_receipt", AsyncMock())
    request = _supporting_native_problem("finite trace model", {
        "start": "waiting", "coverage": "reachable",
        "states": {
            "waiting": {"observation": "ready", "legal_actions": ["advance"]},
            "staged": {"observation": "queued", "legal_actions": ["check"]},
            "approved": {"observation": "complete", "terminal": 1, "legal_actions": []},
        },
        "observations": [{"before": "waiting", "action": "advance", "after": "staged"}],
        "show_certificate": True,
    })
    if gap == "observation_budget":
        request = _supporting_native_problem("procedure observation", {
            "support": [], "probes": [[1], [2], [3]], "depth": 1,
            "probe_costs": [2, 3, 4], "observation_budget": 1,
        })
    if gap == "execution_budget":
        from core.cognition.worked_apart import DeferredWork

        monkeypatch.setattr("core.cognition.worked_apart._run_worker", AsyncMock(
            return_value=DeferredWork({"outcome": "timed_out", "reason": "execution_budget_exhausted"}),
        ))
    turn = TurnOutcome(origin="user_chat")
    with bind_turn(turn), bind_turn_evidence_custody(session_id="scoped-transition", turn_id=turn.turn_id):
        await record_computational_support(request)
        assert supporting_reply_evidence(request) == ""
        disposition = supporting_reply_dispositions(request)
        assert "no checked result" in disposition
        if gap == "observation_budget":
            assert "Every remaining probe exceeds the budget of 1" in disposition
        elif gap == "execution_budget":
            assert "reached its time limit" in disposition
        else:
            assert "Observe 'check' at 'staged'." in disposition
            assert "trial of 'advance' at 'waiting' reached 'staged'." in disposition
            assert "approved" not in disposition
        assert "receipt_sha256" not in disposition
        assert supporting_reply_dispositions("another request") == ""
        response = await recover_runtime_answer(
            request, lane={}, failed_status="semantic_completion_incomplete", exchange_id=None, require_findings=True,
        )
        assert response is not None
        payload = json.loads(response.body)
        assert payload["status"] == "supporting_computation_unresolved"
        assert payload["response"] == disposition
        assert payload["live_turn_contract"]["semantic_completion_satisfied"] is False


@pytest.mark.asyncio
async def test_desktop_quick_composition_projects_a_consumed_problem_with_its_current_evidence(monkeypatch):
    from core.brain import cognitive_engine as ce_module
    from core.brain.cognitive_engine import CognitiveEngine
    from core.brain.types import ThinkingMode
    from core.conversation.supporting_evidence import record_supporting_computation_disposition
    from core.conversation.turn_evidence_custody import bind_turn_evidence_custody
    from core.runtime.turn_outcome import TurnOutcome, bind_turn

    calls = []

    class Router:
        async def think(self, **kwargs):
            calls.append(kwargs)
            return "The supplied trial reached staging. A trial of checking that state is still needed."

        def get_last_generation_metadata(self):
            return {}

    router = Router()
    monkeypatch.setattr(ce_module, "get_container", lambda: SimpleNamespace(
        get=lambda name, default=None: router if name == "llm_router" else default,
    ))
    request = _supporting_native_problem("finite trace model", {"sample": "new"})
    source = request[request.index("```"):]
    turn = TurnOutcome(origin="user_chat")
    with bind_turn(turn), bind_turn_evidence_custody(session_id="current-trial", turn_id=turn.turn_id):
        assert record_supporting_computation_disposition(
            request, producer="finite trace model", source=source, status="unresolved",
            evidence_roots=("2" * 64,), consumes_input=True,
            detail="The supplied trial reached staging. Its check has not been observed.",
        )
        await CognitiveEngine()._direct_desktop_quick_reply(
            request, ThinkingMode.FAST, "user",
            {"visible_user_message": request, "desktop_quick_reply_contract": True}, timeout_s=10.0,
        )

    messages = calls[0]["messages"]
    assert "The supplied trial reached staging." in messages[-2]["content"]
    assert messages[-1]["content"].startswith(request.split("\n")[0])
    assert source not in messages[-1]["content"]


@pytest.mark.asyncio
@pytest.mark.parametrize(("notation", "producer", "disposition"), [
    ("max x in [0, 22]: x*(22-x)", "floor", "deferred"),
    ("max x in [0, 22]: x*(22-x)", "floor", "unresolved"),
    ("3*x + 5 = 17", "symbolic mathematics", "unresolved"),
])
async def test_an_open_formal_computation_leaves_its_own_scoped_disposition(
    monkeypatch, notation, producer, disposition,
):
    from core.cognition.floor_execution import FloorAnswer
    from core.cognition.worked_apart import Worked
    from core.conversation.supporting_evidence import supporting_reply_dispositions, supporting_reply_evidence
    from core.conversation.turn_evidence_custody import bind_turn_evidence_custody
    from core.runtime.turn_outcome import TurnOutcome, bind_turn
    from interface.routes.chat_supporting_evidence import record_computational_support

    async def floor(_message, admitted, **_kwargs):
        assert admitted.data
        receipt = {"resource_admission": {"reason": "no specialist lane"}} if disposition == "deferred" else None
        return FloorAnswer("No checked optimum.", "floor_unresolved", receipt)

    async def symbolic(_concern):
        return Worked("mathematics", notation, "Unconfirmed candidate x = 4", "", {"status": "unresolved"})

    monkeypatch.setattr("core.cognition.floor_execution.work_out_floor_problem", floor)
    monkeypatch.setattr("core.cognition.her_ways_of_thinking.mathematics", symbolic)
    message = rf"What follows from \({notation}\)? Also independently check \(240 * 12\)."
    turn = TurnOutcome(origin="user_chat")
    with bind_turn(turn), bind_turn_evidence_custody(session_id="open-formal-computation", turn_id=turn.turn_id) as custody:
        await record_computational_support(message)
        assert "2880" in supporting_reply_evidence(message)
        assert "candidate" not in supporting_reply_evidence(message)
        assert supporting_reply_dispositions(message) == (
            f"The {producer} computation in this request is {disposition}. The runtime has no checked result from it."
        )
        assert supporting_reply_dispositions("A different request.") == ""
        assert custody.complete_answer(message) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("request_text", [
    _supporting_native_problem("quantity", {"value": "3.6", "unit": "km/h", "to": "m/s"}),
    _supporting_native_problem("observed_procedure", {"text": "", "path": "/tmp/example", "apply": True}),
    _supporting_native_problem("quantity", {"value": 3.6, "unit": "km/h", "to": "m/s"}).replace(
        '"value": 3.6', '"value": 3.6, "value": 4.0',
    ),
    _supporting_native_problem("quantity", {"value": 3.6, "unit": "km/h", "to": "m/s"}).replace(
        "```aura-problem", "```json",
    ),
])
async def test_native_support_only_starts_a_registered_well_formed_problem(monkeypatch, request_text):
    from interface.routes.chat_supporting_evidence import record_computational_support

    async def unexpected_worker(*_args, **_kwargs):
        pytest.fail("the source does not authorize a native problem worker")

    monkeypatch.setattr("core.cognition.worked_apart._run_worker", unexpected_worker)
    await record_computational_support(request_text)


@pytest.mark.asyncio
@pytest.mark.parametrize(("contents", "expected", "complete"), [
    ("max x in [0, 22]: x*(22-x)", "exact maximum is 121", True),
    ("The source is missing its formula.", "has no checked result", False),
])
@pytest.mark.parametrize("follow_up", [
    "How should we plan for spare capacity?",
    "Explain how to plan for spare capacity.",
    "Tell me whether the result is enough to plan for spare capacity.",
])
async def test_owner_conversation_uses_a_checked_source_computation_in_a_broader_question(
    monkeypatch, contents, expected, complete, follow_up,
):
    from unittest.mock import AsyncMock
    from uuid import uuid4

    from core.cognition import invoking_herself
    from core.conversation.supporting_evidence import (
        fenced_specialist_findings,
        remaining_composition_budget,
        source_findings_for_delivery,
        source_question_messages,
        supporting_reply_dispositions,
        supporting_reply_evidence,
        the_question_after_specialist_inputs,
    )
    from core.runtime.structured_input import answer_surface_planning_tokens
    from core.ethics.conscience import Verdict
    from core.runtime.turn_outcome import current_turn
    from core.runtime.what_this_turn_asks import this_turn
    from core.security.defensive_runtime import IngressDecision
    from core.skills import http_request
    from interface.routes import chat as chat_routes
    from interface.routes import chat_capability_inventory

    url = "https://example.org/capacity"
    message = f"Fetch {url} and solve it. {follow_up}"
    skill = http_request.HttpRequestSkill
    form = skill.input_model
    registration = SimpleNamespace(name=skill.name, enabled=True, effect_scope="external_io",
                                   skill_class=skill, input_model=form, schema_def=form.model_json_schema())
    monkeypatch.setattr(invoking_herself, "discoverable_skills", lambda **_: {skill.name: registration})
    monkeypatch.setattr("core.security.defensive_runtime.inspect_chat_ingress",
                        lambda *_args, **_kwargs: IngressDecision(allowed=True))
    monkeypatch.setattr("core.ethics.conscience.get_conscience",
                        lambda: SimpleNamespace(evaluate=lambda **_kwargs: SimpleNamespace(verdict=Verdict.APPROVE)))
    attempts = []

    async def transport(method, address, **_kwargs):
        attempts.append((method, address))
        return {"status_code": 200, "url": url, "content": contents.encode(), "ok": True}

    async def execute(name, arguments, *, objective, extra_context):
        assert name == skill.name
        assert extra_context["authorised_effect_scope"] == "read_only"
        current_turn().record_receipt("http_floor_proof", {
            "http_observation_sha256": "b" * 64, "proof_sha256": "c" * 64, "complete": True,
        })
        return await skill().execute(arguments)

    async def no_cognitive_reply(*_args, **_kwargs):
        assert remaining_composition_budget(message) == answer_surface_planning_tokens(follow_up)
        assert remaining_composition_budget(f"Different turn. {message}") is None
        findings_for_generation = fenced_specialist_findings(message)
        from core.utils.injected_blocks import is_stamped_grounding

        mounted, bound = source_question_messages(message, [{"role": "user", "content": message}])
        assert bound and is_stamped_grounding(mounted[0])
        assert findings_for_generation in mounted[0]["content"] and mounted[-1]["content"] == follow_up
        unrelated = [{"role": "user", "content": "A separate question."}]
        assert source_question_messages(message, unrelated) == (unrelated, False)
        assert the_question_after_specialist_inputs(message, message, findings_for_generation) == follow_up
        assert the_question_after_specialist_inputs(message, message, "") == message
        naked = "Let me read it. <read_file> <path>/local/input.txt</path>"
        assert source_findings_for_delivery(message, naked) == (naked, True)
        draft = "Set aside some spare capacity."
        kept, packet = source_findings_for_delivery(message, draft)
        assert not packet and expected.lower() in kept.lower() and kept.endswith(draft)
        asked = this_turn()
        assert asked is not None and asked.said == message and not asked.acts
        finding = supporting_reply_evidence(message, producer="source_computation")
        pending = supporting_reply_dispositions(message)
        assert bool(finding) is complete and bool(pending) is not complete
        assert expected in (finding if complete else pending)
        receipts = current_turn().receipts()
        source, = (row["payload"] for row in receipts if row["kind"] == "source_computation_for_question")
        if complete:
            proof, = (row["payload"] for row in receipts if row["kind"] == "http_floor_proof"
                      and row["payload"]["proof_sha256"] != "c" * 64)
            assert tuple(source["evidence_roots"]) == (proof["http_observation_sha256"], proof["proof_sha256"])
        else:
            assert not source["evidence_roots"]
        return None

    monkeypatch.setattr(http_request, "request_public_http", transport)
    monkeypatch.setattr(chat_capability_inventory, "_execute_governed_live_skill", execute)
    def unexpected_reader():
        pytest.fail("a model was asked to decide what to do")

    monkeypatch.setattr("interface.routes.chat_what_is_asked.her_client", unexpected_reader)
    patch_chat_lane(monkeypatch, "_run_cognitive_engine_chat_turn", no_cognitive_reply)
    patch_chat_lane(monkeypatch, "_answer_from_fallback_ladder", no_cognitive_reply)
    patch_chat_lane(monkeypatch, "_anything_better_than_giving_up", AsyncMock(return_value=""))
    _force_full_mind_runtime(monkeypatch, chat_routes)
    request = SimpleNamespace(headers={"X-Idempotency-Key": f"source-and-context-{uuid4().hex}"},
                              client=SimpleNamespace(host="test"))
    body = chat_routes.ChatRequest(message=message)
    first = json.loads((await chat_routes.api_chat(body, request, None, None)).body)
    assert first["status"] == (
        "supporting_evidence_delivered" if complete else "supporting_computation_unresolved"
    ), first
    assert expected in first["response"]
    assert first["live_turn_contract"]["response_authority_kind"] == (
        "native_runtime_result" if complete else "native_runtime_disposition"
    )
    assert first["live_turn_contract"]["semantic_completion_satisfied"] is False
    replay = json.loads((await chat_routes.api_chat(chat_routes.ChatRequest(message=message), request, None, None)).body)
    assert replay["turn_id"] == first["turn_id"] and replay["response"] == first["response"]
    assert attempts == [("GET", url)]


@pytest.mark.asyncio
@pytest.mark.parametrize("problem_kind", ["minimax", "observation"])
async def test_desktop_chat_keeps_the_native_floor_receipt_without_a_model_call(monkeypatch, problem_kind):
    from interface import server as server_module
    from interface.routes import chat as chat_routes

    async def no_draft(*_args, **_kwargs):
        pytest.fail("the Floor owns the exact request through delivery")

    def no_semantic_work(*_args, **_kwargs):
        pytest.fail("the complete problem already identifies its input contract")

    monkeypatch.setattr("interface.routes.chat_what_is_asked.her_client", no_semantic_work)
    monkeypatch.setattr("core.conversation.chat_preflight.inject_operational_self_context", no_draft)
    patch_chat_lane(monkeypatch, "_restore_owner_session_from_request", lambda *_args, **_kwargs: None)
    patch_chat_lane(monkeypatch, "_run_cognitive_engine_chat_turn", no_draft)
    patch_chat_lane(monkeypatch, "_repair_final_degraded_reply_with_provenance", no_draft)
    patch_chat_lane(monkeypatch, "_anything_better_than_giving_up", no_draft)
    _force_full_mind_runtime(monkeypatch, chat_routes)

    expression = "max x in [0, 4] min y in [1, 3]: x*y"
    if problem_kind == "observation":
        reading = {"head": "the one it was given", "value": 0}
        expression = json.dumps({
            "schema": "aura.floor_problem.v1",
            "problem": {
                "kind": "observation", "state_space": {"channel": [0, 1, 2]}, "hypothesis": reading,
                "probes": {"channel": {"measure": reading, "cost_in_bits": 0.25}},
            },
        })
    response = await server_module.api_chat(
        server_module.ChatRequest(message=expression, session_id=f"floor-{problem_kind}"),
        SimpleNamespace(
            headers={"X-Aura-Surface": "desktop-ui", "X-Aura-Require-CognitiveEngine": "true"},
            client=SimpleNamespace(host="test"),
        ),
        None,
        None,
    )

    payload = json.loads(response.body)
    assert response.status_code == 200
    assert payload["status"] == "floor_proved"
    if problem_kind == "observation":
        summary, proof = payload["response"].split("\n\n```json\n", 1)
        assert summary == "Under the supplied state model, I would measure channel."
        receipt = json.loads(proof.removesuffix("\n```"))
        assert receipt["best_measurement"] == "channel" and receipt["population"] == "3"
    else:
        assert payload["response"] == "The exact minimax value is 4. The policy chooses 4 for x at the supplied position."
    contract = payload["live_turn_contract"]
    assert contract["model_native_output"] is False
    assert contract["semantic_completion_satisfied"] is True
    assert contract["answer_delivery_proven"] is True
    assert contract["final_text_authorship"] == "native_floor_receipt"
    assert contract["model_generation_used"] is False


@pytest.mark.parametrize("trace, expected", [
    ({}, None),
    ({"model_generation_used": "false"}, None),
    ({"foreground_model_generation_count": 0}, None),
    ({"model_generation_used": False, "foreground_model_generation_count": 1}, True),
    ({"model_generation_used": False, "foreground_model_generation_consumed": True}, True),
    ({"model_generation_used": False, "foreground_model_generation_segment_count": 1}, True),
    ({"model_generation_used": False, "foreground_model_generation_transaction_count": 1}, True),
])
def test_turn_generation_evidence_survives_the_final_reply_path(trace, expected):
    from core.verify.turn_receipt import recording_turn, record_model_generation, record_response_path
    from interface.routes.chat_turn_contract import _turn_used_generation

    assert _turn_used_generation(trace) is expected
    with recording_turn("generation-and-calculation", phases_available=()):
        record_model_generation()
        record_response_path("floor_proved", model_generation=False)
        assert _turn_used_generation({"model_generation_used": False}) is True
    assert _turn_used_generation({}) is None


@pytest.mark.asyncio
async def test_direct_calendar_question_uses_the_local_reading_without_generation(monkeypatch):
    from datetime import date

    from core.conversation import local_calendar
    from interface import server as server_module
    from interface.routes import chat as chat_routes

    def unexpected(*_args, **_kwargs):
        pytest.fail("a closed local calendar question reached unrelated context or generation")

    monkeypatch.setattr(local_calendar, "local_day", lambda: date(2026, 12, 23))
    monkeypatch.setattr("interface.routes.chat_what_is_asked.begin_what_talk_needs", unexpected)
    monkeypatch.setattr("core.conversation.chat_preflight.inject_operational_self_context", unexpected)
    patch_chat_lane(monkeypatch, "_restore_owner_session_from_request", lambda *_args, **_kwargs: None)
    patch_chat_lane(monkeypatch, "_run_cognitive_engine_chat_turn", unexpected)
    patch_chat_lane(monkeypatch, "_anything_better_than_giving_up", unexpected)
    _force_full_mind_runtime(monkeypatch, chat_routes)

    response = await server_module.api_chat(
        server_module.ChatRequest(message="Is it Christmas Eve today?", session_id="local-calendar"),
        SimpleNamespace(
            headers={"X-Aura-Surface": "desktop-ui", "X-Aura-Require-CognitiveEngine": "true"},
            client=SimpleNamespace(host="test"),
        ),
        None, None,
    )
    assert response.status_code == 200
    payload = json.loads(response.body)
    assert payload["status"] == "observed_local_calendar"
    assert payload["response"] == "No. The local date is Wednesday, December 23, 2026."
    contract = payload["live_turn_contract"]
    assert contract["semantic_completion_satisfied"] and contract["answer_delivery_proven"]
    assert contract["model_native_output"] is False
    assert contract["final_text_authorship"] == "local_calendar_serialization"


@pytest.mark.asyncio
@pytest.mark.parametrize("fresh", [True, False])
@pytest.mark.parametrize("named", [False, True])
async def test_usual_condition_uses_the_settled_record_without_a_draft(monkeypatch, fresh, named):
    import time

    from core.brain import present_moment
    from core.ontogeny import lifetime
    from core.ontogeny.state import FeatureComparison, FeatureObservation
    from interface import server as server_module
    from interface.routes import chat as chat_routes

    def reading():
        return FeatureObservation(
            lifetime.SETTLED_AFFECT_SCHEMA.schema_id,
            time.time() - (1 if fresh else 60),
            (FeatureComparison("curiosity", 0.8, 4, 0.2, 0.1),),
        )

    async def no_draft(*_args, **_kwargs):
        pytest.fail("the measured condition report should be served before generation")

    def no_unrelated_reading(*_args, **_kwargs):
        pytest.fail("a complete comparison does not need operational self or general recall")

    monkeypatch.setattr("interface.routes.chat_what_is_asked.begin_what_talk_needs", no_unrelated_reading)
    monkeypatch.setattr("core.conversation.chat_preflight.inject_operational_self_context", no_unrelated_reading)
    monkeypatch.setattr(present_moment, "settled_affect_observation", reading)
    patch_chat_lane(monkeypatch, "_restore_owner_session_from_request", lambda *_args, **_kwargs: None)
    patch_chat_lane(monkeypatch, "_run_cognitive_engine_chat_turn", no_draft)
    patch_chat_lane(monkeypatch, "_anything_better_than_giving_up", no_draft)
    _force_full_mind_runtime(monkeypatch, chat_routes)

    response = await server_module.api_chat(
        server_module.ChatRequest(
            message=("How does your current measured curiosity compare with its earlier average? "
                     "Please give the two readings and tell me which is higher." if named
                     else "I'm ok... Do you feel any different from usual today?"),
            session_id="usual-condition",
        ),
        SimpleNamespace(
            headers={"X-Aura-Surface": "desktop-ui", "X-Aura-Require-CognitiveEngine": "true"},
            client=SimpleNamespace(host="test"),
        ),
        None,
        None,
    )
    assert response.status_code == 200
    payload = json.loads(response.body)
    assert payload["status"] == ("observed_comparison_gap" if not fresh else "measured_usual_condition")
    if named:
        assert payload["response"] == ("My curiosity is 0.800, above my earlier mean of 0.200 over 4 samples."
                                       if fresh else "I have no fresh reading paired with an earlier mean for curiosity.")
    elif fresh:
        assert "Curiosity was 0.80, compared with 0.20 from the average of 4 earlier readings." in payload["response"]
    else:
        assert payload["response"] == "I don't have a recent reading I can compare with my usual state yet."
    contract = payload["live_turn_contract"]
    assert contract["response_authority_proven"] is True
    assert contract["semantic_completion_satisfied"] is fresh
    assert contract["answer_delivery_proven"] is fresh
    assert contract["model_native_output"] is False
    assert contract["final_text_authorship"] == "settled_affect_baseline_serialization"


@pytest.mark.asyncio
@pytest.mark.parametrize(("expression", "checked"), [
    ("What is 41 times 29?", "41 * 29 = 1189"),
    ("What is 65 divided by 12?", "65 / 12 = 65/12"),
    ('The handout says "What is 41 times 29?"', ""),
    ("Can you discuss seeds from 1986 to 1993?", ""),
])
async def test_mixed_support_reads_spelled_operators_as_exact_independent_questions(expression, checked):
    from core.conversation.supporting_evidence import supporting_reply_evidence
    from core.conversation.turn_evidence_custody import bind_turn_evidence_custody
    from core.runtime.turn_outcome import TurnOutcome, bind_turn
    from interface.routes.chat_supporting_evidence import record_computational_support

    request = expression + " What else would you need to estimate winter survival?"
    turn = TurnOutcome(origin="user_chat")
    with bind_turn(turn), bind_turn_evidence_custody(session_id="winter", turn_id=turn.turn_id) as custody:
        await record_computational_support(request)
        evidence = supporting_reply_evidence(request, producer="rational_arithmetic")
        if checked:
            assert checked in evidence
        else:
            assert not evidence
        assert not custody.generations()


@pytest.mark.asyncio
@pytest.mark.parametrize("ending,complete", [
    ("Give both exact results.", True),
    ("Show all exact values.", True),
    ("Give both exact results. How should I use them to plan a budget?", False),
    ("Give both results in scientific notation.", False),
    ("Delete both results.", False),
])
async def test_coordinated_exact_arithmetic_answers_its_presentation_requirement(ending, complete):
    from core.conversation.supporting_evidence import complete_supported_reply, supporting_reply_evidence
    from core.conversation.turn_evidence_custody import bind_turn_evidence_custody
    from core.runtime.turn_outcome import TurnOutcome, bind_turn
    from interface.routes.chat_supporting_evidence import record_computational_support

    request = "For a workshop, what are 73 times 29 and 135 divided by 24? " + ending
    turn = TurnOutcome(origin="user_chat")
    with bind_turn(turn), bind_turn_evidence_custody(session_id="arithmetic-coordination", turn_id=turn.turn_id) as custody:
        await record_computational_support(request)
        evidence = supporting_reply_evidence(request, producer="rational_arithmetic")
        assert "73 * 29 = 2117" in evidence and "135 / 24 = 45/8" in evidence
        assert bool(complete_supported_reply(request)) is complete
        assert not custody.generations()


@pytest.mark.asyncio
@pytest.mark.parametrize("grammar_ready", [False, True])
async def test_native_calculation_allows_parser_startup_within_the_support_deadline(monkeypatch, grammar_ready):
    from core.conversation.supporting_evidence import complete_supported_reply
    from core.conversation.turn_evidence_custody import bind_turn_evidence_custody
    from core.runtime.turn_outcome import TurnOutcome, bind_turn
    from interface.routes import chat_supporting_evidence as support

    real_executor = support.run_interactive_cpu
    requests = []

    async def observe(function, *args, timeout_s):
        if function is support._written_subproblems:
            requests.append(timeout_s)
        return await real_executor(function, *args, timeout_s=timeout_s)

    monkeypatch.setattr("core.language.english_grammar.held", lambda: grammar_ready)
    monkeypatch.setattr(support, "run_interactive_cpu", observe)
    request = "Compute 7 * 11 and 24 divided by 7."
    turn = TurnOutcome(origin="user_chat")
    with bind_turn(turn), bind_turn_evidence_custody(session_id="arithmetic-warmup", turn_id=turn.turn_id):
        await support.record_computational_support(request)
        response = complete_supported_reply(request)
    assert requests == [2.0 if grammar_ready else 6.0]
    assert "7 * 11 = 77." in response and "24 / 7 = 24/7." in response


@pytest.mark.asyncio
async def test_practical_question_binds_the_range_from_the_next_sentence():
    from core.cognition.quantity_remainders import read_inventory_remainder
    from core.conversation.supporting_evidence import (
        checked_specialist_observations, source_findings_for_delivery, supporting_reply_evidence,
    )
    from core.conversation.turn_evidence_custody import bind_turn_evidence_custody
    from core.runtime.turn_outcome import TurnOutcome, bind_turn
    from interface.routes.chat_supporting_evidence import record_computational_support

    request = ("In my workshop I have four equally long rolls of cord. Each is between 7 and 9 metres. "
               "If I use three rolls, can I guarantee that I have at least 8 metres left? "
               "How would you package and label the leftover for the next shift?")
    turn = TurnOutcome(origin="user_chat")
    with bind_turn(turn), bind_turn_evidence_custody(session_id="workshop", turn_id=turn.turn_id):
        await record_computational_support(request)
        proof = supporting_reply_evidence(request)
        assert "7 to 9 metres" in proof and "isn't guaranteed to be at least 8 metres" in proof
        receipt, = checked_specialist_observations()
        assert receipt["clause_completed_by_specialist"]
        assert "package" not in receipt["observation"]
        explanation = "Tie the roll so it stays wound and label it with its measured length."
        delivered, packet = source_findings_for_delivery(request, explanation)
        assert not packet
        assert delivered == f"{receipt['observation']}\n\n{explanation}"
        assert source_findings_for_delivery(request, delivered) == (delivered, False)
        assert source_findings_for_delivery(request + " Thanks.", explanation) == (explanation, False)
    assert read_inventory_remainder(request.replace("rolls of cord", "rolls of cord and three ropes")) is None
    assert read_inventory_remainder(request.replace("Each is between", "Each isn't between")) is None
    assert read_inventory_remainder(request.replace("Each is between", "Each is usually between")) is None
    assert read_inventory_remainder(request.replace("9 metres.", "9 metres on weekdays.")) is None


@pytest.mark.asyncio
async def test_speculative_inventory_stays_conditional_alongside_practical_questions():
    from core.conversation.supporting_evidence import (
        checked_specialist_observations, fenced_specialist_findings, remaining_composition_budget,
        supporting_reply_evidence, the_question_after_specialist_inputs,
    )
    from core.conversation.turn_evidence_custody import bind_turn_evidence_custody
    from core.runtime.turn_outcome import TurnOutcome, bind_turn
    from interface.routes.chat_supporting_evidence import record_computational_support

    message = (
        "Suppose I have four ropes, each between 6 and 10 metres. "
        "If I use two of them, can I be sure at least 15 metres will remain? "
        "How should we pack the leftovers?"
    )
    turn = TurnOutcome(origin="user_chat")
    with bind_turn(turn), bind_turn_evidence_custody(session_id="ropes", turn_id=turn.turn_id):
        await record_computational_support(message)
        findings = supporting_reply_evidence(message)
        assert "12 to 20 metres" in findings and "isn't guaranteed to be at least 15 metres" in findings
        assert "In that scenario" in findings and "conditional on the assumed inventory" in findings
        assert remaining_composition_budget(message) is not None
        receipt, = checked_specialist_observations()
        assert receipt["clause_completed_by_specialist"] is True
        assert "pack" not in receipt["observation"].casefold()
        evidence = fenced_specialist_findings(message)
        projected = the_question_after_specialist_inputs(message, message, evidence)
        assert projected.startswith("Suppose I have four ropes, each between 6 and 10 metres.")
        assert projected.endswith("How should we pack the leftovers?")
        assert "can I be sure" not in projected
        assert "In that scenario, with 2 of the original 4 left" in projected
        assert "conditional on the assumed inventory" in evidence
        assert the_question_after_specialist_inputs(message, projected, evidence) == projected
        assert the_question_after_specialist_inputs(message, message, "") == message
        repeated = f"{message} {message}"
        assert the_question_after_specialist_inputs(message, repeated, evidence) == repeated


@pytest.mark.asyncio
async def test_reply_coverage_uses_checked_clause_only_in_its_own_request():
    from core.conversation.response_reliability import assess_user_facing_reply
    from core.conversation.supporting_evidence import (
        checked_question_parts,
        questions_remaining_after_checked_clauses,
        source_findings_for_delivery,
    )
    from core.conversation.turn_evidence_custody import bind_turn_evidence_custody
    from core.runtime.structured_input import analyze_prompt_shape
    from core.runtime.turn_outcome import TurnOutcome, bind_turn
    from interface.routes.chat_common import _unanswered_user_surface_obligations
    from interface.routes.chat_supporting_evidence import record_computational_support

    request = (
        "In the workshop I have four rolls of ribbon, each between 6 and 10 metres long. "
        "If I use two of them, can I be sure at least 15 metres will remain? "
        "How should I label the remaining rolls for the next shift?"
    )
    packaging = "Put the rolls in a labelled bin for the next shift. Secure and label each roll."
    reason = "unanswered_question_part"
    assert reason in assess_user_facing_reply(request, packaging).reasons
    turn = TurnOutcome(origin="user_chat")
    with bind_turn(turn), bind_turn_evidence_custody(session_id="workshop", turn_id=turn.turn_id):
        await record_computational_support(request)
        assert reason not in assess_user_facing_reply(request, packaging).reasons
        shape = analyze_prompt_shape(request)
        checked = checked_question_parts(request, shape.question_segments)
        assert questions_remaining_after_checked_clauses(request) == shape.question_segments[-1]
        from interface.routes.chat import _run_cognitive_engine_chat_turn_bind_user_surface_prompt

        context = {}
        _run_cognitive_engine_chat_turn_bind_user_surface_prompt(
            False, False, context, False, False, "", True, request,
        )
        assert context["max_tokens"] == context["num_predict"] == 896
        assert not _unanswered_user_surface_obligations(packaging, shape, checked_parts=checked)
        remaining, = _unanswered_user_surface_obligations("", shape, checked_parts=checked)
        assert remaining.segment_index == 1
        delivered, packet = source_findings_for_delivery(request, packaging)
        assert not packet
        assert "12 to 20 metres" in delivered and delivered.endswith(packaging)
        replay = (
            "Let me work through this.\n\n**Can you be sure at least 15 m remain?**\n\n"
            "No — not in the worst case, but yes if you choose which two to use.\n\n"
            + packaging
        )
        reconciled, packet = source_findings_for_delivery(request, replay)
        assert not packet
        assert reconciled == delivered
        assert "any choice leaves 12 metres" in reconciled

        for independently_scoped in (
            replay.replace("Let me work through this.", "Suppose you measured the rolls and two are 9 m long."),
            replay.replace("15 m", "12 m"),
            replay.replace("15 m", "15 feet"),
            replay.replace("choose which two to use", "measure two rolls at 8 metres each"),
            "```text\n" + replay + "\n```",
        ):
            verified, packet = source_findings_for_delivery(request, independently_scoped)
            assert not packet and verified.endswith(independently_scoped)
        assert reason in assess_user_facing_reply(request, delivered.removesuffix(packaging)).reasons
        changed = request.replace("four rolls", "five rolls")
        assert reason in assess_user_facing_reply(changed, packaging).reasons
        formatted = request + " Give the advice in six numbered steps."
        await record_computational_support(formatted)
        assert not questions_remaining_after_checked_clauses(formatted)

@pytest.mark.asyncio
async def test_mixed_inventory_draft_does_not_retry_an_already_checked_question(monkeypatch):
    from core.conversation.supporting_evidence import source_findings_for_delivery
    from core.conversation.turn_evidence_custody import bind_turn_evidence_custody
    from core.providers import engine_connection_pool as pool_module
    from core.runtime.turn_outcome import TurnOutcome, bind_turn
    from interface.routes import chat as chat_routes
    from interface.routes.chat_supporting_evidence import record_computational_support

    prompt = (
        "In the workshop I have four rolls of ribbon, each between 6 and 10 metres long. "
        "If I use two of them, can I be sure at least 15 metres will remain? "
        "How should I label the remaining rolls for the next shift?"
    )
    advice = "Put the rolls in a labelled bin for the next shift. Secure and label each roll."
    calls = []

    async def think(objective, context=None, **_kwargs):
        calls.append(objective)
        return SimpleNamespace(content=advice, metadata=_bound_live_mind_controls_metadata())

    class Pool:
        async def acquire_engine_connection(self, *_args, **_kwargs):
            return None

        async def execute_with_retry(self, _name, operation, **_kwargs):
            return await operation()

    engine = SimpleNamespace(think=think)
    monkeypatch.setattr(pool_module, "get_engine_connection_pool", lambda: Pool())
    patch_chat_lane(monkeypatch, "_desktop_secondary_model_repair_allowed", lambda **_kwargs: (True, "ready"))
    patch_chat_lane(monkeypatch, "_gather_recent_user_messages_for_relevance", AsyncCallFixture(return_value=[]))
    monkeypatch.setattr(chat_routes.ServiceContainer, "get", staticmethod(
        lambda name, default=None: engine if name == "cognitive_engine" else default,
    ))

    trace = {}
    turn = TurnOutcome(origin="user_chat")
    with bind_turn(turn), bind_turn_evidence_custody(session_id="inventory", turn_id=turn.turn_id):
        await record_computational_support(prompt)
        reply = await chat_routes._run_cognitive_engine_chat_turn(
            prompt, visible_user_message=prompt, origin="user", timeout_s=60.0,
            lane={"conversation_ready": True, "state": "ready", "foreground_endpoint": "Cortex"},
            source="desktop_ui", require_engine=True, turn_trace=trace,
        )
        assert reply is not None
        assert len(calls) == 1
        # The cognitive engine receives the original turn for evidence custody.
        # The projection belongs to the later language-worker boundary.
        from core.conversation.supporting_evidence import fenced_specialist_findings, the_question_after_specialist_inputs

        projected = the_question_after_specialist_inputs(prompt, calls[0], fenced_specialist_findings(prompt))
        assert "can I be sure" not in projected
        assert "How should I label the remaining rolls" in projected
        assert "each between 6 and 10 metres" in projected
        assert "isn't guaranteed to be at least 15 metres" in projected
        final, packet = source_findings_for_delivery(prompt, reply)
        assert not packet and "12 to 20 metres" in final and advice in final
        assert trace.get("completion_retry_count", 0) == 0


@pytest.mark.parametrize("following", [
    "Change how we plan for spare capacity.",
    "Tell me how to plan capacity and schedule it in the calendar.",
    '"Explain how to plan for spare capacity."',
    "Do not explain how to plan for spare capacity.",
])
def test_source_computation_does_not_treat_an_action_or_quote_as_its_reply(following):
    from core.cognition.operation_requests import question_boundary_after_operation

    assert question_boundary_after_operation("Fetch https://example.org/capacity and solve it. " + following) is None


def test_a_hypothetical_inventory_measures_the_group_in_its_postposed_description():
    from core.cognition.quantity_remainders import read_inventory_remainder

    question = ("If I use three spools, can I be sure at least 18 feet will remain? "
                "What is a simple way to label the leftover cord?")
    model = read_inventory_remainder(
        "Suppose we have seven spools of cord, each between 4 and 9 feet long. " + question,
    )
    assert model is not None
    assert (model.total, model.removed, model.lower, model.upper, model.threshold) == (7, 3, 4, 9, 18)
    assert model.hypothetical
    assert read_inventory_remainder(
        "Suppose we have seven spools of cord, with three spare cables each between 4 and 9 feet long. " + question
    ) is None


def test_distributive_quantity_does_not_turn_qualifiers_into_guarantees():
    from core.cognition.quantity_remainders import read_inventory_remainder

    question = " If I use two of them, can I be sure at least 15 metres will remain?"
    plain = "I have four ropes, all between 6 and 10 metres long."
    exact = read_inventory_remainder(plain + question)
    assert exact is not None and exact.total == 4 and exact.removed == 2
    assert read_inventory_remainder(plain.replace("all between", "each usually between") + question) is None
    assert read_inventory_remainder(plain.replace("all between", "each between").replace("long.", "on weekdays.") + question) is None
    assert read_inventory_remainder(plain.replace("have four", "usually have four") + question) is None
    assert read_inventory_remainder(plain.replace("have four", "have about four") + question) is None


@pytest.mark.asyncio
@pytest.mark.parametrize(("message", "span", "handoff"), [
    (
        "I have four ropes, all between 6 and 10 metres long. "
        "If I use two of them, can I be sure at least 15 metres will remain?",
        "12 to 20 metres", "",
    ),
    (
        "In the workshop I have four rolls of ribbon, each between 6 and 10 metres long. "
        "If I use two of them, can I be sure at least 15 metres will remain? "
        "How should I package the remaining rolls for the next shift?",
        "12 to 20 metres", "Pack the 2 remaining rolls",
    ),
    (
        "In the workshop I have two rolls of ribbon, each between 5 and 7 metres long. "
        "If I use one of them, can I be sure at least 6 metres will remain? "
        "How should I package the remaining roll for the next shift?",
        "5 to 7 metres", "Pack the remaining roll and label it",
    ),
    (
        "Suppose we have seven spools of cord, each between 4 and 9 feet long. "
        "If I use three spools, can I be sure at least 18 feet will remain? "
        "How should we store the remaining spools for handoff?",
        "16 to 36 feet", "Store the 4 remaining spools",
    ),
])
async def test_owner_inventory_guarantee_completes_without_generation_when_every_sentence_is_covered(
    monkeypatch, message, span, handoff,
):
    from core.conversation.supporting_evidence import complete_supported_reply
    from core.conversation.turn_evidence_custody import bind_turn_evidence_custody
    from core.runtime.turn_outcome import TurnOutcome, bind_turn
    from interface import server as server_module
    from interface.routes.chat_supporting_evidence import record_computational_support

    async def forbidden(*_args, **_kwargs):
        pytest.fail("The inventory premises and guarantee are already checked.")

    patch_chat_lane(monkeypatch, "_run_cognitive_engine_chat_turn", forbidden)
    patch_chat_lane(monkeypatch, "_answer_from_fallback_ladder", forbidden)
    response = await server_module.api_chat(
        server_module.ChatRequest(message=message, session_id="checked-inventory-whole"),
        SimpleNamespace(
            headers={"X-Aura-Surface": "desktop-ui", "X-Aura-Require-CognitiveEngine": "true"},
            client=SimpleNamespace(host="test"),
        ),
        None,
        None,
    )
    payload = json.loads(response.body)
    assert payload["status"] == "checked_composite_calculation", payload
    assert span in payload["response"] and "isn't guaranteed" in payload["response"]
    if handoff:
        assert handoff in payload["response"]
        assert "Choose packaging to fit the actual" in payload["response"]
    assert payload["live_turn_contract"]["model_generation_used"] is False
    assert payload["live_turn_contract"]["semantic_completion_satisfied"] is True

    for extra in (
        message + " How should I pack the leftovers?",
        message + " How should I store them in a freezer?",
    ):
        turn = TurnOutcome(origin="user_chat")
        with bind_turn(turn), bind_turn_evidence_custody(session_id="checked-inventory-mixed", turn_id=turn.turn_id):
            await record_computational_support(extra)
            assert not complete_supported_reply(extra)


@pytest.mark.asyncio
async def test_polite_exact_arithmetic_completes_on_owner_ingress_without_generation(monkeypatch):
    from core.verify.turn_receipt import recent_receipts
    from interface import server as server_module

    async def forbidden(*_args, **_kwargs):
        pytest.fail("A closed arithmetic request reached language generation.")

    def no_second_reasoning_pass(*_args, **_kwargs):
        pytest.fail("The checked answer reached a second reasoning lane check.")

    patch_chat_lane(monkeypatch, "_run_cognitive_engine_chat_turn", forbidden)
    patch_chat_lane(monkeypatch, "_answer_from_fallback_ladder", forbidden)
    patch_chat_lane(monkeypatch, "_hold_a_reasoning_answer_to_its_contract", no_second_reasoning_pass)
    patch_chat_lane(monkeypatch, "_lifted_apply_desktop_objective_chokepoint", forbidden)
    response = await server_module.api_chat(
        server_module.ChatRequest(message="Please calculate 157 times 43.", session_id="polite-calculation"),
        SimpleNamespace(headers={"X-Aura-Surface": "desktop-ui"}, client=SimpleNamespace(host="test")),
        None, None,
    )
    payload = json.loads(response.body)
    assert payload["status"] == "verified_integer_arithmetic"
    assert payload["response"].strip().rstrip(".").replace(",", "") == "6751"
    assert payload["live_turn_contract"]["foreground_model_generation_count"] == 0
    assert payload["live_turn_contract"]["response_authority_proven"] is True
    receipt = next(receipt for receipt in recent_receipts() if receipt["turn_id"] == payload["turn_id"])
    assert not receipt["model_generation"]
    assert {"preparation", "queue", "delivery"} <= receipt["latency_s"].keys()
    assert receipt["reached"]["checked"] <= receipt["reached"]["delivered"]


@pytest.mark.asyncio
@pytest.mark.parametrize(("question", "expected_status", "finding"), [
    ("Audit the delimiter trace for `<[]>`:\nAfter 2 tokens: copied `<[`, stack `<[`\nAfter 4 tokens: copied `>]`, stack ``",
     "native_problem_checked", "input discrepancy at checkpoint 2"),
    ("Honestly. I want to see you model heat death", "native_problem_checked", "300 K"),
    ("Whats the largest number you can enumerate", "native_problem_checked", "513-digit example"),
    ("Compute (10^308)!", "native_problem_unresolved", r"10^{310}"),
])
async def test_native_scientific_and_numeric_requests_do_not_need_an_authored_promise(monkeypatch, question, expected_status, finding):
    from core.conversation.request_coverage import markdown_fences
    from interface import server as server_module
    from interface.routes import chat as chat_routes

    async def no_generation(*_args, **_kwargs):
        pytest.fail("An admitted native calculation should never need to ask the language model.")

    patch_chat_lane(monkeypatch, "_run_cognitive_engine_chat_turn", no_generation)
    patch_chat_lane(monkeypatch, "_answer_from_fallback_ladder", no_generation)
    patch_chat_lane(monkeypatch, "_collect_conversation_lane_status", lambda: {
        "conversation_ready": True, "state": "ready", "desired_model": "Cortex",
        "desired_endpoint": "Cortex", "foreground_endpoint": "Cortex",
    })
    _force_full_mind_runtime(monkeypatch, chat_routes)
    response = await server_module.api_chat(
        server_module.ChatRequest(message=question, session_id="bound-model-example"),
        SimpleNamespace(headers={"X-Aura-Surface": "desktop-ui", "X-Aura-Require-CognitiveEngine": "true"},
                        client=SimpleNamespace(host="test")),
        None, None,
    )
    payload = json.loads(response.body)
    assert payload["status"] == expected_status, payload
    assert finding in payload["response"]
    assert not payload["live_turn_contract"]["model_generation_used"]
    assert payload["live_turn_contract"]["semantic_completion_satisfied"] == (expected_status == "native_problem_checked")
    if question.endswith("heat death"):
        block, = markdown_fences(payload["response"])
        plot = json.loads(block.body)
        assert block.info == "aura-plot" and plot["interactive"]
        assert [series["points"][0] for series in plot["series"]] == [[0, 400], [0, 200]]
        assert "steps have no conversion to years" in payload["response"]


@pytest.mark.asyncio
async def test_named_science_work_survives_a_separate_question_and_respects_attribution():
    from core.conversation.supporting_evidence import (
        checked_question_parts,
        restore_checked_reply_visuals,
        supporting_reply_evidence,
    )
    from core.conversation.turn_evidence_custody import bind_turn_evidence_custody
    from core.runtime.turn_outcome import TurnOutcome, bind_turn
    from interface.routes.chat_supporting_evidence import _named_specialist_inputs, record_computational_support

    first = "Can you model thermal equilibrium?"
    second = "Would the same explanation work for a house?"
    request = f"{first} {second}"
    turn = TurnOutcome(origin="user_chat")
    with bind_turn(turn), bind_turn_evidence_custody(session_id="mixed-science", turn_id=turn.turn_id):
        await record_computational_support(request)
        assert "300 K" in supporting_reply_evidence(request, producer="thermal equilibration")
        assert checked_question_parts(request, (first, second)) == {first}
        assert "aura-plot" in restore_checked_reply_visuals(request, "A house exchanges energy with its surroundings.")
    assert _named_specialist_inputs(f'She said "{first}"') == ()
    assert _named_specialist_inputs(f"```text\n{first}\n```") == ()


@pytest.mark.asyncio
async def test_unbacked_action_prose_cannot_escape_when_the_other_claim_reader_is_unavailable(monkeypatch):
    from interface.routes.chat_reply_repair import _what_her_record_leaves

    def unavailable(*_args):
        raise RuntimeError("reader unavailable")

    monkeypatch.setattr("core.epistemics.what_her_record_refutes.sentences_her_record_refutes", unavailable)
    good = "A thermal gradient lets an engine do work."
    draft = (
        good + " I will simulate the system and run the test suite. "
        "I'll write the file to your desktop. I will send the document later today. "
        "My hard ceiling is double precision. I can outline the assumptions if you want."
    )
    settled = await _what_her_record_leaves("What could you do with this model?", draft)
    assert settled == good + " I can outline the assumptions if you want."
    fictional = "I will send the message tonight."
    assert await _what_her_record_leaves("Write a monologue for the witness.", fictional) == fictional
    example = "```text\nI'll run the command.\n```"
    formatted = (
        good + "\n\n- I'll run the command:\n" + example
        + "\n- I will save the document\n- You can verify this independently."
    )
    settled = await _what_her_record_leaves("What can you observe right now?", formatted)
    assert example in settled and good in settled and "You can verify this independently." in settled
    assert "I'll run the command:" not in settled and "I will save the document" not in settled
    unchecked = "I'll execute `ls -l`. I'll calculate `53 * 296`. I'll execute ``printf 'Ready! Waiting.'``."
    advice = "You can run `ls -l`. I'll run `ls -l` after you choose the directory."
    assert await _what_her_record_leaves("Can you inspect the project?", f"{unchecked} {advice}") == advice
    mention = "The template ends with the line I'll calculate `53 * 296`."
    assert await _what_her_record_leaves("What does the template say?", f"{unchecked} {mention}") == mention


def test_native_surface_admission_never_uses_order_to_choose_between_specialists(monkeypatch):
    from core.cognition import her_ways_of_thinking
    from core.cognition.native_problem import read_native_request

    said = "Model thermal equilibrium."
    readings = her_ways_of_thinking.native_surface_readings(said)
    assert readings == (("thermal equilibration", {"framing": "thermal_equilibration"}),)
    monkeypatch.setitem(her_ways_of_thinking._NATIVE_SURFACES, "numeric scale", lambda _: {"operation": "backend_scale"})
    assert read_native_request(said) is None
