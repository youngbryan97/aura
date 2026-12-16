"""Governed RLC acquisition: one request, one fetch, one continuation."""

from __future__ import annotations

import hashlib
from copy import deepcopy
from types import SimpleNamespace

import pytest

from core.brain.llm.latent_cortex.adaptive_compute import (
    build_adaptive_compute_plan,
)
from core.brain.llm.latent_cortex.cognitive_acquisition import (
    acquisition_has_new_context,
    build_acquisition_receipt,
    build_acquisition_request,
    build_continuation_receipt,
    validate_acquisition_receipt,
    validate_acquisition_request,
    validate_continuation_receipt,
)
from core.brain.llm.latent_cortex.epistemic_state import canonical_sha256

OBJECTIVE = "Compare scheduler lock strategies and justify the safer design."
FIRST_TEXT = "A lease-based single owner is safer because expiry enables recovery."
OLD_MEMORY = {
    "source": "memory",
    "text": "Earlier run used an unbounded lock.",
    "content_sha256": "1" * 64,
}
NEW_MEMORY = {
    "source": "memory.semantic.a1b2c3d4",
    "text": "A bounded lease recovered after owner death.",
    "content_sha256": "2" * 64,
}


def _episode_receipt(action: str = "search_memory") -> dict:
    transition = {
        "schema": "aura.rlc.action_transition.v1",
        "action": action,
        "outcome": "succeeded",
        "checked": True,
        "metrics": {"gain": 0.4, "cost": 0.1},
    }
    return {
        "cognitive_action_trace": [
            {
                "decision": {"action": action},
                "transition": transition,
            }
        ]
    }


def _adaptive_plan(*, deadline_s: float) -> dict:
    return build_adaptive_compute_plan(
        objective=OBJECTIVE,
        stakes=0.8,
        uncertainty=0.8,
        body_pressure=0.1,
        deadline_s=deadline_s,
        resource_snapshot={
            "observation_source": "test_probe",
            "resource_observation_available": True,
            "memory_percent": 40.0,
        },
        foreground_request=True,
        model_parameter_count=32_000_000_000,
        requested_decode_tokens=256,
    )
def test_request_binds_problem_answer_action_and_existing_source_inventory():
    receipt = _episode_receipt()

    request = build_acquisition_request(
        objective=OBJECTIVE,
        first_text=FIRST_TEXT,
        first_receipt=receipt,
        cognitive_context=[OLD_MEMORY],
    )

    assert request is not None
    assert request["action"] == "search_memory"
    assert request["max_acquisitions"] == 1
    assert request["max_continuation_rounds"] == 1
    assert request["worker_performed_io"] is False
    assert request["before_inventory"] == [["memory", "1" * 64]]
    assert "tentative answer" in request["retrieval_query"]
    assert validate_acquisition_request(
        request,
        objective=OBJECTIVE,
        first_text=FIRST_TEXT,
        first_receipt=receipt,
        cognitive_context=[OLD_MEMORY],
    ) == request

    tampered = deepcopy(request)
    tampered["retrieval_query"] += " injected"
    with pytest.raises(ValueError, match="differs"):
        validate_acquisition_request(
            tampered,
            objective=OBJECTIVE,
            first_text=FIRST_TEXT,
            first_receipt=receipt,
            cognitive_context=[OLD_MEMORY],
        )


def test_non_retrieval_action_creates_no_request():
    assert (
        build_acquisition_request(
            objective=OBJECTIVE,
            first_text=FIRST_TEXT,
            first_receipt=_episode_receipt("decompose"),
            cognitive_context=[OLD_MEMORY],
        )
        is None
    )


def test_formalize_action_requests_deterministic_compute_feedback():
    request = build_acquisition_request(
        objective="Compute 12 * 13 exactly.",
        first_text="The answer is 157.",
        first_receipt=_episode_receipt("formalize"),
        cognitive_context=[OLD_MEMORY],
    )

    assert request is not None
    assert request["action"] == "formalize"
    assert request["before_inventory"] == []
    assert "deterministic truth engines" in request["retrieval_query"]


@pytest.mark.asyncio
async def test_compute_broker_emits_typed_machine_evidence_for_wrong_math():
    """The request asked "Compute 12 * 13 exactly." until 9 December 2026. Since 5 December (6f9f7e8fa) the exact
    reader certifies only a request that is the expression and nothing more, and it leaves that one unchecked: a word
    after the expression may change the value ("twice", "backwards"), and the parse gives "exactly" and those the same
    part and the same relation, so it cannot tell which leave the value alone."""
    from core.brain.cortex_compute_acquisition import acquire_cognitive_compute

    result = await acquire_cognitive_compute(
        objective="Compute 12 * 13.",
        first_text="The answer is 157.",
        action="formalize",
        timeout_s=2.0,
    )

    assert result.receipt["status"] == "measured"
    assert result.receipt["verifier"]["checked"] is True
    assert result.receipt["verifier"]["ok"] is False
    assert len(result.context) == 1
    item = result.context[0]
    assert item["source"] == "capability.symbolic_formalize"
    assert item["instruction_authority"] is False
    assert item["evidence_kind"] == "governed_tool_observation"
    assert "156" in item["text"]


@pytest.mark.asyncio
async def test_simulate_broker_executes_one_bounded_sandbox_pass(monkeypatch):
    from core.brain import symbolic_sandbox
    from core.brain.cortex_compute_acquisition import acquire_cognitive_compute

    calls: list[tuple[str, float]] = []

    class Result:
        @staticmethod
        def to_dict():
            return {
                "ok": True,
                "refused": False,
                "timed_out": False,
                "stdout": "42\n",
                "stderr": "",
                "isolation": {"isolation_level": "kernel:test"},
            }

    class Sandbox:
        async def run(self, code, *, timeout_override):
            calls.append((code, timeout_override))
            return Result()

    monkeypatch.setattr(symbolic_sandbox, "get_symbolic_sandbox", lambda: Sandbox())
    result = await acquire_cognitive_compute(
        objective="Run this code and report the result.",
        first_text="```python\nprint(6 * 7)\n```",
        action="simulate",
        timeout_s=3.0,
    )

    assert calls == [("print(6 * 7)", 3.0)]
    assert result.receipt["status"] == "measured"
    assert result.receipt["verifier"]["checked"] is False
    assert result.receipt["sandbox"]["ok"] is True
    assert result.context[0]["source"] == "capability.symbolic_simulate"
    assert "42" in result.context[0]["text"]

    with pytest.raises(ValueError, match="timeout"):
        await acquire_cognitive_compute(
            objective="Run this code.",
            first_text="```python\nprint(42)\n```",
            action="simulate",
            timeout_s=float("nan"),
        )


def test_request_accepts_worker_slot_text_commitments_without_raw_text():
    request = build_acquisition_request(
        objective=OBJECTIVE,
        first_text=FIRST_TEXT,
        first_receipt=_episode_receipt(),
        cognitive_context=[
            {
                "slot": 2,
                "source": "memory",
                "text_sha256": "a" * 64,
            }
        ],
    )

    assert request is not None
    assert request["before_inventory"] == [["memory", "a" * 64]]


def test_acquisition_distinguishes_repeated_and_new_context():
    request = build_acquisition_request(
        objective=OBJECTIVE,
        first_text=FIRST_TEXT,
        first_receipt=_episode_receipt(),
        cognitive_context=[OLD_MEMORY],
    )
    assert request is not None

    repeated = build_acquisition_receipt(
        request,
        acquired_context=[
            {
                **OLD_MEMORY,
                "source": "memory.semantic.different",
            }
        ],
        ingress_receipt={"schema": "ingress", "result": "same"},
        elapsed_s=0.1,
    )
    assert repeated["status"] == "completed_no_new_context"
    assert repeated["new_context_count"] == 0
    assert repeated["continuation_rounds_authorized"] == 0
    assert validate_acquisition_receipt(repeated, request=request) == repeated

    changed = build_acquisition_receipt(
        request,
        acquired_context=[OLD_MEMORY, NEW_MEMORY],
        ingress_receipt={"schema": "ingress", "result": "new"},
        elapsed_s=0.2,
    )
    assert changed["status"] == "completed_new_context"
    assert changed["new_inventory"] == [
        ["memory.semantic.a1b2c3d4", "2" * 64]
    ]
    assert changed["continuation_rounds_authorized"] == 1
    tampered = deepcopy(changed)
    tampered["new_context_count"] = 0
    with pytest.raises(ValueError):
        validate_acquisition_receipt(tampered, request=request)


def test_evidence_acquisition_counts_only_the_reference_adapter():
    request = build_acquisition_request(
        objective=OBJECTIVE,
        first_text=FIRST_TEXT,
        first_receipt=_episode_receipt("retrieve_evidence"),
        cognitive_context=[
            {
                "source": "world_model",
                "text": "Existing world summary.",
            }
        ],
    )
    assert request is not None
    receipt = build_acquisition_receipt(
        request,
        acquired_context=[
            {
                "source": "world_model",
                "text": "A changed but non-retrieved world summary.",
            }
        ],
        ingress_receipt={
            "present_sources": ["world_model"],
            "absent_sources": ["reference"],
        },
        elapsed_s=0.1,
    )

    assert receipt["status"] == "failed"
    assert receipt["error_code"] == "reference_source_unavailable"
    assert receipt["after_inventory"] == []


def test_evidence_acquisition_accepts_governed_capability_observations():
    request = build_acquisition_request(
        objective=OBJECTIVE,
        first_text=FIRST_TEXT,
        first_receipt=_episode_receipt("retrieve_evidence"),
        cognitive_context=[{"source": "world_model", "text": "Existing state."}],
    )
    assert request is not None
    web = {
        "source": "capability.web_search",
        "text": "A current source confirms bounded lease recovery.",
        "content_sha256": "3" * 64,
    }

    assert acquisition_has_new_context(request, [web]) is True
    receipt = build_acquisition_receipt(
        request,
        acquired_context=[web],
        ingress_receipt={"absent_sources": ["reference"]},
        elapsed_s=0.2,
    )

    assert receipt["status"] == "completed_new_context"
    assert receipt["error_code"] == ""
    assert receipt["new_inventory"] == [
        ["capability.web_search", "3" * 64]
    ]


def test_continuation_receipt_binds_both_results_and_returned_round():
    request = build_acquisition_request(
        objective=OBJECTIVE,
        first_text=FIRST_TEXT,
        first_receipt=_episode_receipt(),
        cognitive_context=[OLD_MEMORY],
    )
    assert request is not None
    acquisition = build_acquisition_receipt(
        request,
        acquired_context=[NEW_MEMORY],
        ingress_receipt={"schema": "ingress"},
        elapsed_s=0.2,
    )
    first = {"ok": True, "text": FIRST_TEXT, "receipt": _episode_receipt()}
    second = {"ok": True, "text": "Refined answer.", "receipt": {"round": 2}}

    receipt = build_continuation_receipt(
        request,
        acquisition,
        first_result=first,
        second_result=second,
        returned_round=2,
        continuation_reason="second_episode_succeeded",
    )

    assert receipt["returned_round"] == 2
    assert receipt["second_attempted"] is True
    assert receipt["second_succeeded"] is True
    assert receipt["request"] == request
    assert receipt["acquisition"] == acquisition
    payload = {key: receipt[key] for key in receipt if key != "receipt_sha256"}
    assert receipt["receipt_sha256"] == canonical_sha256(payload)
    assert validate_continuation_receipt(receipt) == receipt
    tampered = deepcopy(receipt)
    tampered["returned_round"] = 1
    with pytest.raises(ValueError):
        validate_continuation_receipt(tampered)


@pytest.mark.asyncio
async def test_service_runs_at_most_one_continuation_with_new_context(monkeypatch):
    from core.brain import cognitive_ingress
    from core.brain.latent_cortex_service import LatentCortexService

    service = LatentCortexService()
    calls: list[dict] = []
    first_receipt = _episode_receipt()
    plan = _adaptive_plan(deadline_s=240.0)
    first_receipt["adaptive_compute"] = {"plan": plan}
    first = {
        "ok": True,
        "text": FIRST_TEXT,
        "receipt": first_receipt,
    }
    second = {
        "ok": True,
        "text": "The bounded lease is safer and the new run confirms recovery.",
        "receipt": {"round": 2},
    }

    async def fake_deep_reason(question=None, *, messages=None, **kwargs):
        calls.append(dict(kwargs))
        return first if len(calls) == 1 else second

    ingress = SimpleNamespace(
        stakes=0.8,
        uncertainty=0.6,
        epistemic_genesis=object(),
        epistemic_state=object(),
        memory_result=object(),
        to_receipt=lambda: {"schema": "aura.cognitive_ingress.v1"},
    )
    acquired_queries: list[tuple[str, str]] = []

    async def fake_ingress(*args, **kwargs):
        acquired_queries.append(
            (kwargs["retrieval_query"], kwargs["acquisition_source"])
        )
        return ingress

    monkeypatch.setattr(service, "deep_reason", fake_deep_reason)
    monkeypatch.setattr(cognitive_ingress, "assemble_cognitive_ingress_async", fake_ingress)
    monkeypatch.setattr(
        cognitive_ingress,
        "cognitive_context_items",
        lambda _ingress: [NEW_MEMORY],
    )

    result = await service.deep_reason_with_acquisition(
        'Search your memory for the scheduler lock discussion.',
        stakes=0.7,
        uncertainty=0.7,
        timeout_s=60.0,
        foreground_request=True,
        cognitive_context=[OLD_MEMORY],
    )

    assert result is second
    assert len(calls) == 2
    assert len(acquired_queries) == 1
    assert acquired_queries[0][1] == "memory"
    assert FIRST_TEXT not in acquired_queries[0][0]
    assert calls[0]["publish_workspace_conclusion"] is False
    assert calls[1]["publish_workspace_conclusion"] is True
    assert calls[1]["cognitive_context"] == [NEW_MEMORY]
    continuation = result["receipt"]["cognitive_acquisition"]
    assert continuation["returned_round"] == 2
    assert continuation["acquisition_cap_exhausted"] is True
    assert continuation["continuation_cap_exhausted"] is True
    assert result["receipt"]["adaptive_acquisition"]["authorized"] is True
    assert result["receipt"]["adaptive_acquisition"]["attempted"] is True


@pytest.mark.asyncio
async def test_service_feeds_formal_verdict_into_one_recurrent_continuation(
    monkeypatch,
):
    from core.brain import cortex_compute_acquisition
    from core.brain.cortex_compute_acquisition import ComputeAcquisition
    from core.brain.latent_cortex_service import LatentCortexService

    objective = "Compute 12 * 13 exactly."
    service = LatentCortexService()
    first_receipt = _episode_receipt("simulate")
    first_receipt["adaptive_compute"] = {
        "plan": _adaptive_plan(deadline_s=240.0)
    }
    first = {"ok": True, "text": "The answer is 157.", "receipt": first_receipt}
    second = {"ok": True, "text": "The exact answer is 156.", "receipt": {"round": 2}}
    calls: list[dict] = []

    async def fake_deep_reason(question=None, *, messages=None, **kwargs):
        calls.append(dict(kwargs))
        return first if len(calls) == 1 else second

    evidence_text = "Verifier result: ok=False. exact(12*13) = 156."
    content_sha256 = hashlib.sha256(evidence_text.encode()).hexdigest()
    evidence = {
        "source": "capability.symbolic_formalize",
        "text": evidence_text,
        "context_role": "evidence_observation",
        "instruction_authority": False,
        "evidence_id": "evidence-" + "a" * 24,
        "content_sha256": content_sha256,
        "retrieval_receipt_sha256": "b" * 64,
        "evidence_kind": "governed_tool_observation",
        "evidence_origin": "core.brain.cortex_compute_acquisition",
        "source_version": "aura.rlc.compute_acquisition.v1",
    }

    async def fake_compute(**kwargs):
        assert kwargs["task_type"] == "math" and kwargs["action"].value == "formalize"
        return ComputeAcquisition((evidence,), {"schema": "compute-test"})

    monkeypatch.setattr(service, "deep_reason", fake_deep_reason)
    monkeypatch.setattr(
        cortex_compute_acquisition,
        "acquire_cognitive_compute",
        fake_compute,
    )

    result = await service.deep_reason_with_acquisition(
        objective,
        stakes=0.8,
        uncertainty=0.8,
        timeout_s=60.0,
        foreground_request=True,
        cognitive_context=[{"source": "goals", "text": "Return an exact answer."}],
    )

    assert result is second
    assert len(calls) == 2
    assert any(
        row["source"] == "capability.symbolic_formalize"
        for row in calls[1]["cognitive_context"]
    )
    continuation = result["receipt"]["cognitive_acquisition"]
    assert continuation["request"]["action"] == "formalize"
    assert continuation["acquisition"]["new_context_count"] == 1
    assert continuation["returned_round"] == 2


@pytest.mark.asyncio
async def test_service_acquires_live_web_evidence_after_reference_miss(monkeypatch):
    from core.brain import cognitive_ingress
    from core.brain.latent_cortex_service import LatentCortexService

    service = LatentCortexService()
    first_receipt = _episode_receipt("simulate")
    first_receipt["adaptive_compute"] = {"plan": _adaptive_plan(deadline_s=240.0)}
    first = {"ok": True, "text": FIRST_TEXT, "receipt": first_receipt}
    second = {
        "ok": True,
        "text": "Current evidence confirms that the bounded lease recovers.",
        "receipt": {"round": 2},
    }
    calls: list[dict] = []

    async def fake_deep_reason(question=None, *, messages=None, **kwargs):
        calls.append(dict(kwargs))
        return first if len(calls) == 1 else second

    ingress = SimpleNamespace(
        stakes=0.8,
        uncertainty=0.6,
        epistemic_genesis=None,
        epistemic_state=None,
        memory_result=None,
        to_receipt=lambda: {
            "schema": "aura.cognitive_ingress.v1",
            "absent_sources": ["reference"],
        },
    )

    async def fake_ingress(*args, **kwargs):
        assert kwargs["acquisition_source"] == "reference"
        return ingress

    class Orchestrator:
        tool_calls: list[tuple] = []

        async def execute_tool(self, *args, **kwargs):
            self.tool_calls.append((args, kwargs))
            return {
                "ok": True,
                "summary": (
                    "Current scheduler evidence confirms bounded lease recovery."
                ),
                "source": "https://example.org/current-scheduler",
            }

    orchestrator = Orchestrator()
    monkeypatch.setattr(service, "deep_reason", fake_deep_reason)
    monkeypatch.setattr(cognitive_ingress, "assemble_cognitive_ingress_async", fake_ingress)
    monkeypatch.setattr(
        cognitive_ingress,
        "cognitive_context_items",
        lambda _ingress: [{"source": "world_model", "text": "No reference hit."}],
    )

    result = await service.deep_reason_with_acquisition(
        'Search the web for scheduler lease recovery.',
        orchestrator=orchestrator,
        stakes=0.8,
        uncertainty=0.8,
        timeout_s=60.0,
        foreground_request=True,
        cognitive_context=[{"source": "world_model", "text": "Prior state."}],
    )

    assert result is second
    assert len(orchestrator.tool_calls) == 1
    assert orchestrator.tool_calls[0][0][1]["query"] == "scheduler lease recovery"
    assert len(calls) == 2
    assert any(
        row["source"] == "capability.web_search"
        for row in calls[1]["cognitive_context"]
    )
    continuation = result["receipt"]["cognitive_acquisition"]
    assert continuation["returned_round"] == 2
    assert continuation["acquisition"]["new_context_count"] == 1


@pytest.mark.asyncio
async def test_service_preserves_answer_when_adaptive_tool_budget_is_zero(monkeypatch):
    from core.brain.latent_cortex_service import LatentCortexService

    service = LatentCortexService()
    receipt = _episode_receipt()
    receipt["adaptive_compute"] = {"plan": _adaptive_plan(deadline_s=35.0)}
    first = {"ok": True, "text": FIRST_TEXT, "receipt": receipt}
    calls = 0

    async def fake_deep_reason(*_args, **_kwargs):
        nonlocal calls
        calls += 1
        return first

    broadcasts: list[str] = []

    async def fake_broadcast(result, *, objective, stakes):
        broadcasts.append(str(result["text"]))

    monkeypatch.setattr(service, "deep_reason", fake_deep_reason)
    monkeypatch.setattr(service, "_broadcast_conclusion", fake_broadcast)

    result = await service.deep_reason_with_acquisition(
        'Search your memory for the scheduler lock discussion.',
        stakes=0.8,
        uncertainty=0.8,
        timeout_s=35.0,
        foreground_request=True,
        cognitive_context=[OLD_MEMORY],
    )

    assert result is first
    assert calls == 1
    assert broadcasts == [FIRST_TEXT]
    authority = result["receipt"]["adaptive_acquisition"]
    assert authority["authorized"] is False
    assert authority["attempted"] is False
    assert "cognitive_acquisition" not in result["receipt"]


@pytest.mark.asyncio
async def test_service_does_not_continue_when_acquisition_repeats_context(monkeypatch):
    from core.brain import cognitive_ingress
    from core.brain.latent_cortex_service import LatentCortexService

    service = LatentCortexService()
    calls = 0
    first = {
        "ok": True,
        "text": FIRST_TEXT,
        "receipt": _episode_receipt(),
    }

    async def fake_deep_reason(question=None, *, messages=None, **kwargs):
        nonlocal calls
        calls += 1
        return first

    async def fake_ingress(*args, **kwargs):
        return SimpleNamespace(
            stakes=0.7,
            uncertainty=0.7,
            epistemic_genesis=object(),
            epistemic_state=object(),
            memory_result=object(),
            to_receipt=lambda: {"schema": "aura.cognitive_ingress.v1"},
        )

    broadcasts: list[str] = []

    async def fake_broadcast(result, *, objective, stakes):
        broadcasts.append(str(result["text"]))

    monkeypatch.setattr(service, "deep_reason", fake_deep_reason)
    monkeypatch.setattr(service, "_broadcast_conclusion", fake_broadcast)
    monkeypatch.setattr(cognitive_ingress, "assemble_cognitive_ingress_async", fake_ingress)
    monkeypatch.setattr(
        cognitive_ingress,
        "cognitive_context_items",
        lambda _ingress: [OLD_MEMORY],
    )

    result = await service.deep_reason_with_acquisition(
        'Search your memory for the scheduler lock discussion.',
        stakes=0.7,
        uncertainty=0.7,
        timeout_s=60.0,
        foreground_request=True,
        cognitive_context=[OLD_MEMORY],
    )

    assert result is first
    assert calls == 1
    assert broadcasts == [FIRST_TEXT]
    continuation = result["receipt"]["cognitive_acquisition"]
    assert continuation["continuation_reason"] == "no_new_context"
    assert continuation["second_attempted"] is False


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ("simulate", "retrieve_evidence", "search_memory"))
async def test_worker_transition_does_not_authorize_acquisition(monkeypatch, action):
    from unittest.mock import AsyncMock

    from core.brain import cognitive_ingress, cortex_compute_acquisition, cortex_web_acquisition
    from core.brain.latent_cortex_service import LatentCortexService

    first = {"ok": True, "text": FIRST_TEXT, "receipt": _episode_receipt(action)}
    service = LatentCortexService()
    reason = AsyncMock(return_value=first)
    monkeypatch.setattr(service, "deep_reason", reason)
    monkeypatch.setattr(service, "_broadcast_conclusion", AsyncMock())
    for module, name in (
        (cognitive_ingress, "assemble_cognitive_ingress_async"),
        (cortex_compute_acquisition, "acquire_cognitive_compute"),
        (cortex_web_acquisition, "acquire_live_web_evidence"),
    ):
        monkeypatch.setattr(module, name, AsyncMock(side_effect=AssertionError("ungrounded acquisition")))

    assert await service.deep_reason_with_acquisition(OBJECTIVE) is first
    reason.assert_awaited_once()
    assert "cognitive_acquisition" not in first["receipt"]


@pytest.mark.asyncio
async def test_external_execution_offer_cannot_enter_acquisition_continuation(
    monkeypatch,
):
    from core.brain.latent_cortex_service import LatentCortexService

    service = LatentCortexService()
    calls = 0

    async def fake_deep_reason(*_args, **_kwargs):
        nonlocal calls
        calls += 1
        return {"ok": True}

    monkeypatch.setattr(service, "deep_reason", fake_deep_reason)
    result = await service.deep_reason_with_acquisition(
        OBJECTIVE,
        external_execution_offer={"untrusted": True},
    )

    assert result["ok"] is False
    assert result["reason"] == "external_execution_requires_single_episode"
    assert calls == 0
