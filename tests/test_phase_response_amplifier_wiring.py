"""The reasoning amplifier must fire on the dominant phase response lane.

These exercise both response implementations directly so the compatibility and
sovereign live paths cannot silently drift apart.
"""
from __future__ import annotations

import asyncio
import time
import types

import pytest

from core.phases.response_generation import ResponseGenerationPhase
from core.phases.response_generation_unitary import UnitaryResponsePhase
from core.state.aura_state import AuraState
from core.utils.completed_capability import make_completed_capability_evidence


class _StubLLM:
    def __init__(self, answer: str) -> None:
        self.answer = answer
        self.calls = 0

    async def think(self, prompt: str, **kwargs) -> str:
        self.calls += 1
        return self.answer


class _StubRouter:
    def __init__(self, answer: str) -> None:
        self.answer = answer
        self.calls = 0
        self.kwargs = []

    async def think(self, **kwargs) -> str:
        self.calls += 1
        self.kwargs.append(kwargs)
        return self.answer


def _self_stub():
    # The method only touches self._last_reasoning_receipt.
    return types.SimpleNamespace(_last_reasoning_receipt=None)


def _state_stub():
    return types.SimpleNamespace(metadata={})


def _phase_stub() -> ResponseGenerationPhase:
    return ResponseGenerationPhase(types.SimpleNamespace())


@pytest.mark.asyncio
async def test_a_checked_subproblem_does_not_start_another_conversation_generation(monkeypatch):
    from core.brain.cognitive_engine_quick_reply import _AnswersTheDesktopDirectly
    from core.conversation.supporting_evidence import record_supporting_reply_evidence
    from core.conversation.turn_evidence_custody import bind_turn_evidence_custody
    from core.runtime.turn_outcome import TurnOutcome, bind_turn

    def must_not_amplify(*_args, **_kwargs):
        pytest.fail("the native subproblem already produced the observation for this turn")

    monkeypatch.setattr("core.brain.reasoning_amplifier_v2.is_amplifiable", must_not_amplify)
    text = "What does the range [18, 33] tell us about the proposed purchase?"
    draft = "The range is conditional on the supplied process model."
    args = {"objective": text, "draft": draft, "request_timeout": 180.0,
            "is_user_facing": True, "is_background": False, "proof_or_benchmark": False}
    turn = TurnOutcome(origin="user_chat")
    router, llm = _StubRouter("unused"), _StubLLM("unused")
    with bind_turn(turn), bind_turn_evidence_custody(session_id="native-support", turn_id=turn.turn_id):
        assert record_supporting_reply_evidence(
            text, producer="quantity bounds", source="[18, 33]", observed="The bound is [18, 33].",
            scope="The range is conditional on the supplied process model.",
        )
        assert await _phase_stub()._maybe_amplify_response(
            **args, router=router, state=AuraState.default(), origin="desktop_ui", tier="primary", runtime_context={},
        ) == draft
        assert await UnitaryResponsePhase._maybe_amplify_response(
            _self_stub(), **args, llm=llm, state=_state_stub(),
        ) == draft
        assert await _AnswersTheDesktopDirectly._direct_desktop_quick_reply_amplify(
            _self_stub(), text, draft, router, {}, {},
        ) is None
    assert router.calls == llm.calls == 0


@pytest.mark.asyncio
async def test_structured_live_task_gets_executable_budget_and_draft_incumbent(monkeypatch):
    from core.brain.reasoning_amplifier_v2 import AmplifiedAnswer, ReasoningReceipt

    captured = {}

    async def fake_amplify_turn(objective, generate, **kwargs):
        del objective, generate
        captured.update(kwargs)
        return AmplifiedAnswer(
            answer="UNPROMOTED",
            source_answer="UNPROMOTED",
            confidence=0.2,
            verified=False,
            calibrated=False,
            receipt=ReasoningReceipt(
                mode="normal",
                strategy_used="none",
                task_type="planning",
                num_candidates=0,
                verifiers_run=[],
                valid_candidates=0,
                winning_candidate_id=None,
                confidence=0.2,
                agreement=0.0,
                epistemic_status="unverified",
            ),
        )

    monkeypatch.setattr(
        "core.brain.reasoning_amplifier_v2.amplify_turn",
        fake_amplify_turn,
    )
    draft = "The first-pass answer remains authoritative unless improved."
    out = await UnitaryResponsePhase._maybe_amplify_response(
        _self_stub(),
        objective=(
            "Schedule these jobs to minimize makespan: "
            "[{'name':'A','duration':2}, {'name':'B','duration':3}]"
        ),
        draft=draft,
        llm=_StubLLM("unused"),
        state=_state_stub(),
        request_timeout=180.0,
        is_user_facing=True,
        is_background=False,
        proof_or_benchmark=False,
    )

    assert out == draft
    # No rate measured here, so nothing is priced and the turn's own timeout bounds it.
    assert captured["time_budget_s"] == 180.0
    assert captured["sample_budget"] == 3
    assert captured["extra_context"] == {
        "seed_candidates": [draft],
        "enable_executable_reasoning": True,
        "allow_textual_fallback_after_executable": True,
    }


@pytest.mark.asyncio
async def test_live_phase_keeps_the_draft_over_an_unchecked_consensus(monkeypatch):
    """An agreeing majority of executable candidates replaced the draft until 4 December 2026 (3e9caeaca). It is
    no check of the answer, so the draft stands and the consensus is not called verification."""
    from core.brain.reasoning_amplifier_v2 import AmplifiedAnswer, ReasoningReceipt

    async def fake_amplify_turn(objective, generate, **kwargs):
        del objective, generate, kwargs
        return AmplifiedAnswer(
            answer="Calibrated presentation that did not earn the consensus.",
            source_answer="The independently computed answer is 42.",
            confidence=0.55,
            verified=False,
            calibrated=True,
            receipt=ReasoningReceipt(
                mode="normal",
                strategy_used="independent_executable_consensus",
                task_type="planning",
                num_candidates=3,
                verifiers_run=["logic"],
                valid_candidates=0,
                winning_candidate_id=None,
                confidence=0.55,
                agreement=2 / 3,
                epistemic_status="uncertain",
                promotion_authority="independent_executable_consensus",
            ),
        )

    monkeypatch.setattr(
        "core.brain.reasoning_amplifier_v2.amplify_turn",
        fake_amplify_turn,
    )
    out = await UnitaryResponsePhase._maybe_amplify_response(
        _self_stub(),
        objective="Given tasks [2,3], compute the optimal schedule within horizon 5.",
        draft="INCUMBENT",
        llm=_StubLLM("unused"),
        state=_state_stub(),
        request_timeout=180.0,
        is_user_facing=True,
        is_background=False,
        proof_or_benchmark=False,
    )

    assert out == "INCUMBENT"


@pytest.fixture(params=["her exact worker reads it", "nothing exact reads it"])
def settled_exactly(request, monkeypatch):
    """Whether her exact worker settles the request. Where it does, nothing more is generated; where not, a search is."""
    if request.param == "her exact worker reads it":
        return True

    async def reads_nothing(*_args, **_kwargs):
        return None

    monkeypatch.setattr("core.brain.reasoning_amplifier_v2._answer_from_native_worker", reads_nothing)
    return False


@pytest.mark.asyncio
async def test_phase_amplifies_verified_math_turn(monkeypatch, settled_exactly):
    # The request states its values: since 4 December 2026 (3e9caeaca) only a check that reaches the answer replaces
    # a draft, and "the product of the two given values" names no values a check could reach.
    monkeypatch.setattr("core.brain.llm.generation_allowance.resident_generation_seconds", lambda *_args, **_kwargs: 1.0)
    llm = _StubLLM("12 * 12 = 144")
    state = _state_stub()
    me = _self_stub()
    out = await UnitaryResponsePhase._maybe_amplify_response(
        me,
        objective="What is 12 * 12?",
        draft="The product is 12 * 12 = 150",  # wrong first draft
        llm=llm,
        state=state,
        request_timeout=20.0,
        is_user_facing=True,
        is_background=False,
        proof_or_benchmark=False,
    )
    assert "144" in out
    assert me._last_reasoning_receipt is not None
    assert state.metadata.get("reasoning_receipt", {}).get("task_type") == "math"
    assert (llm.calls == 0) is settled_exactly


@pytest.mark.asyncio
async def test_phase_keeps_draft_when_amplified_unverified():
    # Amplifier generates an arithmetic error → not verified → keep the original draft.
    llm = _StubLLM("The product: 12 * 12 = 150")
    me = _self_stub()
    out = await UnitaryResponsePhase._maybe_amplify_response(
        me,
        objective="compute the product of the two given values",
        draft="ORIGINAL DRAFT",
        llm=llm,
        state=_state_stub(),
        request_timeout=20.0,
        is_user_facing=True,
        is_background=False,
        proof_or_benchmark=False,
    )
    assert out == "ORIGINAL DRAFT"


@pytest.mark.asyncio
async def test_phase_skips_casual_turn():
    llm = _StubLLM("hello there")
    out = await UnitaryResponsePhase._maybe_amplify_response(
        _self_stub(),
        objective="hey how are you doing today",
        draft="DRAFT",
        llm=llm,
        state=_state_stub(),
        request_timeout=20.0,
        is_user_facing=True,
        is_background=False,
        proof_or_benchmark=False,
    )
    assert out == "DRAFT"
    assert llm.calls == 0


@pytest.mark.asyncio
async def test_phase_does_not_reopen_an_expository_draft_as_candidate_search():
    llm = _StubLLM("a competing draft that must never be requested")
    draft = "Dijkstra's invariant and complete worked example are already here."
    out = await UnitaryResponsePhase._maybe_amplify_response(
        _self_stub(),
        objective=(
            "ChatGPT here. Explain Dijkstra's shortest-path algorithm in one "
            "complete response. Include its invariant, pseudocode, a worked "
            "example, complexity, and the negative-weight limitation."
        ),
        draft=draft,
        llm=llm,
        state=_state_stub(),
        request_timeout=180.0,
        is_user_facing=True,
        is_background=False,
        proof_or_benchmark=False,
    )

    assert out == draft
    assert llm.calls == 0


@pytest.mark.asyncio
async def test_phase_skips_background_and_proof():
    llm = _StubLLM("12 * 12 = 144")
    for kwargs in ({"is_background": True}, {"proof_or_benchmark": True}, {"is_user_facing": False}):
        base = dict(
            objective="compute the product of the two values",
            draft="DRAFT",
            llm=llm,
            state=_state_stub(),
            request_timeout=20.0,
            is_user_facing=True,
            is_background=False,
            proof_or_benchmark=False,
        )
        base.update(kwargs)
        out = await UnitaryResponsePhase._maybe_amplify_response(_self_stub(), **base)
        assert out == "DRAFT"
    assert llm.calls == 0


@pytest.mark.asyncio
async def test_phase_respects_env_disable(monkeypatch):
    monkeypatch.setenv("AURA_REASONING_AMPLIFIER_V2", "0")
    llm = _StubLLM("12 * 12 = 144")
    out = await UnitaryResponsePhase._maybe_amplify_response(
        _self_stub(),
        objective="compute the product of the two values",
        draft="DRAFT",
        llm=llm,
        state=_state_stub(),
        request_timeout=20.0,
        is_user_facing=True,
        is_background=False,
        proof_or_benchmark=False,
    )
    assert out == "DRAFT"
    assert llm.calls == 0


@pytest.mark.asyncio
async def test_active_response_generation_phase_amplifies_verified_math_turn(monkeypatch, settled_exactly):
    # The request states its values: since 4 December 2026 (3e9caeaca) only a check that reaches the answer replaces
    # a draft, and "the product of the two given values" names no values a check could reach.
    monkeypatch.setattr("core.brain.llm.generation_allowance.resident_generation_seconds", lambda *_args, **_kwargs: 1.0)
    router = _StubRouter("12 * 12 = 144")
    state = AuraState.default()
    phase = _phase_stub()

    out = await phase._maybe_amplify_response(
        objective="What is 12 * 12?",
        draft="The product is 12 * 12 = 150",
        router=router,
        state=state,
        request_timeout=20.0,
        origin="desktop",
        tier="primary",
        runtime_context={"desktop_cognitive_engine_required": True},
        is_user_facing=True,
        is_background=False,
        proof_or_benchmark=False,
    )

    assert "144" in out
    assert phase._last_reasoning_receipt is not None
    assert state.response_modifiers["reasoning_receipt"]["task_type"] == "math"
    assert state.response_modifiers["reasoning_amplifier_v2_active_phase"]["adopted"] is True
    assert (router.calls == 0) is settled_exactly
    if not settled_exactly:
        assert router.kwargs[0]["desktop_cognitive_engine_required"] is True


@pytest.mark.asyncio
async def test_active_phase_funds_structured_execution_and_keeps_draft_incumbent(monkeypatch):
    from core.brain.reasoning_amplifier_v2 import AmplifiedAnswer, ReasoningReceipt

    captured = {}

    async def fake_amplify_turn(objective, generate, **kwargs):
        del objective, generate
        captured.update(kwargs)
        return AmplifiedAnswer(
            answer="UNPROMOTED",
            source_answer="UNPROMOTED",
            confidence=0.2,
            verified=False,
            calibrated=False,
            receipt=ReasoningReceipt(
                mode="normal",
                strategy_used="none",
                task_type="planning",
                num_candidates=0,
                verifiers_run=[],
                valid_candidates=0,
                winning_candidate_id=None,
                confidence=0.2,
                agreement=0.0,
                epistemic_status="unverified",
            ),
        )

    monkeypatch.setattr(
        "core.brain.reasoning_amplifier_v2.amplify_turn",
        fake_amplify_turn,
    )
    draft = "Keep this first-pass answer unless a stronger result earns promotion."
    state = AuraState.default()
    phase = _phase_stub()
    out = await phase._maybe_amplify_response(
        objective=(
            "Schedule these jobs to minimize makespan: "
            "[{'name':'A','duration':2}, {'name':'B','duration':3}]"
        ),
        draft=draft,
        router=_StubRouter("unused"),
        state=state,
        request_timeout=180.0,
        origin="desktop_ui",
        tier="primary",
        runtime_context={"desktop_cognitive_engine_required": True},
        is_user_facing=True,
        is_background=False,
        proof_or_benchmark=False,
    )

    assert out == draft
    assert captured["time_budget_s"] == 180.0
    assert captured["sample_budget"] == 3
    assert captured["extra_context"]["seed_candidates"] == [draft]
    assert captured["extra_context"]["enable_executable_reasoning"] is True
    assert captured["extra_context"]["allow_textual_fallback_after_executable"] is True
    assert state.response_modifiers["reasoning_amplifier_v2_active_phase"][
        "promotion_authority"
    ] == "none"


@pytest.mark.asyncio
async def test_active_phase_keeps_the_draft_over_an_unchecked_consensus(monkeypatch):
    """As above, for the active phase: the consensus is recorded as not adopted and as no authority."""
    from core.brain.reasoning_amplifier_v2 import AmplifiedAnswer, ReasoningReceipt

    async def fake_amplify_turn(objective, generate, **kwargs):
        del objective, generate, kwargs
        return AmplifiedAnswer(
            answer="A later rewrite that did not earn consensus.",
            source_answer="FINAL_ANSWER: 42",
            confidence=0.6,
            verified=False,
            calibrated=True,
            receipt=ReasoningReceipt(
                mode="normal",
                strategy_used="independent_executable_consensus",
                task_type="planning",
                num_candidates=3,
                verifiers_run=["logic"],
                valid_candidates=0,
                winning_candidate_id=None,
                confidence=0.6,
                agreement=2 / 3,
                epistemic_status="uncertain",
                promotion_authority="independent_executable_consensus",
            ),
        )

    monkeypatch.setattr(
        "core.brain.reasoning_amplifier_v2.amplify_turn",
        fake_amplify_turn,
    )
    state = AuraState.default()
    phase = _phase_stub()
    out = await phase._maybe_amplify_response(
        objective="Compute the feasible schedule for jobs [2,3] within horizon 5.",
        draft="INCUMBENT",
        router=_StubRouter("unused"),
        state=state,
        request_timeout=180.0,
        origin="desktop_ui",
        tier="primary",
        runtime_context={"desktop_cognitive_engine_required": True},
        is_user_facing=True,
        is_background=False,
        proof_or_benchmark=False,
    )

    assert str(out) == "INCUMBENT"
    record = state.response_modifiers["reasoning_amplifier_v2_active_phase"]
    assert record["adopted"] is False and record["promotion_authority"] == "none"


@pytest.mark.asyncio
@pytest.mark.parametrize("phase_kind", ["active", "unitary"])
async def test_structured_execution_does_not_start_without_one_candidate_budget(
    phase_kind, monkeypatch,
):
    # One candidate is measured at 45 s and the turn has 30 s.
    monkeypatch.setattr("core.brain.llm.generation_allowance.resident_generation_seconds",
                        lambda messages, tokens, **_: 45.0)
    monkeypatch.setattr("core.runtime.completion_admission.admit_completion_work", lambda seconds: False)
    draft = "INCUMBENT"
    if phase_kind == "active":
        router = _StubRouter("must not run")
        out = await _phase_stub()._maybe_amplify_response(
            objective="Minimize the makespan for jobs [2,3].",
            draft=draft,
            router=router,
            state=AuraState.default(),
            request_timeout=30.0,
            origin="desktop_ui",
            tier="primary",
            runtime_context={"desktop_cognitive_engine_required": True},
            is_user_facing=True,
            is_background=False,
            proof_or_benchmark=False,
        )
        assert router.calls == 0
    else:
        llm = _StubLLM("must not run")
        out = await UnitaryResponsePhase._maybe_amplify_response(
            _self_stub(),
            objective="Minimize the makespan for jobs [2,3].",
            draft=draft,
            llm=llm,
            state=_state_stub(),
            request_timeout=30.0,
            is_user_facing=True,
            is_background=False,
            proof_or_benchmark=False,
        )
        assert llm.calls == 0
    assert out == draft


@pytest.mark.asyncio
async def test_active_response_generation_phase_skips_casual_turn():
    router = _StubRouter("hello there")
    state = AuraState.default()
    phase = _phase_stub()

    out = await phase._maybe_amplify_response(
        objective="hey how are you doing today",
        draft="DRAFT",
        router=router,
        state=state,
        request_timeout=20.0,
        origin="desktop",
        tier="primary",
        runtime_context={"desktop_cognitive_engine_required": True},
        is_user_facing=True,
        is_background=False,
        proof_or_benchmark=False,
    )

    assert out == "DRAFT"
    assert router.calls == 0


@pytest.mark.asyncio
async def test_completed_capability_turn_keeps_its_grounded_draft(monkeypatch):
    async def amplifier_must_not_run(*_args, **_kwargs):
        raise AssertionError("completed capability work cannot be regenerated")

    monkeypatch.setattr(
        "core.brain.reasoning_amplifier_v2.amplify_turn",
        amplifier_must_not_run,
    )
    phase = _phase_stub()
    state = AuraState.default()
    router = _StubRouter("must not run")
    receipt = make_completed_capability_evidence(
        ["code_repl"],
        ok=True,
        evidence="stdout: 42",
    )

    out = await phase._maybe_amplify_response(
        objective="Compute 21 * 2 with code_repl and return the exact result.",
        draft="The verified result is 42.",
        router=router,
        state=state,
        request_timeout=180.0,
        origin="desktop_ui",
        tier="primary",
        runtime_context={
            "desktop_cognitive_engine_required": True,
            "completed_capability_evidence": receipt,
        },
        is_user_facing=True,
        is_background=False,
        proof_or_benchmark=False,
    )

    assert out == "The verified result is 42."
    assert router.calls == 0
    disposition = state.response_modifiers["reasoning_amplifier_v2_active_phase"]
    assert disposition["admitted"] is False
    assert disposition["admission_reason"] == (
        "completed_capability_evidence_owned_turn"
    )
    assert disposition["completed_capabilities"] == ["code_repl"]


@pytest.mark.asyncio
async def test_a_capability_that_ran_during_the_reply_keeps_its_draft(monkeypatch):
    """LIVE 2026-10-04: a repair called while the reply was made ran twice more from the pass after it."""
    from core.conversation.surface_disposition import begin_turn_tool_receipts, record_tool_receipt
    from core.conversation.turn_evidence_custody import bind_turn_evidence_custody

    async def amplifier_must_not_run(*_args, **_kwargs):
        raise AssertionError("work done in this turn cannot be regenerated")

    monkeypatch.setattr("core.brain.reasoning_amplifier_v2.amplify_turn", amplifier_must_not_run)
    phase = _phase_stub()
    state = AuraState.default()
    router = _StubRouter("must not run")
    with bind_turn_evidence_custody(session_id="s", turn_id="t"):
        begin_turn_tool_receipts()
        record_tool_receipt("code_repl", ok=True, action="execute", observed_content="42")
        out = await phase._maybe_amplify_response(
            objective="Compute 21 * 2 with code_repl and return the exact result.",
            draft="The verified result is 42.",
            router=router,
            state=state,
            request_timeout=180.0,
            origin="desktop_ui",
            tier="primary",
            runtime_context={"desktop_cognitive_engine_required": True},
            is_user_facing=True,
            is_background=False,
            proof_or_benchmark=False,
        )
    assert out == "The verified result is 42."
    assert router.calls == 0
    assert state.response_modifiers["reasoning_amplifier_v2_active_phase"]["completed_capabilities"] == ["code_repl"]


@pytest.mark.asyncio
async def test_a_failed_run_does_not_count_as_done():
    from core.conversation.surface_disposition import (
        begin_turn_tool_receipts,
        capabilities_run_this_turn,
        record_tool_receipt,
    )
    from core.conversation.turn_evidence_custody import bind_turn_evidence_custody

    with bind_turn_evidence_custody(session_id="s", turn_id="t"):
        begin_turn_tool_receipts()
        record_tool_receipt("code_repl", ok=False, action="execute", observed_content="ImportError")
        assert capabilities_run_this_turn() == frozenset()
        record_tool_receipt("repair_a_program", ok=True, action="execute", observed_content="mended")
        assert capabilities_run_this_turn() == frozenset({"repair_a_program"})
    assert capabilities_run_this_turn() == frozenset()


@pytest.mark.asyncio
async def test_turn_start_capability_authority_survives_mutable_context_boundary(
    monkeypatch,
):
    async def amplifier_must_not_run(*_args, **_kwargs):
        raise AssertionError("captured turn authority cannot be invalidated downstream")

    monkeypatch.setattr(
        "core.brain.reasoning_amplifier_v2.amplify_turn",
        amplifier_must_not_run,
    )
    receipt = make_completed_capability_evidence(
        ["code_repl"],
        ok=True,
        evidence="verified execution",
    )
    captured = frozenset({"code_repl"})
    # Reproduce a downstream owner consuming or rebuilding the mutable receipt
    # after ResponseGeneration established the exact-turn owner.
    receipt.clear()

    state = AuraState.default()
    out = await _phase_stub()._maybe_amplify_response(
        objective="Compute 21 * 2 and verify the arithmetic result.",
        draft="The verified arithmetic result is 42.",
        router=_StubRouter("must not run"),
        state=state,
        request_timeout=180.0,
        origin="desktop_ui",
        tier="primary",
        runtime_context={"completed_capability_evidence": receipt},
        is_user_facing=True,
        is_background=False,
        proof_or_benchmark=False,
        turn_completed_capabilities=captured,
    )

    assert out == "The verified arithmetic result is 42."
    assert state.response_modifiers["reasoning_amplifier_v2_active_phase"][
        "completed_capabilities"
    ] == ["code_repl"]


@pytest.mark.asyncio
async def test_unstamped_capability_claim_cannot_suppress_amplification(monkeypatch):
    from core.brain.reasoning_amplifier_v2 import AmplifiedAnswer, ReasoningReceipt

    calls = 0

    async def fake_amplify_turn(*_args, **_kwargs):
        nonlocal calls
        calls += 1
        return AmplifiedAnswer(
            answer="UNPROMOTED",
            source_answer="UNPROMOTED",
            confidence=0.0,
            verified=False,
            calibrated=False,
            receipt=ReasoningReceipt(
                mode="normal",
                strategy_used="none",
                task_type="math",
                num_candidates=0,
                verifiers_run=[],
                valid_candidates=0,
                winning_candidate_id=None,
                confidence=0.0,
                agreement=0.0,
                epistemic_status="unverified",
            ),
        )

    monkeypatch.setattr(
        "core.brain.reasoning_amplifier_v2.amplify_turn",
        fake_amplify_turn,
    )
    phase = _phase_stub()
    out = await phase._maybe_amplify_response(
        objective="Compute 21 * 2 and return the exact result.",
        draft="42",
        router=_StubRouter("unused"),
        state=AuraState.default(),
        request_timeout=20.0,
        origin="desktop_ui",
        tier="primary",
        runtime_context={
            "completed_capability_evidence": {
                "schema": "aura.completed_capability_evidence.v1",
                "ok": True,
                "completed_capabilities": ["code_repl"],
            }
        },
        is_user_facing=True,
        is_background=False,
        proof_or_benchmark=False,
    )

    assert out == "42"
    assert calls == 1


@pytest.mark.asyncio
async def test_optional_amplifier_deadline_returns_the_exact_draft(monkeypatch):
    from core.brain.generation_provenance import attributed_text

    cancelled = False

    async def stalled_amplifier(*_args, **_kwargs):
        nonlocal cancelled
        try:
            await asyncio.sleep(30.0)
        except asyncio.CancelledError:
            cancelled = True
            raise

    monkeypatch.setattr(
        "core.brain.reasoning_amplifier_v2.amplify_turn",
        stalled_amplifier,
    )
    phase = _phase_stub()
    draft = attributed_text("The original answer is 42.", {"transaction_id": "main"})
    started = time.monotonic()

    out = await phase._maybe_amplify_response(
        objective="Compute 21 * 2 and return the exact result.",
        draft=draft,
        router=_StubRouter("unused"),
        state=AuraState.default(),
        request_timeout=3.5,
        origin="desktop_ui",
        tier="primary",
        runtime_context={"desktop_cognitive_engine_required": True},
        is_user_facing=True,
        is_background=False,
        proof_or_benchmark=False,
    )

    assert out is draft
    assert cancelled is True
    # Nothing priced, so the turn's own 3.5 s bounds it; it never outlives that.
    assert time.monotonic() - started < 3.5 + 0.5


def _captured_amplify(monkeypatch, captured: dict):
    from core.brain.reasoning_amplifier_v2 import AmplifiedAnswer, ReasoningReceipt

    async def fake_amplify_turn(objective, generate, **kwargs):
        captured.update(kwargs)
        return AmplifiedAnswer(
            answer="", source_answer="", confidence=0.0, verified=False, calibrated=False,
            receipt=ReasoningReceipt(
                mode="normal", strategy_used="none", task_type="planning", num_candidates=0,
                verifiers_run=[], valid_candidates=0, winning_candidate_id=None, confidence=0.0,
                agreement=0.0, epistemic_status="unverified",
            ),
        )

    monkeypatch.setattr("core.brain.reasoning_amplifier_v2.amplify_turn", fake_amplify_turn)


_JOBS = "Schedule these jobs to minimize makespan: [{'name':'A','duration':2}, {'name':'B','duration':3}]"


@pytest.mark.asyncio
async def test_the_search_is_priced_from_the_measured_rate_and_admitted_to_the_turn(monkeypatch):
    """Two planned candidates at 40 s each: the turn is asked for 84 s and the search gets 80."""
    captured: dict = {}
    admitted: list[float] = []
    _captured_amplify(monkeypatch, captured)
    monkeypatch.setattr("core.brain.llm.generation_allowance.resident_generation_seconds",
                        lambda messages, tokens, **_: 40.0)
    monkeypatch.setattr("core.runtime.completion_admission.admit_completion_work",
                        lambda seconds: admitted.append(seconds) or True)
    await _phase_stub()._maybe_amplify_response(
        objective=_JOBS, draft="first pass", router=_StubRouter("unused"), state=AuraState.default(),
        request_timeout=20.0, origin="desktop_ui", tier="primary",
        runtime_context={"desktop_cognitive_engine_required": True},
        is_user_facing=True, is_background=False, proof_or_benchmark=False,
    )
    assert admitted == [84.0]
    assert captured["time_budget_s"] == 80.0


@pytest.mark.asyncio
async def test_the_amplifier_stands_down_when_one_candidate_cannot_fit(monkeypatch):
    captured: dict = {}
    _captured_amplify(monkeypatch, captured)
    monkeypatch.setattr("core.brain.llm.generation_allowance.resident_generation_seconds",
                        lambda messages, tokens, **_: 200.0)
    monkeypatch.setattr("core.runtime.completion_admission.admit_completion_work", lambda seconds: False)
    out = await _phase_stub()._maybe_amplify_response(
        objective=_JOBS, draft="first pass", router=_StubRouter("unused"), state=AuraState.default(),
        request_timeout=180.0, origin="desktop_ui", tier="primary",
        runtime_context={"desktop_cognitive_engine_required": True,
                         "cognitive_cycle_deadline_monotonic": time.monotonic() + 100.0},
        is_user_facing=True, is_background=False, proof_or_benchmark=False,
    )
    assert out == "first pass"
    assert captured == {}


def test_the_planned_search_is_the_amplifiers_own():
    from core.brain.reasoning_amplifier_v2 import planned_new_candidates

    assert planned_new_candidates("math", seeds=1) == 8
    assert planned_new_candidates("planning", seeds=1) == 2
    assert planned_new_candidates("planning", sample_budget=3, seeds=1) == 2
    assert planned_new_candidates("factual", seeds=0) == 3
