"""Tests for the Reasoning Amplifier v2 orchestrator."""
from __future__ import annotations

import asyncio
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from core.brain.calibration_gate import CalibrationGate
from core.brain.generation_provenance import attributed_text
from core.brain.reasoning_amplifier_v2 import (
    AmplificationRequest,
    ReasoningAmplifierV2,
    ReasoningBudgetPolicy,
    ReasoningMode,
    classify_task_type,
    normalize_problem,
)
from core.brain.reasoning_memory import ReasoningMemory
from core.brain.verifiers import get_verifier_registry


def _gen(answer: str):
    async def generate(prompt: str, temperature: float) -> str:
        return answer

    return generate


def _amp(generate, tmp_path: Path) -> ReasoningAmplifierV2:
    return ReasoningAmplifierV2(
        generate,
        verifier=get_verifier_registry(),
        calibration=CalibrationGate(),
        memory=ReasoningMemory(path=tmp_path / "refl.jsonl"),
    )


def test_classify_task_type():
    assert classify_task_type("fix the bug in this function") == "code"
    assert classify_task_type("compute the factorial of 6") == "math"
    assert classify_task_type("which file implements the inference gate") == "repo_audit"
    assert classify_task_type("what is the capital of France") == "factual"
    assert classify_task_type("how would you plan the migration steps") == "planning"
    assert classify_task_type("find the optimal schedule and makespan within horizon 7") == "planning"
    assert classify_task_type("infer the causal order from these interventions") == "logic"


def test_normalize_problem_attaches_verification_plan():
    p = normalize_problem("solve x for 2x = 4", task_type="math")
    assert p.task_type == "math"
    assert any("arithmetic" in s or "sympy" in s for s in p.verification_plan)


def test_budget_policy():
    assert ReasoningBudgetPolicy.choose_mode("code") is ReasoningMode.DEEP
    assert ReasoningBudgetPolicy.choose_mode("factual") is ReasoningMode.NORMAL
    assert ReasoningBudgetPolicy.choose_mode("architecture", risk_level="high") is ReasoningMode.EXTREME
    assert ReasoningBudgetPolicy.choose_mode("generic", explicit=ReasoningMode.FAST) is ReasoningMode.FAST


@pytest.mark.asyncio
async def test_fast_mode_returns_calibrated_answer(tmp_path):
    amp = _amp(_gen("Paris is definitely the capital of France."), tmp_path)
    req = AmplificationRequest(objective="capital of France?", mode=ReasoningMode.FAST)
    out = await amp.amplify(req)
    assert out.answer
    assert out.receipt.mode == "fast"
    assert out.receipt.budget_used["samples"] >= 1


@pytest.mark.asyncio
async def test_math_error_is_caught_and_lowers_confidence(tmp_path):
    amp = _amp(_gen("The result: 2 + 2 = 5"), tmp_path)
    req = AmplificationRequest(objective="what is 2 + 2", task_type="math", mode=ReasoningMode.NORMAL)
    out = await amp.amplify(req)
    assert not out.verified
    assert out.confidence < 0.6
    assert any("arithmetic" in f for f in out.receipt.known_failures)


@pytest.mark.asyncio
async def test_proof_mode_refuses_unverified(tmp_path):
    amp = _amp(_gen("3 * 3 = 10"), tmp_path)
    req = AmplificationRequest(objective="3 * 3", task_type="math", mode=ReasoningMode.PROOF)
    out = await amp.amplify(req)
    assert "can't assert" in out.answer.lower() or "did not survive" in out.answer.lower()
    assert "proof_refused_unverified" in out.receipt.fallbacks_used
    assert out.generation_metadata["model_native_output"] is False
    assert out.generation_metadata["deterministic_repair_applied"] is True
    assert any(
        item["stage"] == "reasoning_amplifier.proof_refusal"
        for item in out.text_mutations
    )


@pytest.mark.asyncio
async def test_clean_code_is_verified_only_where_a_check_ran_it_on_the_tasks_examples(tmp_path, monkeypatch):
    """AMPLIFY-001, 13 November 2026: "verified" is said of the text the person gets only where a check reached the answer
    itself, which for code is running it against examples the task supplied. A block that only compiled ranks candidates
    and is served, and is not called verified. This test still asked for "verified" of such a block.

    Its own solved-answer cache: the cache's file outlives a test, and another test's verified "write an add function"
    was served from it as this one's answer."""
    from core.brain import reasoning_solved_cache

    monkeypatch.setattr(reasoning_solved_cache, "_cache_singleton",
                        reasoning_solved_cache.ReasoningSolvedCache(path=tmp_path / "solved.json"))
    answer = "Here is the fix:\n```python\ndef add(a, b):\n    return a + b\n```"
    compiled = await _amp(_gen(answer), tmp_path / "compiled").amplify(
        AmplificationRequest(objective="write an add function", task_type="code", mode=ReasoningMode.NORMAL))
    assert compiled.answer.partition("```python")[2] == answer.partition("```python")[2]
    assert not compiled.verified
    assert compiled.receipt.promotion_authority == "none"
    examples = [{"name": "mixed signs", "function": "add", "args": [-3, 7], "expected": 4},
                {"name": "zero", "function": "add", "args": [0, 0], "expected": 0}]
    run = await _amp(_gen(answer), tmp_path / "run").amplify(
        AmplificationRequest(objective="write an add function", task_type="code", mode=ReasoningMode.NORMAL,
                             context={"function_examples": examples}))
    assert run.verified


@pytest.mark.asyncio
async def test_amplifier_repairs_unawaited_work_through_real_sandbox():
    from core.brain.symbolic_sandbox import SymbolicSandbox
    from core.brain.verifiers.code_engine import CodeTruthEngine

    body = "async def compute():\n    print(sum(range(10)))\n"
    broken = body + "jobs = [compute()]\nassert len(jobs) == 1\n"
    fixed = "import asyncio\n" + body + "asyncio.run(compute())\nassert 2 + 2 == 4\n"
    answer = "Here is the calculation:\n```python\n" + broken.strip() + "\n```\nDone."
    repair_calls = []

    async def generate(prompt, temperature):
        assert "never awaited" in prompt
        repair_calls.append(prompt)
        return fixed

    sandbox = SymbolicSandbox(timeout=15.0)
    verifier = CodeTruthEngine(run_ruff=False, sandbox=sandbox)
    before = await verifier.verify(answer)
    assert not before.ok
    assert any("runtime failure" in issue for issue in before.issues)

    amp = ReasoningAmplifierV2(generate, sandbox=sandbox)
    repaired = await amp._sandbox_repair(answer, normalize_problem("compute this", task_type="code"))
    assert len(repair_calls) == 1
    assert repaired == answer.replace(broken.strip(), fixed.strip())
    after = await verifier.verify(repaired)
    assert after.ok and after.detail["executed_ok"] == 1


@pytest.mark.asyncio
async def test_receipt_is_complete(tmp_path):
    amp = _amp(_gen("The answer is 4."), tmp_path)
    req = AmplificationRequest(objective="2+2", task_type="math", mode=ReasoningMode.NORMAL)
    out = await amp.amplify(req)
    d = out.receipt.to_dict()
    for key in ("mode", "strategy_used", "task_type", "num_candidates", "confidence",
                "epistemic_status", "budget_used"):
        assert key in d


def test_receipt_serialization_preserves_all_bounded_cognitive_operations():
    from core.brain.reasoning_amplifier_v2 import ReasoningReceipt

    receipt = ReasoningReceipt(
        mode="normal",
        strategy_used="fixture",
        task_type="math",
        num_candidates=8,
        verifiers_run=[],
        valid_candidates=0,
        winning_candidate_id=None,
        confidence=0.0,
        agreement=0.0,
        epistemic_status="unverified",
        cognitive_operations=[{"index": index} for index in range(8)],
    )

    assert receipt.to_dict()["cognitive_operations"] == [
        {"index": index} for index in range(8)
    ]


@pytest.mark.asyncio
async def test_read_only_evaluation_cannot_train_on_or_cache_its_items(
    tmp_path,
    monkeypatch,
):
    calls = {
        "episode_record": 0,
        "playbook_record": 0,
        "self_improvement": 0,
        "preference": 0,
        "cache": 0,
    }

    class EvaluationMemory:
        def as_guard_text(self, *_args, **_kwargs):
            return ""

        def record(self, **_kwargs):
            calls["episode_record"] += 1

    class EvaluationPlaybooks:
        def as_playbook_text(self, *_args, **kwargs):
            assert kwargs["record_usage"] is False
            return ""

        def record_win(self, **_kwargs):
            calls["playbook_record"] += 1

    class EvaluationSelfImprovement:
        def record_win(self, *_args, **_kwargs):
            calls["self_improvement"] += 1

    class EvaluationPreferences:
        def ingest(self, *_args, **_kwargs):
            calls["preference"] += 1

    class EvaluationCache:
        def get(self, *_args, **_kwargs):
            calls["cache"] += 1
            return None

        def put(self, *_args, **_kwargs):
            calls["cache"] += 1

    monkeypatch.setattr(
        "core.brain.procedural_memory.get_procedural_memory",
        lambda: EvaluationPlaybooks(),
    )
    monkeypatch.setattr(
        "core.brain.reasoning_self_improvement.get_reasoning_self_improvement",
        lambda: EvaluationSelfImprovement(),
    )
    monkeypatch.setattr(
        "core.learning.verifiable_preference_harness.get_verifiable_preference_harness",
        lambda: EvaluationPreferences(),
    )
    monkeypatch.setattr(
        "core.brain.reasoning_solved_cache.get_reasoning_solved_cache",
        lambda: EvaluationCache(),
    )

    amp = ReasoningAmplifierV2(
        _gen("The answer is 4."),
        verifier=_CheckedPassingVerifier(),
        calibration=CalibrationGate(),
        memory=EvaluationMemory(),
    )
    out = await amp.amplify(
        AmplificationRequest(
            objective="what is 2 + 2",
            task_type="math",
            mode=ReasoningMode.NORMAL,
            sample_budget=3,
            context={
                "disable_batched_candidates": True,
                "read_only_evaluation": True,
            },
        )
    )

    assert out.answer
    assert calls == {
        "episode_record": 0,
        "playbook_record": 0,
        "self_improvement": 0,
        "preference": 0,
        "cache": 0,
    }


@pytest.mark.asyncio
async def test_sealed_evaluation_cannot_retrieve_prior_answers(tmp_path, monkeypatch):
    class ForbiddenMemory:
        def as_guard_text(self, *_args, **_kwargs):
            raise AssertionError("sealed evaluation retrieved reasoning memory")

        def record(self, **_kwargs):
            raise AssertionError("sealed evaluation wrote reasoning memory")

    class ForbiddenPlaybooks:
        def as_playbook_text(self, *_args, **_kwargs):
            raise AssertionError("sealed evaluation retrieved procedural memory")

        def record_win(self, **_kwargs):
            raise AssertionError("sealed evaluation wrote procedural memory")

    monkeypatch.setattr(
        "core.brain.procedural_memory.get_procedural_memory",
        lambda: ForbiddenPlaybooks(),
    )
    amp = ReasoningAmplifierV2(
        _gen("The answer is 4."),
        verifier=_CheckedPassingVerifier(),
        calibration=CalibrationGate(),
        memory=ForbiddenMemory(),
    )

    def _forbidden_live_substrate_read():
        raise AssertionError("sealed evaluation read resident substrate state")

    def _forbidden_cache_access():
        raise AssertionError("sealed evaluation consulted the solved cache")

    monkeypatch.setattr(amp, "_read_substrate", _forbidden_live_substrate_read)
    monkeypatch.setattr(
        "core.brain.reasoning_solved_cache.get_reasoning_solved_cache", _forbidden_cache_access,
    )
    monkeypatch.setattr(amp._calibration, "_felt_trace_for", lambda *_: _forbidden_live_substrate_read())

    out = await amp.amplify(
        AmplificationRequest(
            objective="what is 2 + 2",
            task_type="math",
            mode=ReasoningMode.NORMAL,
            sample_budget=3,
            context={
                "disable_batched_candidates": True,
                "sealed_evaluation": True,
                "skip_evidence": True,
            },
        )
    )

    assert out.answer
    assert "playbooks_injected" not in out.receipt.fallbacks_used


@pytest.mark.asyncio
@pytest.mark.parametrize(("objective", "expected"), [
    ("Solve (x^2 - 1)/(x - 1) = 0.", "yielded [-1]"),
    ('{"schema":"aura.native_problem.v1","backend":"quantity",'
     '"inputs":{"value":3.6,"unit":"km/h","to":"m/s"}}', "yielded 1 m/s"),
])
async def test_amplification_accepts_a_full_native_receipt_before_requesting_a_draft(tmp_path, objective, expected):
    async def forbidden(*_args, **_kwargs):
        pytest.fail("The registered specialist supplied a complete answer.")

    amp = _amp(forbidden, tmp_path)
    out = await amp.amplify(AmplificationRequest(objective=objective, task_type="math", mode=ReasoningMode.DEEP))
    assert out.verified and expected in out.answer
    assert out.receipt.strategy_used == "registered_specialist"
    assert out.receipt.num_candidates == 0
    assert out.generation_metadata["model_native_output"] is False


@pytest.mark.asyncio
async def test_live_amplification_keeps_generated_programs_out_of_its_compute_lane(tmp_path, monkeypatch):
    from core.brain import executable_reasoning

    async def forbidden(*_args, **_kwargs):
        pytest.fail("A live reasoning request attempted to execute generated code.")

    monkeypatch.setattr(executable_reasoning, "derive_executable_candidate", forbidden)
    amp = _amp(_gen("The application still depends on unobserved inputs."), tmp_path)
    monkeypatch.setattr(amp, "_sandbox_repair", forbidden)
    out = await amp.amplify(AmplificationRequest(
        objective="Calculate a model for how the shipment might move given unknown capacities.",
        task_type="math", mode=ReasoningMode.DEEP, sample_budget=1,
        context={"enable_executable_reasoning": True, "skip_evidence": True},
    ))
    assert out.answer and not out.receipt.cognitive_operations


@pytest.mark.asyncio
async def test_sealed_executable_reasoning_does_not_load_learned_steps(monkeypatch):
    from core.brain import executable_reasoning
    from core.brain import reasoning_amplifier_v2 as reasoning

    def forbidden_steps():
        pytest.fail("sealed evaluation consulted learned procedure steps")

    async def derive(**kwargs):
        assert kwargs["kept_steps"] is None

    monkeypatch.setattr(reasoning, "_flag_on", lambda name: name == "AURA_EXECUTABLE_REASONING")
    monkeypatch.setattr("core.learning.procedures_from_solved_examples.her_kept_steps", forbidden_steps)
    monkeypatch.setattr(executable_reasoning, "derive_executable_candidate", derive)
    amp = ReasoningAmplifierV2(_gen("The answer is 4."), sandbox=object(), verifier=_CheckedPassingVerifier())
    context = {"sealed_evaluation": True, "enable_executable_reasoning": True}
    request = AmplificationRequest(objective="What is 2 plus 2?", task_type="math", context=context)
    assert (await amp.amplify(request)).verified
    assert context == {"sealed_evaluation": True, "enable_executable_reasoning": True}


def test_diagnostic_assessment_cannot_supply_verifier_authority():
    from core.brain.verifiers.base import VerificationResult

    verdict = VerificationResult(
        domain="math", ok=True, checked=True, detail={"assessment": {"ground_truth_verified": True}},
    )
    assert not ReasoningAmplifierV2._executable_verdict_is_authoritative(verdict)


@pytest.mark.asyncio
async def test_read_only_evaluation_cannot_update_foundry_weights(monkeypatch):
    from core.brain.verifiers.base import VerificationResult
    from core.brain.verifiers.registry import VerifierRegistry

    class EvaluationVerifier:
        name = "evaluation"

        @staticmethod
        def handles(_task_type):
            return True

        async def verify(self, _candidate, *, context=None):
            return VerificationResult(
                domain="math",
                ok=True,
                checked=True,
                engine=self.name,
            )

    class RefusingFoundry:
        @staticmethod
        def record_verdict(**_kwargs):
            raise AssertionError("read-only evaluation reached Foundry mutation")

    monkeypatch.setattr(
        "core.runtime.service_access.optional_service",
        lambda name, default=None: RefusingFoundry()
        if name == "verifier_foundry"
        else default,
    )
    registry = VerifierRegistry([EvaluationVerifier()])

    result = await registry.verify(
        "4",
        task_type="math",
        context={"read_only_evaluation": True},
    )

    assert result.ok is True
    assert result.checked is True


@pytest.mark.asyncio
async def test_memory_guard_applied_second_time(tmp_path):
    # First episode fails verification → a failure-mode is recorded.
    mem = ReasoningMemory(path=tmp_path / "refl.jsonl")
    amp1 = ReasoningAmplifierV2(_gen("2 + 2 = 5"), verifier=get_verifier_registry(),
                                calibration=CalibrationGate(), memory=mem)
    await amp1.amplify(AmplificationRequest(objective="add 2 and 2 carefully", task_type="math",
                                            mode=ReasoningMode.NORMAL))
    # Second, similar episode should surface the guard.
    captured = {}

    async def capture_gen(prompt: str, temperature: float) -> str:
        captured["prompt"] = prompt
        return "2 + 2 = 4"

    amp2 = ReasoningAmplifierV2(capture_gen, verifier=get_verifier_registry(),
                                calibration=CalibrationGate(), memory=mem)
    out = await amp2.amplify(AmplificationRequest(objective="add 2 and 2 again", task_type="math",
                                                  mode=ReasoningMode.NORMAL))
    assert "Lessons from similar past reasoning" in captured.get("prompt", "")
    assert out.receipt.guards_applied


@pytest.mark.asyncio
async def test_deep_mode_math_uses_answer_preserving_path(tmp_path):
    # Math DEEP must NOT go through the courtroom (its single-line judge/simplifier
    # extraction mangles worked arithmetic); it takes the answer-preserving
    # self-consistency + sandbox path instead.
    amp = _amp(_gen("Answer: 12 * 12 = 144"), tmp_path)
    req = AmplificationRequest(objective="what is 12 times 12", task_type="math", mode=ReasoningMode.DEEP,
                               time_budget_s=20.0)
    out = await amp.amplify(req)
    assert out.receipt.mode == "deep"
    assert "courtroom" not in out.receipt.strategy_used
    assert "sandbox" in out.receipt.strategy_used or out.receipt.strategy_used in {
        "verified_candidate", "provisional_candidate",
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", [ReasoningMode.DEEP, ReasoningMode.EXTREME, ReasoningMode.PROOF])
async def test_deep_prose_checks_each_draft_without_a_model_judge(tmp_path, mode):
    from core.brain.verifiers.base import VerificationResult

    drafts = ["The gateway bypasses governance.", "The gateway applies effect governance."]
    proposed = iter(drafts)
    checked = []

    async def generate(prompt, temperature):
        return next(proposed)

    class Verifier:
        async def verify(self, candidate, **kwargs):
            checked.append(str(candidate))
            matches = candidate == drafts[1]
            return VerificationResult(domain="architecture", ok=matches, checked=True, reaches_the_answer=matches)

    amp = _amp_with_verifier(generate, Verifier(), tmp_path)
    req = AmplificationRequest(
        objective="Explain how the subsystem coordinates governance",
        task_type="architecture", mode=mode, time_budget_s=20.0, sample_budget=2,
        context={"disable_batched_candidates": True, "read_only_evaluation": True},
    )
    out = await amp.amplify(req)
    assert out.receipt.mode == mode.value
    assert out.receipt.strategy_used == "verified_candidate"
    assert out.answer == drafts[1]
    assert out.verified and out.receipt.agreement == 0.0
    assert checked == drafts


@pytest.mark.asyncio
@pytest.mark.parametrize("repair_verified", [False, True])
async def test_deep_sandbox_repair_cannot_replace_a_draft_without_an_answer_check(tmp_path, monkeypatch, repair_verified):
    from unittest.mock import AsyncMock

    from core.brain.verifiers.base import VerificationResult

    provisional = "One possible implementation."
    repaired = "A proposed repair."

    class Verifier:
        async def verify(self, candidate, **kwargs):
            return VerificationResult(
                domain="code", ok=True, checked=True,
                reaches_the_answer=candidate == repaired and repair_verified,
            )

    amp = _amp_with_verifier(_gen(provisional), Verifier(), tmp_path)
    monkeypatch.setattr(amp, "_derive_executable_candidate", AsyncMock(return_value=None))
    monkeypatch.setattr(amp, "_sandbox_repair", AsyncMock(return_value=repaired))
    out = await amp.amplify(AmplificationRequest(
        objective="Give an implementation", task_type="code", mode=ReasoningMode.DEEP,
        sample_budget=1, context={"read_only_evaluation": True},
    ))
    assert out.answer == (repaired if repair_verified else provisional)
    assert out.verified is repair_verified


@pytest.mark.asyncio
@pytest.mark.parametrize("checked_answer", [True, False])
async def test_candidate_repetition_cannot_outvote_independent_verification(tmp_path, monkeypatch, checked_answer):
    from unittest.mock import AsyncMock

    from core.brain.verifiers.base import VerificationResult

    amp = _amp(_gen("unused"), tmp_path)
    problem = SimpleNamespace(objective="Compare the recorded procedure results.", task_type="architecture")
    candidates = ["First reading.", "Repeated reading.", "Repeated reading.", "Independently checked reading."]
    monkeypatch.setattr(amp, "_generate_candidates", AsyncMock(return_value=candidates))
    monkeypatch.setattr("core.brain.executable_reasoning.select_executable_strategies", lambda *_args, **_kwargs: ())
    verified = []

    async def verify(candidate, *_args):
        verified.append(candidate)
        return VerificationResult("architecture", ok=True, checked=True,
                                  reaches_the_answer=checked_answer and candidate == candidates[-1])

    monkeypatch.setattr(amp, "_verify", verify)
    fallbacks = []
    answer, agreement, verdict, count, strategy = await amp._shallow_path(
        problem, "", 4, time.monotonic() + 5, ReasoningMode.NORMAL, {"read_only_evaluation": True}, fallbacks,
    )
    assert count == 4 and agreement == 0.0
    assert verified == [candidates[0], candidates[1], candidates[-1]]
    assert answer == candidates[-1 if checked_answer else 0]
    assert verdict.reaches_the_answer is checked_answer
    assert strategy == ("verified_candidate" if checked_answer else "provisional_candidate")


@pytest.mark.asyncio
async def test_request_wall_clock_budget_cancels_the_whole_pipeline(tmp_path):
    cancelled = False

    async def stalled_generation(_prompt: str, _temperature: float) -> str:
        nonlocal cancelled
        try:
            await asyncio.sleep(30.0)
        except asyncio.CancelledError:
            cancelled = True
            raise

    amp = _amp(stalled_generation, tmp_path)
    started = time.monotonic()

    with pytest.raises(TimeoutError):
        await amp.amplify(
            AmplificationRequest(
                objective="compute 21 * 2",
                task_type="math",
                mode=ReasoningMode.NORMAL,
                time_budget_s=2.0,
                context={
                    "sealed_evaluation": True,
                    "skip_cache": True,
                    "skip_evidence": True,
                },
            )
        )

    assert cancelled is True
    assert time.monotonic() - started < 3.0


class _CheckedPassingVerifier:
    async def verify(self, candidate, *, task_type=None, context=None):
        from core.brain.verifiers.base import VerificationResult

        # A check that reached the answer itself, which is what lets it keep or adopt one.
        return VerificationResult(
            domain=str(task_type or "generic"),
            ok=True,
            checked=True,
            reaches_the_answer=True,
            engine="test_checked",
        )


@pytest.mark.asyncio
async def test_seeded_rlc_candidate_is_verified_without_regeneration(tmp_path):
    async def generation_must_not_run(_prompt: str, _temperature: float) -> str:
        raise AssertionError("a complete one-candidate seed budget regenerated")

    amp = _amp_with_verifier(
        generation_must_not_run,
        _CheckedPassingVerifier(),
        tmp_path,
    )
    out = await amp.amplify(
        AmplificationRequest(
            objective="Explain the bounded result",
            task_type="planning",
            mode=ReasoningMode.FAST,
            sample_budget=1,
            context={
                "seed_candidates": ["The bounded result is 42."],
                "read_only_evaluation": True,
                "skip_cache": True,
                "skip_evidence": True,
            },
        )
    )

    assert out.answer == "The bounded result is 42."
    assert out.verified is True
    assert out.receipt.num_candidates == 1
    assert out.receipt.budget_used["seed_candidates"] == 1
    assert "seed_candidates_admitted:1" in out.receipt.fallbacks_used


@pytest.mark.asyncio
async def test_verified_incumbent_skips_regeneration_even_with_larger_budget(tmp_path):
    async def generation_must_not_run(_prompt: str, _temperature: float) -> str:
        raise AssertionError("a verifier-clean incumbent triggered redundant generation")

    amp = _amp_with_verifier(
        generation_must_not_run,
        _CheckedPassingVerifier(),
        tmp_path,
    )
    out = await amp.amplify(
        AmplificationRequest(
            objective="Explain the verified result",
            task_type="factual",
            mode=ReasoningMode.DEEP,
            sample_budget=5,
            context={
                "seed_candidates": ["The mechanically verified result is 42."],
                "read_only_evaluation": True,
                "skip_cache": True,
            },
        )
    )

    assert out.answer == "The mechanically verified result is 42."
    assert out.receipt.strategy_used == "verified_incumbent"
    assert out.receipt.promotion_authority == "preserve_incumbent"
    assert "incumbent_verified" in out.receipt.fallbacks_used


@pytest.mark.asyncio
async def test_concurrent_winner_keeps_its_own_generation_metadata(tmp_path):
    invocation = 0

    async def generate(prompt: str, temperature: float) -> str:
        nonlocal invocation
        candidate_id = invocation
        invocation += 1
        delays = (0.04, 0.01, 0.02)
        await asyncio.sleep(delays[candidate_id])
        text = "Answer: 4" if candidate_id in {0, 2} else "Answer: 5"
        return attributed_text(text, {"candidate_id": candidate_id})

    amp = _amp_with_verifier(generate, _CheckedPassingVerifier(), tmp_path)
    out = await amp.amplify(
        AmplificationRequest(
            objective="what is 2 + 2",
            task_type="math",
            mode=ReasoningMode.NORMAL,
            context={"disable_batched_candidates": True},
        )
    )

    assert out.answer == "Answer: 4"
    assert out.generation_metadata == {
        "candidate_id": 0,
        "reasoning_candidate_index": 0,
    }
    assert out.receipt.winning_candidate_id == 0


@pytest.mark.asyncio
async def test_calibration_rewrite_cannot_retain_model_native_attribution(tmp_path):
    class _RewritingCalibration:
        def assess(self, *_args, **_kwargs):
            return SimpleNamespace(
                calibrated_answer="Calibrated answer.",
                confidence=0.81,
                overall=SimpleNamespace(value="bounded"),
                downgraded=1,
                flagged_impossible=0,
            )

    amp = ReasoningAmplifierV2(
        _gen(attributed_text("Raw candidate.", {"candidate_id": 4})),
        verifier=_CheckedPassingVerifier(),
        calibration=_RewritingCalibration(),
        memory=ReasoningMemory(path=tmp_path / "refl.jsonl"),
    )
    out = await amp.amplify(
        AmplificationRequest(
            objective="Give a bounded answer",
            task_type="generic",
            mode=ReasoningMode.FAST,
        )
    )

    assert out.answer == "Calibrated answer."
    assert out.source_answer == "Raw candidate."
    assert out.generation_metadata["candidate_id"] == 4
    assert out.generation_metadata["model_native_output"] is False
    assert out.generation_metadata["post_generation_repair_applied"] is True
    assert [item["stage"] for item in out.text_mutations] == [
        "reasoning_amplifier.calibration"
    ]


# ── Verified-answer semantics, fail-closed (July external review) ────────


class _CrashingVerifier:
    async def verify(self, candidate, *, task_type=None, context=None):
        raise RuntimeError("verifier backend unavailable")


class _VacuousVerifier:
    """ok=True but checked=False — 'no objection' without an actual check."""

    async def verify(self, candidate, *, task_type=None, context=None):
        from core.brain.verifiers.base import VerificationResult

        return VerificationResult(domain="generic", ok=True, checked=False, engine="vacuous")


def _amp_with_verifier(generate, verifier, tmp_path: Path) -> ReasoningAmplifierV2:
    return ReasoningAmplifierV2(
        generate,
        verifier=verifier,
        calibration=CalibrationGate(),
        memory=ReasoningMemory(path=tmp_path / "refl.jsonl"),
    )


@pytest.mark.asyncio
async def test_crashed_verifier_never_yields_verified(tmp_path):
    """A verdict of None (verifier crashed) is NOT a pass. verified=True was
    the old behavior — the exact 'verified-answer semantics' defect."""
    amp = _amp_with_verifier(_gen("The answer is 4."), _CrashingVerifier(), tmp_path)
    out = await amp.amplify(
        AmplificationRequest(objective="what is 2 + 2", mode=ReasoningMode.FAST)
    )
    assert out.answer
    assert out.verified is False
    assert out.confidence <= 0.55, "unverified answers keep the honest confidence cap"


@pytest.mark.asyncio
async def test_vacuous_pass_is_not_verified(tmp_path):
    """ok=True/checked=False means nothing was actually evaluated — the
    answer may be fine, but 'verified' may not be claimed."""
    amp = _amp_with_verifier(_gen("Prose with nothing checkable."), _VacuousVerifier(), tmp_path)
    out = await amp.amplify(
        AmplificationRequest(objective="describe the weather", mode=ReasoningMode.FAST)
    )
    assert out.answer
    assert out.verified is False


@pytest.mark.asyncio
async def test_proof_mode_refuses_when_verifier_unavailable(tmp_path):
    """PROOF with a crashed verifier must REFUSE, not assert. Refusal-on-
    unverifiable is the feature."""
    amp = _amp_with_verifier(_gen("The answer is 4."), _CrashingVerifier(), tmp_path)
    out = await amp.amplify(
        AmplificationRequest(objective="what is 2 + 2", mode=ReasoningMode.PROOF)
    )
    assert "can't assert" in out.answer
    assert "verifier was unavailable" in out.answer
    assert "proof_refused_unverified" in out.receipt.fallbacks_used


@pytest.mark.asyncio
async def test_proof_mode_refuses_on_vacuous_pass(tmp_path):
    amp = _amp_with_verifier(_gen("Prose with nothing checkable."), _VacuousVerifier(), tmp_path)
    out = await amp.amplify(
        AmplificationRequest(objective="describe the weather", mode=ReasoningMode.PROOF)
    )
    assert "can't assert" in out.answer
    assert "mechanically checkable" in out.answer


@pytest.mark.asyncio
async def test_proof_mode_requires_verification_of_the_answer_itself(tmp_path):
    from core.brain.verifiers.base import VerificationResult

    class _ChecksWorking:
        async def verify(self, _candidate, **_kwargs):
            return VerificationResult(domain="generic", ok=True, checked=True, engine="structure")

    amp = _amp_with_verifier(_gen("A well-formed candidate."), _ChecksWorking(), tmp_path)
    out = await amp.amplify(AmplificationRequest(objective="Establish the result of the recorded task.",
                                                 task_type="generic", mode=ReasoningMode.PROOF))
    assert "the check did not establish the answer" in out.answer
    assert out.verified is False
    assert out.receipt.promotion_authority == "none"


@pytest.mark.asyncio
async def test_a_rewrite_that_fails_its_own_check_keeps_the_verified_answer(tmp_path):
    from core.brain.verifiers.base import VerificationResult

    class _RewritingCalibration:
        def assess(self, *_args, **_kwargs):
            return SimpleNamespace(calibrated_answer="Calibrated answer.", confidence=0.81,
                                   overall=SimpleNamespace(value="bounded"), downgraded=1, flagged_impossible=0)

    class _PassesOnlyTheRaw:
        async def verify(self, candidate, *, task_type=None, context=None):
            raw = str(candidate).strip() == "Raw candidate."
            return VerificationResult(domain="generic", ok=raw, checked=True, engine="exact",
                                      reaches_the_answer=raw)

    amp = ReasoningAmplifierV2(_gen("Raw candidate."), verifier=_PassesOnlyTheRaw(),
                               calibration=_RewritingCalibration(),
                               memory=ReasoningMemory(path=tmp_path / "refl.jsonl"))
    out = await amp.amplify(AmplificationRequest(objective="Give a bounded answer", task_type="generic",
                                                 mode=ReasoningMode.FAST))
    assert out.answer == "Raw candidate." and out.verified is True
    assert "retained_verified_answer_after_rewrite" in out.receipt.fallbacks_used
    assert out.receipt.promotion_authority == "checked_verifier"
    assert not out.text_mutations


def test_the_search_asks_the_question_as_it_was_asked():
    amplifier = ReasoningAmplifierV2(generate=None)
    question = "What is the only prime that is even, with no other? Give exactly one number."
    problem = normalize_problem(question, task_type="math")
    assert amplifier._build_prompt(problem, "") == question
    problem.required_evidence.append("m1: two is even")
    assert amplifier._build_prompt(problem, "") == f"{question}\n\nFound on this:\n- m1: two is even"
