"""Real execution distinguishes useful results, checked effects and failed work."""

from types import SimpleNamespace

import pytest

from core.agency.goal_planner import GoalPlanner
from core.agency.goal_pursuit import GoalPursuitEngine
from core.brain.reasoning_amplifier import VerifierOutcome, amplify
from core.capabilities.post_action_verifier import VerificationResult
from core.skills.fluid_executor import ExecutionReceipt, FluidExecutor, Step, StepActionResult, StepResult


async def no_wait(_seconds):
    return None


class Allowed:
    def approve(self, name):
        return True


def executor(**kwargs):
    return FluidExecutor(gateway=Allowed(), sleep=no_wait, **kwargs)


@pytest.mark.asyncio
async def test_omitted_check_allows_work_without_verified_progress():
    async def act():
        return StepActionResult(True)

    receipt = await executor().run("produce", [Step("produce", act)])
    assert receipt.completed
    assert receipt.verified_progress == 0
    assert not receipt.verification_complete
    assert receipt.steps[0].action_completed
    assert receipt.steps[0].verification_outcome == "not_requested"
    assert receipt.to_dict()["verification_complete"] is False


@pytest.mark.asyncio
async def test_explicit_action_failure_cannot_pass_unconditional_check():
    async def act():
        return StepActionResult(False, "no result")

    receipt = await executor().run("produce", [Step("produce", act, max_retries=0)])
    assert not receipt.completed
    assert not receipt.steps[0].action_completed
    assert receipt.steps[0].detail == "no result"


@pytest.mark.asyncio
async def test_unavailable_observation_retries_only_observer():
    actions = []
    observations = []

    async def act():
        actions.append("effect")

    class Verifier:
        async def verify(self, predicate, args):
            observations.append("read")
            if len(observations) < 3:
                return VerificationResult.unavailable(predicate, args, "temporarily offline")
            return VerificationResult(predicate, args, True, evidence="effect observed")

    receipt = await executor(verifier=Verifier()).run("effect", [Step("effect", act, verify="measured")])
    assert receipt.completed and receipt.verification_complete
    assert actions == ["effect"] and len(observations) == 3
    assert receipt.steps[0].attempts == 1


@pytest.mark.asyncio
async def test_missing_observation_cannot_replan_and_repeat_effect():
    actions = []
    replans = []

    async def act():
        actions.append("effect")

    class Verifier:
        async def verify(self, predicate, args):
            return VerificationResult.unavailable(predicate, args, "offline")

    def replan(receipt):
        replans.append(receipt)
        return [Step("repeat", act)]

    outcome = await GoalPursuitEngine(executor=executor(verifier=Verifier())).pursue(
        "effect", [Step("effect", act, verify="measured")], replan=replan,
    )
    assert outcome.deferred and not outcome.completed and not outcome.verified
    assert actions == ["effect"] and not replans
    assert outcome.receipts[0].outcome == "awaiting_verification"
    assert outcome.receipts[0].steps[0].to_dict()["awaiting_verification"]


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["raises", "malformed"])
async def test_unavailable_and_malformed_verifiers_do_not_repeat_actions(kind):
    actions = []

    async def act():
        actions.append(1)

    class Verifier:
        async def verify(self, predicate, args):
            if kind == "raises":
                raise RuntimeError("offline")
            return {"success": True}

    receipt = await executor(verifier=Verifier()).run("effect", [Step("effect", act, verify="measured")])
    assert not receipt.completed and actions == [1]
    assert receipt.steps[0].awaiting_verification


@pytest.mark.asyncio
async def test_required_effect_check_cannot_be_overridden_by_action_assessment():
    async def act():
        return StepActionResult(True, assessment=VerificationResult("internal", {}, True))

    class Verifier:
        async def verify(self, predicate, args):
            return VerificationResult(predicate, args, False, evidence="effect absent")

    receipt = await executor(verifier=Verifier()).run(
        "effect", [Step("effect", act, verify="external", max_retries=0)],
    )
    assert not receipt.completed
    assert receipt.steps[0].verification_outcome == "measured_mismatch"


@pytest.mark.asyncio
@pytest.mark.parametrize("ok,answer", [(False, ""), (True, "")])
async def test_unsolved_computation_does_not_complete_goal(monkeypatch, ok, answer):
    from core.brain import tool_augmented_reasoning

    monkeypatch.setattr(tool_augmented_reasoning, "solve_exact", lambda _: SimpleNamespace(
        ok=ok, answer=answer, detail="unsupported computation",
    ))
    step = GoalPlanner()._compute_step("compute")
    step.max_retries = 0
    result = await executor().run_step(step)
    assert not result.ok and not result.verified


@pytest.mark.asyncio
async def test_real_exact_computation_completes_without_invented_assessment():
    planner = GoalPlanner()
    receipt = await executor().run("compute", [planner._compute_step("47 * 89")])
    assert receipt.completed and "4183" in planner.last.answer
    assert not receipt.verification_complete


@pytest.mark.asyncio
async def test_implicit_pursuit_can_use_and_retain_spoken_exact_rational_arithmetic(monkeypatch):
    from core.agency.goal_pursuit import GoalPursuitEngine
    from core.brain import tool_augmented_reasoning
    from core.cognition import invoking_herself
    from core.runtime.chat_delivery_journal import canonical_request_hash

    goal = "What is 7 divided by 12?"
    held = []

    def forbidden(*args, **kwargs):
        pytest.fail("The exact calculation entered the legacy solver or inquiry.")

    async def record(concern, way, found, elapsed, *, verified):
        assert concern.what == goal and concern.task == "goal_pursuit"
        assert concern.private and concern.no_more_than == "pure_compute"
        assert way == "working out mathematics exactly" and verified and elapsed >= 0
        held.append(found)

    monkeypatch.setattr(invoking_herself, "record_closed_invocation", record)
    monkeypatch.setattr(tool_augmented_reasoning, "solve_exact", forbidden)
    monkeypatch.setattr("core.agency.goal_planner.get_runtime_service", forbidden)
    outcome = await GoalPursuitEngine(executor=executor()).pursue(goal, think=forbidden)

    assert outcome.completed and outcome.verified
    proof, = held
    assert proof["answer"] == "7/12"
    assert proof["receipt_sha256"] == canonical_request_hash(
        {name: value for name, value in proof.items() if name != "receipt_sha256"}
    )
    assert proof["receipt_sha256"] in outcome.receipts[0].steps[0].detail


@pytest.mark.asyncio
async def test_goal_pursuit_uses_checked_floor_proofs_for_complete_native_problems(monkeypatch):
    from core.agency.goal_pursuit import GoalPursuitEngine

    def forbidden(*args, **kwargs):
        pytest.fail("An exact Floor goal reached the inquiry service.")

    goal = "Solve max x in [0, 19]: x*(19-x)"
    monkeypatch.setattr("core.agency.goal_planner.get_runtime_service", forbidden)
    planner = GoalPlanner()
    prepared = await planner.plan(goal)
    async def cannot_choose_steps(*args, **kwargs):
        pytest.fail("Implicit pursuit asked a model to supply its steps.")

    outcome = await GoalPursuitEngine(executor=executor()).pursue(goal, think=cannot_choose_steps)

    assert len(prepared) == 1 and prepared[0].approach == "floor"
    assert outcome.verified and outcome.completed
    proof = outcome.receipts[0].steps[0].detail
    assert "exact maximum is 90" in proof
    assert "Proof sha256" in proof
    assert await planner.plan(goal, avoid=("floor",)) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("covered", [True, False])
async def test_goal_pursuit_uses_the_registered_specialist_without_inquiry(monkeypatch, covered):
    import json

    from core.agency.goal_pursuit import GoalPursuitEngine

    goal = json.dumps({"schema": "aura.native_problem.v1", "backend": "finite trace model", "inputs": {
        "start": "before", "states": {
            "before": {"observation": "ready", "legal_actions": ["advance"]},
            "after": {"observation": "complete", "terminal": 1, "legal_actions": []},
        },
        "observations": [{"before": "before", "action": "advance", "after": "after"}] if covered else [],
    }})
    monkeypatch.setattr("core.agency.goal_planner.get_runtime_service",
                        lambda *_args, **_kwargs: pytest.fail("the specialist goal started an inquiry"))
    planner = GoalPlanner()
    assert planner.classify(goal) == "native"
    assert await planner.plan(goal, avoid=("native",)) == []
    steps = await planner.plan(goal)
    assert len(steps) == 1 and steps[0].approach == "native"
    outcome = await GoalPursuitEngine(executor=executor()).pursue(goal)
    assert outcome.verified is covered and outcome.completed is covered
    detail = outcome.receipts[0].steps[0].detail
    if covered:
        assert "terminal value 1 in 1 action" in detail and "Receipt sha256" in detail
    else:
        assert "unobserved choice is 'advance'" in detail


@pytest.mark.asyncio
async def test_implicit_pursuit_cannot_take_a_desktop_action(monkeypatch, tmp_path):
    from core.epistemics import inquiry_engine

    monkeypatch.setattr(inquiry_engine, "_default_db_path", lambda: tmp_path / "inquiries.json")
    inquiry = inquiry_engine.InquiryEngine()
    monkeypatch.setattr("core.agency.goal_planner.get_runtime_service", lambda *args, **kwargs: inquiry)
    monkeypatch.setattr("core.agency.desktop_planner.get_desktop_planner",
                        lambda: pytest.fail("Implicit pursuit tried a desktop effect."))

    goal = "Create a folder called Notes on the desktop"
    outcome = await GoalPursuitEngine(executor=executor()).pursue(goal)
    assert outcome.deferred and not outcome.completed
    assert inquiry.get_active_question().question == goal


@pytest.mark.asyncio
async def test_unresolved_floor_goal_has_no_completion_credit(monkeypatch):
    from core.cognition.floor_execution import FloorAnswer

    async def exhausted(*args, **kwargs):
        return FloorAnswer("The search budget ended.", "floor_unresolved")

    monkeypatch.setattr("core.agency.goal_planner.work_out_floor_problem", exhausted)
    goal = "max x in [0, 19]: x*(19-x)"
    planner = GoalPlanner()
    receipt = await executor().run(goal, await planner.plan(goal))

    assert not receipt.completed and not receipt.verification_complete
    assert receipt.steps[0].attempts == 1
    assert receipt.steps[0].detail == "The search budget ended."


@pytest.mark.asyncio
@pytest.mark.parametrize("reader_busy", [False, True])
async def test_admission_deferral_does_not_retry_or_replan_a_floor_goal(monkeypatch, reader_busy):
    from core.agency.goal_pursuit import GoalPursuitEngine
    from core.cognition.floor_execution import FloorAnswer, FloorInputDeferred, read_floor_input

    tried = []

    async def read(message):
        if reader_busy:
            raise FloorInputDeferred()
        return await read_floor_input(message)

    async def deferred(*args, **kwargs):
        tried.append("proof")
        return FloorAnswer("Proof resources are busy.", "floor_unresolved", {"resource_admission": {"outcome": "deferred"}})

    monkeypatch.setattr("core.agency.goal_planner.read_floor_input", read)
    monkeypatch.setattr("core.agency.goal_planner.work_out_floor_problem", deferred)
    goal = "max x in [0, 19]: x*(19-x)"
    planner = GoalPlanner()
    outcome = await GoalPursuitEngine(executor=executor()).pursue(
        goal, await planner.plan(goal), replan=lambda _receipt: pytest.fail("Deferred work reached the replanner"),
    )

    assert outcome.deferred and not outcome.completed and outcome.attempts == 1
    held, = outcome.receipts[0].steps
    assert held.deferred and held.attempts == 1 and not held.action_completed
    assert tried == ([] if reader_busy else ["proof"])


@pytest.mark.asyncio
async def test_investigation_carries_a_checked_refutation_after_restart(monkeypatch, tmp_path):
    from core.epistemics import inquiry_engine

    monkeypatch.setattr(inquiry_engine, "_default_db_path", lambda: tmp_path / "inquiries.json")
    goal = "17 * 23 + 4 = 396"
    original = await inquiry_engine.InquiryEngine().investigate_goal_async(goal)
    restored = inquiry_engine.InquiryEngine()
    monkeypatch.setattr("core.agency.goal_planner.get_runtime_service", lambda *args, **kwargs: restored)

    planner = GoalPlanner()
    receipt = await executor().run(goal, [planner._investigate_step(goal)])
    assert receipt.completed and receipt.verification_complete
    reread = await restored.investigate_goal_async(goal)
    assert reread.id == original.id and reread.answer_evidence.claim_value == "refuted"
    assert "395" in planner.last.answer


@pytest.mark.asyncio
async def test_amplifier_marks_selected_unknown_distinct_from_other_failed_candidate():
    async def verify(answer):
        return (VerifierOutcome.FAIL if answer == "bad" else VerifierOutcome.UNKNOWN), []

    result = await amplify(["bad", "unchecked"], verify=verify)
    assert result.answer == "unchecked" and result.verifier_checked
    assert result.answer_verdict == VerifierOutcome.UNKNOWN
    rejected = await amplify(["bad"], verify=verify)
    assert rejected.answer_verdict == VerifierOutcome.FAIL
    assert rejected.to_dict()["answer_verdict"] == VerifierOutcome.FAIL.value


@pytest.mark.asyncio
async def test_denied_reach_does_not_complete_goal():
    class Reach:
        async def get(self, url):
            return SimpleNamespace(ok=False, reason="denied", body_preview="")

    step, = await GoalPlanner(reach=Reach()).plan("fetch https://example.com")
    assert step.approach == "reach"
    result = await executor().run_step(step)
    assert not result.ok and not result.verified


@pytest.mark.asyncio
async def test_pursuit_preserves_unverified_completion():
    async def act():
        return StepActionResult(True)

    outcome = await GoalPursuitEngine(executor=executor()).pursue("produce", [Step("produce", act)])
    assert outcome.completed and not outcome.verified
    assert outcome.to_dict()["verified"] is False


def test_replanner_targets_failure_not_earlier_unchecked_success():
    from core.agency.replanning import failed_step

    receipt = ExecutionReceipt("goal", False, steps=[
        StepResult("read", ok=True, verified=False),
        StepResult("compute", ok=False, verified=False),
    ])
    assert failed_step(receipt) == "compute"


def test_completion_evidence_invariant():
    from core.skills.fluid_executor import _action_evidence_invariant

    assert _action_evidence_invariant() == ()


@pytest.mark.asyncio
async def test_empty_recombination_cannot_transfer_its_verdict_to_a_subanswer():
    from core.brain.reasoning_amplifier import DeliberationEngine

    async def generate(question, temperature):
        return "partial subanswer"

    async def decompose(question):
        return ["part"]

    async def recombine(question, parts):
        return ""

    async def verify(answer):
        return VerifierOutcome.PASS, []

    result = await DeliberationEngine(n_samples=1).decompose_and_solve(
        "whole", generate, decompose, recombine=recombine, verify=verify,
    )
    assert result.answer == "partial subanswer"
    assert not result.verified
    assert result.answer_verdict == VerifierOutcome.UNKNOWN


@pytest.mark.asyncio
@pytest.mark.parametrize(("goal", "matched"), [
    ("Solve (x^2 - 1)/(x - 1) = 0 for x", "[-1]"),
    ("Solve x = x + 1 for x", "no solutions"),
])
async def test_goal_equation_uses_a_checked_polynomial_result_with_its_original_domain(monkeypatch, goal, matched):
    from core.brain import tool_augmented_reasoning

    def legacy(*_args, **_kwargs):
        pytest.fail("a scoped equation should run in the mathematics worker")

    monkeypatch.setattr(tool_augmented_reasoning, "solve_exact", legacy)
    planner = GoalPlanner()
    steps = await planner.plan(goal)
    receipt = await executor().run(goal, steps)
    assert receipt.completed and receipt.verification_complete
    assert matched in planner.last.answer
    assert "original domain" in receipt.steps[0].detail


@pytest.mark.asyncio
@pytest.mark.parametrize(("goal", "finding", "complete"), [
    ("Model thermal equilibrium.", "300 K", True),
    ("What is the largest integer you can compute?", "513-digit example", True),
    ("Compute (10^308)!", "expanded output exceeds", False),
])
async def test_one_registered_directive_reaches_task_pursuit_and_inquiry(monkeypatch, goal, finding, complete):
    from hashlib import sha256
    from types import SimpleNamespace

    from core.agency.autonomous_task_engine import AutonomousTaskEngine
    from core.agency.cognitive_loop_pathway import _ObservedInquiry
    from core.agency.her_inquiries import Inquiry
    from core.cognition.native_problem import native_directive_input, work_out_native_directive
    from core.epistemics.checked_answer import answer_from_specialist
    from interface.routes import her_own_time

    def unexpected(*args, **kwargs):
        pytest.fail("The admitted directive reached an unrelated faculty.")

    monkeypatch.setattr("core.agency.goal_planner.get_runtime_service", unexpected)
    monkeypatch.setattr(her_own_time, "_pages", unexpected)
    assert native_directive_input(goal) is not None
    assert native_directive_input(f'A colleague said "{goal}"') is None
    planner = GoalPlanner()
    assert planner.classify(goal) == "native"
    outcome = await GoalPursuitEngine(executor=executor()).pursue(goal)
    assert outcome.completed is complete
    assert finding in outcome.receipts[0].steps[0].detail

    engine = AutonomousTaskEngine(SimpleNamespace(organs={}))
    plan = await engine._decompose_goal(goal, "native", None)
    step, = plan.steps
    assert step.tool == "prove_floor" and step.args == {"problem": goal}

    dispatch = await engine._tool_registry[step.tool](**step.args)
    assert dispatch["ok"] is complete
    assert finding in dispatch["summary"]
    assert dispatch["computation_receipt"]["source_roots"] == (sha256(goal.encode()).hexdigest(),)

    result = await work_out_native_directive(goal, within_s=6.0)
    assert result is not None and result.complete is complete
    assert result.receipt["source_roots"] == (sha256(goal.encode()).hexdigest(),)
    evidence, status = await _ObservedInquiry()._answer(goal)
    assert (evidence is not None) is complete
    assert status == ("checked" if complete else "unresolved")
    assert answer_from_specialist(goal + " Added words.", result.receipt) is None
    if complete:
        assert evidence.matches(goal)
        assert finding in evidence.answer
        assert await her_own_time._asks(goal) == "known"
        inquiry = Inquiry(goal)
        settled = await her_own_time._looks(inquiry, lambda _: None)
        assert settled.got == 1.0 and inquiry.is_done
        restored = Inquiry.of(inquiry.kept()).questions[0].evidence
        assert restored is not None and restored.matches(goal)
