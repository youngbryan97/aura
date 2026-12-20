import asyncio
import json
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from core.agency.autonomous_task_engine import TaskResult
from core.agency.commitment_engine import CommitmentStatus
from core.agency.task_commitment_verifier import (
    CapabilityAssessment,
    DispatchOutcome,
    TaskCommitmentVerifier,
)
from core.runtime.skill_contract import SkillStatus


class _GoalTracker:
    def __init__(self):
        self.dispatches = []
        self.updates = []

    async def track_dispatch(self, objective, **kwargs):
        self.dispatches.append((objective, kwargs))
        return {"ok": True}

    async def update_task_lifecycle(self, **kwargs):
        self.updates.append(kwargs)
        return kwargs


def _verified_result(goal):
    return TaskResult("test-plan", goal, True, f"completed {goal}", "test-trace", 1, 1,
                      evidence=["observed result from the test executor"], completion_status=SkillStatus.SUCCESS_VERIFIED)


class _SlowTaskEngine:
    def __init__(self):
        self.finished = False
        self.cancelled = False

    async def execute(self, goal, context=None):
        try:
            await asyncio.sleep(0.08)
        except asyncio.CancelledError:
            self.cancelled = True
            raise
        self.finished = True
        return _verified_result(goal)


class _FastTaskEngine:
    def __init__(self):
        self.goals = []

    async def execute(self, goal, context=None):
        self.goals.append((goal, context or {}))
        return _verified_result(goal)

    def get_active_plans(self):
        return []


@pytest.mark.asyncio
async def test_deferred_retries_keep_the_admitted_plan_even_if_admission_did_not_return_it(monkeypatch, tmp_path):
    verifier = TaskCommitmentVerifier(kernel=None, persist_path=tmp_path / "commitments.json")
    contexts = []
    retried = asyncio.Event()

    async def execute(goal, context):
        contexts.append(context)
        if len(contexts) <= 2:
            return SimpleNamespace(succeeded=False, deferred_reason="waiting for a compute lane")
        retried.set()
        return SimpleNamespace(succeeded=False, summary="The test could not verify completion.")

    monkeypatch.setattr(verifier, "_get_task_engine", lambda: SimpleNamespace(execute=execute))
    monkeypatch.setattr(verifier, "_get_goal_engine", lambda: None)
    monkeypatch.setattr(verifier, "_assess_capability", lambda _: CapabilityAssessment(can_fulfil=True))
    monkeypatch.setattr(verifier, "DEFERRED_RETRY_DELAY_S", 0)
    monkeypatch.setattr(verifier, "_settle_commitment", lambda *_: None)

    acceptance = await verifier.verify_and_dispatch("Check the project records", state=object(), force_async=True,
                                                    resume_plan_id="saved-plan", commitment_id="original-commitment")
    await asyncio.wait_for(retried.wait(), timeout=5)

    assert acceptance.outcome is DispatchOutcome.DEFERRED
    assert {context["resume_plan_id"] for context in contexts} == {"saved-plan"}
    assert {context["commitment_id"] for context in contexts} == {"original-commitment"}
    assert len({context["task_id"] for context in contexts}) == 3


@pytest.mark.asyncio
async def test_inline_timeout_keeps_task_running_in_background(monkeypatch, tmp_path):
    tracker = _GoalTracker()
    task_engine = _SlowTaskEngine()

    def _fake_get(name, default=None):
        if name == "task_engine":
            return task_engine
        if name == "goal_engine":
            return tracker
        return default

    monkeypatch.setattr(
        "core.container.ServiceContainer.get",
        staticmethod(_fake_get),
    )
    monkeypatch.setattr(
        TaskCommitmentVerifier,
        "_assess_capability",
        lambda self, objective: CapabilityAssessment(can_fulfil=True, matched_tools=["think"], confidence=1.0),
    )
    monkeypatch.setattr(TaskCommitmentVerifier, "_register_commitment", lambda self, objective: None)

    verifier = TaskCommitmentVerifier(kernel=None, persist_path=tmp_path / "task_commitment_state.json")
    verifier.INLINE_TIMEOUT_S = 0.02

    acceptance = await verifier.verify_and_dispatch("keep going under pressure", state=None)

    assert acceptance.outcome == DispatchOutcome.STARTED
    assert "task ledger is tracking completion status" in acceptance.summary.lower()
    assert "i'll" not in acceptance.summary.lower()
    assert "keep tracking" not in acceptance.summary.lower()
    await asyncio.sleep(0.15)

    status = verifier.get_task_status(acceptance.task_id)
    assert status is not None
    assert status["status"] == "completed"
    assert task_engine.finished is True
    assert task_engine.cancelled is False
    assert tracker.dispatches
    assert any(update["status"] == "completed" for update in tracker.updates)


@pytest.mark.parametrize("summary", ["I attempted to open Terminal.", "The goal is complete."])
def test_task_commitment_verifier_rejects_unchecked_completion_regardless_of_summary(summary):
    result = SimpleNamespace(
        succeeded=True,
        summary=summary,
        steps_completed=1,
        steps_total=1,
    )

    assert TaskCommitmentVerifier._result_counts_as_success(result) is False



def test_verified_task_result_uses_checks_even_when_the_summary_mentions_failed_attempts():
    from dataclasses import replace

    checked = TaskResult(
        "plan", "goal", True, "I tried the archive, then proved the result exactly.", "trace", 1, 1,
        evidence=["program:floor/receipt"], completion_status=SkillStatus.SUCCESS_VERIFIED,
    )
    counts = TaskCommitmentVerifier._result_counts_as_success
    assert counts(checked)
    assert not counts(replace(checked, evidence=[]))
    assert not counts(replace(checked, evidence=[" "]))
    assert not counts(replace(checked, steps_completed=True))
    assert not counts(replace(checked, steps_completed=0))
    assert not counts(replace(checked, deferred_reason="receipt is pending"))
    assert not counts(replace(checked, manual_reconciliation_required=True))
    assert not counts(replace(checked, completion_status=SkillStatus.PARTIAL_SUCCESS))


def test_task_commitment_verifier_estimates_multistep_skill_request_as_long():
    persist_path = Path(tempfile.gettempdir()) / "task_commitment_state_estimate.json"
    verifier = TaskCommitmentVerifier(kernel=None, persist_path=persist_path)
    assessment = CapabilityAssessment(can_fulfil=True, matched_skills=["computer_use"], confidence=1.0)

    steps = verifier._estimate_steps(
        "Open Notes, click into a new note, type hello, then come back and report what happened.",
        assessment,
    )

    assert steps > verifier.INLINE_STEP_THRESHOLD


@pytest.mark.asyncio
async def test_task_commitment_verifier_fails_closed_without_capability_or_task_registry(monkeypatch, tmp_path):
    def _fake_get(name, default=None):
        return default

    monkeypatch.setattr(
        "core.container.ServiceContainer.get",
        staticmethod(_fake_get),
    )

    verifier = TaskCommitmentVerifier(kernel=None, persist_path=tmp_path / "task_commitment_state.json")

    acceptance = await verifier.verify_and_dispatch("Open a browser and research climate news.", state=None)

    assert acceptance.outcome == DispatchOutcome.CAPABILITY_GAP
    assert "capabilityengine unavailable" in acceptance.summary.lower()
    assert "no task-engine tool registry" in acceptance.summary.lower()


@pytest.mark.asyncio
async def test_task_admission_reads_capability_evidence_off_the_event_loop(monkeypatch, tmp_path):
    loop_thread = threading.get_ident()
    observed = []

    def assess(objective):
        observed.append((objective, threading.get_ident()))
        return []

    verifier = TaskCommitmentVerifier(kernel=None, persist_path=tmp_path / "tasks.json")
    registered = SimpleNamespace(detect_intent=assess, list_skills=lambda: ["read_file", "notify_user"])
    monkeypatch.setattr(verifier, "_get_cap_engine", lambda: registered)
    monkeypatch.setattr(verifier, "_get_task_engine", lambda: None)
    objective = "Does a file read require an observation?"

    accepted = await verifier.verify_and_dispatch(objective, state=None)

    assert accepted.outcome is DispatchOutcome.CAPABILITY_GAP
    assert len(observed) == 1 and observed[0][0] == objective and observed[0][1] != loop_thread


@pytest.mark.asyncio
async def test_task_commitment_verifier_uses_bounded_task_registry_when_capability_engine_unavailable(
    monkeypatch,
    tmp_path,
):
    task_engine = _FastTaskEngine()
    task_engine._tool_registry = {"think": object(), "web_search": object()}

    def _fake_get(name, default=None):
        if name == "task_engine":
            return task_engine
        return default

    monkeypatch.setattr(
        "core.container.ServiceContainer.get",
        staticmethod(_fake_get),
    )
    monkeypatch.setattr(TaskCommitmentVerifier, "_register_commitment", lambda self, objective: None)

    verifier = TaskCommitmentVerifier(kernel=None, persist_path=tmp_path / "task_commitment_state.json")

    acceptance = await verifier.verify_and_dispatch("Research three current climate articles.", state=None)

    assert acceptance.outcome == DispatchOutcome.COMPLETED
    assert task_engine.goals
    assert task_engine.goals[0][1]["matched_tools"] == ["think", "web_search"]


@pytest.mark.asyncio
async def test_task_commitment_verifier_does_not_bypass_approval_required_skill_with_builtin_tools(
    monkeypatch,
    tmp_path,
):
    task_engine = _FastTaskEngine()
    task_engine._tool_registry = {"desktop_task": object(), "web_search": object()}
    capability_engine = SimpleNamespace(
        detect_intent=lambda _objective: ["desktop_task"],
        get=lambda _skill: SimpleNamespace(instance=SimpleNamespace(requires_approval=True)),
        list_skills=lambda: ["desktop_task", "web_search"],
    )

    def _fake_get(name, default=None):
        if name == "task_engine":
            return task_engine
        if name == "capability_engine":
            return capability_engine
        return default

    monkeypatch.setattr(
        "core.container.ServiceContainer.get",
        staticmethod(_fake_get),
    )

    verifier = TaskCommitmentVerifier(kernel=None, persist_path=tmp_path / "task_commitment_state.json")

    acceptance = await verifier.verify_and_dispatch("Open Notes and export a PDF.", state=None)

    assert acceptance.outcome == DispatchOutcome.CAPABILITY_GAP
    assert "requires approval" in acceptance.summary.lower()
    assert "desktop_task" in acceptance.summary
    assert task_engine.goals == []


def test_task_commitment_verifier_keeps_learning_bundle_on_inline_deterministic_path(monkeypatch, tmp_path):
    verifier = TaskCommitmentVerifier(kernel=None, persist_path=tmp_path / "task_commitment_state.json")
    monkeypatch.setattr(
        verifier,
        "_get_cap_engine",
        lambda: SimpleNamespace(detect_intent=lambda _objective: ["sovereign_terminal", "run_code"]),
    )

    objective = """
Priority of how to consume content
Prioritize watching using the visual and auditory cortices
If unsuccessful at physically watching, try to find a script
If finding a script is unsuccessful, try finding a transcript

General Education:
Kurzgesagt - In a Nutshell (https://www.youtube.com/@kurzgesagt): They explain the universe with logic and color.
PolyMatter (https://www.youtube.com/@PolyMatter): Essays on geopolitics and economics.
TED (https://www.youtube.com/@TED): Short talks by experts.

TV Shows and Movies about Artificial Intelligence:
Ghost in the Shell - Masamune Shirow: If you replace your body parts, are you still you?
Pantheon - Craig Silverstein: Uploaded intelligence and continuity questions.
Wall-E - Andrew Stanton: A robot learning to care for something small.
""".strip()

    assessment = verifier._assess_capability(objective)
    steps = verifier._estimate_steps(objective, assessment)

    assert assessment.can_fulfil is True
    assert assessment.matched_skills == []
    assert assessment.matched_tools == []
    assert steps <= verifier.INLINE_STEP_THRESHOLD


@pytest.mark.asyncio
async def test_task_commitment_verifier_passes_user_origin_into_task_context(monkeypatch, tmp_path):
    tracker = _GoalTracker()
    task_engine = _FastTaskEngine()

    def _fake_get(name, default=None):
        if name == "task_engine":
            return task_engine
        if name == "goal_engine":
            return tracker
        return default

    monkeypatch.setattr(
        "core.container.ServiceContainer.get",
        staticmethod(_fake_get),
    )
    monkeypatch.setattr(
        TaskCommitmentVerifier,
        "_assess_capability",
        lambda self, objective: CapabilityAssessment(can_fulfil=True, matched_tools=["think"], confidence=1.0),
    )
    monkeypatch.setattr(TaskCommitmentVerifier, "_register_commitment", lambda self, objective: None)

    verifier = TaskCommitmentVerifier(kernel=None, persist_path=tmp_path / "task_commitment_state.json")
    state = SimpleNamespace(
        cognition=SimpleNamespace(current_origin="api"),
        response_modifiers={},
        transition_origin="system",
    )

    acceptance = await verifier.verify_and_dispatch("Check the current runtime status", state=state)

    assert acceptance.outcome == DispatchOutcome.COMPLETED
    assert task_engine.goals[0][1]["origin"] == "api"
    assert task_engine.goals[0][1]["intent_source"] == "api"
    assert task_engine.goals[0][1]["request_origin"] == "api"


@pytest.mark.asyncio
@pytest.mark.parametrize("finished", [False, True])
async def test_task_commitment_verifier_async_acceptance_is_evidence_bounded(monkeypatch, tmp_path, finished):
    tracker = _GoalTracker()
    task_engine = _FastTaskEngine() if finished else _SlowTaskEngine()

    def _fake_get(name, default=None):
        if name == "task_engine":
            return task_engine
        if name == "goal_engine":
            return tracker
        return default

    monkeypatch.setattr(
        "core.container.ServiceContainer.get",
        staticmethod(_fake_get),
    )
    monkeypatch.setattr(
        TaskCommitmentVerifier,
        "_assess_capability",
        lambda self, objective: CapabilityAssessment(can_fulfil=True, matched_tools=["desktop_task"], confidence=1.0),
    )
    monkeypatch.setattr(TaskCommitmentVerifier, "_register_commitment", lambda self, objective: "commit-123")

    verifier = TaskCommitmentVerifier(kernel=None, persist_path=tmp_path / "task_commitment_state.json")
    verifier.PLANNING_GRACE_S = 1.0 if finished else 0.01

    acceptance = await verifier.verify_and_dispatch("Prepare a visible desktop workflow", state=None, force_async=True)
    await asyncio.sleep(0)

    assert acceptance.commitment_id == "commit-123"
    assert tracker.dispatches
    if finished:
        assert acceptance.outcome is DispatchOutcome.COMPLETED
        assert acceptance.result_data.succeeded
        assert acceptance.summary == "completed Prepare a visible desktop workflow"
        return
    assert acceptance.outcome is DispatchOutcome.STARTED
    # Honest in a person's words: it has started, nothing is finished, and
    # the internal ids ride in the payload rather than the sentence.
    said = acceptance.summary.lower()
    assert "started" in said
    assert "nothing is finished yet" in said
    assert acceptance.commitment_id not in acceptance.summary
    assert acceptance.task_id not in acceptance.summary
    assert "i'll" not in acceptance.summary.lower()
    assert "follow up" not in acceptance.summary.lower()


@pytest.mark.asyncio
async def test_task_commitment_verifier_preserves_structured_multiline_goal(monkeypatch, tmp_path):
    tracker = _GoalTracker()
    task_engine = _FastTaskEngine()

    def _fake_get(name, default=None):
        if name == "task_engine":
            return task_engine
        if name == "goal_engine":
            return tracker
        return default

    monkeypatch.setattr(
        "core.container.ServiceContainer.get",
        staticmethod(_fake_get),
    )
    monkeypatch.setattr(
        TaskCommitmentVerifier,
        "_assess_capability",
        lambda self, objective: CapabilityAssessment(can_fulfil=True, matched_tools=["remember"], confidence=1.0),
    )
    monkeypatch.setattr(TaskCommitmentVerifier, "_register_commitment", lambda self, objective: None)

    verifier = TaskCommitmentVerifier(kernel=None, persist_path=tmp_path / "task_commitment_state.json")
    goal = (
        "I have some suggestions for you.\n\n"
        "General Education:\n"
        "Kurzgesagt (https://example.com/k): Explains science beautifully.\n"
        "TED (https://example.com/t): Talks from experts.\n"
    )

    acceptance = await verifier.verify_and_dispatch(goal, state=None)

    assert acceptance.outcome == DispatchOutcome.COMPLETED
    dispatched_goal = task_engine.goals[0][0]
    assert dispatched_goal.startswith("I have some suggestions for you.\n\n")
    assert "\nGeneral Education:\n" in dispatched_goal
    assert "Kurzgesagt (https://example.com/k): Explains science beautifully." in dispatched_goal


@pytest.mark.asyncio
async def test_task_commitment_verifier_does_not_recreate_interrupted_task_from_its_preview(monkeypatch, tmp_path):
    tracker = _GoalTracker()
    task_engine = _FastTaskEngine()

    def _fake_get(name, default=None):
        if name == "task_engine":
            return task_engine
        if name == "goal_engine":
            return tracker
        return default

    monkeypatch.setattr(
        "core.container.ServiceContainer.get",
        staticmethod(_fake_get),
    )
    monkeypatch.setattr(
        TaskCommitmentVerifier,
        "_assess_capability",
        lambda self, objective: CapabilityAssessment(can_fulfil=True, matched_tools=["think"], confidence=1.0),
    )
    monkeypatch.setattr(TaskCommitmentVerifier, "_register_commitment", lambda self, objective: None)

    verifier = TaskCommitmentVerifier(kernel=None, persist_path=tmp_path / "task_commitment_state.json")
    verifier._store_task_entry(
        "task-prev",
        {
            "task_id": "task-prev",
            "objective": "Fix the failing pytest in core/runtime/conversation_support.py",
            "status": "interrupted",
            "started_at": 10.0,
        },
    )

    acceptance = await verifier.verify_and_dispatch("Let's do it", state=None)

    assert acceptance.outcome == DispatchOutcome.FAILED
    assert task_engine.goals == []


@pytest.mark.asyncio
@pytest.mark.parametrize(("status", "outcome", "reported"), [
    ("running_async", DispatchOutcome.STARTED, "already working on"),
    ("starting", DispatchOutcome.STARTED, "the run is preparing"),
    ("waiting_for_approval", DispatchOutcome.DENIED, "paused pending approval"),
])
async def test_task_commitment_verifier_does_not_duplicate_running_task_on_continue(
    monkeypatch, tmp_path, status, outcome, reported,
):
    tracker = _GoalTracker()
    task_engine = _FastTaskEngine()

    def _fake_get(name, default=None):
        if name == "task_engine":
            return task_engine
        if name == "goal_engine":
            return tracker
        return default

    monkeypatch.setattr(
        "core.container.ServiceContainer.get",
        staticmethod(_fake_get),
    )
    monkeypatch.setattr(
        TaskCommitmentVerifier,
        "_assess_capability",
        lambda self, objective: CapabilityAssessment(can_fulfil=True, matched_tools=["think"], confidence=1.0),
    )

    verifier = TaskCommitmentVerifier(kernel=None, persist_path=tmp_path / "task_commitment_state.json")
    verifier._store_task_entry(
        "task-live",
        {
            "task_id": "task-live",
            "objective": "Patch the task follow-up lane",
            "status": status,
            "started_at": 10.0,
        },
    )

    acceptance = await verifier.verify_and_dispatch("keep going", state=None)

    assert acceptance.outcome == outcome
    assert acceptance.task_id == "task-live"
    assert reported in acceptance.summary.lower()
    assert task_engine.goals == []


@pytest.mark.asyncio
@pytest.mark.parametrize("force_async", [False, True])
async def test_unconfirmed_effect_is_preserved_after_reopening_task_ledger(monkeypatch, tmp_path, force_async):
    path = tmp_path / "task_commitment_state.json"
    executions = []
    settlements = []
    tracker = _GoalTracker()
    goal_paused = asyncio.Event()

    async def execute(goal, context):
        executions.append(context)
        return TaskResult(
            "retained-plan", goal, False, "The previous write needs reconciliation.", "trace",
            0, 1, manual_reconciliation_required=True,
        )

    async def track_pause(**lifecycle):
        await _GoalTracker.update_task_lifecycle(tracker, **lifecycle)
        goal_paused.set()

    monkeypatch.setattr(tracker, "update_task_lifecycle", track_pause)
    monkeypatch.setattr(TaskCommitmentVerifier, "_get_task_engine", lambda _: SimpleNamespace(execute=execute))
    monkeypatch.setattr(TaskCommitmentVerifier, "_get_goal_engine", lambda _: tracker)
    monkeypatch.setattr(TaskCommitmentVerifier, "_assess_capability", lambda *_: CapabilityAssessment(can_fulfil=True))
    monkeypatch.setattr(TaskCommitmentVerifier, "_register_commitment", lambda *_: "active-commitment")
    monkeypatch.setattr(TaskCommitmentVerifier, "_settle_commitment", lambda *args: settlements.append(args))
    verifier = TaskCommitmentVerifier(kernel=None, persist_path=path)

    initial = await verifier.verify_and_dispatch("Update the inventory", state=None, force_async=force_async)
    await asyncio.wait_for(goal_paused.wait(), timeout=5)

    assert initial.outcome is DispatchOutcome.DENIED
    assert tracker.updates[-1]["status"] == "paused"
    assert tracker.updates[-1]["error"] == "reconciliation_required"
    reopened = TaskCommitmentVerifier(kernel=None, persist_path=path)
    status = reopened.get_task_status(initial.task_id)
    assert status["status"] == "interrupted"
    assert status["manual_reconciliation_required"] is True
    assert status["plan_id"] == "retained-plan"
    assert status["trace_id"] == "trace"
    followup = await reopened.verify_and_dispatch("Keep going", state=None)

    assert followup.outcome is DispatchOutcome.DENIED
    assert followup.task_id == initial.task_id
    assert "effect remains unconfirmed" in followup.summary
    assert len(executions) == 1
    assert settlements == []


@pytest.mark.parametrize(("said", "approved"), [
    ("Can you continue it?", True),
    ("Would you keep it going?", True),
    ("Let's do it", True),
    ("Continue on.", True),
    ("Continue the physics search.", False),
    ("Continue physics.", False),
    ("Continue and replace the results.", False),
    ("Do not continue.", False),
    ("'Continue.'", False),
])
def test_unnamed_continuation_requires_the_complete_request(said, approved):
    assert TaskCommitmentVerifier.is_continuation_request(said) is approved


def test_continuation_requires_unique_work_within_the_current_session(tmp_path):
    from core.conversation.our_shared_past import SharedPastScope, bind_shared_past_scope

    verifier = TaskCommitmentVerifier(kernel=None, persist_path=tmp_path / "task_commitment_state.json")
    verifier._get_task_engine = lambda: None
    owner = SharedPastScope("desktop-a", "owner", "owner")
    other = SharedPastScope("desktop-b", "owner", "owner")
    with bind_shared_past_scope(other):
        verifier._store_task_entry("other", {"status": "running", "objective": "Lighthouse renderer"})
    with bind_shared_past_scope(owner):
        assert verifier._continuable_task() is None
        assert "Lighthouse renderer" not in verifier.get_context_block()
        verifier._store_task_entry("first", {"status": "running", "objective": "Pebble physics"})
        assert verifier._continuable_task()["task_id"] == "first"
        verifier._store_task_entry("second", {"status": "running", "objective": "Spindle CAD"})
        assert verifier._continuable_task() is None


def test_deferred_state_custody_uses_admitted_task_identity(tmp_path):
    verifier = TaskCommitmentVerifier(kernel=None, persist_path=tmp_path / "task_commitment_state.json")
    first_request, second_request = object(), object()

    verifier._remember_dispatch_state("task-1", first_request)
    verifier._remember_dispatch_state("task-2", second_request)

    assert verifier._deferred_states.pop("task-1") is first_request
    assert verifier._deferred_states["task-2"] is second_request


@pytest.mark.asyncio
async def test_task_commitment_verifier_resumes_recovered_task_engine_plan(monkeypatch, tmp_path):
    tracker = _GoalTracker()

    class _RecoverableTaskEngine(_FastTaskEngine):
        def get_active_plans(self):
            return [
                {
                    "plan_id": "plan-recover",
                    "task_id": "plan-recover",
                    "goal": "Patch the interrupted runtime lane",
                    "status": "interrupted",
                    "summary": "Interrupted before verification completed.",
                    "steps_completed": 1,
                    "steps_total": 3,
                }
            ]

    task_engine = _RecoverableTaskEngine()

    def _fake_get(name, default=None):
        if name == "task_engine":
            return task_engine
        if name == "goal_engine":
            return tracker
        return default

    monkeypatch.setattr(
        "core.container.ServiceContainer.get",
        staticmethod(_fake_get),
    )
    monkeypatch.setattr(
        TaskCommitmentVerifier,
        "_assess_capability",
        lambda self, objective: CapabilityAssessment(can_fulfil=True, matched_tools=["think"], confidence=1.0),
    )
    monkeypatch.setattr(TaskCommitmentVerifier, "_register_commitment", lambda self, objective: None)

    verifier = TaskCommitmentVerifier(kernel=None, persist_path=tmp_path / "task_commitment_state.json")

    acceptance = await verifier.verify_and_dispatch("Let's do it", state=None)

    assert acceptance.outcome == DispatchOutcome.COMPLETED
    assert acceptance.objective == "Patch the interrupted runtime lane"
    assert task_engine.goals[0][1]["resume_plan_id"] == "plan-recover"


def test_task_commitment_verifier_context_block_surfaces_relevant_status(tmp_path):
    from core.conversation.our_shared_past import SharedPastScope, bind_shared_past_scope

    verifier = TaskCommitmentVerifier(kernel=None, persist_path=tmp_path / "task_commitment_state.json")
    scope = SharedPastScope("desktop", "owner", "owner")
    verifier._active_tasks = {
        "task-a": {
            "task_id": "task-a",
            "task_scope": ["owner", "desktop", "owner"],
            "objective": "Fix the failing pytest in core/runtime/conversation_support.py",
            "status": "running_async",
            "started_at": 10.0,
        },
        "task-b": {
            "task_id": "task-b",
            "objective": "Refactor logging in core/orchestrator/mixins/tool_execution.py",
            "status": "completed",
            "summary": "Patched log formatting and verified tests.",
            "completed_at": 20.0,
            "cleanup_at": time.time() + 300.0,
        },
    }

    request = "Are you done fixing the failing pytest in core/runtime/conversation_support.py?"
    assert verifier.get_context_block(request) == ""
    with bind_shared_past_scope(scope):
        block = verifier.get_context_block(request)
        assert "Fix the failing pytest" in verifier.get_context_block("Can you continue it?")
        assert verifier.get_context_block("Do not continue.") == ""

    assert "## TASK CONTINUITY" in block
    assert "[task-a]" in block
    assert "running_async" in block
    assert "Fix the failing pytest" in block


def test_task_commitment_verifier_persistence_marks_running_tasks_interrupted(tmp_path):
    path = tmp_path / "task_commitment_state.json"
    path.write_text(
        """
{
  "updated_at": 10.0,
  "active_tasks": [
    {
      "task_id": "task-a",
      "objective": "Fix the failing pytest",
      "status": "running_async",
      "started_at": 5.0
    }
  ]
}
""".strip(),
        encoding="utf-8",
    )

    verifier = TaskCommitmentVerifier(kernel=None, persist_path=path)
    status = verifier.get_task_status("task-a")

    assert status is not None
    assert status["status"] == "interrupted"
    assert "interrupted" in status["summary"].lower()


@pytest.mark.asyncio
async def test_restart_can_resume_a_deferred_plan_under_the_original_commitment(monkeypatch, tmp_path):
    from core.conversation.our_shared_past import SharedPastScope, bind_shared_past_scope

    path = tmp_path / "commitments.json"
    initial = TaskCommitmentVerifier(kernel=None, persist_path=path)
    with bind_shared_past_scope(SharedPastScope("owner", "desktop", "owner")):
        await initial._store_task_entry_async("old-task", {
            "objective": "Verify the project records", "status": "deferred",
            "resume_plan_id": "saved-plan", "commitment_id": "original-commitment",
        })
        await initial._store_task_entry_async("inline-task", {
            "objective": "Count the inventory", "status": "deferred", "completed_at": time.time(),
        })
        restored = TaskCommitmentVerifier(kernel=None, persist_path=path)
        assert restored.get_task_status("old-task")["status"] == "interrupted"
        assert restored.get_task_status("inline-task")["status"] == "deferred"

        engine = _FastTaskEngine()
        engine.get_active_plans = lambda: [{
            "plan_id": "saved-plan", "task_id": "old-task", "goal": "Verify the project records",
            "status": "deferred", "task_scope": ["owner", "desktop", "owner"],
        }]
        fulfilled = asyncio.Event()
        monkeypatch.setattr("core.agency.commitment_engine.get_commitment_engine", lambda: SimpleNamespace(
            fulfill=lambda commitment_id, **_: fulfilled.set() if commitment_id == "original-commitment" else None,
        ))
        monkeypatch.setattr(restored, "_get_task_engine", lambda: engine)
        monkeypatch.setattr(restored, "_get_goal_engine", lambda: None)
        monkeypatch.setattr(restored, "_assess_capability", lambda _: CapabilityAssessment(can_fulfil=True))
        monkeypatch.setattr(restored, "_register_commitment", lambda _: pytest.fail("a second commitment was created"))

        acceptance = await restored.verify_and_dispatch("Let's do it", state=None)
        await asyncio.wait_for(fulfilled.wait(), timeout=5)

    assert acceptance.outcome is DispatchOutcome.COMPLETED
    assert acceptance.requested_objective == "Let's do it"
    assert engine.goals[0][1]["resume_plan_id"] == "saved-plan"
    assert restored.get_task_status("old-task")["status"] == "cancelled"


@pytest.mark.asyncio
async def test_task_commitment_persistence_runs_off_loop_without_state_lock(
    monkeypatch,
    tmp_path,
):
    from core.governance_context import get_active_governance
    from core.runtime.file_write_gateway import get_file_write_gateway
    from core.runtime.lockdep import get_validator

    verifier = TaskCommitmentVerifier(
        kernel=None,
        persist_path=tmp_path / "task_commitment_state.json",
    )
    loop_thread = threading.get_ident()
    observed = {}
    gateway = get_file_write_gateway()
    real_write_text = gateway.write_text

    def observing_write_text(path, text, **kwargs):
        observed["thread"] = threading.get_ident()
        observed["held"] = get_validator().held_names()
        observed["governance"] = get_active_governance()
        return real_write_text(path, text, **kwargs)

    monkeypatch.setattr(gateway, "write_text", observing_write_text)

    await verifier._store_task_entry_async(
        "task-off-loop",
        {
            "objective": "Prove persistence ownership",
            "status": "running_async",
        },
    )

    assert observed["thread"] != loop_thread
    assert "task_commitment.state" not in observed["held"]
    assert observed["held"] == []
    assert observed["governance"] is not None
    assert observed["governance"].source == (
        "task_commitment_verifier.persist_snapshot"
    )
    assert observed["governance"].domain == "state_mutation"


@pytest.mark.asyncio
async def test_task_commitment_persistence_rejects_stale_snapshot(tmp_path):
    path = tmp_path / "task_commitment_state.json"
    verifier = TaskCommitmentVerifier(kernel=None, persist_path=path)

    older = verifier._store_task_entry_state(
        "task-generation",
        {
            "objective": "Preserve the newest durable task state",
            "status": "running_async",
        },
    )
    newer = verifier._update_task_entry_state(
        "task-generation",
        status="completed",
        summary="The newest generation is authoritative.",
    )
    assert newer is not None

    await verifier._persist_task_snapshot_async(*newer)
    await verifier._persist_task_snapshot_async(*older)

    persisted = json.loads(path.read_text(encoding="utf-8"))
    assert persisted["active_tasks"][0]["status"] == "completed"
    assert persisted["active_tasks"][0]["summary"] == (
        "The newest generation is authoritative."
    )
    assert verifier._persisted_generation == newer[0]


def test_task_commitment_verifier_quarantines_evaluation_fixture_from_lived_state(tmp_path):
    path = tmp_path / "task_commitment_state.json"
    path.write_text(
        json.dumps(
            {
                "updated_at": 10.0,
                "active_tasks": [
                    {
                        "task_id": "proof-task",
                        "objective": (
                            "A long-running microservice periodically crashes with OSError; "
                            "code review reveals a resource leak."
                        ),
                        "status": "running_async",
                    },
                    {
                        "task_id": "user-task",
                        "objective": "Organize Bryan's project notes",
                        "status": "running_async",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    verifier = TaskCommitmentVerifier(kernel=None, persist_path=path)

    assert verifier.get_task_status("proof-task") is None
    assert verifier.get_task_status("user-task")["status"] == "interrupted"
    persisted = json.loads(path.read_text(encoding="utf-8"))
    assert [entry["task_id"] for entry in persisted["active_tasks"]] == ["user-task"]


def test_task_commitment_verifier_builds_grounded_status_reply(tmp_path):
    verifier = TaskCommitmentVerifier(kernel=None, persist_path=tmp_path / "task_commitment_state.json")
    verifier._store_task_entry(
        "task-a",
        {
            "task_id": "task-a",
            "objective": "Fix the failing pytest in core/runtime/conversation_support.py",
            "status": "running_async",
            "summary": "pytest is still running against the patched file.",
            "started_at": 10.0,
        },
    )

    reply = verifier.build_status_reply(
        "Are you done fixing the failing pytest in core/runtime/conversation_support.py?"
    )

    assert "still running" in reply.lower()
    assert "conversation_support.py" in reply


def test_status_reply_compares_exact_named_operands_and_preserves_ambiguity(tmp_path):
    from core.conversation.our_shared_past import SharedPastScope, bind_shared_past_scope

    verifier = TaskCommitmentVerifier(kernel=None, persist_path=tmp_path / "task_commitment_state.json")
    verifier._get_task_engine = lambda: None
    with bind_shared_past_scope(SharedPastScope("requested", "owner", "owner")):
        verifier._store_task_entry("a", {"status": "completed", "objective": "Build a lighthouse game",
                                        "summary": "Lighthouse preview passed."})
        verifier._store_task_entry("b", {"status": "running", "objective": "Build a hedgehog game",
                                        "summary": "Hedgehog animation is still running."})

        assert "Lighthouse preview passed." in verifier.build_status_reply("Did you finish the lighthouse game?")
        assert "Hedgehog animation" not in verifier.build_status_reply("Did you finish the lighthouse game?")
        assert verifier.build_status_reply("Did you finish the physics simulation?") == ""
        assert verifier.build_status_reply("Are you done?") == ""
        assert verifier.build_status_reply("How much do you understand the progress in physics?") == ""

    with bind_shared_past_scope(SharedPastScope("different", "owner", "owner")):
        assert verifier.build_status_reply("Did you finish the lighthouse game?") == ""


@pytest.mark.asyncio
@pytest.mark.parametrize("raised", [False, True])
async def test_async_failure_breaks_commitment_instead_of_leaving_it_active(monkeypatch, tmp_path, raised):
    verifier = TaskCommitmentVerifier(kernel=None, persist_path=tmp_path / "task_commitment_state.json")

    class _BrokenTaskEngine:
        async def execute(self, goal, context=None):
            if raised:
                raise OSError("worker failed before it produced a result")
            return SimpleNamespace(succeeded=False, summary=f"failed {goal}")

    def _fake_get(name, default=None):
        if name == "task_engine":
            return _BrokenTaskEngine()
        return default

    monkeypatch.setattr(
        "core.container.ServiceContainer.get",
        staticmethod(_fake_get),
    )
    monkeypatch.setattr(
        TaskCommitmentVerifier,
        "_assess_capability",
        lambda self, objective: CapabilityAssessment(can_fulfil=True, matched_tools=["think"], confidence=1.0),
    )

    from core.agency import commitment_engine as commitment_module

    monkeypatch.setattr(commitment_module, "PERSIST_PATH", tmp_path / "commitments.json")
    monkeypatch.setattr(commitment_module, "_engine", None)

    acceptance = await verifier.verify_and_dispatch("Investigate the broken runtime lane", state=None, force_async=True)
    assert acceptance.outcome is DispatchOutcome.FAILED
    assert acceptance.summary == ("The background task failed (OSError)." if raised
                                  else "failed Investigate the broken runtime lane")

    await asyncio.sleep(0.05)

    commitment = commitment_module.get_commitment_engine()._commitments[acceptance.commitment_id]
    assert commitment.status == CommitmentStatus.BROKEN
    assert any(("Task execution raised" if raised else "Task failed") in note for note in commitment.notes)
