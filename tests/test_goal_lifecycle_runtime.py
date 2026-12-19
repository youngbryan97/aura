from types import SimpleNamespace

import pytest

from core.container import ServiceContainer
from core.goals.goal_engine import GoalEngine
from core.runtime.errors import get_degradation_tracker
from core.state.aura_state import AuraState


def test_deferred_attempts_survive_reopen_without_counting_as_open_work(tmp_path, monkeypatch):
    from core.agency.intention_loop import IntentionLoop, IntentionStatus
    from core.self.capability_ledger import _probe_deferred_action

    directory = tmp_path / "memory"
    directory.mkdir()
    path = str(directory / "intention_loop.db")
    monkeypatch.setattr("core.config.config", SimpleNamespace(paths=SimpleNamespace(data_dir=tmp_path)))
    loop = IntentionLoop(db_path=path)
    try:
        deferred = loop.intend("Review the compliance report", "maintenance", "Review checked")
        loop.revise(deferred, success=False, status=IntentionStatus.DEFERRED)
        ongoing = loop.intend("Check the part inventory", "maintenance")
    finally:
        loop.close()

    reopened = IntentionLoop(db_path=path)
    try:
        assert reopened.get_intention(deferred).status == IntentionStatus.DEFERRED
        monkeypatch.setattr(ServiceContainer, "get", lambda name, default=None: reopened if name == "intention_loop" else default)
        engine = GoalEngine(db_path=str(tmp_path / "goals.db"))
        active = engine.get_active_goals(limit=10, include_external=True, fresh=True)
        assert {item["intention_id"] for item in active} == {ongoing}
        assert _probe_deferred_action().evidence == {"intentions": 2, "open_intentions": 1}
    finally:
        reopened.close()


@pytest.mark.asyncio
async def test_goal_engine_persists_short_and_long_horizon_lifecycle(tmp_path):
    engine = GoalEngine(db_path=str(tmp_path / "goal_lifecycle.db"))

    await engine.add_goal(
        "Ship the strategic planner cleanup",
        horizon="long_term",
        priority=0.88,
        status="queued",
        success_criteria="Planner runtime is stable and durable.",
    )

    running_step = SimpleNamespace(tool="web_search")
    plan = SimpleNamespace(
        plan_id="plan-1",
        goal="Verify the live runtime pressure path",
        steps=[running_step, SimpleNamespace(tool="clock")],
        succeeded_steps=[running_step],
        trace_id="trace-1",
        status="running",
        final_result="",
        requires_approval=False,
        context={
            "task_id": "task-1",
            "source": "task_engine",
            "priority": 0.97,
            "horizon": "short_term",
            "quick_win": True,
        },
    )

    engine.sync_task_plan(plan)

    active = engine.get_active_goals(limit=10, include_external=False)
    assert any(item["task_id"] == "task-1" for item in active)
    assert any(item["horizon"] == "long_term" for item in active)

    updated = await engine.update_task_lifecycle(
        task_id="task-1",
        status="completed",
        summary="Verified under runtime pressure.",
    )

    assert updated is not None
    assert updated["status"] == "completed"
    assert updated["progress"] == 1.0

    completed = engine.get_completed_goals(limit=10, include_external=False)
    assert any(item["task_id"] == "task-1" for item in completed)
    assert any("runtime pressure" in item["summary"].lower() for item in completed)

    settled = await engine.update_goal_status(
        updated["id"],
        status="completed",
        summary="Verified under runtime pressure and settled.",
    )
    assert settled is not None
    assert settled["completed_at"] is not None

    snapshot = engine.build_snapshot(limit=20, include_external=False)
    assert snapshot["summary"]["short_term_count"] >= 0
    assert snapshot["summary"]["long_term_count"] >= 1
    assert snapshot["summary"]["completed_count"] >= 1

    active_async = await engine.get_active_goals_async(limit=10, include_external=False)
    assert any(item["horizon"] == "long_term" for item in active_async)


@pytest.mark.asyncio
async def test_failed_goal_replan_persists_its_authorizing_receipt(tmp_path, monkeypatch):
    engine = GoalEngine(db_path=str(tmp_path / "goal_lifecycle.db"))
    parent = await engine.add_goal(
        "Inspect the runtime dependency graph",
        status="in_progress",
        priority=0.8,
    )
    decisions = []

    class Will:
        def decide(self, **kwargs):
            decisions.append(kwargs)
            return SimpleNamespace(
                receipt_id="goal-replan-will-receipt",
                reason="approved",
                is_approved=lambda: True,
            )

    monkeypatch.setattr("core.will.get_will", lambda: Will())

    failed = await engine.update_goal_status(
        parent["id"],
        status="failed",
        error="dependency probe timed out",
    )

    assert failed is not None and failed["status"] == "failed"
    assert len(decisions) == 1
    assert decisions[0]["source"] == "goal_engine"
    assert decisions[0]["context"]["parent_goal_id"] == parent["id"]
    stack = engine.get_subgoal_stack()
    assert len(stack) == 1
    assert stack[0]["parent_goal_id"] == parent["id"]
    assert stack[0]["metadata"]["will_receipt_id"] == "goal-replan-will-receipt"
    assert "goal-replan-will-receipt" in stack[0]["evidence"]


@pytest.mark.asyncio
async def test_goal_engine_context_block_surfaces_long_horizon_and_recovery_pressure(tmp_path):
    engine = GoalEngine(db_path=str(tmp_path / "goal_lifecycle.db"))

    await engine.add_goal(
        "Finish the long-horizon runtime stabilization project",
        objective="Finish the long-horizon runtime stabilization project",
        horizon="long_term",
        priority=0.9,
        status="in_progress",
    )

    interrupted_step = SimpleNamespace(tool="sovereign_terminal")
    interrupted_plan = SimpleNamespace(
        plan_id="plan-recovery",
        goal="Repair the interrupted runtime verification loop",
        steps=[interrupted_step, SimpleNamespace(tool="read_file")],
        succeeded_steps=[],
        trace_id="trace-recovery",
        status="interrupted",
        final_result="",
        requires_approval=False,
        context={
            "task_id": "task-recovery",
            "source": "task_engine",
            "priority": 0.96,
            "horizon": "short_term",
            "quick_win": False,
            "error": "Interrupted during verification.",
        },
    )

    engine.sync_task_plan(interrupted_plan)
    block = engine.get_context_block("Keep going on the interrupted runtime project")

    assert "## GOAL EXECUTION STATE" in block
    assert "Immediate execution:" in block
    assert "Long-horizon anchors:" in block
    assert "Recovery pressure:" in block


@pytest.mark.asyncio
async def test_goal_engine_reuses_existing_active_record_for_same_objective_and_source(tmp_path):
    engine = GoalEngine(db_path=str(tmp_path / "goal_lifecycle.db"))

    first = await engine.add_goal(
        "Protect identity, memory integrity, and process continuity.",
        objective="Protect identity, memory integrity, and process continuity.",
        horizon="long_term",
        priority=0.98,
        source="executive_authority",
        status="in_progress",
    )
    second = await engine.add_goal(
        "Protect identity, memory integrity, and process continuity.",
        objective="Protect identity, memory integrity, and process continuity.",
        horizon="long_term",
        priority=0.98,
        source="executive_authority",
        status="in_progress",
    )

    assert first["id"] == second["id"]

    snapshot = engine.build_snapshot(limit=20, include_external=False)
    matching = [
        item
        for item in snapshot["items"]
        if item["objective"] == "Protect identity, memory integrity, and process continuity."
    ]
    assert len(matching) == 1
    assert matching[0]["status"] == "in_progress"


@pytest.mark.asyncio
async def test_same_named_project_steps_keep_their_own_progress_through_restart(tmp_path):
    db = str(tmp_path / "goal_lifecycle.db")
    engine = GoalEngine(db_path=db)
    source = "task_engine"
    parents = [
        await engine.add_goal(f"Maintain {project}", source=source, project_id="studio")
        for project in ("the schedule", "the inventory")
    ]
    children = [
        await engine.add_goal(
            "Check updated records", source=source, project_id="studio", parent_goal_id=parent["id"],
            commitment_id="maintenance", intention_id="keep current", evidence=[f"original-{index}"],
        )
        for index, parent in enumerate(parents)
    ]

    assert len({record["id"] for record in [*parents, *children]}) == 4
    active = engine.get_active_goals(limit=10, include_external=False, fresh=True)
    assert {record["id"] for record in children} <= {record["id"] for record in active}

    step = SimpleNamespace(tool="observe_records")
    plan = SimpleNamespace(
        plan_id="check-schedule", goal="Check updated records", steps=[step], succeeded_steps=[step],
        status="succeeded", context={"goal_id": children[0]["id"], "project_id": "studio"},
    )
    engine.sync_task_plan(plan)
    reopened = GoalEngine(db_path=db)
    settled, queued = (reopened.get_goal(child["id"]) for child in children)
    assert settled["status"] == "completed" and settled["steps_done"] == 1
    assert settled["parent_goal_id"] == parents[0]["id"]
    assert settled["evidence"] == ["original-0"]
    assert queued["status"] == "queued" and queued["steps_done"] == 0
    assert queued["parent_goal_id"] == parents[1]["id"]
    assert queued["evidence"] == ["original-1"]


def test_one_plan_cannot_inherit_progress_from_another_plan_with_the_same_title(tmp_path):
    engine = GoalEngine(db_path=str(tmp_path / "goal_lifecycle.db"))
    step = SimpleNamespace(tool="observe_records")
    other = SimpleNamespace(tool="publish_local_report")
    first = engine.sync_task_plan(SimpleNamespace(
        plan_id="a", goal="Investigate the change", steps=[step, other], succeeded_steps=[step],
        status="running", context={"project_id": "weekly"},
    ))
    second_plan = SimpleNamespace(
        plan_id="b", goal="Investigate the change", steps=[step, other], succeeded_steps=[],
        status="running", context={"project_id": "weekly"},
    )
    second = engine.sync_task_plan(second_plan)
    assert second["id"] != first["id"]
    assert second["steps_done"] == 0
    assert len(engine.get_active_goals(limit=10, include_external=False, fresh=True)) == 2

    second_plan.status = "succeeded"
    held = engine.sync_task_plan(second_plan)
    assert held["id"] == second["id"]
    assert held["status"] == "blocked" and held["completed_at"] is None
    assert engine.get_goal(first["id"])["progress"] == 0.5


@pytest.mark.asyncio
async def test_goal_engine_reconciles_stale_task_engine_plan_records(tmp_path, monkeypatch):
    engine = GoalEngine(db_path=str(tmp_path / "goal_lifecycle.db"))

    running_step = SimpleNamespace(tool="think")
    plan = SimpleNamespace(
        plan_id="plan-stale",
        goal="Protect identity, memory integrity, and process continuity.",
        steps=[running_step],
        succeeded_steps=[],
        trace_id="trace-stale",
        status="running",
        final_result="",
        requires_approval=False,
        context={
            "source": "task_engine",
            "priority": 0.75,
            "horizon": "short_term",
            "quick_win": True,
        },
    )
    engine.sync_task_plan(plan)

    stale_at = engine._now() - 120.0
    assert engine._conn is not None
    engine._conn.execute(
        "UPDATE goals SET created_at = ?, updated_at = ? WHERE plan_id = ?",
        (stale_at, stale_at, "plan-stale"),
    )
    engine._conn.commit()

    monkeypatch.setattr(
        "core.goals.goal_engine.ServiceContainer.get",
        staticmethod(
            lambda name, default=None: (
                SimpleNamespace(get_active_plans=lambda: []) if name == "task_engine" else default
            )
        ),
    )

    snapshot = engine.build_snapshot(limit=20, include_external=False)
    matching = [
        item
        for item in snapshot["items"]
        if item["objective"] == "Protect identity, memory integrity, and process continuity."
    ]

    assert matching
    assert matching[0]["status"] == "blocked"
    assert "interrupted" in str(matching[0]["summary"]).lower()


@pytest.mark.parametrize("plan_status", ["running", "succeeded"])
def test_stale_plan_reconciliation_preserves_a_newer_plan_update(tmp_path, monkeypatch, plan_status):
    db_path = str(tmp_path / "goal_lifecycle.db")
    engine = GoalEngine(db_path=db_path)
    clock = 1000.0
    monkeypatch.setattr(engine, "_now", lambda: clock)
    steps = [SimpleNamespace(tool="observe_records"), SimpleNamespace(tool="verify_records")]
    plan = SimpleNamespace(
        plan_id="plan-recovered", goal="Check the retained measurements",
        steps=steps, succeeded_steps=[], status="running", context={"source": "task_engine"},
    )
    initial = engine.sync_task_plan(plan)
    clock += 120.0
    monkeypatch.setattr(engine, "_active_task_engine_plan_ids", set)
    fetch = engine._fetch_records
    fetched = False
    done = 2 if plan_status == "succeeded" else 1

    def fetch_before_plan_update(*args, **kwargs):
        nonlocal fetched, clock
        records = fetch(*args, **kwargs)
        if not fetched:
            fetched = True
            clock += 1.0
            plan.status, plan.succeeded_steps = plan_status, steps[:done]
            plan.final_result = "Recorded the newly checked measurements."
            engine.sync_task_plan(plan)
        return records

    monkeypatch.setattr(engine, "_fetch_records", fetch_before_plan_update)
    engine.build_snapshot(limit=20, include_external=False)
    assert fetched

    saved = GoalEngine(db_path=db_path).get_goal(initial["id"])
    assert saved is not None
    assert saved["status"] == ("completed" if plan_status == "succeeded" else "in_progress")
    assert saved["steps_done"] == done and saved["progress"] == done / len(steps)
    assert saved["summary"] == "Recorded the newly checked measurements."
    assert not saved["metadata"].get("reconciled_stale_plan")


@pytest.mark.asyncio
async def test_goal_engine_state_sync_prefers_actionable_goals(service_container, tmp_path):
    state = AuraState()
    ServiceContainer.register_instance("state_repo", SimpleNamespace(_current=state), required=False)

    engine = GoalEngine(db_path=str(tmp_path / "goal_lifecycle.db"))

    await engine.add_goal(
        "Protect identity, memory integrity, and process continuity.",
        objective="Protect identity, memory integrity, and process continuity.",
        horizon="long_term",
        priority=0.98,
        source="executive_authority",
        status="in_progress",
    )

    running_step = SimpleNamespace(tool="read_file")
    plan = SimpleNamespace(
        plan_id="plan-actionable",
        goal="Investigate hierarchical phi event loop lag",
        steps=[running_step],
        succeeded_steps=[],
        trace_id="trace-actionable",
        status="running",
        final_result="",
        requires_approval=False,
        context={
            "task_id": "task-actionable",
            "source": "task_engine",
            "priority": 0.91,
            "horizon": "short_term",
            "quick_win": True,
        },
    )

    engine.sync_task_plan(plan)

    assert state.cognition.current_objective == "Investigate hierarchical phi event loop lag"
    assert state.cognition.active_goals
    assert all(
        goal.get("description") != "Protect identity, memory integrity, and process continuity."
        for goal in state.cognition.active_goals
        if isinstance(goal, dict)
    )


def test_goal_engine_sanitizes_corrupt_json_fields(tmp_path):
    get_degradation_tracker().reset()
    engine = GoalEngine(db_path=str(tmp_path / "goal_lifecycle.db"))

    record = engine._upsert_goal(
        name="Verify durable goal loading",
        objective="Verify durable goal loading",
        status="queued",
        required_tools=["search"],
        metadata={"owner": "runtime"},
    )
    assert engine._conn is not None
    engine._conn.execute(
        "UPDATE goals SET required_tools_json = ?, metadata_json = ? WHERE id = ?",
        ("not-json", "[]", record.id),
    )
    engine._conn.commit()

    loaded = engine.get_goal(record.id)

    assert loaded is not None
    assert loaded["required_tools"] == []
    assert loaded["metadata"] == {}
    assert get_degradation_tracker().count("goal_engine", "warning") >= 2


def test_goal_engine_reconciliation_failure_records_structured_degradation(tmp_path, monkeypatch):
    get_degradation_tracker().reset()
    engine = GoalEngine(db_path=str(tmp_path / "goal_lifecycle.db"))

    def fail_reconcile():
        detail = "reconcile failed"
        raise RuntimeError(detail)

    monkeypatch.setattr(engine, "_reconcile_stale_task_engine_records", fail_reconcile)

    engine._maybe_reconcile_runtime_records()

    assert engine._reconciling is False
    assert get_degradation_tracker().count("goal_engine", "degraded") >= 1
