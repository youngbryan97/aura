from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from core.data.project_store import ProjectStore
from core.planning.strategic_planner import StrategicPlanner


@pytest.mark.asyncio
async def test_explicit_plan_preserves_dependencies_and_survives_reopen(tmp_path):
    db_path = tmp_path / "projects.db"
    store = ProjectStore(db_path)
    brain = SimpleNamespace(think=AsyncMock(side_effect=AssertionError("the model has no plan authority")))
    planner = StrategicPlanner(brain, store)
    assert await planner.analyze_and_plan("Build a Mars rover") is None
    assert not store.get_active_projects()

    project = await planner.analyze_and_plan("Measure 'birch panel'. Then survey 'kiln'. Measure 'cedar panel'.")
    assert project is not None
    first = planner.get_next_task(project.id)
    assert first.description == "Measure 'birch panel'."
    planner.mark_task_failed(first.id, "The gauge was unavailable.")
    stored = StrategicPlanner(brain, ProjectStore(db_path))
    assert stored.get_next_task(project.id).description == "Measure 'cedar panel'."
    report = await stored.get_project_status_report(project.id)
    assert "Measure 'birch panel'. (failed)" in report
    assert "survey 'kiln'. (pending)" in report
    brain.think.assert_not_awaited()


@pytest.mark.asyncio
async def test_replanning_preserves_completed_work_and_requires_explicit_steps(tmp_path):
    store = ProjectStore(tmp_path / "projects.db")
    brain = SimpleNamespace(think=AsyncMock(side_effect=AssertionError("no delegated replanning")))
    planner = StrategicPlanner(brain, store)
    project = store.create_project("Instrument review", "Compare readings")
    old = store.add_task(project.id, "Old proposal", priority=100, metadata={"strategic_intent": True})
    reviewed = store.add_task(project.id, "Measure 'birch panel'.")
    planner.mark_task_complete(reviewed.id, "The panel measured 400 mm.")
    assert planner.get_next_task(project.id) is None
    assert store.get_next_strategic_task() is None
    assert not await planner.replan_project(project.id, "The next source was unavailable.")
    assert store.get_tasks_for_project(project.id)[0] == old

    assert await planner.replan_project(
        project.id, "Use the alternate evidence", revised_directives="Survey 'kiln'. Then measure 'cedar panel'.",
    )
    next_task = planner.get_next_task(project.id)
    assert next_task.description == "Survey 'kiln'."
    assert store.get_next_strategic_task() == next_task
    planner.mark_task_complete(next_task.id, "The kiln survey arrived.")
    assert planner.get_next_task(project.id).description == "measure 'cedar panel'."
    assert {task.id: task.status for task in store.get_tasks_for_project(project.id)}[reviewed.id] == "completed"
    brain.think.assert_not_awaited()
