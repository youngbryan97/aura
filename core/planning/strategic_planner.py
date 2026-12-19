"""Record ordered objectives and resume work whose prerequisites are complete."""

from __future__ import annotations

import asyncio
import logging
import sqlite3

from core.cognition.operation_requests import OperationClauses, operation_clauses
from core.data.project_store import Project, ProjectStore, StrategicTask
from core.runtime.errors import record_degradation
from core.runtime.service_registry import get_runtime_service

logger = logging.getLogger("Aura.StrategicPlanner")


def _read_plan(directives: str) -> OperationClauses | None:
    if not directives.strip() or len(directives) > 4096:
        return None
    clauses = operation_clauses(directives)
    return clauses if clauses and not clauses.denied and 2 <= len(clauses.parts) <= 8 else None


class StrategicPlanner:
    """Retain explicitly supplied steps and their execution dependencies."""

    def __init__(self, cognitive_engine, project_store: ProjectStore):
        self.store = project_store
        self.active_project_id: str | None = None

    async def analyze_and_plan(self, goal_text: str) -> Project | None:
        """Compile ordered directives into a project when its steps can be read."""
        try:
            if (plan := await asyncio.to_thread(_read_plan, goal_text)) is None:
                return None
            project = await asyncio.to_thread(self._persist_plan, goal_text, plan)
        except (OSError, RuntimeError, ValueError, sqlite3.Error) as exc:
            record_degradation("strategic_planner", exc)
            return None
        self.active_project_id = project.id
        self._report_plan(project, len(plan.parts))
        return project

    def _persist_plan(self, goal_text: str, plan: OperationClauses) -> Project:
        with self.store.transaction() as conn:
            project = self.store.create_project(name=plan.parts[0][:100], goal=goal_text, conn=conn)
            self._write_tasks(project.id, plan, conn)
        return project

    def _write_tasks(self, project_id: str, plan: OperationClauses, conn: sqlite3.Connection) -> None:
        task_ids: list[str] = []
        for index, directive in enumerate(plan.parts):
            prerequisite_ids = [task_ids[dependency] for dependency in plan.dependencies(index)]
            task = self.store.add_task(
                project_id, directive, priority=len(plan.parts) - index,
                metadata={"prerequisite_task_ids": prerequisite_ids}, conn=conn,
            )
            task_ids.append(task.id)

    @staticmethod
    def _report_plan(project: Project, count: int) -> None:
        try:
            feed = get_runtime_service("neural_feed", default=None)
            if feed is not None:
                feed.push(f"Saved {count} steps for '{project.name}'.", category="STRATEGY")
        except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
            record_degradation("strategic_planner", exc, action="kept the saved plan when its notification failed")

    def get_next_task(self, project_id: str | None = None) -> StrategicTask | None:
        """Find pending work whose recorded prerequisites succeeded."""
        active = project_id or self.active_project_id
        projects = (active,) if active else tuple(project.id for project in self.store.get_active_projects())
        for identity in projects:
            if active and ((project := self.store.get_project(identity)) is None or project.status != "active"):
                continue
            tasks = self.store.get_tasks_for_project(identity)
            completed = {task.id for task in tasks if task.status == "completed"}
            if ready := next((task for task in tasks if task.ready_with(completed)), None):
                return ready
        return None

    def mark_task_complete(self, task_id: str, result_summary: str) -> None:
        self.store.update_task_status(task_id, "completed", {"result": result_summary})

    def mark_task_failed(self, task_id: str, error_msg: str) -> None:
        self.store.update_task_status(task_id, "failed", {"error": error_msg})

    async def replan_project(self, project_id: str, reason: str, *, revised_directives: str = "") -> bool:
        """Replace unstarted work when the caller supplies revised steps."""
        try:
            if (plan := await asyncio.to_thread(_read_plan, revised_directives)) is None:
                return False
            project = await asyncio.to_thread(self._replace_plan, project_id, reason, plan)
        except (OSError, RuntimeError, ValueError, sqlite3.Error) as exc:
            record_degradation("strategic_planner", exc)
            return False
        if project is None:
            return False
        self._report_plan(project, len(plan.parts))
        return True

    def _replace_plan(self, project_id: str, reason: str, plan: OperationClauses) -> Project | None:
        with self.store.transaction() as conn:
            project = self.store.get_project(project_id, conn=conn)
            if project is None or project.status != "active":
                return None
            tasks = self.store.get_tasks_for_project(project_id, conn=conn)
            if any(task.status == "in_progress" for task in tasks):
                return None
            for task in tasks:
                if task.status == "pending":
                    self.store.update_task_status(task.id, "archived", {"reason": reason}, conn=conn)
            self._write_tasks(project_id, plan, conn)
        return project

    async def get_project_status_report(self, project_id: str) -> str:
        project = self.store.get_project(project_id)
        if not project:
            return "Project not found."
        tasks = self.store.get_tasks_for_project(project_id)
        completed = sum(task.status == "completed" for task in tasks)
        details = "\n".join(f"- {task.description} ({task.status})" for task in tasks)
        return f"### Project: {project.name}\nGoal: {project.goal}\nProgress: {completed}/{len(tasks)} tasks complete.\n\n{details}"
