"""core/planning/task_decomposer.py — Natural Language → TaskGraph DAG
======================================================================
Converts vague natural-language objectives into structured TaskGraph DAGs
with dependency ordering, verification predicates, rollback actions,
and fallback alternatives.

No model plans the steps. Until 15 December 2026 a planning prompt of 3,229
characters went to her model first, and its answer set every step and its
order. Nothing she runs reaches this module (MissionState.create_mission has
no caller), so that plan was never seen live either.

What is left matches a few patterns of words in the objective (a wallpaper,
a note, a PDF, a web search), which is no general planner. Planning an
objective is hers to do, and that gap stays open (F06). A plan records the
situation frame it was made in; its steps do not change with it.

The decomposer never hardcodes specific demo flows. It produces general
task graphs that the MissionState executor runs.
"""
from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any
from uuid import uuid4

from core.container import ServiceContainer
from core.conversation.word_markers import names_any
from core.planning.task_graph import TaskGraph, TaskNode
from core.runtime.errors import record_degradation

logger = logging.getLogger("Aura.TaskDecomposer")

# ---------------------------------------------------------------------------
# Task decomposition prompt template
# ---------------------------------------------------------------------------

class TaskDecomposer:
    """Converts natural-language objectives into TaskGraph DAGs.

    Usage:
        decomposer = get_task_decomposer()
        graph = await decomposer.decompose("Find an image of a mountain and set it as wallpaper")
    """

    def __init__(self) -> None:
        self._decomposition_count = 0
        self._started = False

    async def start(self) -> None:
        if self._started:
            return
        ServiceContainer.register_instance("task_decomposer", self, required=False)
        self._started = True
        logger.info("TaskDecomposer ONLINE")

    async def decompose(
        self,
        objective: str,
        context: dict[str, Any] | None = None,
    ) -> TaskGraph:
        """Decompose a natural-language objective into a TaskGraph.

        1. Read the current state and the situation the objective is in
        2. Decompose it into steps
        3. Build the TaskGraph with dependencies, and validate it
        """
        context = context or {}
        self._decomposition_count += 1
        mission_id = f"m_{uuid4().hex}"

        current_state = self._get_current_state()

        context = dict(context)
        cognitive_situation = self._cognitive_situation_for_objective(objective, context)
        if cognitive_situation and "cognitive_situation_frame" not in context:
            context["cognitive_situation_frame"] = cognitive_situation

        # Lessons from prior episodes: strategies that have failed for this CLASS of goal
        # are surfaced as structured guidance so the decomposition can steer away from them.
        # A learned statistic (see PlanFailureMemory), not a heuristic — best-effort.
        try:
            from core.planning.plan_failure_memory import get_plan_failure_memory

            _guidance = get_plan_failure_memory().guidance(objective)
            if _guidance.has_lessons:
                context["plan_failure_guidance"] = _guidance.to_dict()
        except (ImportError, AttributeError, RuntimeError, TypeError, ValueError) as exc:
            logger.debug(
                "no plan-failure guidance, so decomposition steers by itself (%s: %s)",
                type(exc).__name__,
                exc,
            )

        steps = self._heuristic_decompose(objective, context)

        # Build the TaskGraph
        graph = TaskGraph(
            mission_id=mission_id,
            objective=objective,
            metadata={
                "planning_context": {
                    "cognitive_situation_frame": cognitive_situation,
                    "current_state": current_state,
                }
            },
        )
        for step in steps:
            node = TaskNode(
                task_id=step.get("id", f"t{len(graph.nodes) + 1}"),
                action=step.get("action", ""),
                params=step.get("params", {}),
                preconditions=step.get("depends_on", []),
                verification=step.get("verify", "true"),
                verification_args=step.get("verify_args", {}),
                rollback_action=step.get("rollback", ""),
                rollback_params=step.get("rollback_params", {}),
                fallback_action=step.get("fallback", ""),
                fallback_params=step.get("fallback_params", {}),
                risk_level=step.get("risk", "low"),
                description=step.get("description", step.get("action", "")),
                critical=step.get("critical", True),
                timeout_s=float(step.get("timeout", 30.0)),
            )
            graph.add_node(node)

        # Validate
        warnings = graph.validate()
        for w in warnings:
            logger.warning("TaskGraph validation: %s", w)

        logger.info(
            "Decomposed '%s' into %d steps (mission=%s)",
            objective[:60], graph.total_steps, mission_id,
        )
        return graph

    def _cognitive_situation_for_objective(
        self,
        objective: str,
        context: dict[str, Any],
    ) -> dict[str, Any]:
        """Build the same semantic/body grounding frame used by live cognition."""

        supplied = context.get("cognitive_situation_frame")
        if isinstance(supplied, dict):
            return supplied
        try:
            from core.brain.cognitive_situation import get_cognitive_situation_engine

            frame = get_cognitive_situation_engine().frame(
                objective,
                context=context,
                origin=str(context.get("origin") or "task_decomposer"),
            )
            return frame.to_dict()
        except (ImportError, AttributeError, RuntimeError, TypeError, ValueError) as exc:
            record_degradation(
                "task_decomposer.cognitive_situation",
                exc,
                action="planned without cognitive situation frame after frame construction failed",
            )
            return {}

    def _get_current_state(self) -> str:
        """Get current environment state summary."""
        try:
            ws = ServiceContainer.get("world_state", default=None)
            if ws:
                parts = []
                if hasattr(ws, "active_foreground_app") and ws.active_foreground_app:
                    parts.append(f"Active app: {ws.active_foreground_app}")
                if hasattr(ws, "active_window_title") and ws.active_window_title:
                    parts.append(f"Window: {ws.active_window_title}")
                parts.append(f"Time: {ws.time_of_day}")
                return "; ".join(parts) if parts else "No state available"
            return "WorldState not available"
        except (ImportError, AttributeError, RuntimeError):
            return "WorldState not available"

    # ------------------------------------------------------------------
    # Decomposition
    # ------------------------------------------------------------------

    def _heuristic_decompose(
        self,
        objective: str,
        context: dict[str, Any],
    ) -> list[dict[str, Any]]:
        """Pattern-matching decomposition for common task patterns."""
        text = objective.lower()
        steps: list[dict[str, Any]] = []
        step_id = 0

        def _next_id() -> str:
            nonlocal step_id
            step_id += 1
            return f"t{step_id}"

        # Pattern: contains "wallpaper"
        if "wallpaper" in text:
            query = self._extract_subject(text, "wallpaper")
            save_dir = str(Path.home() / "Documents" / "Aura" / "images")
            img_id = _next_id()
            steps.extend([
                {
                    "id": _next_id(),
                    "action": "create_folder",
                    "params": {"path": save_dir},
                    "depends_on": [],
                    "verify": "folder_exists",
                    "verify_args": {"path": save_dir},
                    "description": "Create images folder",
                    "risk": "low",
                    "critical": False,
                },
                {
                    "id": _next_id(),
                    "action": "get_wallpaper",
                    "params": {},
                    "depends_on": [],
                    "verify": "true",
                    "description": "Save current wallpaper for rollback",
                    "risk": "low",
                    "critical": False,
                },
                {
                    "id": (img_id := _next_id()),
                    "action": "search_images",
                    "params": {"query": query or "nature landscape"},
                    "depends_on": [],
                    "verify": "true",
                    "description": f"Search for images of {query or 'nature'}",
                    "risk": "medium",
                    "critical": True,
                },
                {
                    "id": _next_id(),
                    "action": "download_image",
                    "params": {"save_dir": save_dir},
                    "depends_on": [img_id],
                    "verify": "file_is_image",
                    "verify_args": {},
                    "description": "Download selected image",
                    "risk": "medium",
                    "critical": True,
                },
                {
                    "id": _next_id(),
                    "action": "set_wallpaper",
                    "params": {},
                    "depends_on": [f"t{step_id}"],
                    "verify": "wallpaper_changed",
                    "description": "Set as desktop wallpaper",
                    "risk": "medium",
                    "critical": True,
                },
            ])

        # Pattern: contains "note" or "document" or "write"
        if names_any(text, ("note", "document", "write", "journal", "pdf")):
            folder_path = str(Path.home() / "Documents" / "Aura")
            folder_id = _next_id()
            file_id = _next_id()
            steps.extend([
                {
                    "id": folder_id,
                    "action": "create_folder",
                    "params": {"path": folder_path},
                    "depends_on": [],
                    "verify": "folder_exists",
                    "verify_args": {"path": folder_path},
                    "description": "Create documents folder",
                    "risk": "low",
                    "critical": False,
                },
                {
                    "id": file_id,
                    "action": "create_text_file",
                    "params": {"path": f"{folder_path}/note.txt", "content": "{{generated_content}}"},
                    "depends_on": [folder_id],
                    "verify": "file_exists",
                    "verify_args": {"path": f"{folder_path}/note.txt"},
                    "description": "Create text file",
                    "risk": "low",
                    "critical": True,
                },
            ])
            if "pdf" in text:
                steps.append({
                    "id": _next_id(),
                    "action": "create_pdf",
                    "params": {"path": f"{folder_path}/document.pdf", "title": "Document", "body": "{{generated_content}}"},
                    "depends_on": [file_id],
                    "verify": "file_is_pdf",
                    "verify_args": {"path": f"{folder_path}/document.pdf"},
                    "description": "Render PDF",
                    "risk": "low",
                    "critical": True,
                })

        # Pattern: contains "search" or "research" or "article"
        if names_any(text, ("search", "research", "article", "browse", "find information")):
            query = self._extract_subject(text, "search|research|find|browse")
            steps.append({
                "id": _next_id(),
                "action": "search_web",
                "params": {"query": query or objective[:100], "count": 3},
                "depends_on": [],
                "verify": "browser_has_tabs",
                "verify_args": {"min_count": 1},
                "description": f"Search for: {query or objective[:50]}",
                "risk": "low",
                "critical": True,
            })

        # Pattern: contains "open" + app name
        app_match = re.search(r"open\s+(\w[\w\s]*?)(?:\s+and|\s*$|,)", text)
        if app_match:
            app_name = app_match.group(1).strip().title()
            steps.append({
                "id": _next_id(),
                "action": "launch_app",
                "params": {"name": app_name},
                "depends_on": [],
                "verify": "app_is_frontmost",
                "verify_args": {"name": app_name},
                "rollback": "close_app",
                "rollback_params": {"name": app_name},
                "description": f"Open {app_name}",
                "risk": "low",
                "critical": True,
            })

        return steps

    @staticmethod
    def _extract_subject(text: str, marker: str) -> str:
        """Extract the subject/topic from text near a marker word."""
        # Try "X of Y" pattern
        match = re.search(
            rf"(?:{marker})\s+(?:an?\s+)?(?:image|picture|photo)?\s*(?:of\s+)?(.+?)(?:\s+and|\s*$|,|\.)",
            text, re.IGNORECASE,
        )
        if match:
            subj = match.group(1).strip()
            # Remove common suffixes
            subj = re.sub(r"\s*(?:for me|please|now|quickly)\s*$", "", subj, flags=re.IGNORECASE)
            if subj and len(subj) > 2:
                return subj[:100]

        # Try extracting after common verbs
        match = re.search(r"(?:find|get|search|set)\s+(?:me\s+)?(?:an?\s+)?(.+?)(?:\s+and|\s*$|,)", text)
        if match:
            return match.group(1).strip()[:100]

        return ""

    def get_status(self) -> dict[str, Any]:
        return {
            "decompositions": self._decomposition_count,
        }


# ---------------------------------------------------------------------------
# Singleton
# ---------------------------------------------------------------------------

_instance: TaskDecomposer | None = None


def get_task_decomposer() -> TaskDecomposer:
    global _instance
    if _instance is None:
        _instance = TaskDecomposer()
    return _instance


__all__ = ["TaskDecomposer", "get_task_decomposer"]
