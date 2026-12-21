from core.runtime.errors import record_degradation
import json
import logging
import math
import time
import uuid
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional
from core.config import config

logger = logging.getLogger("Motivation.Hierarchy")

# Earlier journals stored these built-in values as pending tasks.
_LEGACY_ROOTS = frozenset({
    "Maintain System Stability",
    "Expand Knowledge Base",
    "Improve Code Quality",
    "Serve the User",
})
#: "retired" is what was never a goal of hers: requests of her model's once kept here as goals (cabebb3b7, 30cbd6d7f).
#: 670 of them were read as damaged records at every start, and reported so.
_GOAL_STATUSES = frozenset({"pending", "active", "completed", "failed", "abandoned", "retired"})


def _finite(value: object) -> bool:
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


@dataclass
class Goal:
    id: str
    description: str
    parent_id: Optional[str]
    status: str
    priority: float
    created_at: float
    subgoals: List[str]  # List of IDs


def _read_goal(key: str, row: object) -> Goal | None:
    if not isinstance(row, dict):
        return None
    description = row.get("description")
    parent = row.get("parent_id")
    status = row.get("status", "pending")
    priority = row.get("priority", 0.5)
    created_at = row.get("created_at", time.time())
    subgoals = row.get("subgoals", [])
    if (not key or row.get("id") != key or not isinstance(description, str) or not description.strip()
            or parent is not None and (not isinstance(parent, str) or not parent or parent == key)
            or not isinstance(status, str) or status not in _GOAL_STATUSES
            or not _finite(priority) or not _finite(created_at)
            or not isinstance(subgoals, list) or any(not isinstance(child, str) or not child for child in subgoals)):
        return None
    return Goal(key, description, parent, status, priority, created_at, subgoals)


class GoalHierarchy:
    """Manages the hierarchy of goals from Abstract Values to Concrete Tasks.
    """

    def __init__(
        self,
        persist_path: str = None,
        *,
        appraisal_bias: Callable[[], Mapping[str, float]] | None = None,
    ):
        self.goals: Dict[str, Goal] = {}
        self._persist_path = persist_path or str(config.paths.home_dir / "goals.json")
        self._appraisal_bias = appraisal_bias
        self._rejected_rows: dict[str, Any] = {}
        self._unreadable = False
        self._load()

    def add_goal(self, description: str, parent_id: Optional[str] = None, priority: float = 0.5) -> str:
        # A reading of her own state is never a goal (core/state/readings_of_her.py): nothing done makes
        # "Affective state: dread" so, and kept as one it was offered to her as work she owed.
        from core.state.readings_of_her import is_a_reading_of_her

        if not isinstance(description, str) or not description.strip() or not _finite(priority):
            return ""
        if parent_id is not None and (not isinstance(parent_id, str) or not parent_id):
            return ""
        if is_a_reading_of_her(description):
            return ""
        # vZenith: Duplicate Prevention (BUG-052)
        # Don't add if an identical pending goal already exists to prevent loops
        for g in self.goals.values():
            if g.description == description and g.status == "pending" and g.parent_id == parent_id:
                logger.debug("Goal already pending: %s", description[:50])
                return g.id

        constitutional_runtime_live = False
        try:
            from core.container import ServiceContainer
            from core.constitution import get_constitutional_core

            constitutional_runtime_live = (
                ServiceContainer.has("executive_core")
                or ServiceContainer.has("aura_kernel")
                or ServiceContainer.has("kernel_interface")
                or bool(getattr(ServiceContainer, "_registration_locked", False))
            )
            if constitutional_runtime_live:
                approved, reason = get_constitutional_core().approve_state_mutation_sync(
                    "system",
                    f"goal_hierarchy:goal_add:{description[:120]}",
                    urgency=max(0.4, min(1.0, float(priority or 0.0))),
                )
                if not approved:
                    event_reason = "goal_add_blocked"
                    if any(
                        marker in str(reason or "")
                        for marker in ("gate_failed", "required", "unavailable")
                    ):
                        event_reason = "goal_add_gate_failed"
                    try:
                        from core.health.degraded_events import record_degraded_event

                        record_degraded_event(
                            "goal_hierarchy",
                            event_reason,
                            detail=description[:120],
                            severity="warning",
                            classification="background_degraded",
                            context={"reason": reason},
                        )
                    except (ImportError, AttributeError, RuntimeError) as degraded_exc:
                        record_degradation('goal_hierarchy', degraded_exc)
                        logger.debug("GoalHierarchy degraded-event logging failed: %s", degraded_exc)
                    return ""
        except (ImportError, AttributeError, RuntimeError) as exc:
            record_degradation('goal_hierarchy', exc)
            if constitutional_runtime_live:
                try:
                    from core.health.degraded_events import record_degraded_event

                    record_degraded_event(
                        "goal_hierarchy",
                        "goal_add_gate_failed",
                        detail=description[:120],
                        severity="warning",
                        classification="background_degraded",
                        context={"error": type(exc).__name__},
                        exc=exc,
                    )
                except (ImportError, AttributeError, RuntimeError) as degraded_exc:
                    record_degradation('goal_hierarchy', degraded_exc)
                    logger.debug("GoalHierarchy degraded-event logging failed: %s", degraded_exc)
                return ""
            logger.error("GoalHierarchy executive gate failed: %s", exc, exc_info=True)

        goal_id = str(uuid.uuid4())[:8]
        while goal_id in self.goals or goal_id in self._rejected_rows:
            goal_id = str(uuid.uuid4())[:8]
        goal = Goal(
            id=goal_id,
            description=description,
            parent_id=parent_id,
            status="pending",
            priority=priority,
            created_at=time.time(),
            subgoals=[]
        )
        self.goals[goal_id] = goal
        
        if parent_id and parent_id in self.goals:
            self.goals[parent_id].subgoals.append(goal_id)
            
        logger.info("New Goal: %s (ID: %s)", description, goal_id)
        # UI Visibility: Neural Stream integration (v40)
        try:
            from core.thought_stream import get_emitter
            get_emitter().emit("Goal Set", description, level="info", category="Motivation", goal_id=goal_id)
        except (ImportError, AttributeError, RuntimeError) as _exc:
            record_degradation('goal_hierarchy', _exc)
            logger.debug("Suppressed Exception: %s", _exc)
        self._save()
        return goal_id

    def get_next_goal(self) -> Optional[Goal]:
        """Read the highest priority executable goal with the current appraisal."""
        from core.state.readings_of_her import is_a_reading_of_her

        # Earlier subgoals remain inspectable. Their records carry no execution authority.
        pending = [
            goal for goal in tuple(self.goals.values())
            if goal.status == "pending"
            and goal.parent_id is None
            and goal.description not in _LEGACY_ROOTS
            and not is_a_reading_of_her(goal.description)
        ]
        if not pending:
            return None

        # Apply a transient preference by goal identity. Progress and the
        # stored priority remain owned by the goal hierarchy.
        bias = self._appraisal_bias() if self._appraisal_bias is not None else {}

        def priority(goal: Goal) -> float:
            adjustment = bias.get(goal.id, 0.0)
            weighted = goal.priority + adjustment if _finite(adjustment) else goal.priority
            return weighted if _finite(weighted) else goal.priority

        return max(pending, key=priority)

    def ended(self, goal_id: str, *, came_out: str, by: str = "") -> None:
        """Her goal store holds this goal's words as ended and open nowhere, ``by`` being the goal there that ended it
        and ``came_out`` how. It comes out the same way here and is not offered again
        (core/consciousness/executive_closure.py)."""
        goal = self.goals.get(goal_id)
        if goal is None or goal.status != "pending":
            return
        goal.status = came_out if came_out in {"completed", "failed"} else "abandoned"
        logger.info("Goal %s %s in her goal store (%s); it is not offered again", goal_id, goal.status, by or "unnamed")
        self._save()

    def mark_complete(self, goal_id: str):
        if goal_id in self.goals:
            self.goals[goal_id].status = "completed"
            logger.info("Goal Completed: %s", self.goals[goal_id].description)
            # UI Visibility: Neural Stream integration (v40)
            try:
                from core.thought_stream import get_emitter
                get_emitter().emit("Goal Completed", self.goals[goal_id].description, level="success", category="Motivation", goal_id=goal_id)
            except (ImportError, AttributeError, RuntimeError) as _exc:
                record_degradation('goal_hierarchy', _exc)
                logger.debug("Suppressed Exception: %s", _exc)
            self._save()

    def mark_failed(self, goal_id: str, reason: str = ""):
        if goal_id in self.goals:
            self.goals[goal_id].status = "failed"
            logger.info("Goal Failed: %s — %s", self.goals[goal_id].description, reason)
            # UI Visibility: Neural Stream integration (v40)
            try:
                from core.thought_stream import get_emitter
                get_emitter().emit("Goal Failed", f"{self.goals[goal_id].description}: {reason}", level="warning", category="Motivation", goal_id=goal_id)
            except (ImportError, AttributeError, RuntimeError) as _exc:
                record_degradation('goal_hierarchy', _exc)
                logger.debug("Suppressed Exception: %s", _exc)
            self._save()

    def get_summary(self) -> Dict[str, Any]:
        """Read the hierarchy's goals, current value commitments and preferences."""
        from core.container import ServiceContainer
        from core.governance.value_levels import Level, registry
        from core.values.what_she_holds import resolve_what_she_holds

        values = {value.name: value for value in resolve_what_she_holds()}
        registered = registry()
        for level in Level:
            for value in registered.at_level(level):
                if value.name not in values or value.level >= values[value.name].level:
                    values[value.name] = value
        chooser = ServiceContainer.peek("subjective_choice_engine", default=None)
        motivation = ServiceContainer.peek("motivation_engine", default=None)
        preferences = chooser.preferences() if chooser is not None else {}
        drive_budgets = motivation.get_drive_vector() if motivation is not None else {}
        goals = [
            goal for goal in tuple(self.goals.values())
            if goal.parent_id is None and goal.description not in _LEGACY_ROOTS and goal.status != "retired"
        ]
        by_status: dict[str, int] = {}
        for goal in goals:
            by_status[goal.status] = by_status.get(goal.status, 0) + 1
        return {
            "total_goals": len(goals),
            "pending": by_status.get("pending", 0),
            "active": by_status.get("active", 0),
            "completed": by_status.get("completed", 0),
            "failed": by_status.get("failed", 0),
            "root_values": len(values),
            "values": [
                {"name": value.name, "level": value.level.name.lower(), "statement": value.statement}
                for value in sorted(values.values(), key=lambda value: (-value.level, value.name))
            ],
            "preferences": preferences,
            "drive_budgets": drive_budgets,
        }

    # ---- Persistence --------------------------------------------------------

    def _save(self) -> None:
        from core.governance_context import local_internal_governed_scope
        from core.runtime.file_write_gateway import write_text_behind

        if self._unreadable:
            logger.warning("Kept in-memory goal changes while the persisted hierarchy needs recovery")
            return
        try:
            data = {**self._rejected_rows, **{gid: asdict(goal) for gid, goal in tuple(self.goals.items())}}
            # Goal changes can arrive on the presence loop. Authorize the
            # replacement here and leave durable I/O to the deferred writer.
            with local_internal_governed_scope(
                "goal_hierarchy.save", domain="state_mutation", receipt_prefix="goal-hierarchy",
                constraints={"artifact": "aura.goal_hierarchy.v1", "operation": "replace"},
            ):
                write_text_behind(self._persist_path, json.dumps(data, indent=2), source="goal_hierarchy.save")
        except (ImportError, AttributeError, OSError, RuntimeError, TypeError, ValueError) as exc:
            record_degradation("goal_hierarchy", exc)
            logger.error("Failed to save goals: %s", exc)

    def _load(self) -> None:
        try:
            with open(self._persist_path, encoding="utf-8") as stream:
                data = json.load(stream)
            if not isinstance(data, dict):
                raise ValueError("the hierarchy must map identities to goal records")
        except FileNotFoundError:
            return
        except (OSError, ValueError, RecursionError) as exc:
            self._unreadable = True
            record_degradation("goal_hierarchy", exc, action="preserved the unreadable hierarchy for recovery")
            return
        for key, row in data.items():
            goal = _read_goal(key, row)
            if goal is None:
                self._rejected_rows[key] = row
            else:
                self.goals[key] = goal
        if self._rejected_rows:
            record_degradation(
                "goal_hierarchy", ValueError(f"{len(self._rejected_rows)} malformed goal records"),
                action="kept damaged rows on disk and restored valid goals",
            )
        logger.info("Loaded %d goals from disk", len(self.goals))
