"""core/planning/mission_state.py — Durable Mission Progress with Crash-Resume
===============================================================================
Persists mission state to SQLite so tasks survive process restarts.
If Aura crashes halfway through, she can resume or explain exactly where
she stopped.

Each mission is a TaskGraph + metadata. Progress is tracked per-step
in the database with receipts, artifacts, and error logs.

Integrates with:
- TaskDecomposer: to create new missions from objectives
- TaskGraph: to track step-by-step progress
- PostActionVerifier: to verify each step
- Adapter receipts: to permit a bounded retry after a confirmed non-dispatch
- LifeTraceLedger: to log audit events
- InitiativeSynthesizer: active missions submit impulses for their next steps
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
import sqlite3
import time
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Any

from core.container import ServiceContainer
from core.interiority.event import EventKind, GoalOpportunity, InteriorEvent
from core.planning.task_graph import TaskGraph, TaskNode, TaskStatus
from core.runtime.component_health import ComponentHealth
from core.runtime.errors import record_degradation
from core.runtime.file_write_gateway import get_file_write_gateway
from core.runtime.sqlite_support import connecting
from core.runtime.state_ownership import state_root
from core.runtime.task_ownership import drain_owned_awaitable
from core.runtime.tool_result_contracts import tool_requires_reconciliation

if TYPE_CHECKING:
    from core.interiority.arbitration import Arbitrated
    from core.interiority.service import InteriorityService

logger = logging.getLogger("Aura.MissionState")


class UnboundMissionArgumentsError(ValueError):
    """One or more declared result bindings cannot be resolved."""


def _user_path(raw: Any) -> Path:
    """A path the way a person wrote it.

    "in my Documents folder" invites a planner to emit "~/Documents/Orca
    Demo", and Path() does not expand that — mkdir would silently create a
    directory literally named "~" under the process's cwd (the repo), and the
    step would report success while the user's folder never appeared. Every
    filesystem action takes its path through here.
    """
    return Path(str(raw or "")).expanduser()


class MissionStatus(StrEnum):
    PLANNING = "planning"
    ACTIVE = "active"
    PAUSED = "paused"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass
class Mission:
    """A single mission with its task graph and metadata."""
    mission_id: str
    objective: str
    status: MissionStatus = MissionStatus.PLANNING
    graph: TaskGraph | None = None
    source: str = ""                    # "voice", "text", "initiative"
    priority: float = 0.5              # 0-1
    created_at: float = field(default_factory=lambda: time.time())
    updated_at: float = field(default_factory=lambda: time.time())
    completed_at: float = 0.0
    error_summary: str = ""
    narration_log: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "mission_id": self.mission_id,
            "objective": self.objective,
            "status": self.status.value,
            "source": self.source,
            "priority": self.priority,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "completed_at": self.completed_at,
            "error_summary": self.error_summary,
            "narration_log": self.narration_log[-10:],
            "progress": self.graph.get_progress() if self.graph else {},
        }


class MissionState:
    """Durable mission progress with crash-resume and proof bundling.

    Persisted to SQLite so missions survive process restarts.

    Usage:
        ms = get_mission_state()
        mission = await ms.create_mission("Find a squid image and set as wallpaper")
        # ... MissionExecutor runs the graph ...
        ms.update_mission_status(mission.mission_id, MissionStatus.COMPLETED)
    """

    DB_NAME = "missions.db"

    def __init__(self, data_dir: str | None = None) -> None:
        self._data_dir = Path(data_dir) if data_dir else state_root() / "data" / "missions"
        self._data_dir.mkdir(parents=True, exist_ok=True)
        self._db_path = self._data_dir / self.DB_NAME
        self._active_missions: dict[str, Mission] = {}
        self._conn: sqlite3.Connection | None = None
        self._storage_health = ComponentHealth(None, "mission persistence has not been read")
        self._started = False
        self._advancing: set[str] = set()

    async def start(self) -> None:
        if self._started:
            return
        try:
            self._init_db()
            self._load_active_missions()
        except (OSError, RuntimeError, sqlite3.Error) as exc:
            connection, self._conn = self._conn, None
            if connection is not None:
                connection.close()
            if self._storage_health.score is None:
                self._storage_health = ComponentHealth(0.0, f"mission storage failed: {type(exc).__name__}").at_sample()
            raise
        ServiceContainer.register_instance("mission_state", self, required=False)
        self._started = True
        active_count = len(self._active_missions)
        logger.info(
            "MissionState ONLINE — %d active mission(s) loaded from %s",
            active_count, self._db_path,
        )

    def close(self) -> None:
        """Commit and close mission persistence idempotently."""

        connection = self._conn
        self._conn = None
        self._started = False
        self._storage_health = ComponentHealth(None, "mission persistence is closed")
        if connection is None:
            return
        try:
            connection.commit()
        finally:
            connection.close()

    def _init_db(self) -> None:
        """Initialize the SQLite database."""
        self._conn = sqlite3.connect(str(self._db_path), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.executescript("""
            CREATE TABLE IF NOT EXISTS missions (
                mission_id TEXT PRIMARY KEY,
                objective TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'planning',
                source TEXT DEFAULT '',
                priority REAL DEFAULT 0.5,
                graph_json TEXT,
                narration_json TEXT DEFAULT '[]',
                error_summary TEXT DEFAULT '',
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL,
                completed_at REAL DEFAULT 0
            );
            CREATE TABLE IF NOT EXISTS mission_steps (
                step_id TEXT NOT NULL,
                mission_id TEXT NOT NULL,
                action TEXT NOT NULL,
                params_json TEXT DEFAULT '{}',
                status TEXT NOT NULL DEFAULT 'pending',
                result_json TEXT DEFAULT '{}',
                receipt_id TEXT DEFAULT '',
                artifacts_json TEXT DEFAULT '[]',
                error TEXT DEFAULT '',
                started_at REAL DEFAULT 0,
                completed_at REAL DEFAULT 0,
                PRIMARY KEY (mission_id, step_id),
                FOREIGN KEY (mission_id) REFERENCES missions(mission_id)
            );
            CREATE INDEX IF NOT EXISTS idx_missions_status ON missions(status);
            CREATE INDEX IF NOT EXISTS idx_steps_mission ON mission_steps(mission_id);
        """)
        self._conn.commit()

    def _load_active_missions(self) -> None:
        """Load active missions from SQLite on startup."""
        if not self._conn:
            return
        restored = {}
        try:
            cursor = self._conn.execute(
                "SELECT mission_id, objective, status, source, priority, graph_json, "
                "narration_json, error_summary, created_at, updated_at, completed_at "
                "FROM missions WHERE status IN ('planning', 'active', 'paused')"
            )
            for row in cursor.fetchall():
                mission_id, objective, status, source, priority, graph_json, \
                    narration_json, error_summary, created_at, updated_at, completed_at = row

                mission = Mission(
                    mission_id=mission_id,
                    objective=objective,
                    status=MissionStatus(status),
                    source=source or "",
                    priority=priority,
                    created_at=created_at,
                    updated_at=updated_at,
                    completed_at=completed_at,
                    error_summary=error_summary or "",
                )

                # Restore narration log
                mission.narration_log = json.loads(narration_json or "[]")
                if not isinstance(mission.narration_log, list):
                    raise ValueError("invalid mission narration record")

                # Restore task graph
                if graph_json:
                    mission.graph = TaskGraph.from_json(graph_json)
                    if mission.graph.mission_id != mission_id:
                        raise ValueError("saved mission graph identity differs from its row")
                    for node in mission.graph.nodes.values():
                        if node.status in {TaskStatus.RUNNING, TaskStatus.RETRYING}:
                            self._hold_unresolved_effect(mission, node, "Execution was interrupted before its outcome was recorded")

                restored[mission_id] = mission
        except (sqlite3.Error, ValueError, TypeError, KeyError, AttributeError) as e:
            self._storage_health = ComponentHealth(0.0, f"mission checkpoint read failed: {type(e).__name__}").at_sample()
            record_degradation("mission_state.load", e)
            raise RuntimeError("the active mission checkpoint could not be restored") from e
        self._active_missions = restored
        self._storage_health = ComponentHealth(1.0, "active mission checkpoints read").at_sample()

    # ------------------------------------------------------------------
    # Mission lifecycle
    # ------------------------------------------------------------------

    async def create_mission(
        self,
        objective: str,
        source: str = "text",
        priority: float = 0.5,
        context: dict[str, Any] | None = None,
    ) -> Mission:
        """Create a new mission from an objective.

        Decomposes the objective into a TaskGraph and persists to SQLite.
        """
        # Decompose into task graph
        decomposer = ServiceContainer.get("task_decomposer", default=None)
        if decomposer is None:
            from core.planning.task_decomposer import get_task_decomposer
            decomposer = get_task_decomposer()

        graph = await decomposer.decompose(objective, context)

        mission = Mission(
            mission_id=graph.mission_id,
            objective=objective,
            status=MissionStatus.ACTIVE,
            graph=graph,
            source=source,
            priority=priority,
        )
        mission.narration_log.append(
            f"Mission created: {objective[:100]} ({graph.total_steps} steps)"
        )

        if issues := graph.validate():
            self._hold_invalid_plan(mission, issues)
        cancellation = await self._checkpoint_mission(mission)
        self._active_missions[mission.mission_id] = mission
        if cancellation is not None:
            raise cancellation

        # Log to LifeTrace
        self._log_to_life_trace("initiative_proposed", mission.mission_id, {
            "objective": objective[:200],
            "steps": graph.total_steps,
            "source": source,
        })

        logger.info(
            "Mission created: %s — '%s' (%d steps)",
            mission.mission_id, objective[:50], graph.total_steps,
        )
        return mission

    async def advance_mission(self, mission_id: str) -> TaskNode | None:
        """Advance one mission once, including an outstanding observation."""
        if mission_id in self._advancing:
            return None
        self._advancing.add(mission_id)
        try:
            return await self._advance_mission(mission_id)
        finally:
            self._advancing.discard(mission_id)

    @staticmethod
    def next_mission_step(mission: Mission) -> TaskNode | None:
        """Rank eligible continuations while preserving open observation barriers."""
        graph = mission.graph
        if graph is None or mission.status is not MissionStatus.ACTIVE:
            return None
        if any(node.status is TaskStatus.AWAITING_RECONCILIATION for node in graph.nodes.values()):
            return None
        observing = next((node for node in graph.nodes.values()
                          if node.status is TaskStatus.AWAITING_VERIFICATION), None)
        if observing is not None:
            return observing

        ready = graph.get_ready_nodes()
        if len(ready) <= 1:
            return ready[0] if ready else None
        from core.interiority.service import current_goal_priority_bias

        bias = current_goal_priority_bias()
        return max(ready, key=lambda node: bias.get(f"{mission.mission_id}:{node.task_id}", 0.0))

    async def _advance_mission(self, mission_id: str) -> TaskNode | None:
        """Execute the next ready node in a mission's graph.

        Returns the node that was executed, or None if no nodes are ready.
        This is called by the MissionExecutor or InitiativeSynthesizer.
        """
        mission = self._active_missions.get(mission_id)
        if not mission or not mission.graph:
            return None

        if mission.status != MissionStatus.ACTIVE:
            return None

        graph = mission.graph
        if issues := graph.validate():
            previous_error = mission.error_summary
            self._hold_invalid_plan(mission, issues)
            try:
                cancellation = await self._checkpoint_mission(mission)
            except (sqlite3.Error, RuntimeError, OSError, TypeError, ValueError):
                mission.status = MissionStatus.ACTIVE
                mission.error_summary = previous_error
                mission.narration_log.pop()
                raise
            if cancellation is not None:
                raise cancellation
            return None
        blocked = graph.block_failed_dependents()
        node = self.next_mission_step(mission)
        if node is not None and node.status is TaskStatus.AWAITING_VERIFICATION:
            await self._checkpoint_mission_or_cancel(mission)
            opportunity = await self._finish_executed_node(mission, node)
            await self._checkpoint_mission_or_cancel(mission)
            if opportunity is not None:
                await self._appraise_opportunity(opportunity)
            if graph.is_complete:
                await self._complete_mission(mission)
            return node
        if node is None:
            if graph.is_complete:
                await self._complete_mission(mission)
            elif blocked:
                await self._checkpoint_mission_or_cancel(mission)
            return None

        # Mark running
        previous_start = node.started_at
        previous_graph_update = graph.updated_at
        previous_outcome = node.result, node.receipt_id, node.verification_result, node.error

        def restore_pending() -> None:
            node.status = TaskStatus.PENDING
            node.started_at = previous_start
            graph.updated_at = previous_graph_update
            node.result, node.receipt_id, node.verification_result, node.error = previous_outcome
            mission.narration_log.pop()

        graph.mark_running(node.task_id)
        node.result, node.receipt_id, node.verification_result, node.error = None, "", None, ""
        mission.narration_log.append(f"Starting: {node.description or node.action}")
        try:
            cancellation = await self._checkpoint_mission(mission)
        except (sqlite3.Error, RuntimeError, OSError, TypeError, ValueError):
            # No effect has started; this node is safe to admit after storage recovers.
            restore_pending()
            raise
        if cancellation is not None:
            restore_pending()
            try:
                await self._checkpoint_mission(mission)
            except (sqlite3.Error, RuntimeError, OSError, TypeError, ValueError) as exc:
                record_degradation("mission_state.cancel_before_dispatch", exc)
            raise cancellation

        try:
            result = await asyncio.wait_for(
                self._execute_node(node, graph), timeout=self._node_timeout_s(node)
            )
        except asyncio.CancelledError:
            self._hold_unresolved_effect(mission, node, "Execution was cancelled before its outcome was recorded")
            try:
                await self._checkpoint_mission(mission)
            except (sqlite3.Error, RuntimeError, OSError, TypeError, ValueError) as exc:
                record_degradation("mission_state.reconciliation", exc)
            raise
        except (TimeoutError, RuntimeError, OSError, TypeError, ValueError) as exc:
            self._hold_unresolved_effect(mission, node, f"Execution ended with {type(exc).__name__} before an outcome was recorded")
            await self._checkpoint_mission_or_cancel(mission)
            return node

        opportunity = None
        if not isinstance(result, dict):
            self._hold_unresolved_effect(mission, node, "Execution did not return a structured outcome")
        elif (
            tool_requires_reconciliation(result)
            or (result.get("success") is not True and result.get("input_dispatched") is not False)
        ):
            node.result = result
            node.receipt_id = str(result.get("receipt_id") or "")
            self._hold_unresolved_effect(mission, node, "The adapter did not establish whether its effect occurred")
        elif result.get("success") is True:
            node.result = result
            node.receipt_id = result.get("receipt_id", "")
            node.status = TaskStatus.AWAITING_VERIFICATION
            # Persist the effect receipt before awaiting an independent observer.
            await self._checkpoint_mission_or_cancel(mission)
            opportunity = await self._finish_executed_node(mission, node)
        else:
            error = str(result.get("error") or "The action was not dispatched")
            if result.get("retryable") is True and node.retries_used < node.retry_count:
                node.retries_used += 1
                node.status = TaskStatus.PENDING
                node.error = error
                node.result = result
                node.receipt_id = str(result.get("receipt_id") or "")
                graph.updated_at = time.time()
                mission.narration_log.append(f"The adapter reported no dispatch. Retry {node.retries_used} is pending.")
            else:
                graph.mark_failed(node.task_id, error, result=result)
                node.receipt_id = str(result.get("receipt_id") or "")
                mission.narration_log.append(f"✗ {node.description}: {error[:100]}")

        # Persist updated state
        await self._checkpoint_mission_or_cancel(mission)
        if opportunity is not None:
            await self._appraise_opportunity(opportunity)

        # Check if mission is complete
        if graph.is_complete:
            await self._complete_mission(mission)

        return node

    @staticmethod
    def _hold_invalid_plan(mission: Mission, issues: list[str]) -> None:
        detail = ". ".join(issues)
        mission.status = MissionStatus.PAUSED
        mission.error_summary = f"The mission needs a valid plan. {detail}."
        mission.narration_log.append(mission.error_summary)

    @staticmethod
    def _hold_unresolved_effect(mission: Mission, node: TaskNode, reason: str) -> None:
        node.status = TaskStatus.AWAITING_RECONCILIATION
        node.error = reason
        mission.status = MissionStatus.PAUSED
        mission.error_summary = reason
        mission.narration_log.append(reason)

    async def _finish_executed_node(self, mission: Mission, node: TaskNode) -> GoalOpportunity | None:
        graph = mission.graph
        result = node.result or {}
        if await self._verify_node(node):
            verified = bool(node.receipt_id) and (
                node.verification_result or {}
            ).get("conclusive_success") is True
            before = frozenset(step.task_id for step in graph.get_ready_nodes()) if verified else frozenset()
            node.error = ""
            graph.mark_succeeded(node.task_id, result=result, receipt_id=node.receipt_id,
                                 artifacts=result.get("artifacts", []))
            mission.narration_log.append(f"Completed: {node.description or node.action}")
            if verified:
                after = frozenset(step.task_id for step in graph.get_ready_nodes())
                if after - before:
                    return GoalOpportunity(
                        prerequisite=f"{mission.mission_id}:{node.task_id}",
                        execution_receipt=node.receipt_id,
                        before=frozenset(f"{mission.mission_id}:{task}" for task in before),
                        after=frozenset(f"{mission.mission_id}:{task}" for task in after),
                    )
            return None
        observation = node.verification_result or {}
        if not observation.get("checked") or observation.get("infrastructure_failed"):
            node.status = TaskStatus.AWAITING_VERIFICATION
            node.error = "Action executed; verification observation unavailable"
            logger.info("Mission %s step %s awaits observation; effect will not be repeated",
                        mission.mission_id, node.task_id)
            return None
        # A postcondition mismatch says what did not hold after dispatch. It
        # cannot establish that repeating the operation is safe.
        self._hold_unresolved_effect(
            mission, node, "Verification measured a mismatch after the action was dispatched",
        )
        return None

    @staticmethod
    async def _appraise_opportunity(opportunity: GoalOpportunity) -> None:
        """Deliver the internal readiness change after its checkpoint commits."""
        try:
            from core.interiority.service import get_interiority

            def appraised() -> tuple[InteriorityService, Arbitrated]:
                service = get_interiority()
                state = service.tick(InteriorEvent(
                    EventKind.GOAL, object=opportunity.prerequisite,
                    source="mission_verification", goal_opportunity=opportunity,
                ))
                return service, state

            service, state = await asyncio.to_thread(appraised)
            if not service.apply_soon(state):
                raise RuntimeError("the committed goal opportunity could not queue its effect")
        except (ImportError, AttributeError, RuntimeError, OSError, TypeError, ValueError) as exc:
            record_degradation(
                "mission_state.goal_opportunity", exc,
                action="the verified mission step remained committed without an affect update",
            )

    #: Floors for actions whose real work cannot finish inside TaskNode's 30s
    #: default. The default was never enforced at all, so nothing noticed that
    #: it was far too short for network fetches and 32B synthesis; enforcing it
    #: naively would have converted an unbounded hang into a guaranteed
    #: timeout. A floor never shortens what a planner explicitly asked for.
    _ACTION_TIMEOUT_FLOOR_S: dict[str, float] = {
        "summarize_sources": 300.0,
        "search_web": 180.0,
        "search_and_open": 180.0,
        "extract_article": 90.0,
        "search_images": 90.0,
        "download_image": 90.0,
        "create_pdf": 60.0,
        "render_pdf": 60.0,
        "get_screen_text": 60.0,
        "run_command": 60.0,
    }

    def _node_timeout_s(self, node: TaskNode) -> float:
        """The wall-clock budget for one step.

        node.timeout_s has always been declared and serialised, and was never
        enforced — so a single hung fetch stalled a mission indefinitely with
        no error to show for it.
        """
        declared = float(getattr(node, "timeout_s", 0.0) or 0.0)
        floor = self._ACTION_TIMEOUT_FLOOR_S.get(node.action, 0.0)
        return max(declared, floor, 5.0)

    # Legacy field names denote output contracts. A new graph can refer to
    # the exact producer and result field instead.
    _PLACEHOLDER_SOURCES: dict[str, tuple[str, ...]] = {
        "generated_content": ("summarize_sources", "extract_article", "get_screen_text"),
        "synthesis": ("summarize_sources",),
        "article_text": ("extract_article",),
        "sources": ("summarize_sources", "extract_article", "search_web"),
        "screen_text": ("get_screen_text",),
    }
    _PLACEHOLDER_RE = re.compile(r"\{\{\s*([a-zA-Z_][a-zA-Z0-9_-]*(?:\.[a-zA-Z_][a-zA-Z0-9_]*)*)\s*\}\}")

    @staticmethod
    def _ancestor_ids(node: TaskNode, nodes: dict[str, TaskNode]) -> set[str]:
        scope: set[str] = set()
        pending = list(node.preconditions)
        while pending:
            key = pending.pop()
            if key == node.task_id or key in scope or key not in nodes:
                continue
            scope.add(key)
            pending.extend(nodes[key].preconditions)
        return scope

    @staticmethod
    def _legacy_output(name: str, node: TaskNode) -> Any:
        value = node.result.get("result")
        if name == "sources":
            if isinstance(value, dict):
                if isinstance(value.get("sources"), list) and value["sources"]:
                    return value["sources"]
                if value.get("url"):
                    return [{"title": value.get("title", ""), "url": value["url"]}]
            return None
        if isinstance(value, dict):
            value = value.get("text") or value.get("body")
        return value if isinstance(value, str) and value.strip() else None

    def _resolve_params(self, node: TaskNode, graph: Any) -> dict[str, Any]:
        """Bind outputs of completed dependencies before authorizing a step."""
        nodes = getattr(graph, "nodes", None)
        if not isinstance(nodes, dict):
            nodes = {}
        scope = self._ancestor_ids(node, nodes)
        completed = {
            key: producer for key, producer in nodes.items()
            if key in scope and producer.status == TaskStatus.SUCCEEDED
            and isinstance(producer.result, dict)
            and not tool_requires_reconciliation(producer.result)
        }
        articles = [
            producer.result["result"] for producer in completed.values()
            if producer.action == "extract_article"
            and isinstance(producer.result.get("result"), dict)
            and producer.result["result"].get("body")
        ]
        unresolved: set[str] = set()
        body_origins: set[str] = set()

        def read_reference(name: str) -> tuple[Any, str | None]:
            producer, *path = name.split(".")
            if path:
                if producer not in completed:
                    return None, None
                value: Any = completed[producer].result
                for field in path:
                    if not isinstance(value, dict) or field not in value:
                        return None, None
                    value = value[field]
                return value, producer

            if name == "sources" and node.action == "summarize_sources":
                return (articles or None), None
            actions = self._PLACEHOLDER_SOURCES.get(name, ())
            matches = {}
            for key, candidate in completed.items():
                if candidate.action in actions:
                    value = self._legacy_output(name, candidate)
                    if value is not None:
                        matches[key] = value
            # An explicitly downstream producer can supersede one it used.
            # Completion order says nothing about independent branches.
            superseded = set().union(*(self._ancestor_ids(nodes[key], nodes) for key in matches))
            maximal = matches.keys() - superseded
            if len(maximal) != 1:
                return None, None
            key = maximal.pop()
            return matches[key], key

        def resolve(value: Any, *, body: bool = False) -> Any:
            if isinstance(value, str):
                def from_reference(match: re.Match[str], *, in_text: bool) -> Any:
                    name = match.group(1)
                    found, producer = read_reference(name)
                    if found is None or (in_text and type(found) not in (str, int, float, bool)):
                        unresolved.add(name)
                        return match.group(0)
                    if body and producer is not None and isinstance(found, str):
                        body_origins.add(producer)
                    return str(found) if in_text else deepcopy(found)

                whole = self._PLACEHOLDER_RE.fullmatch(value.strip())
                if whole:
                    return from_reference(whole, in_text=False)
                return self._PLACEHOLDER_RE.sub(lambda match: from_reference(match, in_text=True), value)
            if isinstance(value, list):
                return [resolve(part) for part in value]
            if isinstance(value, dict):
                return {key: resolve(part) for key, part in value.items()}
            return value

        resolved = {key: resolve(value, body=key == "body") for key, value in (node.params or {}).items()}
        if unresolved:
            raise UnboundMissionArgumentsError(", ".join(sorted(unresolved)))

        if node.action == "summarize_sources":
            selections = resolved.get("sources")
            if not selections:
                resolved["sources"] = deepcopy(articles)
            else:
                if not isinstance(selections, list):
                    selections = [selections]
                selected = []
                for selection in selections:
                    if isinstance(selection, str):
                        matches = [article for article in articles if article.get("url") == selection]
                    elif isinstance(selection, dict):
                        matches = [article for article in articles if article == selection]
                    else:
                        matches = []
                    if not matches or any(article != matches[0] for article in matches[1:]):
                        raise UnboundMissionArgumentsError("source selection needs one completed extraction per citation")
                    selected.append(matches[0])
                resolved["sources"] = deepcopy(selected)
        if node.action in ("create_pdf", "render_pdf") and not resolved.get("sources") and len(body_origins) == 1:
            producer = completed[next(iter(body_origins))]
            citations = self._legacy_output("sources", producer)
            if citations:
                resolved["sources"] = deepcopy(citations)
        return resolved

    async def _execute_node(
        self, node: TaskNode, graph: Any = None
    ) -> dict[str, Any]:
        """Execute a single task node using the appropriate capability."""
        # Resolve placeholders BEFORE the permission check, so the check sees
        # the arguments that will actually run rather than "{{...}}".
        action = node.action
        try:
            params = self._resolve_params(node, graph)
        except UnboundMissionArgumentsError as exc:
            return {"success": False, "input_dispatched": False, "retryable": False,
                    "error": f"Unresolved mission arguments: {exc}"}

        try:
            perm_model = ServiceContainer.get("permission_model", default=None)
            if perm_model:
                decision = perm_model.check_permission(action, str(params))
                if not decision.approved:
                    if decision.requires_confirmation:
                        return {"success": False, "input_dispatched": False, "error": f"Needs user approval: {decision.reason}"}
                    return {"success": False, "input_dispatched": False, "error": f"Permission denied: {decision.reason}"}
        except (ImportError, AttributeError, RuntimeError) as exc:
            record_degradation(
                "mission_state.permission_model",
                exc,
                severity="warning",
                action="refused the step rather than running it unchecked",
            )
            return {"success": False, "input_dispatched": False, "error": f"Permission model could not decide: {exc}"}

        if action == "open_url":
            return await self._open_mission_url(params.get("url", ""))

        try:
            host = ServiceContainer.get("host_automation", default=None)
            if host is None:
                from core.capabilities.host_automation import get_host_automation
                host = get_host_automation()
            if action == "launch_app":
                receipt = await host.launch_app(params.get("name", ""))
                return {"success": receipt.success, "result": receipt.result, "error": receipt.error, "receipt_id": receipt.receipt_id}

            elif action == "focus_app":
                receipt = await host.focus_app(params.get("name", ""))
                return {"success": receipt.success, "result": receipt.result, "error": receipt.error, "receipt_id": receipt.receipt_id}

            elif action == "close_app":
                receipt = await host.close_app(params.get("name", ""))
                return {"success": receipt.success, "error": receipt.error, "receipt_id": receipt.receipt_id}

            elif action == "type_text":
                receipt = await host.type_text(params.get("text", ""))
                return {"success": receipt.success, "error": receipt.error, "receipt_id": receipt.receipt_id}

            elif action == "hotkey":
                keys = params.get("keys", [])
                receipt = await host.hotkey(*keys)
                return {"success": receipt.success, "error": receipt.error, "receipt_id": receipt.receipt_id}

            elif action == "menu_select":
                receipt = await host.menu_select(params.get("app", ""), params.get("path", []))
                return {"success": receipt.success, "error": receipt.error, "receipt_id": receipt.receipt_id}

            elif action == "take_screenshot":
                receipt = await host.take_screenshot(params.get("save_path", ""))
                return {"success": receipt.success, "result": receipt.result, "artifacts": [receipt.result] if receipt.result else [], "receipt_id": receipt.receipt_id}

            elif action == "run_command":
                receipt = await host.run_command(params.get("command", ""))
                return {"success": receipt.success, "result": receipt.result, "error": receipt.error, "receipt_id": receipt.receipt_id}

            elif action == "create_folder":
                path = _user_path(params.get("path", ""))
                await asyncio.to_thread(path.mkdir, parents=True, exist_ok=True)
                exists = await asyncio.to_thread(path.exists)
                return {"success": exists, "result": str(path)}

            elif action == "create_text_file":
                path = _user_path(params.get("path", ""))
                content = params.get("content", "")
                await get_file_write_gateway().write_text_async(
                    path,
                    content,
                    encoding="utf-8",
                    source="mission_state.create_text_file",
                )
                return {"success": path.exists(), "result": str(path), "artifacts": [str(path)]}

            elif action in ("create_pdf", "render_pdf"):
                doc_service = ServiceContainer.get("document_service", default=None)
                if doc_service is None:
                    try:
                        from core.capabilities.document_service import (
                            get_document_service,
                        )
                        doc_service = get_document_service()
                    except ImportError as exc:
                        return {
                            "success": False,
                            "error": f"PDF service not available: {exc}",
                        }
                body = params.get("body", "")
                if not str(body).strip():
                    # Refuse rather than write an empty PDF and report success.
                    return {"success": False, "input_dispatched": False, "error": "No body content to render"}
                sources = params.get("sources") or None
                if isinstance(sources, dict):
                    sources = [sources]
                path = str(_user_path(params.get("path", "")))
                success = await doc_service.create_pdf(
                    path,
                    params.get("title", "Document"),
                    body,
                    sources=sources,
                )
                if not success:
                    return {
                        "success": False,
                        "error": "PDF publication could not be verified",
                        "artifacts": [],
                    }
                return {"success": True, "result": path, "artifacts": [path]}

            elif action in ("search_web", "search_and_open"):
                try:
                    browser = ServiceContainer.get("browser_controller", default=None)
                    if browser:
                        receipt = await browser.search_and_open(params.get("query", ""), params.get("count", 3))
                        return {"success": receipt.success, "result": receipt.result, "receipt_id": receipt.receipt_id}
                except (ImportError, AttributeError) as exc:
                    # An adapter that RAISED is not an adapter that is
                    # missing, and the line below said the second about
                    # both.
                    return {
                        "success": False,
                        "error": f"Browser controller failed: {exc}",
                    }
                return {"success": False, "error": "Browser controller not available"}

            elif action == "search_images":
                try:
                    asset_handler = ServiceContainer.get("web_asset_handler", default=None)
                    if asset_handler:
                        results = await asset_handler.search_images(params.get("query", ""))
                        return {"success": bool(results), "result": results}
                except (ImportError, AttributeError) as exc:
                    # An adapter that RAISED is not an adapter that is
                    # missing, and the line below said the second about
                    # both.
                    return {
                        "success": False,
                        "error": f"Web asset handler failed: {exc}",
                    }
                return {"success": False, "error": "Web asset handler not available"}

            elif action == "download_image":
                try:
                    asset_handler = ServiceContainer.get("web_asset_handler", default=None)
                    if asset_handler:
                        path = await asset_handler.download_image(params.get("url", ""), params.get("save_dir", ""))
                        return {"success": bool(path), "result": path, "artifacts": [path] if path else []}
                except (ImportError, AttributeError) as exc:
                    # An adapter that RAISED is not an adapter that is
                    # missing, and the line below said the second about
                    # both.
                    return {
                        "success": False,
                        "error": f"Web asset handler failed: {exc}",
                    }
                return {"success": False, "error": "Web asset handler not available"}

            elif action == "set_wallpaper":
                try:
                    os_settings = ServiceContainer.get("os_settings", default=None)
                    if os_settings:
                        receipt = await os_settings.set_wallpaper(params.get("image_path", ""))
                        return {"success": receipt.success, "receipt_id": receipt.receipt_id}
                except (ImportError, AttributeError) as exc:
                    # An adapter that RAISED is not an adapter that is
                    # missing, and the line below said the second about
                    # both.
                    return {
                        "success": False,
                        "error": f"OS settings adapter failed: {exc}",
                    }
                return {"success": False, "error": "OS settings adapter not available"}

            elif action == "get_wallpaper":
                try:
                    os_settings = ServiceContainer.get("os_settings", default=None)
                    if os_settings:
                        path = await os_settings.get_wallpaper()
                        return {"success": bool(path), "result": path}
                except (ImportError, AttributeError) as exc:
                    # An adapter that RAISED is not an adapter that is
                    # missing, and the line below said the second about
                    # both.
                    return {
                        "success": False,
                        "error": f"OS settings adapter failed: {exc}",
                    }
                return {"success": False, "error": "OS settings adapter not available"}

            elif action == "get_screen_text":
                receipt = await host.get_screen_text()
                return {"success": receipt.success, "result": receipt.result, "receipt_id": receipt.receipt_id}

            elif action == "notify_user":
                engine = ServiceContainer.get("capability_engine", default=None)
                if not callable(getattr(engine, "execute", None)):
                    return {
                        "success": False, "input_dispatched": False, "retryable": False,
                        "error": "Notification capability is unavailable",
                    }
                outcome = await engine.execute(
                    action, params, {"origin": "mission_state", "source": "mission_state"},
                )
                if not isinstance(outcome, dict):
                    return {"success": False, "manual_reconciliation_required": True, "retryable": False}
                success = (outcome.get("ok") is True and outcome.get("delivered") is True
                           and not tool_requires_reconciliation(outcome))
                return {
                    "success": success,
                    "input_dispatched": outcome.get("input_dispatched"),
                    "manual_reconciliation_required": tool_requires_reconciliation(outcome),
                    "retryable": False,
                    "receipt_id": outcome.get("receipt_id"),
                    **({"result": outcome.get("message")} if success else {
                        "error": outcome.get("error") or "The desktop did not confirm the notification",
                    }),
                }

            elif action == "wait":
                await asyncio.sleep(float(params.get("seconds", 1.0)))
                return {"success": True}

            # ── Primitives the decomposer advertises to the planner ──────
            # task_decomposer's AVAILABLE PRIMITIVES block is the planner's
            # menu. Six entries on it had no handler here, so a plan that used
            # one failed with "Unknown action" on a step the planner had every
            # reason to believe existed. "Find 3 articles, read them, write a
            # synthesis" decomposes straight into extract_article and
            # summarize_sources — both advertised, neither executable.
            # tests/test_mission_primitives_are_executable.py holds the menu
            # and the executor to the same list.

            elif action == "extract_article":
                browser = ServiceContainer.get("browser_controller", default=None)
                if browser is None:
                    from core.capabilities.browser_controller import (
                        get_browser_controller,
                    )
                    browser = get_browser_controller()
                extract = await browser.extract_article_text(params.get("url", ""))
                body = getattr(extract, "body", "") or ""
                return {
                    "success": bool(body),
                    "result": {
                        "url": getattr(extract, "url", ""),
                        "title": getattr(extract, "title", ""),
                        "author": getattr(extract, "author", ""),
                        "date": getattr(extract, "date", ""),
                        "body": body,
                        "source_domain": getattr(extract, "source_domain", ""),
                        "word_count": getattr(extract, "word_count", 0),
                    },
                    "error": "" if body else "No article text could be extracted",
                }

            elif action == "summarize_sources":
                return await self._summarize_sources(params)

            elif action == "move_file":
                source = _user_path(params.get("source", ""))
                destination = _user_path(params.get("destination", ""))
                if not await asyncio.to_thread(source.exists):
                    return {"success": False, "input_dispatched": False, "error": f"Source not found: {source}"}
                gateway = get_file_write_gateway()
                await gateway.ensure_directory_async(
                    destination.parent, source="mission_state.move_file"
                )
                await gateway.move_path_async(
                    source, destination, source="mission_state.move_file"
                )
                moved = await asyncio.to_thread(destination.exists)
                return {
                    "success": moved,
                    "result": str(destination),
                    "artifacts": [str(destination)] if moved else [],
                }

            elif action == "click_at":
                receipt = await host.click_at(
                    int(params.get("x", 0)),
                    int(params.get("y", 0)),
                    params.get("button", "left"),
                )
                return {
                    "success": receipt.success,
                    "error": receipt.error,
                    "receipt_id": receipt.receipt_id,
                }

            elif action == "set_clipboard":
                clipboard = ServiceContainer.get("clipboard_manager", default=None)
                if clipboard is None:
                    from core.capabilities.clipboard_manager import (
                        get_clipboard_manager,
                    )
                    clipboard = get_clipboard_manager()
                ok = await clipboard.set(params.get("text", ""))
                return {
                    "success": bool(ok),
                    "error": "" if ok else "Could not write to the clipboard",
                }

            elif action == "paste":
                clipboard = ServiceContainer.get("clipboard_manager", default=None)
                if clipboard is None:
                    from core.capabilities.clipboard_manager import (
                        get_clipboard_manager,
                    )
                    clipboard = get_clipboard_manager()
                ok = await clipboard.paste()
                return {
                    "success": bool(ok),
                    "error": "" if ok else "Paste keystroke was not delivered",
                }

            else:
                return {"success": False, "input_dispatched": False, "error": f"Unknown action: {action}"}

        except (RuntimeError, OSError, TypeError, ValueError) as e:
            return {"success": False, "error": str(e)}

    @staticmethod
    async def _open_mission_url(url: str) -> dict[str, Any]:
        """Keep navigation and its outcome with the browser controller."""
        from core.capabilities.browser_controller import BrowserNavigationRefused
        from core.capabilities.host_automation import AutomationReceipt

        browser = ServiceContainer.peek("browser_controller", default=None)
        navigate = getattr(browser, "open_url", None)
        if not callable(navigate):
            return {"success": False, "input_dispatched": False, "retryable": False,
                    "error": "The browser navigation controller is unavailable"}
        try:
            receipt = await navigate(url)
            if not isinstance(receipt, AutomationReceipt) or receipt.action != "open_url":
                raise TypeError("browser navigation returned no matching receipt")
            return {
                "success": receipt.success, "receipt_id": receipt.receipt_id, "error": receipt.error,
                **{key: receipt.evidence[key] for key in (
                    "input_dispatched", "retryable", "manual_reconciliation_required",
                ) if key in receipt.evidence},
            }
        except BrowserNavigationRefused as exc:
            return {"success": False, "input_dispatched": False, "retryable": False, "error": str(exc)}
        except (AttributeError, ImportError, RuntimeError, OSError, TypeError, ValueError) as exc:
            record_degradation("mission_state.browser_navigation", exc)
            return {"success": False, "manual_reconciliation_required": True, "retryable": False,
                    "error": "The browser controller did not confirm this navigation"}

    async def _summarize_sources(self, params: dict[str, Any]) -> dict[str, Any]:
        """Make a report of the source material bound by the mission graph."""
        from core.capabilities.source_summarizer import SourceEntry, get_source_summarizer

        sources = [
            SourceEntry(
                url=source.get("url", ""), title=source.get("title", ""),
                body=source["body"], author=source.get("author", ""),
                domain=source.get("source_domain", ""),
            )
            for source in params.get("sources", ())
        ]
        if not sources:
            return {
                "success": False, "input_dispatched": False, "retryable": False,
                "error": "No completed source extraction feeds this step",
            }
        summarizer = ServiceContainer.get("source_summarizer", default=None) or get_source_summarizer()
        report = await summarizer.summarize_sources(
            sources,
            str(params.get("instruction") or "Review the extracted sources"),
            params.get("target_words", 500),
            per_source_chars=params.get("per_source_chars", 6000),
            include_opinion=params.get("include_opinion") is True,
        )
        if not any(row.excerpt_words for row in report.coverage):
            return {
                "success": False, "input_dispatched": False, "retryable": False,
                "error": "No extractable text fit the requested source budget",
            }
        return {
            "success": True,
            "result": {
                "text": report.summary,
                "sources": report.sources,
                "source_count": len(report.sources),
                "summary_kind": report.kind,
                "source_coverage": [asdict(row) for row in report.coverage],
            },
        }

    async def _verify_node(self, node: TaskNode) -> bool:
        """Run post-action verification for a node."""
        try:
            from core.capabilities.post_action_verifier import VerificationResult
            if node.verification == "true" or not node.verification:
                result = VerificationResult.not_requested(node.verification, node.verification_args)
                node.verification_result = result.to_dict()
                return True
            verifier = ServiceContainer.get("post_action_verifier", default=None)
            if verifier is None:
                from core.capabilities.post_action_verifier import get_post_action_verifier
                verifier = get_post_action_verifier()

            result = await verifier.verify(node.verification, node.verification_args)
            if not isinstance(result, VerificationResult):
                raise TypeError("Verifier returned no typed observation")
            node.verification_result = result.to_dict()
            return result.success
        except (ImportError, AttributeError, RuntimeError, OSError, TypeError, ValueError) as e:
            record_degradation("mission_state.verify", e)
            logger.debug("Verification failed for %s: %s", node.task_id, e)
            node.verification_result = {
                "predicate": node.verification,
                "success": False,
                "checked": False,
                "infrastructure_failed": True,
                "conclusive_success": False,
                "outcome": "unavailable",
                "evidence": f"Verifier unavailable: {e}",
            }
            return False

    async def _complete_mission(self, mission: Mission) -> None:
        """Mark a mission as complete and generate proof bundle."""
        if mission.graph is None or not mission.graph.is_complete:
            return

        previous_status = mission.status
        previous_error = mission.error_summary
        previous_completion = mission.completed_at
        if mission.graph.is_successful:
            mission.status = MissionStatus.COMPLETED
            mission.narration_log.append("✓ Mission completed successfully")
        else:
            mission.status = MissionStatus.FAILED
            mission.error_summary = mission.graph.get_failure_summary()
            mission.narration_log.append(f"✗ Mission failed: {mission.error_summary[:100]}")

        mission.completed_at = time.time()
        try:
            cancellation = await self._checkpoint_mission(mission)
        except (sqlite3.Error, RuntimeError, OSError, TypeError, ValueError):
            mission.status = previous_status
            mission.error_summary = previous_error
            mission.completed_at = previous_completion
            mission.narration_log.pop()
            raise
        if cancellation is not None:
            raise cancellation

        # Log to LifeTrace
        event_type = "mission_complete" if mission.status == MissionStatus.COMPLETED else "mission_failed"
        self._log_to_life_trace(event_type, mission.mission_id, {
            "objective": mission.objective[:200],
            "status": mission.status.value,
            "steps_completed": mission.graph.completed_steps,
            "steps_total": mission.graph.total_steps,
            "duration_s": round(mission.completed_at - mission.created_at, 1),
        })

        logger.info(
            "Mission %s: %s — %d/%d steps",
            mission.status.value, mission.mission_id,
            mission.graph.completed_steps, mission.graph.total_steps,
        )

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    def get_mission(self, mission_id: str) -> Mission | None:
        return self._active_missions.get(mission_id)

    def list_active_missions(self) -> list[Mission]:
        return [m for m in self._active_missions.values()
                if m.status in (MissionStatus.PLANNING, MissionStatus.ACTIVE, MissionStatus.PAUSED)]

    def list_all_missions(self, limit: int = 50) -> list[dict[str, Any]]:
        """List all missions from SQLite."""
        if not self._conn:
            return []
        try:
            cursor = self._conn.execute(
                "SELECT mission_id, objective, status, created_at, updated_at, completed_at "
                "FROM missions ORDER BY created_at DESC LIMIT ?",
                (limit,)
            )
            return [
                {"mission_id": r[0], "objective": r[1], "status": r[2],
                 "created_at": r[3], "updated_at": r[4], "completed_at": r[5]}
                for r in cursor.fetchall()
            ]
        except sqlite3.Error:
            return []

    def get_mission_proof(self, mission_id: str) -> dict[str, Any] | None:
        """Get proof bundle for a mission."""
        mission = self._active_missions.get(mission_id)
        if mission and mission.graph:
            return mission.graph.get_proof_bundle()
        return None

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    async def _checkpoint_mission(self, mission: Mission) -> asyncio.CancelledError | None:
        """Settle the write before the mission's owner can release its turn."""
        settled = await drain_owned_awaitable(
            asyncio.to_thread(self._persist_mission, mission),
            name="mission_state.checkpoint", owner="mission_state",
        )
        settled.task.result()
        return settled.cancellation

    async def _checkpoint_mission_or_cancel(self, mission: Mission) -> None:
        cancellation = await self._checkpoint_mission(mission)
        if cancellation is not None:
            raise cancellation

    def _persist_mission(self, mission: Mission) -> None:
        """Save mission state to SQLite."""
        if not self._conn:
            raise RuntimeError("Mission persistence is not open")
        try:
            graph_json = mission.graph.to_json() if mission.graph else ""
            narration_json = json.dumps(mission.narration_log[-50:])
            # Each writer owns its transaction. A failure in another worker
            # cannot roll back this write on the shared read connection.
            with connecting(sqlite3.connect(str(self._db_path))) as write:
                write.execute(
                    "INSERT OR REPLACE INTO missions "
                    "(mission_id, objective, status, source, priority, graph_json, "
                    "narration_json, error_summary, created_at, updated_at, completed_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        mission.mission_id, mission.objective, mission.status.value,
                        mission.source, mission.priority, graph_json,
                        narration_json, mission.error_summary,
                        mission.created_at, time.time(), mission.completed_at,
                    ),
                )
        except sqlite3.Error as e:
            self._storage_health = ComponentHealth(0.0, f"mission checkpoint write failed: {type(e).__name__}").at_sample()
            record_degradation("mission_state.persist", e)
            raise
        self._storage_health = ComponentHealth(1.0, "mission checkpoint write committed").at_sample()

    def observe_health(self) -> ComponentHealth:
        return self._storage_health

    def _log_to_life_trace(self, event_type: str, mission_id: str, data: dict[str, Any]) -> None:
        try:
            from core.runtime.life_trace import get_life_trace
            get_life_trace().record(
                event_type=event_type,
                origin="mission_state",
                action_taken={"mission_id": mission_id},
                result=data,
            )
        except (ImportError, AttributeError, RuntimeError) as exc:
            # The life trace is the record of what the mission did. A write
            # that does not land leaves no other trace of itself.
            record_degradation(
                "mission_state.life_trace",
                exc,
                severity="warning",
                action="continued the mission without recording this event",
            )

    def update_mission_status(self, mission_id: str, status: MissionStatus) -> None:
        mission = self._active_missions.get(mission_id)
        if mission:
            if mission_id in self._advancing:
                raise RuntimeError("the mission already has an active owner")
            mission.status = status
            mission.updated_at = time.time()
            self._persist_mission(mission)

    def get_status(self) -> dict[str, Any]:
        active = [m for m in self._active_missions.values() if m.status == MissionStatus.ACTIVE]
        return {
            "total_missions": len(self._active_missions),
            "active": len(active),
            "active_missions": [
                {"id": m.mission_id, "objective": m.objective[:60], "progress": m.graph.get_progress() if m.graph else {}}
                for m in active[:5]
            ],
        }


# ---------------------------------------------------------------------------
# Singleton
# ---------------------------------------------------------------------------

_instance: MissionState | None = None


def get_mission_state() -> MissionState:
    global _instance
    if _instance is None:
        _instance = MissionState()
    return _instance


def close_mission_state() -> dict[str, object]:
    """Close the singleton without constructing it during root teardown."""

    if _instance is None:
        return {"clean": True, "closed": False, "reason": "not_initialized"}
    try:
        _instance.close()
    except (OSError, RuntimeError, sqlite3.Error) as exc:
        return {
            "clean": False,
            "closed": False,
            "error": f"{type(exc).__name__}: {exc}",
        }
    return {"clean": True, "closed": True}


__all__ = [
    "MissionState",
    "Mission",
    "MissionStatus",
    "close_mission_state",
    "get_mission_state",
]
