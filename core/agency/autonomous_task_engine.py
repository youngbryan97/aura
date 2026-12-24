from __future__ import annotations

import asyncio
import inspect
import json
import logging
import re
import sqlite3
import time
import uuid
from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from enum import Enum
from itertools import count
from pathlib import Path
from typing import Any

from core.agency.capability_system import get_capability_manager
from core.agency.safety_registry import get_safety_registry
from core.agency.task_recovery import current_task_scope
from core.agency.task_result_bindings import (
    AttributedSourceText,
    NamedText,
    ObservedFileText,
    ResultBinding,
    ResultPort,
    ResultTransform,
    checked_floor_source_text,
    local_corpus_source_text,
    observed_file_text,
    output_digest,
    port_among,
    registered_result_input,
    registered_result_port,
    search_source_text,
)
from core.config import config
from core.conversation.word_markers import names_any
from core.runtime.atomic_writer import atomic_write_text
from core.runtime.errors import record_degradation
from core.runtime.executors import run_durable_receipt_io, run_durable_receipt_io_sync
from core.runtime.flags import FlagKind, declare
from core.runtime.service_access import resolve_orchestrator
from core.runtime.skill_contract import SkillStatus
from core.runtime.skill_task_bridge import (
    looks_like_multi_step_skill_request,
    normalize_matched_skills,
)
from core.runtime.tool_result_contracts import (
    tool_execution_outcome,
    tool_receipt_is_unconfirmed,
    tool_requires_reconciliation,
    undispatched_tool_deferral,
)
from core.runtime.what_runs_before_what import AStep, TheOrder
from core.skills.action_scope import within_scope

logger = logging.getLogger("Aura.TaskEngine")
_ADVISORY_TASK_TOOLS = frozenset({"think"})
_BOUND_RESULT_BYTES = 64 * 1024
_PERSISTED_ERROR_CHARS = 1200

# ── Data structures ──────────────────────────────────────────────────────────



#: A self-set goal without a compiled plan can continue through its own-time
#: route. Its native reader must supply a specific way of working it.
HER_GOALS_WORKED_BY_HER = declare("AURA_HER_GOALS_WORKED_BY_HER", kind=FlagKind.BOOL, default=True,
                                  description="Let the own-time reader resolve a self-set goal without a compiled plan",
                                  owner="core.agency.autonomous_task_engine")

#: What a step that only reads has to come to. Nothing is changed by it, so there is no effect to observe and no receipt:
#: what it can show is its answer. To 19 December 2026 such a step was asked for the verified evidence of an act, which no
#: reading gives, so the clock told the time and the plan was said to have failed.
IT_ANSWERED = "The registered operation answered in the form it declares."


class StepStatus(Enum):
    PENDING = "pending"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    SKIPPED = "skipped"
    ROLLED_BACK = "rolled_back"
    RECONCILIATION_REQUIRED = "reconciliation_required"


class TaskExecutionDeferred(RuntimeError):
    """Execution admission was postponed without consuming a task attempt."""

    def __init__(self, reason: str):
        self.reason = str(reason or "execution_admission_deferred")[:240]
        super().__init__(self.reason)


def _persistable_context(context: Any) -> dict[str, Any]:
    """Plan context reduced to what can survive a restart.

    LIVE DEFECT, 2026-08-10. Aura's autonomous action lane died on every
    self-chosen objective with:

        TypeError: Object of type RobustOrchestrator is not JSON serializable

    ``overt_action_loop`` puts a live orchestrator handle into the governance
    context so actuators can reach capabilities, then hands that same dict to
    the task engine as the plan's context. ``to_runtime_dict`` copied it
    verbatim into the persisted payload, so the plan file could never be
    written. The engine is on the fail-closed list, so a durability failure
    the code explicitly intends to survive escalated to CRITICAL SERVICE
    FAILURE and took the objective — and overt_action_loop with it — down.

    A live in-process handle is not restorable from a file: on reload it
    would be a dangling reference to an object from a dead process. The
    honest persisted form is a note that it was present, so a resumed plan
    can tell "this key was dropped at persistence" apart from "this key was
    never set". The in-memory plan keeps the real handle; only the durable
    copy is reduced.
    """
    if not isinstance(context, Mapping):
        return {}
    persistable: dict[str, Any] = {}
    for key, value in context.items():
        name = str(key)
        try:
            json.dumps(value)
        except (TypeError, ValueError):
            persistable[name] = f"<dropped_at_persistence:{type(value).__name__}>"
            continue
        persistable[name] = value
    return persistable


def _read_history_fits(attempts: list[dict[str, str]]) -> bool:
    """Give the retained read history the same size budget as a bound result."""
    return len(json.dumps(attempts, separators=(",", ":"))) <= _BOUND_RESULT_BYTES


@dataclass
class TaskStep:
    """One atomic step in a task plan."""

    step_id: str
    description: str  # What to do in natural language
    tool: str  # Tool name to invoke
    args: dict[str, Any]  # Tool arguments
    success_criterion: str  # Natural language: "the result contains X"
    rollback_action: str | None = None  # Tool call to undo this step (or None)
    rollback_args: dict[str, Any] = field(default_factory=dict)
    depends_on: list[str] = field(default_factory=list)
    parallel_safe: bool = False

    # Runtime state
    status: StepStatus = StepStatus.PENDING
    attempts: int = 0
    raw_result: Any = None
    verified: bool = False
    error: str | None = None
    result_summary: str | None = None
    started_at: float | None = None
    completed_at: float | None = None
    read_only_at_dispatch: bool | None = None
    result_bindings: dict[str, ResultBinding] = field(default_factory=dict)
    observed_outputs: dict[str, Any] = field(default_factory=dict)
    observed_output_ports: dict[str, str] = field(default_factory=dict)
    observed_output_digest: str = ""
    observed_input_digests: dict[str, str] = field(default_factory=dict)
    bound_operation_digest: str = ""
    inquiry_source: str = ""
    bound_transform_digest: str = ""
    #: The words of the request this step is for, where its planner read them there.
    asked: str = ""
    #: The ability ran, and what was asked is still not known: it failed at it, ran out of time, or found nothing. A step
    #: that was refused, or never reached its ability, has not come to nothing, and nothing is tried in its place.
    came_to_nothing: bool = False

    def to_dict(self) -> dict:
        return {
            "step_id": self.step_id,
            "description": self.description,
            "tool": self.tool,
            "args": self.args,
            "result_bindings": {name: asdict(binding) for name, binding in self.result_bindings.items()},
            "depends_on": list(self.depends_on),
            "parallel_safe": self.parallel_safe,
            "success_criterion": self.success_criterion,
            "status": self.status.value,
            "attempts": self.attempts,
            "verified": self.verified,
            "error": self.error,
        }

    def to_runtime_dict(self) -> dict[str, Any]:
        payload = self.to_dict()
        payload["error"] = str(self.error or "")[:1200] or None
        payload.update(
            {
                "rollback_action": self.rollback_action,
                "rollback_args": dict(self.rollback_args or {}),
                "raw_result": self.raw_result,
                "result_summary": (str(self.result_summary or "") if self.inquiry_source else str(self.result_summary or "")[:2400]) or None,
                "started_at": self.started_at,
                "completed_at": self.completed_at,
                "read_only_at_dispatch": self.read_only_at_dispatch,
                "observed_outputs": self.observed_outputs,
                "observed_output_ports": self.observed_output_ports,
                "observed_output_digest": self.observed_output_digest,
                "observed_input_digests": self.observed_input_digests,
                "bound_operation_digest": self.bound_operation_digest,
                "inquiry_source": self.inquiry_source,
                "bound_transform_digest": self.bound_transform_digest,
                "asked": self.asked,
                "came_to_nothing": self.came_to_nothing,
            }
        )
        return payload

    @classmethod
    def from_runtime_dict(cls, payload: dict[str, Any]) -> TaskStep:
        raw_status = str(
            payload.get("status", StepStatus.PENDING.value) or StepStatus.PENDING.value
        )
        try:
            status = StepStatus(raw_status)
        except (RuntimeError, AttributeError, TypeError, ValueError):
            status = StepStatus.PENDING
        return cls(
            step_id=str(payload.get("step_id", "") or ""),
            description=str(payload.get("description", "") or ""),
            tool=str(payload.get("tool", "") or ""),
            args=dict(payload.get("args", {}) or {}),
            success_criterion=str(payload.get("success_criterion", "") or ""),
            rollback_action=str(payload.get("rollback_action", "") or "") or None,
            rollback_args=dict(payload.get("rollback_args", {}) or {}),
            depends_on=list(payload.get("depends_on", []) or []),
            result_bindings={name: ResultBinding(**binding)
                             for name, binding in payload.get("result_bindings", {}).items()},
            observed_outputs=dict(payload.get("observed_outputs") or {}),
            observed_output_ports=dict(payload.get("observed_output_ports") or {}),
            observed_output_digest=str(payload.get("observed_output_digest") or ""),
            observed_input_digests=dict(payload.get("observed_input_digests") or {}),
            bound_operation_digest=str(payload.get("bound_operation_digest") or ""),
            inquiry_source=str(payload.get("inquiry_source") or ""),
            bound_transform_digest=str(payload.get("bound_transform_digest") or ""),
            asked=str(payload.get("asked") or ""),
            came_to_nothing=payload.get("came_to_nothing") is True,
            parallel_safe=payload.get("parallel_safe") is True,
            status=status,
            attempts=int(payload.get("attempts", 0) or 0),
            raw_result=payload.get("raw_result"),
            verified=payload.get("verified") is True,
            error=str(payload.get("error", "") or "") or None,
            result_summary=str(payload.get("result_summary", "") or "") or None,
            started_at=payload.get("started_at"),
            completed_at=payload.get("completed_at"),
            read_only_at_dispatch=(
                payload["read_only_at_dispatch"] if isinstance(payload.get("read_only_at_dispatch"), bool) else None
            ),
        )


@dataclass
class TaskPlan:
    """Complete execution plan for a goal."""

    plan_id: str
    goal: str
    steps: list[TaskStep]
    trace_id: str  # Observability Fix 5.2
    context: dict[str, Any] = field(default_factory=dict)
    token_id: str | None = None  # Associated CapabilityToken
    is_shadow: bool = False  # If true, no side effects
    requires_approval: bool = False  # If high cost/complexity
    created_at: float = field(default_factory=lambda: time.time())
    completed_at: float | None = None
    status: str = "pending"
    final_result: str | None = None
    exhausted_reads: list[dict[str, str]] = field(default_factory=list)
    _read_only_schedule: bool = field(default=False, init=False, repr=False, compare=False)

    def _dependency_order(self) -> TheOrder:
        order = TheOrder(self.plan_id)
        for step in self.steps:
            if not step.step_id:
                raise ValueError("A step has no identifier")
            order.add(AStep(step.step_id, requires=tuple(step.depends_on)))
        return order

    def _settled_ids(self, candidates: set[str]) -> set[str]:
        if not candidates:
            return set()
        try:
            order = self._dependency_order()
            needed = order.edges()
            settled: set[str] = set()
            for key in order.sequence():
                if key in candidates and needed[key] <= settled:
                    settled.add(key)
        except ValueError:
            return set()
        return settled

    @property
    def succeeded_steps(self) -> list[TaskStep]:
        settled = self._settled_ids({step.step_id for step in self.steps
                                    if step.status == StepStatus.SUCCEEDED and step.verified and step.tool not in _ADVISORY_TASK_TOOLS})
        return [step for step in self.steps if step.step_id in settled]

    @property
    def all_complete(self) -> bool:
        return all(s.status in (StepStatus.SUCCEEDED, StepStatus.SKIPPED) for s in self.steps)

    @property
    def all_succeeded(self) -> bool:
        """Every step actually SUCCEEDED — skipped/pending do not count.

        ``all_complete`` treats a SKIPPED step as done, which is right for
        "no more work to do" but wrong for "the goal was achieved": a plan
        that skipped its load-bearing step did not succeed.
        """
        return bool(self.steps) and len(self.succeeded_steps) == len(self.steps)

    @property
    def requires_reconciliation(self) -> bool:
        return any(step.status == StepStatus.RECONCILIATION_REQUIRED for step in self.steps)

    @property
    def any_failed(self) -> bool:
        return any(s.status == StepStatus.FAILED for s in self.steps)

    def to_runtime_dict(self) -> dict[str, Any]:
        return {
            "plan_id": self.plan_id,
            "goal": self.goal,
            "steps": [step.to_runtime_dict() for step in self.steps],
            "trace_id": self.trace_id,
            "context": _persistable_context(self.context),
            "token_id": self.token_id,
            "is_shadow": self.is_shadow,
            "requires_approval": self.requires_approval,
            "created_at": self.created_at,
            "completed_at": self.completed_at,
            "status": self.status,
            "final_result": self.final_result,
            "exhausted_reads": [dict(attempt) for attempt in self.exhausted_reads],
        }

    @classmethod
    def from_runtime_dict(cls, payload: dict[str, Any]) -> TaskPlan:
        exhausted_reads = payload.get("exhausted_reads", [])
        if not isinstance(exhausted_reads, list) or any(
            not isinstance(attempt, dict) or attempt.keys() != {"asked", "tool", "why"}
            or any(not isinstance(value, str) or not value for value in attempt.values())
            or len(attempt["why"]) > _PERSISTED_ERROR_CHARS
            for attempt in exhausted_reads
        ) or not _read_history_fits(exhausted_reads):
            raise ValueError("Invalid saved read attempts")
        return cls(
            plan_id=str(payload.get("plan_id", "") or ""),
            goal=str(payload.get("goal", "") or ""),
            steps=[
                TaskStep.from_runtime_dict(item)
                for item in list(payload.get("steps", []) or [])
                if isinstance(item, dict)
            ],
            trace_id=str(payload.get("trace_id", "") or ""),
            context=dict(payload.get("context", {}) or {}),
            token_id=str(payload.get("token_id", "") or "") or None,
            is_shadow=bool(payload.get("is_shadow", False)),
            requires_approval=bool(payload.get("requires_approval", False)),
            created_at=float(payload.get("created_at", time.time()) or time.time()),
            completed_at=payload.get("completed_at"),
            status=str(payload.get("status", "pending") or "pending"),
            final_result=str(payload.get("final_result", "") or "") or None,
            exhausted_reads=[dict(attempt) for attempt in exhausted_reads],
        )


@dataclass
class TaskResult:
    """Final result of task execution."""

    plan_id: str
    goal: str
    succeeded: bool
    summary: str
    trace_id: str  # Observability Fix 5.2
    steps_completed: int
    steps_total: int
    evidence: list[str] = field(default_factory=list)
    duration_s: float = 0.0
    deferred_reason: str = ""
    completion_status: SkillStatus | None = None
    resume_plan_id: str = ""
    manual_reconciliation_required: bool = False


# ── The Engine ────────────────────────────────────────────────────────────────


def _normalize_origin(origin: Any) -> str:
    return str(origin or "").strip().lower().replace("-", "_")


def _extract_url(goal: str) -> str:
    match = re.search(r"https?://[^\s<>\"')\]]+", str(goal or ""))
    return match.group(0) if match else ""


def _argument_is_supplied(args: dict[str, Any], name: str) -> bool:
    if name not in args or args[name] is None:
        return False
    return not isinstance(args[name], str) or bool(args[name].strip())


def _matched_skills_from_context(context: dict[str, Any] | None) -> list[str]:
    if not isinstance(context, dict):
        return []
    return normalize_matched_skills(context.get("matched_skills"))


def _came_to_nothing(result: Any) -> bool:
    """Whether an ability that ran fell short of what was asked, by its own account.

    What shows that it ran is the count of its attempts, which the capability engine writes only after it has used an ability.
    A refusal by her Will or any other gate comes back without one. An ability can refuse as well, and says so with a status
    of its own; only one that says plainly that it failed, or that it found nothing, is taken to have come to nothing."""
    from core.runtime.skill_contract import SkillStatus
    from core.skills.what_every_skill_gives_back import found_nothing

    if not isinstance(result, Mapping) or "retries" not in result:
        return False
    if found_nothing(dict(result)):
        return True
    status = str(getattr(result.get("status"), "value", result.get("status")) or "").casefold()
    return result.get("ok") is False and status in {"", "error", "failed", "failure", "timeout", SkillStatus.FAILED_RECOVERABLE,
                                                    SkillStatus.FAILED_FATAL}


def _not_planned(engine: Any, goal: str, plan_id: str, context: dict | None, why: str) -> TaskPlan:
    """A grounded goal's deterministic plan where it has one; else no steps, and why. Not one `think` step with the goal
    as its prompt and any reply a success: to 19 October 2026, 203 of 209 plans "complete. Success=True (1/1 steps)",
    their goals "[SWARM PROTOCOL: You are 'The Architect'..." and "[SYSTEM ROLE: THE ADVERSARY]"."""
    if engine._requires_grounded_action(goal, context):
        fallback = engine._build_grounded_fallback_plan(goal, plan_id, context)
        if fallback is not None:
            logger.info("TaskEngine: deterministic grounded plan for '%s' (%s)", goal[:60], why[:80])
            return fallback
    return TaskPlan(plan_id=plan_id, goal=goal, steps=[], trace_id="", context={**dict(context or {}), "not_planned": why[:200]})


def _her_own_goal(context: dict | None) -> bool:
    """A goal she set herself: an initiative of hers, started by her own action loop."""
    context = dict(context or {})
    return context.get("requested_by") == "aura" and isinstance(context.get("initiative"), dict)


async def _worked_by_her(goal: str, plan_id: str, trace_id: str) -> TaskResult:
    from core.agency.her_goal_at_work import work_as_task

    return await work_as_task(goal, plan_id, trace_id)


from .task_fallback_plans import _BuildsAPlanWithoutTheModel


class AutonomousTaskEngine(_BuildsAPlanWithoutTheModel):
    """
    Reliable multi-step autonomous task execution.

    Handles:
      - Grounded plan construction and dependency validation
      - Step-level verification (not just "did it run" but "did it succeed")
      - Receipt-gated retries after a confirmed pre-dispatch failure
      - Rollback of completed steps on irrecoverable failure
      - Progress reporting via state.cognition.active_goals
      - Parallel execution of independent steps
    """

    MAX_RETRIES = 3
    #: Who asked for a step, and under what: the engine gives these to a tool, and nothing in a step can.
    NOT_A_STEP_S_TO_SAY = frozenset({"origin", "payload_context"})
    MAX_STEPS = 12  # Cap plan complexity
    STEP_TIMEOUT = 60.0  # Per-step timeout

    APPROVAL_TIMEOUT = 300.0  # 5 minutes to approve before auto-reject
    MAX_PARALLEL_STEPS = 4
    MAX_RESULT_CHARS = 1200
    MAX_BOUND_RESULT_BYTES = _BOUND_RESULT_BYTES
    MAX_PERSISTED_ERROR_CHARS = _PERSISTED_ERROR_CHARS
    TERMINAL_PLAN_STATUSES = frozenset({"succeeded", "failed", "partial", "rejected"})
    NON_EXECUTING_TOOLS = _ADVISORY_TASK_TOOLS
    TECHNICAL_FACT_HINTS = (
        "def ",
        "class ",
        ".py",
        ".ts",
        ".tsx",
        ".js",
        ".jsx",
        "function ",
        "method ",
        "module ",
        "endpoint",
        "api ",
        "schema ",
    )
    DESKTOP_TOOL_PREFERENCES = (
        "computer_use",
        "os_manipulation",
        "sovereign_vision",
        "sovereign_terminal",
    )
    LEARNING_BUNDLE_INTRO_MARKERS = (
        "i have some suggestions",
        "places to start",
        "journey to life",
        "understanding yourself",
        "understanding us",
        "learn about humans",
        "general education",
        "science education",
        "tv shows and movies about artificial intelligence",
        "uploaded intelligence",
    )
    LEARNING_BUNDLE_SECTION_MARKERS = (
        "learn about humans",
        "general education",
        "science education",
        "tv shows and movies",
        "sci-fi",
        "ai media",
    )

    def __init__(self, kernel: Any):
        self.kernel = kernel
        self._active_plans: dict[str, TaskPlan] = {}
        self._plan_snapshot_sequence = count(1)
        self._committed_plan_snapshot = 0
        self._persist_path = (
            Path(config.paths.data_dir) / "runtime" / "task_engine_active_plans.json"
        )
        self._tool_registry: dict[str, Callable] = {}
        self._capability_manager = get_capability_manager()
        self._safety_registry = get_safety_registry()
        self._approval_events: dict[str, asyncio.Event] = {}
        self._register_default_tools()
        self._load_persisted_active_plans()

    @staticmethod
    def _record_coding_execution(callback_name: str, **kwargs: Any) -> None:
        try:
            from core.runtime.coding_session_memory import get_coding_session_memory

            recorder = get_coding_session_memory()
            callback = getattr(recorder, callback_name, None)
            if callable(callback):
                callback(**kwargs)
        except (ImportError, AttributeError, RuntimeError) as exc:
            record_degradation("autonomous_task_engine", exc)
            logger.debug(
                "TaskEngine: coding execution recording skipped (%s): %s", callback_name, exc
            )



    @classmethod
    def _context_origin(cls, context: dict[str, Any] | None) -> str:
        if not isinstance(context, dict):
            return ""
        for candidate in (
            context.get("origin"),
            context.get("intent_source"),
            context.get("request_origin"),
        ):
            normalized = _normalize_origin(candidate)
            if normalized:
                return normalized
        return ""

    @staticmethod
    def _callable_accepts_kwarg(tool_fn: Callable[..., Any], name: str) -> bool:
        try:
            signature = inspect.signature(tool_fn)
        # not a failure: a callable whose signature cannot be read is not one this can
        # prove accepts the keyword, and False refuses.
        except (TypeError, ValueError):
            return False
        for parameter in signature.parameters.values():
            if parameter.kind == inspect.Parameter.VAR_KEYWORD:
                return True
            if parameter.name == name:
                return True
        return False

    @staticmethod
    def _required_callable_parameters(tool_fn: Callable[..., Any]) -> list[inspect.Parameter]:
        """Return required caller-owned fields declared by a registered tool."""
        try:
            signature = inspect.signature(tool_fn)
        except (TypeError, ValueError):
            return []
        return [
            parameter
            for parameter in signature.parameters.values()
            if parameter.name not in AutonomousTaskEngine.NOT_A_STEP_S_TO_SAY
            and parameter.default is inspect.Parameter.empty
            and parameter.kind
            in {
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.KEYWORD_ONLY,
            }
        ]


    def _plan_argument_errors(self, plan: TaskPlan) -> list[str]:
        """Check required inputs of pending steps against registered adapters."""
        errors: list[str] = []
        for step in plan.steps:
            tool = getattr(self, "_tool_registry", {}).get(step.tool)
            if tool is None or step.inquiry_source or step.status != StepStatus.PENDING:
                continue
            missing = [
                parameter.name for parameter in self._required_callable_parameters(tool)
                if parameter.name not in step.result_bindings and not _argument_is_supplied(step.args, parameter.name)
            ]
            if missing:
                errors.append(f"{step.step_id or step.tool}:{step.tool}:{','.join(missing)}")
        return errors

    @staticmethod
    def _tool_result_deferral_reason(result: Any) -> str:
        if not isinstance(result, dict):
            return ""
        if result.get("deferred") is not True and result.get("status") not in ("deferred", "deferred_by_executive"):
            return ""
        return str(
            result.get("reason")
            or result.get("message")
            or result.get("error")
            or "execution_admission_deferred"
        )[:240]

    def _snapshot_active_plans(self) -> tuple[int, dict[str, Any]]:
        generation = next(self._plan_snapshot_sequence)
        payload = {
            "updated_at": time.time(),
            "plans": [plan.to_runtime_dict() for plan in self._active_plans.values()],
        }
        return generation, deepcopy(payload)

    def _persist_active_plans(self, generation: int, payload: dict[str, Any]) -> bool:
        if generation <= self._committed_plan_snapshot:
            return False
        atomic_write_text(self._persist_path, json.dumps(payload, indent=2), require_sync=True)
        self._committed_plan_snapshot = generation
        return True

    @staticmethod
    def _report_plan_persistence_failure(exc: Exception) -> bool:
        record_degradation(
            "autonomous_task_engine",
            exc,
            severity="warning",
            action="kept the plan in memory after durable persistence failed",
            enforce_failure_policy=False,
        )
        return False

    def _persist_active_plans_sync(self) -> bool:
        """Persist plans for synchronous recovery and approval callers."""
        try:
            return run_durable_receipt_io_sync(
                self._persist_active_plans, *self._snapshot_active_plans(), label="task_plan.persist",
            )
        except (OSError, RuntimeError, AttributeError, TypeError, ValueError) as exc:
            return self._report_plan_persistence_failure(exc)

    async def _persist_active_plans_async(self) -> bool:
        """Publish a detached plan snapshot on the shared durable writer."""
        try:
            return await run_durable_receipt_io(
                self._persist_active_plans, *self._snapshot_active_plans(), label="task_plan.persist",
            )
        except (OSError, RuntimeError, AttributeError, TypeError, ValueError) as exc:
            return self._report_plan_persistence_failure(exc)

    async def _persist_plan_state(self, plan: TaskPlan) -> bool:
        active_plans = getattr(self, "_active_plans", None)
        registered = isinstance(active_plans, dict) and plan.plan_id in active_plans
        if registered:
            active_plans[plan.plan_id] = plan
        durable = await self._persist_active_plans_async()
        return registered and durable

    def _normalize_loaded_plan(self, plan: TaskPlan) -> TaskPlan:
        plan.context = dict(plan.context or {})
        plan.context["recovered_after_restart"] = True
        for step in plan.steps:
            if step.status in {
                StepStatus.SUCCEEDED, StepStatus.SKIPPED, StepStatus.ROLLED_BACK, StepStatus.RECONCILIATION_REQUIRED,
            }:
                continue
            could_have_dispatched = step.status in {StepStatus.RUNNING, StepStatus.FAILED} or (
                step.attempts > 0 and step.started_at is not None
            )
            if could_have_dispatched and not self._interrupted_read_can_resume(plan, step):
                step.status = StepStatus.RECONCILIATION_REQUIRED
                step.verified = False
                step.error = "Interrupted action may have dispatched. Reconcile its effect before resuming."
                continue
            previous = str(step.error or "").strip()
            prefix = "Interrupted before completion. Previous state: "
            while previous.startswith(prefix):
                previous = previous[len(prefix) :].strip()
            if previous == "Interrupted before this step could be fully verified.":
                previous = ""
            interruption_note = (
                f"{prefix}{previous}"
                if previous
                else "Interrupted before this step could be fully verified."
            )[: self.MAX_PERSISTED_ERROR_CHARS]
            step.status = StepStatus.PENDING
            step.verified = False
            step.error = interruption_note
            step.completed_at = None
        plan.status = "interrupted"
        return plan

    def _interrupted_read_can_resume(self, plan: TaskPlan, step: TaskStep) -> bool:
        if step.read_only_at_dispatch is not True:
            return False
        if not step.bound_operation_digest:
            return self._tool_is_read_only(step.tool)
        try:
            return within_scope(self._verify_bound_operation(plan, step, step.args), "read_only")
        except ValueError:
            return False

    def _load_persisted_active_plans(self) -> None:
        try:
            if not self._persist_path.exists():
                return
            raw = json.loads(self._persist_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
            # OSError included: a permission/IO error reading the plan file
            # must degrade to "no restored plans", never crash init.
            record_degradation("autonomous_task_engine", exc)
            logger.debug("TaskEngine: persisted active plan load skipped: %s", exc)
            return

        restored: dict[str, TaskPlan] = {}
        for item in list(raw.get("plans", []) or []):
            if not isinstance(item, dict):
                continue
            try:
                plan = TaskPlan.from_runtime_dict(item)
            except (RuntimeError, AttributeError, TypeError, ValueError) as exc:
                record_degradation("autonomous_task_engine", exc)
                logger.debug("TaskEngine: persisted plan decode skipped: %s", exc)
                continue
            if not plan.plan_id or not plan.goal:
                continue
            if plan.status in self.TERMINAL_PLAN_STATUSES:
                continue
            restored[plan.plan_id] = self._normalize_loaded_plan(plan)

        if not restored:
            return

        self._active_plans.update(restored)
        for plan in restored.values():
            try:
                self._update_state_goals(plan)
            except (RuntimeError, AttributeError, TypeError, ValueError) as exc:
                record_degradation("autonomous_task_engine", exc)
                logger.debug("TaskEngine: recovered plan state sync skipped: %s", exc)
        self._persist_active_plans_sync()

    def _recovery_candidates(self, context: dict[str, Any]) -> list[TaskPlan]:
        """Read plans by durable identity within the caller's actual authority."""
        requested = context.get("resume_plan_id")
        scope = current_task_scope()
        origin = self._context_origin(context)
        return [
            plan for plan in self._active_plans.values()
            if plan.status not in self.TERMINAL_PLAN_STATUSES
            and plan.context.get("task_scope", []) == scope
            and self._context_origin(plan.context) == origin
            and (
                plan.plan_id == requested if requested else any(
                    context.get(key) and context[key] == plan.context.get(key)
                    for key in ("task_id", "commitment_id", "goal_id")
                )
            )
        ]

    @staticmethod
    def _reconciliation_result(plan: TaskPlan, trace_id: str) -> TaskResult:
        return TaskResult(
            plan_id=plan.plan_id, goal=plan.goal, succeeded=False, trace_id=trace_id,
            summary=("A previous action needs reconciliation before this plan can resume. "
                     + (AutonomousTaskEngine._plan_summary(plan) or "")),
            steps_completed=len(plan.succeeded_steps), steps_total=len(plan.steps),
            manual_reconciliation_required=True,
        )

    @staticmethod
    def _plan_summary(plan: TaskPlan) -> str:
        for step in reversed(plan.steps):
            if step.error:
                return str(step.error)[:180]
            if step.result_summary:
                return str(step.result_summary)[:180]
        return str(plan.final_result or "")[:180]

    @staticmethod
    def _requires_plan_level_approval(
        plan: TaskPlan,
        context: dict[str, Any] | None,
    ) -> bool:
        """Return explicit plan-review intent; effect gates still run per step."""
        return bool(
            plan.requires_approval
            or bool((context or {}).get("requires_human_approval", False))
        )

    # === AUDIT FIXES: Logic & Safety ===

    async def _invoke_tool(
        self,
        tool_name: str,
        args: dict,
        token_id: str | None = None,
        is_shadow: bool = False,
        origin: str | None = None,
        payload_context: dict[str, Any] | None = None,
        registered: bool = False,
    ) -> Any:
        """Invoke a registered tool with capability enforcement and shadow mode support."""
        if tool_name in self.NON_EXECUTING_TOOLS:
            return {"ok": False, "error": "Advisory text cannot execute a task step"}
        origin = _normalize_origin(origin)

        # ── Capability Check (Token-based) ──
        # Note: token_id is generated per-plan based on decomposed steps.
        if not self._capability_manager.verify_access(tool_name, token_id):
            # If not in the plan's static allow-list, check if it's a generally safe tool
            if not self._capability_manager.verify_access(tool_name, None):
                raise PermissionError(
                    f"Capability Error: Tool '{tool_name}' is not authorized for this specific session."
                )

        tool_fn = None if registered else self._tool_registry.get(tool_name)
        if is_shadow:
            read_only = (
                within_scope(getattr(tool_fn, "effect_scope", None), "read_only")
                if tool_fn is not None
                else await asyncio.to_thread(self._catalogued_tool_is_read_only, tool_name)
            )
            if not read_only:
                logger.info("TaskEngine: [SHADOW MODE] Simulating execution of '%s'", tool_name)
                return {
                    "ok": False,
                    "simulated": True,
                    "effect_verified": False,
                    "retry_safe": False,
                    "error": "shadow mode skipped this action",
                }

        if tool_fn is not None:
            # The caller's authority comes from runtime context.
            call_args = {name: value for name, value in (args or {}).items() if name not in self.NOT_A_STEP_S_TO_SAY}
            if origin and self._callable_accepts_kwarg(tool_fn, "origin"):
                call_args["origin"] = origin
            if payload_context and self._callable_accepts_kwarg(tool_fn, "payload_context"):
                call_args["payload_context"] = dict(payload_context)
            missing = [
                parameter.name
                for parameter in self._required_callable_parameters(tool_fn)
                if not _argument_is_supplied(call_args, parameter.name)
            ]
            if missing:
                raise RuntimeError(
                    f"tool_argument_contract_missing:{tool_name}:{','.join(missing)}"
                )
            result = tool_fn(**call_args)
            if inspect.isawaitable(result):
                return await result
            return result

        # Unknown tool: try via orchestrator's capability engine
        try:

            orchestrator = resolve_orchestrator()
            if orchestrator and hasattr(orchestrator, "execute_tool"):
                kwargs = {"origin": origin} if origin else {}
                if payload_context:
                    kwargs["payload_context"] = dict(payload_context)
                return await orchestrator.execute_tool(tool_name, args, **kwargs)
        except (ImportError, AttributeError, RuntimeError) as e:
            record_degradation("autonomous_task_engine", e)
            logger.debug("Orchestrator tool fallback failed: %s", e)

        raise RuntimeError(f"Tool '{tool_name}' not found in registry or orchestrator")

    def _tool_is_read_only(self, tool_name: str) -> bool:
        """Read the effect declaration for the implementation that would dispatch."""
        local = getattr(self, "_tool_registry", {}).get(tool_name)
        if local is not None:
            return within_scope(getattr(local, "effect_scope", None), "read_only")
        return self._catalogued_tool_is_read_only(tool_name)

    @staticmethod
    def _catalogued_tool_is_read_only(tool_name: str) -> bool:
        """Read a capability's declared effect scope without loading it."""
        from core.container import ServiceContainer
        from core.skills.catalog_policy import effect_scope_of

        capabilities = ServiceContainer.peek("capability_engine", default=None)
        if capabilities is None:
            return False
        name = capabilities.resolve_skill_name(tool_name)
        meta = capabilities.skills.get(name)
        if meta is None or not meta.enabled:
            return False

        return within_scope(effect_scope_of(name, meta), "read_only")

    # ── Public interface ──────────────────────────────────────────────────────

    def register_tool(self, name: str, fn: Callable) -> None:
        """Register a tool, retaining port declarations only for a forwarding adapter."""
        previous = self._tool_registry.get(name)
        if previous is not None and getattr(fn, "forwards_result_contract_of", None) == name:
            for attribute in ("result_ports", "result_input_types", "result_transform", "step_output_fields"):
                if hasattr(previous, attribute):
                    setattr(fn, attribute, getattr(previous, attribute))
        self._tool_registry[name] = fn
        logger.debug("TaskEngine: registered tool '%s'", name)

    async def execute(
        self,
        goal: str,
        context: dict | None = None,
        on_progress: Callable | None = None,
        is_shadow: bool = False,
    ) -> TaskResult:
        """Compatibility alias for older callers."""
        return await self.execute_goal(
            goal=goal,
            context=context,
            on_progress=on_progress,
            is_shadow=is_shadow,
        )

    async def execute_goal(
        self,
        goal: str,
        context: dict | None = None,
        on_progress: Callable | None = None,
        is_shadow: bool = False,
    ) -> TaskResult:
        """Logic for decomposing a goal and executing the plan."""
        if on_progress is None:
            from core.runtime.chat_delivery_progress import current_task_progress_callback

            on_progress = current_task_progress_callback()
        trace_id = uuid.uuid4().hex[:8]
        # A uuid suffix makes the id unique: deriving it from int(time.time())
        # alone meant two goals started in the same second shared plan id,
        # step ids, approval events, persistence slots, and cleanup keys.
        requested_plan_id = f"plan_{int(time.time())}_{trace_id}"
        logger.info(
            "TaskEngine: starting goal '%s' (requested_plan=%s) [trace=%s]",
            goal[:50],
            requested_plan_id,
            trace_id,
        )
        await self._report_progress_event(
            on_progress,
            {
                "event": "planning",
                "plan_id": requested_plan_id,
                "status": "planning",
                "steps_completed": 0,
                "steps_total": 0,
            },
        )

        # 0. Safety Check: Is this goal/skill allowed?
        # The FULL goal is evaluated — truncating to 50 chars let a
        # disallowed instruction placed after character 50 slip past the
        # goal-level policy entirely (the log line is still truncated only
        # for readability).
        if not await self._safety_registry.is_allowed(goal):
            logger.warning("TaskEngine: Goal '%s' blocked by SafetyRegistry", goal[:50])
            return TaskResult(
                plan_id=requested_plan_id,
                goal=goal,
                succeeded=False,
                summary="This autonomous action is currently disabled or restricted by safety policies.",
                trace_id=trace_id,
                steps_completed=0,
                steps_total=0,
            )

        # 0.5. Resilience Check: Are we depleted or unable to persist?
        try:
            from core.container import ServiceContainer
            resilience = ServiceContainer.get("resilience_engine", default=None)
            if resilience:
                if not resilience.should_persist("task_execution") or resilience.get_effort_modifier() <= 0.0:
                    logger.warning("TaskEngine: Execution suppressed due to depletion/exhaustion in ResilienceEngine")
                    return TaskResult(
                        plan_id=requested_plan_id,
                        goal=goal,
                        succeeded=False,
                        summary="I am currently too exhausted or depleted to perform autonomous tasks. Please let me rest.",
                        trace_id=trace_id,
                        steps_completed=0,
                        steps_total=0,
                    )
        except (ImportError, AttributeError, KeyError, RuntimeError) as resilience_exc:
            logger.debug("Failed to perform resilience checks in TaskEngine: %s", resilience_exc)

        context = {**(context or {}), "task_scope": current_task_scope()}
        candidates = self._recovery_candidates(context)
        plan = candidates[0] if len(candidates) == 1 else None
        if (len(candidates) > 1 or (context.get("resume_plan_id") and plan is None)
                or (plan is not None and (plan.goal != goal or plan.is_shadow != is_shadow))):
            return TaskResult(
                plan_id=requested_plan_id, goal=goal, succeeded=False, trace_id=trace_id,
                summary="The request does not identify one matching saved plan in this conversation.",
                steps_completed=0, steps_total=0,
            )
        if plan is not None and plan.status not in {"interrupted", "deferred"}:
            return TaskResult(
                plan_id=plan.plan_id, goal=plan.goal, succeeded=False, trace_id=trace_id,
                summary="This plan is already active.",
                steps_completed=len(plan.succeeded_steps), steps_total=len(plan.steps),
                deferred_reason="plan_already_active",
            )
        if plan is not None and plan.requires_reconciliation:
            return self._reconciliation_result(plan, trace_id)

        if plan is None:
            plan = await self._decompose_goal(goal, requested_plan_id, context)
            plan.context = dict(plan.context or {}) | dict(context or {})
        else:
            plan.context = dict(plan.context or {}) | dict(context or {})
            plan.context["resume_count"] = int(plan.context.get("resume_count", 0) or 0) + 1
            plan.context["last_resumed_at"] = time.time()
            logger.info(
                "TaskEngine: resuming interrupted plan %s for goal '%s'", plan.plan_id, goal[:60]
            )

        planning_deferred_reason = str(
            plan.context.get("planning_deferred_reason", "") or ""
        ).strip()
        if planning_deferred_reason:
            logger.info(
                "TaskEngine: planning for '%s' deferred until %s clears",
                goal[:60],
                planning_deferred_reason,
            )
            await self._report_progress_event(
                on_progress,
                {
                    "event": "planning_deferred",
                    "plan_id": plan.plan_id,
                    "status": "deferred",
                    "reason": planning_deferred_reason,
                    "steps_completed": 0,
                    "steps_total": 0,
                },
            )
            return TaskResult(
                plan_id=plan.plan_id,
                goal=goal,
                succeeded=False,
                summary=(
                    "Planning is waiting for the required reader or worker."
                ),
                trace_id=trace_id,
                steps_completed=0,
                steps_total=0,
                deferred_reason=planning_deferred_reason,
            )

        unbound = plan.context.get("unbound_result")
        if not plan.steps and unbound:
            return TaskResult(
                plan_id=plan.plan_id, goal=plan.goal, succeeded=False, trace_id=trace_id,
                summary=str(unbound), steps_completed=0, steps_total=0,
            )
        if (not plan.steps and plan.context.get("not_planned") and _her_own_goal(context)
                and context.get("requires_grounded_action") is not True and HER_GOALS_WORKED_BY_HER.value()):
            return await _worked_by_her(goal, plan.plan_id, trace_id)

        if self._plan_needs_grounding_repair(plan, goal, plan.context):
            repaired = await asyncio.to_thread(self._build_grounded_fallback_plan, goal, plan.plan_id, plan.context)
            if repaired is not None:
                logger.warning(
                    "TaskEngine: replacing under-grounded plan %s with deterministic fallback for '%s'",
                    plan.plan_id,
                    goal[:60],
                )
                plan = repaired
            else:
                logger.warning(
                    "TaskEngine: no grounded fallback available for '%s'; refusing to degrade to think-only execution",
                    goal[:60],
                )
                return TaskResult(
                    plan_id=plan.plan_id,
                    goal=goal,
                    succeeded=False,
                    summary="I couldn't build a grounded execution plan with real skills/tools for that task.",
                    trace_id=trace_id,
                    steps_completed=0,
                    steps_total=0,
                )

        plan.trace_id = trace_id
        plan.is_shadow = is_shadow
        self._record_coding_execution(
            "record_execution_plan",
            goal=goal,
            steps=[step.description for step in list(plan.steps or [])],
            plan_id=plan.plan_id,
            objective=goal,
        )

        if not plan.steps:
            return TaskResult(
                plan_id=plan.plan_id,
                goal=goal,
                succeeded=False,
                summary="I couldn't decompose this goal into executable steps.",
                steps_completed=0,
                steps_total=0,
                trace_id=trace_id,
            )

        if context.get("requires_grounded_action") is True and any(
            step.tool in self.NON_EXECUTING_TOOLS for step in plan.steps
        ):
            return TaskResult(
                plan_id=plan.plan_id, goal=goal, succeeded=False, trace_id=trace_id,
                summary="The goal needs steps with verified effects.",
                steps_completed=len(plan.succeeded_steps), steps_total=len(plan.steps),
            )

        contract_errors = self._plan_argument_errors(plan)
        if contract_errors:
            plan.status = "failed"
            plan.final_result = "invalid_tool_argument_contract"
            self._active_plans.pop(plan.plan_id, None)
            await self._persist_active_plans_async()
            return TaskResult(
                plan_id=plan.plan_id,
                goal=goal,
                succeeded=False,
                summary=(
                    "The execution plan did not supply required tool fields: "
                    + "; ".join(contract_errors)
                )[:600],
                steps_completed=0,
                steps_total=len(plan.steps),
                trace_id=trace_id,
            )

        # 1.5. Plan-level review is explicit. Step count and tool names are not
        # proxies for user consent: each real effect is independently governed
        # at execution time by its capability and standing-authority contract.
        plan.requires_approval = self._requires_plan_level_approval(plan, context)

        # Register a token for the plan (static allow-list)
        tools_needed = [s.tool for s in plan.steps if s.tool]
        token = self._capability_manager.generate_token(tools_needed)
        plan.token_id = token.token_id

        plan.status = "starting"
        self._active_plans[plan.plan_id] = plan
        await asyncio.to_thread(self._update_state_goals, plan)
        await self._persist_plan_state(plan)

        # Pause if escalation required (except in shadow mode)
        if plan.requires_approval and not plan.is_shadow:
            logger.warning(
                "TaskEngine: Plan %s requires human approval. Blocking execution.", plan.plan_id
            )
            plan.status = "waiting_for_approval"
            await self._persist_plan_state(plan)
            await asyncio.to_thread(self._update_state_goals, plan)
            event = asyncio.Event()
            self._approval_events[plan.plan_id] = event
            try:
                approved = await asyncio.wait_for(event.wait(), timeout=self.APPROVAL_TIMEOUT)
            # not a failure: nobody approved inside the window, which is what the timeout
            # decides.
            except TimeoutError:
                approved = False
            finally:
                self._approval_events.pop(plan.plan_id, None)
            if not approved or plan.status == "rejected":
                plan.status = "rejected"
                await asyncio.to_thread(self._update_state_goals, plan)
                self._active_plans.pop(plan.plan_id, None)
                await self._persist_active_plans_async()
                return TaskResult(
                    plan_id=plan.plan_id,
                    goal=goal,
                    succeeded=False,
                    summary="Plan requires human approval. Call approve_plan(plan_id) to proceed.",
                    steps_completed=0,
                    steps_total=len(plan.steps),
                    trace_id=trace_id,
                )

        try:
            await self._execute_plan(plan, on_progress)
            plan = await self._by_another_way(plan, on_progress)
        except asyncio.CancelledError:
            # A replacement plan can already own the active slot while its
            # execution is awaiting completion. Preserve its verified work.
            plan = self._active_plans.get(plan.plan_id, plan)
            plan.status = "interrupted"
            await self._persist_plan_state(plan)
            await asyncio.to_thread(self._update_state_goals, plan)
            raise

        if plan.requires_reconciliation:
            await asyncio.to_thread(self._update_state_goals, plan)
            return self._reconciliation_result(plan, trace_id)
        if plan.status == "deferred":
            deferred_reason = str(
                plan.context.get("execution_deferred_reason", "")
                or "execution_admission_deferred"
            )[:240]
            await self._report_progress_event(
                on_progress,
                {
                    "event": "execution_deferred",
                    "plan_id": plan.plan_id,
                    "status": "deferred",
                    "reason": deferred_reason,
                    "steps_completed": len(plan.succeeded_steps),
                    "steps_total": len(plan.steps),
                },
            )
            await self._persist_plan_state(plan)
            await asyncio.to_thread(self._update_state_goals, plan)
            return TaskResult(
                plan_id=plan.plan_id,
                goal=goal,
                succeeded=False,
                summary="Execution remains queued until runtime admission clears.",
                steps_completed=len(plan.succeeded_steps),
                steps_total=len(plan.steps),
                trace_id=trace_id,
                deferred_reason=deferred_reason,
                resume_plan_id=plan.plan_id,
            )

        # 3. Synthesize result
        result = await self._synthesize_result(plan, time.time() - plan.created_at)
        self._record_coding_execution(
            "record_execution_result",
            summary=result.summary,
            succeeded=result.succeeded,
            steps_completed=result.steps_completed,
            steps_total=result.steps_total,
        )
        # Issue ATE-007: Update goals BEFORE deleting from active_plans.
        # Wrap in try/finally so the plan is always cleaned up even if
        # the goal engine write fails — prevents zombie active plans.
        try:
            if result.succeeded and context.get("requires_grounded_action") is True:
                plan.context["evidence"] = list(result.evidence)
            await asyncio.to_thread(self._update_state_goals, plan)
            # Mark the associated goal as completed via lifecycle when plan succeeded
            if result.succeeded and not plan.is_shadow:
                try:
                    from core.container import ServiceContainer

                    _ge = ServiceContainer.get("goal_engine", default=None)
                    if _ge and hasattr(_ge, "update_task_lifecycle"):
                        await _ge.update_task_lifecycle(
                            task_id=str(plan.context.get("task_id", "") or plan.plan_id),
                            status="completed",
                            summary=result.summary or "",
                            evidence=result.evidence or [],
                        )
                except (ImportError, AttributeError, RuntimeError) as _lc_err:
                    record_degradation(
                        "autonomous_task_engine",
                        _lc_err,
                        action="kept completed plan result and active-plan cleanup; lifecycle incident will escalate if repeated",
                        extra={
                            "plan_id": plan.plan_id,
                            "task_id": str(plan.context.get("task_id", "") or plan.plan_id),
                            "phase": "goal_lifecycle_completion",
                        },
                    )
                    logger.debug(
                        "TaskEngine: goal lifecycle completion failed for plan %s: %s",
                        plan.plan_id,
                        _lc_err,
                    )
        except (ImportError, AttributeError, RuntimeError) as exc:
            record_degradation(
                "autonomous_task_engine",
                exc,
                action="isolated goal-state sync failure, persisted plan outcome, and cleaned active plan slot",
                extra={"plan_id": plan.plan_id, "phase": "goal_state_sync"},
            )
            logger.error("TaskEngine: goal state sync failed for plan %s: %s", plan.plan_id, exc)
        finally:
            self._active_plans.pop(plan.plan_id, None)
            await self._persist_active_plans_async()

        logger.info(
            "TaskEngine: plan %s complete. Success=%s (%d/%d steps)",
            plan.plan_id,
            result.succeeded,
            result.steps_completed,
            result.steps_total,
        )
        return result

    def approve_plan(self, plan_id: str) -> bool:
        """Signal approval for a plan waiting for human review. Returns True if plan was found."""
        event = self._approval_events.get(plan_id)
        if event:
            if plan_id in self._active_plans:
                self._active_plans[plan_id].status = "approved"
                self._persist_active_plans_sync()
            event.set()
            logger.info("TaskEngine: Plan %s approved by operator.", plan_id)
            return True
        logger.warning("TaskEngine: approve_plan called for unknown/expired plan %s", plan_id)
        return False

    def reject_plan(self, plan_id: str) -> bool:
        """Signal rejection for a plan waiting for human review. Returns True if plan was found."""
        event = self._approval_events.get(plan_id)
        if event:
            if plan_id in self._active_plans:
                self._active_plans[plan_id].status = "rejected"
                self._persist_active_plans_sync()
            event.set()
            logger.info("TaskEngine: Plan %s rejected by operator.", plan_id)
            return True
        logger.warning("TaskEngine: reject_plan called for unknown/expired plan %s", plan_id)
        return False

    def get_active_plans(self) -> list[dict]:
        """Returns snapshot of all currently running task plans (thread-safe copy)."""
        snapshot = list(
            self._active_plans.values()
        )  # Issue ATE-006: Snapshot to avoid mutation race
        plans = []
        for p in snapshot:
            requires_reconciliation = p.requires_reconciliation
            plans.append({
                "plan_id": p.plan_id,
                "goal": p.goal,
                "steps": [s.to_dict() for s in p.steps],
                "status": p.status,
                "summary": self._plan_summary(p),
                "task_id": str(p.context.get("task_id", "") or p.plan_id),
                "project_id": str(p.context.get("project_id", "") or ""),
                "task_scope": list(p.context.get("task_scope", [])),
                "trace_id": p.trace_id,
                "steps_completed": len(p.succeeded_steps),
                "steps_total": len(p.steps),
                "resumable": p.status in {"interrupted", "deferred"} and not requires_reconciliation,
                "manual_reconciliation_required": requires_reconciliation,
            })
        return plans

    # ── Decomposition ─────────────────────────────────────────────────────────

    async def _decompose_goal(
        self,
        goal: str,
        plan_id: str,
        context: dict | None,
    ) -> TaskPlan:
        """Use the runtime's plan builders and report where they leave an objective unresolved."""
        from core.cognition.floor_execution import FLOOR_TASK_TOOL, FloorInputDeferred, read_floor_input

        from core.cognition.native_problem import native_directive_input

        if FLOOR_TASK_TOOL in getattr(self, "_tool_registry", {}) and await asyncio.to_thread(native_directive_input, goal) is not None:
            step = TaskStep(f"{plan_id}_s0", "Solve the supplied specialist problem", FLOOR_TASK_TOOL,
                            {"problem": goal}, "The specialist returns a checked finding", parallel_safe=True)
            return TaskPlan(plan_id, goal, [step], "", context=dict(context or {}))
        try:
            admitted = FLOOR_TASK_TOOL in getattr(self, "_tool_registry", {}) and await read_floor_input(goal)
        except FloorInputDeferred as exc:
            return TaskPlan(plan_id, goal, [], "", context={**(context or {}), "planning_deferred_reason": str(exc)})
        if admitted:
            step = TaskStep(f"{plan_id}_s0", "Prove the supplied integer problem", FLOOR_TASK_TOOL,
                            {"problem": goal}, "The requested proof is settled", parallel_safe=True)
            return TaskPlan(plan_id, goal, [step], "", context=dict(context or {}))

        if self._looks_like_learning_resource_bundle(goal):
            bundle_plan = self._build_learning_resource_plan(goal, plan_id, context)
            if bundle_plan is not None:
                logger.info(
                    "TaskEngine: recognized structured learning-resource bundle; using deterministic ingestion plan for '%s'",
                    goal[:60],
                )
                return bundle_plan

        chain_plan = await asyncio.to_thread(self._build_tool_chain_fallback_plan, goal, plan_id, context)
        if chain_plan is not None:
            logger.info(
                "TaskEngine: recognized executable tool chain; using deterministic plan for '%s'",
                goal[:60],
            )
            return chain_plan
        if operation_plan := await asyncio.to_thread(self._build_bound_operation_plan, goal, plan_id, context):
            return operation_plan
        if not _her_own_goal(context):
            source_plan = await asyncio.to_thread(self._build_worked_out_plan, goal, plan_id, context, source_only=True)
            if source_plan is not None:
                return source_plan
        unplanned = await asyncio.to_thread(_not_planned, self, goal, plan_id, context, "no grounded executable plan was found")
        if unplanned.steps or _her_own_goal(context):
            return unplanned
        return await asyncio.to_thread(self._build_worked_out_plan, goal, plan_id, context) or unplanned

    @staticmethod
    def _looks_like_desktop_goal(goal: str) -> bool:
        lowered = str(goal or "").lower()
        return names_any(
            lowered,
            (
                "desktop",
                "screen",
                "window",
                "app",
                "application",
                "notes",
                "terminal",
                "browser",
                "tab",
                "click",
                "type",
                "mouse",
                "keyboard",
                "on my computer",
                "on my screen",
            )
        )

    def _can_run_in_parallel(self, step: TaskStep) -> bool:
        return step.parallel_safe and self._tool_is_read_only(step.tool)

    # Older tool registrations can return untyped failure text.
    _TOOL_FAILURE_MARKERS = (
        "failed", "error:", "[error]", "exception", "traceback",
        "permission denied", "not found", "could not", "unable to",
        "timed out", "timeout", "refused",
    )

    def _tool_result_is_failure(self, result: Any) -> bool:
        """True when a tool result signals failure, even as a plain string.

        Structured results use their explicit flags. Older registrations can
        also return an untyped error.
        """
        if result is None:
            return True
        if isinstance(result, Mapping):
            if result.get("ok") is False or result.get("verified") is False:
                return True
            if result.get("error"):
                return True
            code = result.get("exit_code", result.get("return_code"))
            return code not in (None, 0)
        text = str(result).strip().lower()
        if not text:
            return True
        # Only treat a SHORT marker-led string as failure — a long answer that
        # merely mentions "error" in passing is not a tool failure.
        if len(text) <= 200:
            return any(text.startswith(m) or f" {m}" in text[:60]
                       for m in self._TOOL_FAILURE_MARKERS)
        return False

    def _looks_technical_fact(self, content: str) -> bool:
        lowered = str(content or "").lower()
        if any(hint in lowered for hint in self.TECHNICAL_FACT_HINTS):
            return True
        return bool(
            re.search(r"(?:[\w.-]+/)+[\w.-]+\.(?:py|tsx?|jsx?|json|ya?ml|toml|sh)", lowered)
        )


    def _requires_grounded_action(self, goal: str, context: dict[str, Any] | None) -> bool:
        if context and context.get("requires_grounded_action") is True:
            return True
        # Structured learning bundles are grounded by parsing + memory
        # ingestion. Incidental copied verbs/URLs or stale skill metadata must
        # not turn them into "perform this external action" requests.
        if self._looks_like_learning_resource_bundle(goal):
            return False

        matched_skills = _matched_skills_from_context(context)
        lowered = str(goal or "").lower()
        if looks_like_multi_step_skill_request(goal, matched_skills):
            return True
        if matched_skills and self._looks_like_desktop_goal(goal):
            return True
        if matched_skills and names_any(
            lowered,
            (
                "actually",
                "on your own",
                "interact",
                "perform",
                "click",
                "type",
                "press",
                "open",
            )
        ):
            return True
        return False

    def _plan_needs_grounding_repair(
        self, plan: TaskPlan, goal: str, context: dict[str, Any] | None
    ) -> bool:
        if not self._requires_grounded_action(goal, context):
            return False

        non_think_steps = [step for step in plan.steps if step.tool not in self.NON_EXECUTING_TOOLS]
        if not non_think_steps:
            return True

        matched_skills = _matched_skills_from_context(context)
        if self._looks_like_desktop_goal(goal) and looks_like_multi_step_skill_request(
            goal, matched_skills
        ):
            grounded_steps = [
                step
                for step in plan.steps
                if step.tool in set(self.DESKTOP_TOOL_PREFERENCES) | set(matched_skills)
            ]
            if len(grounded_steps) < 3:
                return True

        return False

    @staticmethod
    def _extract_quoted_text(goal: str) -> str:
        text = str(goal or "")
        for pattern in (
            # A straight apostrophe delimits a quote only outside a word.
            # Without the boundary guards, "i'm going to ask ... i'll talk"
            # opens at the contraction in "i'm" and closes at the one in
            # "i'll", handing the sentence between them back as a QUOTED
            # ARGUMENT. Live 2026-08-18: a request to remember a number was
            # dispatched to a program-reconstruction skill whose target was
            # "m going to ask you about it later in this conversation, and in
            # between i". Any English with two contractions produces one, and
            # so does any possessive.
            r"[\"“”]([^\"“”]{1,400})[\"“”]",
            r"(?<![A-Za-z])'([^']{1,400})'(?![A-Za-z])",
            r"\btype\s+exactly\s*:\s*(.+?)(?:,?\s+(?:press|hit|then|and|come back|report)\b|$)",
            r"\b(?:type|write|enter)\s+(.+?)(?:,?\s+(?:press|hit|then|and|come back|report)\b|$)",
        ):
            match = re.search(pattern, text, re.IGNORECASE | re.DOTALL)
            if match:
                candidate = " ".join(match.group(1).split()).strip().strip(".,")
                if candidate:
                    return candidate
        return ""

    @staticmethod
    def _extract_terminal_command(goal: str) -> str:
        text = str(goal or "")
        for pattern in (
            r"^\s*(?:execute|run|terminal)(?:\s+the\s+command)?\s*:\s*(.+?)\s*$",
            r"\btype\s+exactly\s*:\s*(.+?)(?:,?\s+(?:press|hit)\s+(?:return|enter)\b|$)",
            r"\b(?:run|execute)\s+(.+?)(?:\.|!|\?|$)",
        ):
            match = re.search(pattern, text, re.IGNORECASE | re.DOTALL)
            if match:
                candidate = " ".join(match.group(1).split()).strip().strip(".,")
                if candidate:
                    return candidate
        return ""

    @staticmethod
    def _extract_app_name(goal: str) -> str:
        """The app ``goal`` asks for; see `core.agency.the_app_asked_for`."""
        from core.agency.the_app_asked_for import the_app_asked_for

        return the_app_asked_for(goal)

    def _compact_tool_result(self, result: Any) -> str:
        if result is None:
            return ""
        if isinstance(result, bytes):
            text = result.decode("utf-8", errors="ignore")
        elif isinstance(result, (dict, list, tuple, set)):
            try:
                text = json.dumps(result, ensure_ascii=False, default=str, sort_keys=True)
            except (json.JSONDecodeError, TypeError, ValueError):
                text = repr(result)
        else:
            text = str(result)
        text = text.strip()
        if not text:
            return ""

        prefix = ""
        if isinstance(result, dict):
            prefix = f"[dict keys={len(result)}] "
        elif isinstance(result, (list, tuple, set)):
            prefix = f"[items={len(result)}] "

        if len(text) <= self.MAX_RESULT_CHARS:
            return f"{prefix}{text}" if prefix else text

        head = text[: int(self.MAX_RESULT_CHARS * 0.65)]
        tail = text[-int(self.MAX_RESULT_CHARS * 0.2) :]
        omitted = max(0, len(text) - len(head) - len(tail))
        compacted = f"{head}\n...[trimmed {omitted} chars]...\n{tail}"
        return f"{prefix}{compacted}" if prefix else compacted

    @staticmethod
    async def _report_progress_event(
        on_progress: Callable | None,
        payload: dict[str, Any],
    ) -> None:
        try:
            from core.runtime.chat_delivery_progress import invoke_progress_callback

            await invoke_progress_callback(on_progress, payload)
        except (RuntimeError, AttributeError, TypeError, ValueError) as e:
            record_degradation("autonomous_task_engine", e)
            logger.debug("Ignored Exception in autonomous_task_engine.py: %s", e)

    def _report_progress(self, step: TaskStep, on_progress: Callable | None) -> Any:
        """Legacy two-argument callback contract retained for integrations."""

        if on_progress is None:
            return None
        try:
            return on_progress(step.to_dict())
        except (RuntimeError, AttributeError, TypeError, ValueError) as e:
            record_degradation("autonomous_task_engine", e)
            logger.debug("Ignored Exception in autonomous_task_engine.py: %s", e)
            return None

    async def _emit_step_progress(
        self,
        step: TaskStep,
        on_progress: Callable | None,
        plan: TaskPlan,
        *,
        event: str = "step_update",
        scheduling: dict[str, Any] | None = None,
    ) -> None:
        payload = step.to_dict()
        payload.update(
            {
                "event": event,
                "plan_id": plan.plan_id,
                "steps_completed": len(plan.succeeded_steps),
                "steps_total": len(plan.steps),
                **({"scheduling": scheduling} if scheduling is not None else {}),
            }
        )
        await self._report_progress_event(on_progress, payload)

    async def _fail_plan(self, plan: TaskPlan, completed_ids: set[str], reason: str) -> None:
        logger.error("TaskEngine: %s", reason)
        await self._rollback_completed(plan, completed_ids)
        for remaining in plan.steps:
            if remaining.status == StepStatus.PENDING:
                remaining.status = StepStatus.SKIPPED
                remaining.error = "skipped due to earlier failure"
        plan.status = "failed"
        await self._persist_plan_state(plan)

    # ── Execution ─────────────────────────────────────────────────────────────

    async def _by_another_way(self, plan: TaskPlan, on_progress: Callable | None) -> TaskPlan:
        """``plan``, or the same goal done by others of her abilities where one of them came to nothing.

        To 19 December 2026 a plan ended with the first ability that fell short, though another of hers fitted the same words:
        with no internet, what her own library holds was not looked up there. Only a plan that reads is gone on with, so
        nothing is done twice, and only where no step was refused. What was finished is kept. It ends by itself: each time
        round, an ability is left out for good. Of all the ways tried, the one that came to most is told."""
        best, tried, over = plan, list(plan.exhausted_reads), {"deferred", "interrupted"}
        exhausted = {(one["asked"], one["tool"]) for one in tried}

        def came_to(one: TaskPlan) -> tuple[int, int]:
            done = one.succeeded_steps
            return sum(not step.came_to_nothing for step in done), len(done)

        # A typed gap stays attached to the request that needs it. The
        # alternate-read planner cannot fill that missing input.
        while (plan.status not in over and all(step.tool for step in plan.steps)
               and (short := [step for step in plan.steps if step.came_to_nothing])):
            if (not plan._read_only_schedule or plan.is_shadow or plan.requires_approval
                    or any(step.status == StepStatus.FAILED and not step.came_to_nothing for step in plan.steps)):
                break
            recorded = list(tried)
            for step in short:
                # A plan of one step is for all that was asked, whichever planner made it.
                asked = step.asked or (plan.goal if len(plan.steps) == 1 else "")
                if (asked, step.tool) not in exhausted:
                    reason = step.error or step.result_summary or "it found nothing"
                    recorded.append({"asked": asked, "tool": step.tool, "why": reason[:self.MAX_PERSISTED_ERROR_CHARS]})
                    exhausted.add((asked, step.tool))
            if len(recorded) == len(tried) or not all(one["asked"] for one in recorded):
                break
            if not _read_history_fits(recorded):
                logger.info("TaskEngine: read alternative history reached its retention budget.")
                break
            tried = recorded
            again = await asyncio.to_thread(self._build_worked_out_plan, plan.goal, plan.plan_id, plan.context,
                                            [(one["asked"], one["tool"]) for one in tried])
            if again is None or not again.steps:
                break
            kept: dict[str, TaskStep] = {}
            before = {step.step_id: step for step in plan.succeeded_steps if not step.came_to_nothing}
            for step in again.steps:
                was = before.get(step.step_id)
                if (was is not None and all(one in kept for one in step.depends_on)
                        and (was.tool, was.args, was.result_bindings, was.depends_on, was.bound_operation_digest)
                        == (step.tool, step.args, step.result_bindings, step.depends_on, step.bound_operation_digest)):
                    kept[step.step_id] = was
            again.steps = [kept.get(step.step_id, step) for step in again.steps]
            again.trace_id, again.created_at = plan.trace_id, plan.created_at
            again.exhausted_reads = list(tried)
            again.token_id = self._capability_manager.generate_token([step.tool for step in again.steps]).token_id
            self._record_coding_execution("record_execution_repair", step_description=short[0].asked or plan.goal,
                                          reason=f"{short[0].tool} came to nothing: {tried[-1]['why']}"[:400],
                                          new_args={"tools": [step.tool for step in again.steps]})
            logger.info("TaskEngine: %s came to nothing; trying %s", ", ".join(step.tool for step in short),
                        ", ".join(step.tool for step in again.steps if step.step_id not in kept))
            plan = again
            self._active_plans[plan.plan_id] = plan
            await self._persist_plan_state(plan)
            await self._execute_plan(plan, on_progress)
            if plan.status in over or came_to(plan) > came_to(best):
                best = plan
        # Only clause-addressed attempts can guide another reading on resume.
        best.exhausted_reads = [one for one in tried if one["asked"]]
        self._active_plans[best.plan_id] = best
        return best

    async def _execute_plan(
        self,
        plan: TaskPlan,
        on_progress: Callable | None,
    ) -> None:
        """Execute all steps, respecting dependencies and handling failures."""
        plan._read_only_schedule = False
        try:
            ordering = plan._dependency_order()
            ordering.sequence()
            prerequisites = ordering.edges()
            completed_ids = {step.step_id for step in plan.succeeded_steps}
            read_only = True
            for step in plan.steps:
                if step.status == StepStatus.SKIPPED and not step.tool:
                    continue  # A typed input gap has no invocation or effect.
                if step.tool in self.NON_EXECUTING_TOOLS:
                    raise ValueError("An advisory text step has no verified effect")
                if step.inquiry_source and not step.bound_operation_digest:
                    raise ValueError("A source-directed step lacks its registered operation contract")
                if step.bound_operation_digest and step.status == StepStatus.PENDING:
                    scope = await asyncio.to_thread(self._verify_bound_operation, plan, step, step.args)
                    can_continue = within_scope(scope, "read_only")
                elif read_only and step.status == StepStatus.PENDING:
                    can_continue = await asyncio.to_thread(self._tool_is_read_only, step.tool)
                else:
                    can_continue = step.read_only_at_dispatch is True
                read_only = read_only and can_continue and not step.rollback_action
            for step in plan.steps:
                if step.status == StepStatus.PENDING:
                    self._resolve_step_args(step.args, plan, step, preflight=True, allow_partial_outputs=read_only)
                elif step.status == StepStatus.SUCCEEDED and step.verified:
                    if step.step_id not in completed_ids:
                        raise ValueError(f"Retained step {step.step_id!r} lacks a verified prerequisite")
                    await asyncio.to_thread(self._check_retained_step_inputs, plan, step)
            if missing := self._plan_argument_errors(plan):
                raise ValueError("Required tool fields are missing: " + "; ".join(missing))
            plan._read_only_schedule = read_only
        except ValueError as exc:
            plan.status = "failed"
            for step in plan.steps:
                if step.status == StepStatus.PENDING:
                    step.status = StepStatus.SKIPPED
                    step.error = f"Invalid step graph: {exc}"
                    await self._emit_step_progress(step, on_progress, plan)
            await self._persist_plan_state(plan)
            return

        # Final safety check before execution — the FULL goal, so a
        # disallowed suffix cannot survive to execution time (same bypass as
        # the admission check).
        if not await self._safety_registry.is_allowed(plan.goal):
            plan.status = "failed"
            await self._persist_plan_state(plan)
            logger.error(
                "TaskEngine: Execution aborted for '%s' - Safety revocation triggered.",
                plan.goal[:50],
            )
            return

        await self._report_progress_event(on_progress, {
            "event": "plan_ready", "plan_id": plan.plan_id, "status": "ready",
            "steps_completed": len(plan.succeeded_steps), "steps_total": len(plan.steps),
            "dependency_graph": {key: sorted(dependencies) for key, dependencies in prerequisites.items()},
        })
        plan.status = "running"
        await self._persist_plan_state(plan)

        max_iterations = max(1, len(plan.steps) + 1)
        for _iteration in range(max_iterations):
            pending_steps = [step for step in plan.steps if step.status == StepStatus.PENDING]
            if not pending_steps:
                break

            ready_steps = [
                step
                for step in pending_steps
                if prerequisites[step.step_id] <= completed_ids
            ]
            if not ready_steps:
                for step in pending_steps:
                    step.status = StepStatus.SKIPPED
                    step.error = "A prerequisite did not return a verified result."
                    await self._emit_step_progress(step, on_progress, plan)
                if plan._read_only_schedule:
                    break
                plan.status = "failed"
                await self._persist_plan_state(plan)
                logger.error("TaskEngine: no runnable steps remain for plan %s", plan.plan_id)
                return

            parallel_wave = [step for step in ready_steps if self._can_run_in_parallel(step)][
                : self.MAX_PARALLEL_STEPS
            ]
            ready_ids = [step.step_id for step in ready_steps]
            if parallel_wave:
                wave_ids = [step.step_id for step in parallel_wave]
                for step in parallel_wave:
                    await self._emit_step_progress(
                        step,
                        on_progress,
                        plan,
                        event="step_started",
                        scheduling={
                            "ready": ready_ids, "verified_prerequisites": sorted(prerequisites[step.step_id]),
                            "mode": "read_only_parallel", "wave": wave_ids,
                        },
                    )
                await asyncio.gather(
                    *(self._execute_step_with_retry(step, plan) for step in parallel_wave)
                )
                for step in parallel_wave:
                    if step.status == StepStatus.SUCCEEDED and step.verified:
                        completed_ids.add(step.step_id)
                    await self._emit_step_progress(step, on_progress, plan)
                await self._persist_plan_state(plan)
                if plan.status in {"deferred", "interrupted"}:
                    return
                failed_step = next(
                    (step for step in parallel_wave if step.status == StepStatus.FAILED), None
                )
                if failed_step is not None and not plan._read_only_schedule:
                    await self._fail_plan(
                        plan,
                        completed_ids,
                        f"step '{failed_step.description[:60]}' failed after {failed_step.attempts} attempts",
                    )
                    return
                continue

            step = ready_steps[0]
            await self._emit_step_progress(
                step,
                on_progress,
                plan,
                event="step_started",
                scheduling={
                    "ready": ready_ids, "verified_prerequisites": sorted(prerequisites[step.step_id]),
                    "mode": "ordered_single_step", "wave": [step.step_id],
                },
            )
            await self._execute_step_with_retry(step, plan)
            if step.status == StepStatus.SUCCEEDED and step.verified:
                completed_ids.add(step.step_id)
            await self._emit_step_progress(step, on_progress, plan)
            await self._persist_plan_state(plan)

            if plan.status in {"deferred", "interrupted"}:
                return

            if step.status == StepStatus.FAILED and not plan._read_only_schedule:
                await self._fail_plan(
                    plan,
                    completed_ids,
                    f"step '{step.description[:60]}' failed after {step.attempts} attempts",
                )
                return

        else:
            await self._fail_plan(
                plan,
                completed_ids,
                f"plan {plan.plan_id} exceeded its scheduling iteration limit",
            )
            return

        if plan.status != "failed":
            plan.status = "succeeded" if plan.all_succeeded else "partial"
            await self._persist_plan_state(plan)

    @staticmethod
    def _step_result_text(step: TaskStep | None) -> str:
        if step is None:
            return ""
        for value in (step.raw_result, step.result_summary):
            if value not in (None, ""):
                if isinstance(value, str):
                    return value
                try:
                    return json.dumps(value, ensure_ascii=False, default=str, sort_keys=True)
                except (TypeError, ValueError):
                    return str(value)
        return ""

    def _resolve_step_args(
        self, args: dict[str, Any], plan: TaskPlan, step: TaskStep, *, preflight: bool = False,
        input_digests: dict[str, str] | None = None, allow_partial_outputs: bool = False,
    ) -> dict[str, Any]:
        """Validate declared data flow and bind results once the sources are verified."""
        references = re.compile(r"\{\{\s*(?:step_result:(?P<step_id>[A-Za-z0-9_.:-]+)|previous_result)\s*\}\}")
        steps = {candidate.step_id: candidate for candidate in plan.steps}
        dependencies = {key: steps[key] for key in step.depends_on if key in steps and key != step.step_id}

        def resolve(value: Any, field: str) -> Any:
            if isinstance(value, dict):
                return {key: resolve(item, field) for key, item in value.items()}
            if isinstance(value, list):
                return [resolve(item, field) for item in value]
            if isinstance(value, tuple):
                return tuple(resolve(item, field) for item in value)
            if not isinstance(value, str):
                return value

            def bind(match: re.Match[str]) -> str:
                tool = getattr(self, "_tool_registry", {}).get(step.tool)
                if field not in getattr(tool, "step_output_fields", ()):
                    raise ValueError(f"Step input {field!r} cannot receive another step's output")
                source_id = match.group("step_id")
                if source_id is None and len(dependencies) == 1:
                    source_id = next(iter(dependencies))
                source = dependencies.get(source_id)
                if source is None:
                    raise ValueError(f"Step input {field!r} needs an explicit dependency")
                if source.tool in self.NON_EXECUTING_TOOLS:
                    raise ValueError(f"Step input {field!r} needs an observed result")
                if preflight:
                    return match[0]
                if source.status != StepStatus.SUCCEEDED or not source.verified:
                    raise ValueError(f"Step input {field!r} needs a verified dependency")
                observed = self._step_result_text(source)
                if not observed:
                    raise ValueError(f"Step input {field!r} needs a result from its dependency")
                return observed

            return references.sub(bind, value)

        # A proved literal can contain the same spelling as a legacy template.
        resolved = deepcopy(args) if step.bound_operation_digest else {key: resolve(value, key) for key, value in args.items()}
        registry = getattr(self, "_tool_registry", {})
        self._verify_bound_transform(step, registry)
        checked: set[str] = set()
        visiting: set[str] = set()
        catalog: Mapping[str, Any] | None = None

        def registration_for(owner: TaskStep | None) -> Any:
            nonlocal catalog
            if owner is None or not owner.bound_operation_digest:
                return None
            if catalog is None:
                from core.cognition.invoking_herself import discoverable_skills

                catalog = discoverable_skills()
            return catalog.get(owner.tool)

        def declared_port(owner: TaskStep, field: str, binding: ResultBinding) -> tuple[TaskStep, ResultPort]:
            source = steps.get(binding.source_step) if binding.source_step in owner.depends_on else None
            producer = registry.get(source.tool) if source is not None else None
            port = (port_among(getattr(producer, "result_ports", {}), binding.output) if producer is not None or source is None
                    else registered_result_port(registration_for(source), binding.output))
            if owner.tool in registry:
                accepts = getattr(registry[owner.tool], "result_input_types", {}).get(field)
            elif owner.bound_operation_digest:
                accepts = registered_result_input(registration_for(owner), field)
            else:
                accepts = None
            if (source is None or source is owner or source.tool in self.NON_EXECUTING_TOOLS or not isinstance(port, ResultPort)
                    or accepts != port.annotation or (binding.put_in and port.annotation in (int, bool, float))):
                raise ValueError(f"Step input {field!r} needs a compatible declared output from a dependency")
            return source, port

        def check_output(source: TaskStep, port: ResultPort, field: str, output: str) -> None:
            if source.status != StepStatus.SUCCEEDED or not source.verified or output not in source.observed_outputs:
                raise ValueError(f"Step input {field!r} has no verified output from its dependency")
            if source.observed_output_ports.get(output) != port.identity():
                raise ValueError(f"Step input {field!r} no longer has its admitted output contract")
            if source.step_id in checked:
                return
            if source.step_id in visiting:
                raise ValueError("retained task evidence contains a dependency cycle")
            visiting.add(source.step_id)
            digest = output_digest(
                plan.plan_id, source.step_id, source.tool, source.attempts,
                arguments=source.args, inputs=source.result_bindings, parents=source.observed_input_digests,
                outputs=source.observed_outputs, ports=source.observed_output_ports,
            )
            if digest != source.observed_output_digest:
                raise ValueError(f"Step input {field!r} has a different result from the one recorded")
            for input_field, prior_binding in source.result_bindings.items():
                prior, prior_port = declared_port(source, input_field, prior_binding)
                check_output(prior, prior_port, input_field, prior_binding.output)
                if source.observed_input_digests.get(input_field) != prior.observed_output_digest:
                    raise ValueError(f"Step input {field!r} depends on an earlier result that changed")
            visiting.remove(source.step_id)
            checked.add(source.step_id)

        for field, binding in step.result_bindings.items():
            if field in resolved:
                raise ValueError(f"Step input {field!r} has more than one source")
            source, port = declared_port(step, field, binding)
            if preflight and (
                source.status != StepStatus.SUCCEEDED
                or (allow_partial_outputs and source.observed_outputs
                    and binding.output not in source.observed_outputs)
            ):
                continue
            check_output(source, port, field, binding.output)
            resolved[field] = binding.said_with(port.restore(source.observed_outputs[binding.output]))
            if input_digests is not None:
                input_digests[field] = source.observed_output_digest
        return resolved

    @staticmethod
    def _verify_bound_transform(step: TaskStep, registry: Mapping[str, Callable]) -> None:
        if not step.bound_transform_digest:
            return
        adapter = registry.get(step.tool)
        transform = getattr(adapter, "result_transform", None)
        if (getattr(adapter, "effect_scope", None) != "pure_compute" or not isinstance(transform, ResultTransform)
                or set(transform.input_fields) != step.result_bindings.keys()
                or not step.result_bindings.keys() <= getattr(adapter, "result_input_types", {}).keys()
                or transform.identity(adapter) != step.bound_transform_digest):
            raise ValueError("The admitted calculation changed after this task was planned.")
        if transform.peer_field and (
            step.result_bindings[transform.input_field].source_step
            == step.result_bindings[transform.peer_field].source_step
        ):
            raise ValueError("The admitted calculation needs two distinct observed results.")

    def _verify_bound_operation(self, plan: TaskPlan, step: TaskStep, arguments: dict[str, Any]) -> str | None:
        """Check the exact operation and return its admitted per-invocation effect scope."""
        from core.cognition.invoking_herself import discoverable_skills
        from core.cognition.operation_requests import registered_operation_contract

        if step.tool in self._tool_registry and not step.inquiry_source:
            raise ValueError("A local executor replaced the registered operation")
        registration = discoverable_skills().get(step.tool)
        try:
            # What an earlier step is to give was not there to be admitted. It is held to its own contract, and the rest
            # to what was admitted with the plan.
            admitted = {name: value for name, value in arguments.items() if name not in step.result_bindings}
            contract = registered_operation_contract(step.tool, registration, admitted, plan.goal, inquiry_source=step.inquiry_source)
            if contract.digest != step.bound_operation_digest:
                raise ValueError("The registered operation or its admitted inputs changed")
            if step.result_bindings:
                if len(admitted) != len(arguments):
                    contract = registered_operation_contract(step.tool, registration, arguments, plan.goal, inquiry_source=step.inquiry_source)
                if not within_scope(contract.effect_scope, "read_only"):
                    raise ValueError("What an earlier step gave can be read or looked up, and cannot be acted on")
        except TypeError as exc:
            raise ValueError("The registered operation could not be validated") from exc
        return contract.effect_scope

    def _check_retained_step_inputs(self, plan: TaskPlan, step: TaskStep) -> None:
        """A recovered success needs its original observation and any bound inputs."""
        result = step.raw_result
        # The persisted display string can contain ordinary fault descriptions from a verified read.
        if not result or (isinstance(result, dict) and self._tool_result_is_failure(result)) or tool_requires_reconciliation(result):
            raise ValueError(f"Retained step {step.step_id!r} lacks a successful observation")
        resolved = step.args
        if step.result_bindings or step.observed_input_digests:
            current: dict[str, str] = {}
            resolved = self._resolve_step_args(step.args, plan, step, input_digests=current)
            if current != step.observed_input_digests:
                raise ValueError(f"Step {step.step_id!r} depended on an earlier result that changed")
        if step.tool == "compare_observed_text":
            from core.agency.task_procedure_transforms import checked_file_text_comparison

            # Earlier builds stored the whole small receipt as a display string.
            if isinstance(result, str) and result.startswith("[dict keys=5] "):
                try:
                    result = json.loads(result.removeprefix("[dict keys=5] "))
                except (ValueError, RecursionError):
                    result = None
            if not checked_file_text_comparison(resolved, result) or step.result_summary != result["summary"]:
                raise ValueError("The retained comparison did not match its observed texts.")
        if step.inquiry_source:
            from core.agency.task_inquiry import check_inquiry
            from core.cognition.invoking_herself import discoverable_skills

            self._verify_bound_operation(plan, step, resolved)
            if not isinstance(result, Mapping):
                raise ValueError("The retained inquiry lacks its source observations.")
            try:
                complete, summary = check_inquiry(discoverable_skills().get(step.tool), step.inquiry_source,
                                                  resolved, result, step.bound_operation_digest)
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError("The retained source receipt could not be checked.") from exc
            if not complete or summary != step.result_summary:
                raise ValueError("The retained inquiry does not establish its reported result.")
        from core.cognition.floor_execution import FLOOR_TASK_TOOL

        problem = resolved.get("problem")
        if isinstance(result, dict) and "computation_receipt" in result:
            if not self._checked_computation_receipt(result, problem):
                raise ValueError(f"Retained step {step.step_id!r} has a different computation receipt")
            summary = result.get("summary")
            if not isinstance(summary, str) or not summary.strip():
                raise ValueError(f"Retained step {step.step_id!r} lacks its computation summary")
            expected = self._compact_tool_result(summary)
            if put := [str(resolved[field]) for field, binding in step.result_bindings.items() if binding.put_in]:
                expected = self._compact_tool_result(f"{'; '.join(put)}: {expected}")
            if step.result_summary != expected:
                raise ValueError(f"Retained step {step.step_id!r} has a different computation summary")
        elif step.tool == FLOOR_TASK_TOOL:
            from core.cognition.native_problem import OBSERVED_PROBLEM_CHARS, native_directive_input, read_native_problem

            if isinstance(problem, ObservedFileText):
                native = read_native_problem(problem.text, max_chars=OBSERVED_PROBLEM_CHARS) is not None
            else:
                native = isinstance(problem, str) and native_directive_input(problem) is not None
            if native:
                raise ValueError(f"Retained step {step.step_id!r} lacks its computation receipt")

    def _capture_bound_outputs(self, step: TaskStep, plan: TaskPlan, result: Any) -> None:
        uses = {
            binding.output for follower in plan.steps if follower.status == StepStatus.PENDING
            for binding in follower.result_bindings.values()
            if binding.source_step == step.step_id
        }
        if not uses:
            return
        declared = getattr(self._tool_registry[step.tool], "result_ports", {}) if step.tool in self._tool_registry else None
        registration = None
        if declared is None and step.bound_operation_digest:
            from core.cognition.invoking_herself import discoverable_skills

            catalog = discoverable_skills()
            registration = catalog.get(step.tool)
        ports = {
            key: port for key in uses
            if (port := registered_result_port(registration, key) if declared is None else port_among(declared, key)) is not None
        }
        values, contracts = {}, {}
        first_failure = None
        for key in sorted(uses):
            try:
                port = ports[key]
                value = port.capture(result, max_bytes=self.MAX_BOUND_RESULT_BYTES)
                contract = port.identity()
            except (KeyError, TypeError, ValueError) as exc:
                if first_failure is None:
                    first_failure = exc
                continue
            values[key], contracts[key] = value, contract
        if first_failure is not None and (not values or step.read_only_at_dispatch is not True):
            raise first_failure
        step.observed_output_digest = output_digest(
            plan.plan_id, step.step_id, step.tool, step.attempts,
            arguments=step.args, inputs=step.result_bindings, parents=step.observed_input_digests,
            outputs=values, ports=contracts,
        )
        step.observed_outputs = values
        step.observed_output_ports = contracts

    async def _execute_step_with_retry(self, step: TaskStep, plan: TaskPlan) -> None:
        """Execute a single step with up to MAX_RETRIES retries."""
        may_have_applied = False
        for attempt in range(self.MAX_RETRIES + 1):
            # Query resilience engine to see if we should persist this tool_execution
            try:
                from core.container import ServiceContainer
                resilience = ServiceContainer.get("resilience_engine", default=None)
                if resilience and not resilience.should_persist("tool_execution"):
                    step.error = "Suppressed by ResilienceEngine: depletion or excessive failures"
                    logger.warning("TaskEngine: step '%s' retry suppressed by ResilienceEngine", step.description[:40])
                    break
            except (ImportError, AttributeError, KeyError, RuntimeError) as res_err:
                logger.debug("Failed to check should_persist: %s", res_err)

            step.read_only_at_dispatch = None if step.bound_operation_digest else await asyncio.to_thread(
                self._tool_is_read_only, step.tool,
            )
            step.attempts += 1
            step.status = StepStatus.RUNNING
            step.started_at = time.time()
            step.completed_at = None
            step.verified = False
            step.observed_outputs.clear()
            step.observed_output_ports.clear()
            step.observed_output_digest = ""
            step.observed_input_digests.clear()
            self._record_coding_execution(
                "record_execution_step",
                step_description=step.description,
                tool_name=step.tool,
                status="running",
                attempt=step.attempts,
                success_criterion=step.success_criterion,
                steps_completed=len(plan.succeeded_steps),
                steps_total=len(plan.steps),
            )
            # Dynamically scale step timeout based on ResilienceEngine effort
            step_timeout = self.STEP_TIMEOUT
            try:
                from core.container import ServiceContainer
                resilience = ServiceContainer.get("resilience_engine", default=None)
                if resilience:
                    effort = resilience.get_effort_modifier()
                    step_timeout = max(15.0, self.STEP_TIMEOUT * max(0.3, effort))
            except (ImportError, AttributeError, KeyError, RuntimeError) as e:
                logger.debug("Failed to retrieve resilience effort modifier: %s", e)

            try:
                # Issue ATE-001: asyncio.timeout() is 3.11+, use wait_for for compatibility
                try:
                    resolved_args = self._resolve_step_args(step.args, plan, step, input_digests=step.observed_input_digests)
                    if step.inquiry_source and not step.bound_operation_digest:
                        raise ValueError("A source-directed step lacks its registered operation contract")
                    if step.bound_operation_digest:
                        scope = await asyncio.to_thread(self._verify_bound_operation, plan, step, resolved_args)
                        step.read_only_at_dispatch = within_scope(scope, "read_only")
                except ValueError as exc:
                    step.error = str(exc)
                    break
                admitted_inputs = dict(step.observed_input_digests)
                admitted_operation = step.bound_operation_digest
                durable = await self._persist_plan_state(plan)
                if not durable and not plan.is_shadow and not step.read_only_at_dispatch:
                    step.error = "Action did not dispatch because its recovery record could not be saved."
                    break
                try:
                    if step.bound_operation_digest != admitted_operation:
                        raise ValueError("The operation changed while its attempt was being saved.")
                    if admitted_operation:
                        scope = await asyncio.to_thread(self._verify_bound_operation, plan, step, step.args)
                        if plan._read_only_schedule and not within_scope(scope, "read_only"):
                            raise ValueError("The operation no longer meets this plan's read-only scope.")
                    elif plan._read_only_schedule and not step.bound_transform_digest and not self._tool_is_read_only(step.tool):
                        raise ValueError("The operation no longer meets this plan's read-only scope.")
                    if admitted_inputs or step.result_bindings:
                        current_inputs: dict[str, str] = {}
                        current_args = self._resolve_step_args(step.args, plan, step, input_digests=current_inputs)
                        if (current_inputs != admitted_inputs or current_args != resolved_args
                                or step.observed_input_digests != admitted_inputs):
                            raise ValueError("The observed inputs changed while the attempt was being saved.")
                    self._verify_bound_transform(step, getattr(self, "_tool_registry", {}))
                except ValueError as exc:
                    step.error = str(exc)
                    break
                inquiry_registration = None
                dispatch_context = plan.context
                dispatch_options = {}
                if step.inquiry_source:
                    from core.agency.task_inquiry import inquiry_context
                    from core.cognition.invoking_herself import discoverable_skills

                    inquiry_registration = await asyncio.to_thread(lambda: discoverable_skills().get(step.tool))
                    dispatch_context = dict(plan.context or {})
                    dispatch_context.update(await asyncio.to_thread(
                        inquiry_context, inquiry_registration, step.inquiry_source, resolved_args,
                    ))
                    dispatch_options["registered"] = True
                may_have_applied = not plan.is_shadow and not step.read_only_at_dispatch
                raw_result = await asyncio.wait_for(
                    self._invoke_tool(
                        step.tool,
                        resolved_args,
                        plan.token_id,
                        plan.is_shadow,
                        origin=self._context_origin(plan.context),
                        payload_context=dispatch_context,
                        **dispatch_options,
                    ),
                    timeout=step_timeout,
                )

                requires_reconciliation = tool_requires_reconciliation(raw_result) or (
                    may_have_applied and isinstance(raw_result, Mapping) and tool_receipt_is_unconfirmed(raw_result)
                )
                deferred_reason = self._tool_result_deferral_reason(raw_result) if not requires_reconciliation else ""
                if deferred_reason and (not may_have_applied or undispatched_tool_deferral(raw_result)):
                    raise TaskExecutionDeferred(deferred_reason)
                if deferred_reason:
                    requires_reconciliation = True

                text_comparison = step.tool == "compare_observed_text"
                if text_comparison and (not isinstance(raw_result, Mapping) or raw_result.get("ok") is not False):
                    from core.agency.task_procedure_transforms import checked_file_text_comparison

                    if not checked_file_text_comparison(resolved_args, raw_result):
                        raw_result = {"ok": False, "error": "The comparison did not match its observed texts."}
                step.raw_result = self._compact_tool_result(raw_result)
                summary = raw_result.get("summary") if isinstance(raw_result, Mapping) else None
                step.result_summary = self._compact_tool_result(summary) if isinstance(summary, str) and summary else step.raw_result
                # What was read is what was asked for, and the line about it can be a count: "5 passage(s) in her library".
                says = raw_result.get("text") if step.success_criterion == IT_ANSWERED and isinstance(raw_result, Mapping) else None
                if isinstance(says, str) and says.strip():
                    step.result_summary = self._compact_tool_result(f"{summary}: {says}" if isinstance(summary, str) and summary else says)
                # The question as it was put, so that what she found in the step before can be seen, and seen to be wrong.
                if put := [str(resolved_args[field]) for field, one in step.result_bindings.items() if one.put_in]:
                    step.result_summary = self._compact_tool_result(f"{'; '.join(put)}: {step.result_summary}")
                if isinstance(raw_result, Mapping) and raw_result.get("simulated") is True:
                    step.status = StepStatus.SKIPPED
                    step.verified = False
                    step.error = "shadow mode skipped this action"
                    step.completed_at = time.time()
                    await self._persist_plan_state(plan)
                    return

                # Verify the step succeeded
                self._record_coding_execution(
                    "record_execution_step",
                    step_description=step.description,
                    tool_name=step.tool,
                    status="verifying",
                    attempt=step.attempts,
                    result_summary=step.result_summary or "",
                    success_criterion=step.success_criterion,
                    steps_completed=len(plan.succeeded_steps),
                    steps_total=len(plan.steps),
                )
                step.came_to_nothing = not step.inquiry_source and step.read_only_at_dispatch is True and _came_to_nothing(raw_result)
                if step.inquiry_source and not requires_reconciliation and isinstance(raw_result, Mapping) and (
                    raw_result.get("ok", raw_result.get("success")) is True
                    and not tool_receipt_is_unconfirmed(raw_result)
                    and tool_execution_outcome({**raw_result, "ok": raw_result.get("ok", raw_result.get("success"))}) == "ok"
                ):
                    from core.agency.task_inquiry import check_inquiry, retain_inquiry

                    try:
                        step.raw_result = await asyncio.to_thread(
                            retain_inquiry, inquiry_registration, step.inquiry_source, resolved_args,
                            raw_result, step.bound_operation_digest, max_bytes=self.MAX_BOUND_RESULT_BYTES,
                        )
                        verified, step.result_summary = await asyncio.to_thread(
                            check_inquiry, inquiry_registration, step.inquiry_source, resolved_args,
                            step.raw_result, step.bound_operation_digest,
                        )
                    except (KeyError, TypeError, ValueError) as exc:
                        step.error = str(exc)
                        break
                    if not verified:
                        step.error = step.result_summary.split("\n\n", 1)[0]
                        break
                else:
                    verified = not step.inquiry_source and not requires_reconciliation and await self._verify_step(step, raw_result)
                if verified and isinstance(raw_result, Mapping) and "computation_receipt" in raw_result:
                    verified = await asyncio.to_thread(
                        self._checked_computation_receipt, raw_result, resolved_args.get("problem"),
                    )
                if verified:
                    try:
                        if (isinstance(raw_result, dict)
                                and (text_comparison or isinstance(raw_result.get("computation_receipt"), dict))):
                            encoded_receipt = json.dumps(raw_result, ensure_ascii=False, allow_nan=False).encode()
                            if len(encoded_receipt) > self.MAX_BOUND_RESULT_BYTES:
                                raise ValueError("the computation receipt exceeds the retained result size limit")
                            step.raw_result = raw_result
                        # The bound source determines the material delivered to a follower.
                        port_result = raw_result
                        if step.inquiry_source:
                            from core.agency.task_inquiry import inquiry_port_result

                            port_result = await asyncio.to_thread(
                                inquiry_port_result, inquiry_registration, step.inquiry_source,
                                resolved_args, raw_result, step.raw_result,
                            )
                        # Off her event loop: who a search was after is read from its pages by her grammar and her reader.
                        await asyncio.to_thread(self._capture_bound_outputs, step, plan, port_result)
                    except (KeyError, TypeError, ValueError) as exc:
                        step.error = f"The step verified, but its required output could not be retained: {exc}"
                        # A reading without what the next step needs of it came to nothing, and another of hers may have it.
                        step.came_to_nothing = not step.inquiry_source and step.read_only_at_dispatch is True
                        break
                    step.status = StepStatus.SUCCEEDED
                    step.verified = True
                    may_have_applied = False
                    step.error = None
                    step.completed_at = time.time()
                    self._record_coding_execution(
                        "record_execution_step",
                        step_description=step.description,
                        tool_name=step.tool,
                        status="verified",
                        attempt=step.attempts,
                        result_summary=step.result_summary or "",
                        success_criterion=step.success_criterion,
                        steps_completed=len(plan.succeeded_steps) + 1,
                        steps_total=len(plan.steps),
                    )
                    logger.debug(
                        "TaskEngine: step '%s' succeeded (attempt %d)",
                        step.description[:40],
                        attempt + 1,
                    )

                    # Record success to ResilienceEngine
                    try:
                        from core.container import ServiceContainer
                        resilience = ServiceContainer.get("resilience_engine", default=None)
                        if resilience:
                            resilience.record_success("tool_execution", stakes=0.5)
                    except (ImportError, AttributeError, KeyError, RuntimeError) as res_err:
                        logger.debug("Failed to record success: %s", res_err)

                    await self._persist_plan_state(plan)
                    return
                else:
                    reported_error = raw_result.get("error") if isinstance(raw_result, Mapping) else None
                    step.error = reported_error[:400] if isinstance(reported_error, str) and reported_error else "verification failed"
                    self._record_coding_execution(
                        "record_execution_step",
                        step_description=step.description,
                        tool_name=step.tool,
                        status="verification_failed",
                        attempt=step.attempts,
                        result_summary=step.result_summary or "",
                        error=step.error,
                        success_criterion=step.success_criterion,
                        steps_completed=len(plan.succeeded_steps),
                        steps_total=len(plan.steps),
                    )
                    logger.warning(
                        "TaskEngine: step '%s' verification failed (attempt %d)",
                        step.description[:40],
                        attempt + 1,
                    )

                    # Record failure to ResilienceEngine
                    try:
                        from core.container import ServiceContainer
                        resilience = ServiceContainer.get("resilience_engine", default=None)
                        if resilience:
                            resilience.record_failure("tool_execution", severity=0.3, stakes=0.5)
                    except (ImportError, AttributeError, KeyError, RuntimeError) as res_err:
                        logger.debug("Failed to record verification failure: %s", res_err)

                    if requires_reconciliation:
                        may_have_applied = True
                        break
                    no_effect = (
                        isinstance(raw_result, Mapping)
                        and raw_result.get("post_action_receipt_pending") is not True
                        and raw_result.get("effect_verified") is not True
                        and (
                            raw_result.get("input_dispatched") is False
                            or ("input_dispatched" not in raw_result
                                and raw_result.get("transport_succeeded") is False
                                and raw_result.get("effect_verified") is False)
                        )
                    )
                    if no_effect:
                        may_have_applied = False
                    if not (no_effect and raw_result.get("retry_safe") is True):
                        break
                    if attempt < self.MAX_RETRIES:
                        self._record_coding_execution(
                            "record_execution_repair",
                            step_description=step.description,
                            reason="the executor confirmed dispatch did not occur",
                            new_args=step.args,
                        )
                    await self._persist_plan_state(plan)

            except TaskExecutionDeferred as exc:
                # Admission pressure and boot grace are scheduling facts, not
                # failed actions. Preserve the exact step and its attempt
                # budget so the plan can resume when the runtime is ready.
                step.attempts = max(0, step.attempts - 1)
                step.status = StepStatus.PENDING
                step.error = f"execution deferred: {exc.reason}"
                step.started_at = None
                step.completed_at = None
                step.read_only_at_dispatch = None
                plan.status = "deferred"
                plan.context["execution_deferred_reason"] = exc.reason
                plan.context["execution_deferred_at"] = time.time()
                await self._persist_plan_state(plan)
                logger.info(
                    "TaskEngine: step '%s' deferred without consuming an attempt: %s",
                    step.description[:40],
                    exc.reason,
                )
                return
            except TimeoutError:
                step.error = f"timeout after {step_timeout}s"
                step.came_to_nothing = step.read_only_at_dispatch is True
                self._record_coding_execution(
                    "record_execution_step",
                    step_description=step.description,
                    tool_name=step.tool,
                    status="timeout",
                    attempt=step.attempts,
                    error=step.error,
                    success_criterion=step.success_criterion,
                    steps_completed=len(plan.succeeded_steps),
                    steps_total=len(plan.steps),
                )
                logger.warning(
                    "TaskEngine: step '%s' timed out (attempt %d)",
                    step.description[:40],
                    attempt + 1,
                )

                # Record failure to ResilienceEngine
                try:
                    from core.container import ServiceContainer
                    resilience = ServiceContainer.get("resilience_engine", default=None)
                    if resilience:
                        resilience.record_failure("tool_execution", severity=0.6, stakes=0.5)
                except (ImportError, AttributeError, KeyError, RuntimeError) as res_err:
                    logger.debug("Failed to record timeout failure: %s", res_err)

                await self._persist_plan_state(plan)
                break
            except asyncio.CancelledError:
                # Shutdown/caller cancellation must abort the plan, not be
                # laundered into another retry-and-fallback cycle that
                # eventually synthesizes a "result" nobody asked to finish.
                if may_have_applied:
                    step.status = StepStatus.RECONCILIATION_REQUIRED
                    step.completed_at = time.time()
                    step.error = "The caller cancelled while the action could have been taking effect."
                    plan.status = "interrupted"
                    await self._persist_plan_state(plan)
                elif step.status == StepStatus.RUNNING:
                    step.status = StepStatus.PENDING
                    step.attempts = max(0, step.attempts - 1)
                    step.started_at = None
                    step.read_only_at_dispatch = None
                logger.info(
                    "TaskEngine: step '%s' cancelled; aborting plan.",
                    step.description[:40],
                )
                raise
            except (RuntimeError, AttributeError, OSError) as e:
                record_degradation(
                    "autonomous_task_engine",
                    e,
                    action="retained the action outcome and reported the execution error to resilience",
                    extra={
                        "plan_id": plan.plan_id,
                        "step_id": step.step_id,
                        "tool": step.tool,
                        "attempt": step.attempts,
                    },
                )
                step.error = str(e)
                self._record_coding_execution(
                    "record_execution_step",
                    step_description=step.description,
                    tool_name=step.tool,
                    status="failed",
                    attempt=step.attempts,
                    error=step.error,
                    success_criterion=step.success_criterion,
                    steps_completed=len(plan.succeeded_steps),
                    steps_total=len(plan.steps),
                )
                logger.warning(
                    "TaskEngine: step '%s' error: %s (attempt %d)",
                    step.description[:40],
                    e,
                    attempt + 1,
                )

                # Record failure to ResilienceEngine
                try:
                    from core.container import ServiceContainer
                    resilience = ServiceContainer.get("resilience_engine", default=None)
                    if resilience:
                        resilience.record_failure("tool_execution", severity=0.8, stakes=0.5)
                except (ImportError, AttributeError, KeyError, RuntimeError) as res_err:
                    logger.debug("Failed to record exception failure: %s", res_err)

                await self._persist_plan_state(plan)
                break

        if may_have_applied:
            step.status = StepStatus.RECONCILIATION_REQUIRED
            plan.status = "interrupted"
        else:
            step.status = StepStatus.FAILED
        step.completed_at = time.time()
        await self._persist_plan_state(plan)

    # ── Verification ─────────────────────────────────────────────────────────

    @staticmethod
    def _checked_computation_receipt(result: Mapping[str, Any], problem: Any) -> bool:
        from hashlib import sha256

        from core.cognition.native_problem import (
            OBSERVED_PROBLEM_CHARS,
            directive_notation_limit,
            native_directive_input,
            read_native_problem,
        )
        from core.runtime.chat_delivery_journal import canonical_request_hash

        receipt = result.get("computation_receipt")
        if not isinstance(receipt, dict):
            return False
        if receipt.get("schema") == "aura.floor_analysis.v1":
            from core.cognition.floor_execution import check_floor_result

            if isinstance(problem, ObservedFileText):
                root = "file-reading:" + canonical_request_hash(problem.model_dump())
                return check_floor_result(result, problem.text, source_root=root)
            return isinstance(problem, str) and check_floor_result(result, problem, source_root="task-floor-request")
        if receipt.get("schema") != "aura.native_problem_result.v1":
            return False
        body = {key: value for key, value in receipt.items() if key != "receipt_sha256"}
        try:
            if receipt.get("receipt_sha256") != canonical_request_hash(body):
                return False
        except (TypeError, ValueError, RecursionError):
            return False
        complete = receipt.get("complete") is True and (
            receipt.get("status") == "checked"
            or (receipt.get("status") == "supported" and receipt.get("backend") == "stochastic choice acquisition")
        )
        if not complete:
            return False
        if isinstance(problem, ObservedFileText):
            source = problem.text
            roots = ("file-reading:" + canonical_request_hash(problem.model_dump()),)
            admitted = read_native_problem(source, max_chars=OBSERVED_PROBLEM_CHARS)
        elif isinstance(problem, str):
            source = native_directive_input(problem)
            if source is None:
                return False
            roots = (sha256(problem.encode()).hexdigest(),) if source != problem else ()
            admitted = read_native_problem(source, max_chars=directive_notation_limit(problem, source))
        else:
            return False
        if not (
            isinstance(receipt.get("source_roots"), (list, tuple))
            and tuple(receipt["source_roots"]) == roots
            and receipt.get("source_sha256") == sha256(source.encode()).hexdigest()
            and admitted is not None
            and admitted == (receipt.get("backend"), receipt.get("way"), receipt.get("inputs"))
        ):
            return False
        from core.cognition.worked_apart import passes_required_replay

        if not passes_required_replay(
            admitted[0], admitted[2],
            tuple(receipt.get(name) for name in ("asked", "answer", "method", "worker_evidence")),
        ):
            return False
        if admitted[0] == "observed task evaluation":
            from core.cognition.observed_task_learning import (
                ObservedTaskEvaluation, describe_observed_task_evaluation, evaluate_observed_task,
            )

            try:
                replayed = evaluate_observed_task(ObservedTaskEvaluation.model_validate(admitted[2]))
                evidence = receipt.get("worker_evidence")
                if not isinstance(evidence, dict) or canonical_request_hash(evidence) != canonical_request_hash(replayed):
                    return False
            except (TypeError, ValueError, RecursionError):
                return False
            asked, answer, method = describe_observed_task_evaluation(replayed)
            summary = f"{asked[:1].upper()}{asked[1:]} yielded {answer}. {method}"
            return (
                (receipt.get("asked"), receipt.get("answer"), receipt.get("method")) == (asked, answer, method)
                and result.get("summary", summary) == summary
            )
        if admitted[0] == "stochastic choice acquisition":
            from core.cognition.stochastic_choice_acquisition import (
                StochasticChoiceWorld, describe_stochastic_comparison, recheck_stochastic_snapshot,
            )

            spec = StochasticChoiceWorld.model_validate(admitted[2])
            evidence = receipt.get("worker_evidence")
            if (receipt.get("status") != "supported" or not isinstance(evidence, dict)
                    or evidence.get("status") != "supported"
                    or not recheck_stochastic_snapshot(
                        spec, evidence.get("statistical_comparison"),
                    )):
                return False
            if tuple(receipt.get(field) for field in ("asked", "answer", "method")) != describe_stochastic_comparison(
                spec, evidence["statistical_comparison"],
            ):
                return False
        return True

    @staticmethod
    def _answered(tool_name: str, result: Any) -> bool:
        """Whether an ability says it succeeded and gave back what it declares it gives back."""
        from core.container import ServiceContainer
        from core.skills.what_each_gives import not_as_declared

        if not isinstance(result, Mapping) or result.get("ok") is not True:
            return False
        capabilities = ServiceContainer.peek("capability_engine", default=None)
        meta = capabilities.skills.get(capabilities.resolve_skill_name(tool_name)) if capabilities is not None else None
        return not not_as_declared(tool_name, meta, dict(result))

    async def _verify_step(self, step: TaskStep, result: Any) -> bool:
        """Check the result against the execution evidence for this step."""
        if step.tool in self.NON_EXECUTING_TOOLS or not result or tool_requires_reconciliation(result):
            return False

        # A tool result that ANNOUNCES its own failure (even as a plain
        # string like "Search failed") never satisfies a success criterion,
        # however trivial. This closes the gap where non-empty failure text
        # passed the "non-empty" / "any result" criteria.
        if self._tool_result_is_failure(result):
            return False
        if isinstance(result, Mapping) and (
            tool_receipt_is_unconfirmed(result)
            or ("status" in result or "deferred" in result) and tool_execution_outcome(result) != "ok"
        ):
            return False

        effect_possible = step.read_only_at_dispatch is False
        if isinstance(result, Mapping):
            if result.get("post_action_receipt_pending") is True or result.get("receipt_persisted") is False:
                return False
            if effect_possible and (result.get("effect_verified") is False or result.get("input_dispatched") is False):
                return False
            if "post_action_receipt_id" in result:
                receipt_id = result["post_action_receipt_id"]
                if not isinstance(receipt_id, str) or not receipt_id:
                    return False
                from core.runtime.post_action_receipt import get_post_action_receipt_store

                try:
                    receipt = await asyncio.to_thread(
                        lambda: get_post_action_receipt_store().get_receipt(receipt_id)
                    )
                except (OSError, ValueError) as exc:
                    record_degradation("autonomous_task_engine", exc, action="left step unverified")
                    return False
                return (
                    receipt is not None
                    and receipt.action_id == result.get("action_id")
                    and receipt.request_digest == result.get("request_digest")
                    and receipt.output_hash == result.get("post_action_output_hash")
                    and receipt.effect_verified is True
                    and receipt.welfare_transaction_completed is True
                    and receipt.status == SkillStatus.SUCCESS_VERIFIED
                )
            verdict = result.get("expectation_verdict")
            if isinstance(verdict, Mapping):
                return verdict.get("passed") is True and verdict.get("status") == SkillStatus.SUCCESS_VERIFIED

            if result.get("verified") is True:
                return True
            if result.get("ok") is True and result.get("effect_verified") is True:
                return True

        # A step that could change the world needs an explicitly verified return.
        # Legacy content criteria still describe observations made by read-only steps.
        if effect_possible:
            return False
        if step.success_criterion == IT_ANSWERED:
            return step.read_only_at_dispatch is True and await asyncio.to_thread(self._answered, step.tool, result)
        result_str = str(result)[:1000]
        criterion = str(step.success_criterion or "").lower()
        if isinstance(result, Mapping):
            exit_code = result.get("exit_code", result.get("return_code"))
            if criterion and any(
                marker in criterion for marker in ("no error", "without error", "completes")
            ):
                if exit_code == 0 and not result.get("stderr"):
                    return True

        if criterion:
            contains_match = re.search(
                r"(?:contains?|includes?|mentions?)\s+['\"]([^'\"]+)['\"]", criterion
            )
            if contains_match:
                needle = contains_match.group(1).strip().lower()
                if needle and needle in result_str.lower():
                    return True
            if any(
                marker in criterion
                for marker in ("non-empty", "non empty", "response is non-empty", "any result")
            ):
                return bool(result_str.strip())
            if "file exists" in criterion and names_any(
                result_str, ("exists", "found", "present")
            ):
                return True

        # Fast path: trivial criteria
        trivial_pass = ["step completes", "non-empty", "any result", "no error"]
        if any(t in step.success_criterion.lower() for t in trivial_pass):
            return bool(result_str.strip())

        return False

    # ── Rollback ─────────────────────────────────────────────────────────────

    async def _rollback_completed(self, plan: TaskPlan, completed_ids: set) -> None:
        """Rollback completed steps in reverse order after failure."""
        to_rollback = [
            s for s in reversed(plan.steps) if s.step_id in completed_ids and s.rollback_action
        ]
        for step in to_rollback:
            logger.info("TaskEngine: rolling back '%s'", step.description[:40])
            try:
                # Rollback runs under the SAME plan token and shadow flag as
                # the plan it undoes: without them a shadow (dry-run) plan
                # could fire a real rollback side effect, and a real rollback
                # could run without the plan's scoped authority.
                rollback_result = await self._invoke_tool(
                    step.rollback_action,
                    step.rollback_args,
                    token_id=plan.token_id,
                    is_shadow=plan.is_shadow,
                    origin=self._context_origin(plan.context),
                    payload_context=plan.context,
                )
                # A rollback that returned a failure value did not restore
                # state — do not mark the step ROLLED_BACK on a bare
                # non-exception, or the ledger claims a restore that never
                # happened.
                if self._tool_result_is_failure(rollback_result):
                    logger.error(
                        "Rollback for '%s' returned failure: %s",
                        step.description[:40],
                        str(rollback_result)[:120],
                    )
                    record_degradation(
                        "autonomous_task_engine",
                        RuntimeError("rollback_returned_failure"),
                        severity="error",
                        action="left step NOT marked rolled-back after failed rollback",
                    )
                    continue
                step.status = StepStatus.ROLLED_BACK
            except asyncio.CancelledError:
                raise
            except (RuntimeError, AttributeError, TypeError, ValueError) as e:
                record_degradation("autonomous_task_engine", e)
                logger.warning("Rollback failed for step '%s': %s", step.description[:40], e)

    # ── Result synthesis ──────────────────────────────────────────────────────

    async def _synthesize_result(self, plan: TaskPlan, duration: float) -> TaskResult:
        """Report the work recorded by the task engine."""
        plan.completed_at = time.time()
        candidates: set[str] = set()
        lost_dependency = ""
        for step in plan.succeeded_steps:
            try:
                await asyncio.to_thread(self._check_retained_step_inputs, plan, step)
            except ValueError as exc:
                lost_dependency = lost_dependency or str(exc)
                continue
            candidates.add(step.step_id)
        verified = plan._settled_ids(candidates)
        if verified != candidates and not lost_dependency:
            lost_dependency = "A retained step lacks a verified prerequisite result"
        verified_steps = [step for step in plan.steps if step.step_id in verified]
        total = len(plan.steps)
        completed = len(verified_steps)
        if plan.status not in {"failed", "aborted", "rejected"}:
            if total and completed == total:
                plan.status = "succeeded"
            else:
                plan.status = "partial" if completed else "failed"

        evidence = [f"[{step.description[:40]}] {str(step.raw_result)[:200]}" for step in verified_steps]
        summary = f"Verified {completed}/{total} steps toward '{plan.goal}'."
        if verified_steps:
            consumed = {binding.source_step for step in verified_steps for binding in step.result_bindings.values()}
            delivered = [
                step for step in verified_steps
                if step.step_id not in consumed or step.result_bindings
                or getattr(self._tool_registry.get(step.tool), "effect_scope", None) == "pure_compute"
            ]
            detail = "\n".join(str(step.result_summary or step.raw_result) if step.inquiry_source else str(step.result_summary or step.raw_result)[:200] for step in delivered)
            summary = f"{summary} {detail}"
        for step in plan.steps:
            if (step.inquiry_source and step.step_id not in verified and isinstance(step.raw_result, Mapping)
                    and "inquiry_receipt" in step.raw_result):
                try:
                    from core.agency.task_inquiry import check_inquiry
                    from core.cognition.invoking_herself import discoverable_skills

                    await asyncio.to_thread(self._verify_bound_operation, plan, step, step.args)
                    complete, observed = await asyncio.to_thread(
                        check_inquiry, discoverable_skills().get(step.tool), step.inquiry_source, step.args,
                        step.raw_result, step.bound_operation_digest,
                    )
                except (KeyError, TypeError, ValueError):
                    continue
                if not complete:
                    summary = f"{summary} {observed}"
        if plan.status != "succeeded":
            reason = lost_dependency or next((step.error for step in plan.steps if step.error), None)
            summary = f"{summary} {reason or f'The goal ended with status {plan.status}.'}"
        used = {(step.asked or (plan.goal if total == 1 else ""), step.tool) for step in plan.steps}
        if others := [one for one in plan.exhausted_reads if (one["asked"], one["tool"]) not in used]:
            summary = f"{summary} Tried and came to nothing: " + "; ".join(f"{one['tool']} ({str(one['why'])[:160]})" for one in others) + "."
        plan.final_result = summary
        succeeded = plan.status == "succeeded"
        return TaskResult(
            plan_id=plan.plan_id,
            goal=plan.goal,
            succeeded=succeeded,
            summary=summary,
            trace_id=plan.trace_id,
            steps_completed=completed,
            steps_total=total,
            evidence=evidence[:6],
            duration_s=duration,
            completion_status=(SkillStatus.SUCCESS_VERIFIED if succeeded else
                               SkillStatus.PARTIAL_SUCCESS if completed and plan.status == "partial" else None),
        )

    # ── State integration ─────────────────────────────────────────────────────

    def _update_state_goals(self, plan: TaskPlan) -> None:
        """Keep AuraState.cognition.active_goals in sync with running plans."""
        if plan.is_shadow:
            return
        try:
            from core.container import ServiceContainer

            goal_engine = ServiceContainer.get("goal_engine", default=None)
            if goal_engine and hasattr(goal_engine, "sync_task_plan"):
                goal_engine.sync_task_plan(plan, context=getattr(plan, "context", None))

            state = getattr(self.kernel, "state", None)
            if state is None:
                return
            cognition = getattr(state, "cognition", None)
            if cognition is None:
                return

            # The goal engine owns this projection; the raw list written here
            # dropped the urgency the workspace prices deliberation's bid on.
            if goal_engine and hasattr(goal_engine, "project_onto"):
                goal_engine.project_onto(cognition, plan=plan)
                return
            if goal_engine and hasattr(goal_engine, "get_active_goals"):
                try:
                    cognition.active_goals = goal_engine.get_active_goals(
                        limit=6,
                        include_external=False,
                        actionable_only=True,
                    )
                    if not cognition.active_goals:
                        cognition.active_goals = goal_engine.get_active_goals(
                            limit=6,
                            include_external=True,
                            actionable_only=True,
                        )
                    # The first goal listed is not taken up for being listed (goal_engine_projection.py).
                    if plan.status in {"starting", "running"} and not getattr(cognition, "current_objective", None):
                        cognition.current_objective = str(plan.goal or "")
                    return
                except (OSError, ConnectionError, TimeoutError) as exc:
                    record_degradation("autonomous_task_engine", exc)
                    logger.debug("GoalEngine-backed state sync failed: %s", exc)

            if not hasattr(cognition, "active_goals") or cognition.active_goals is None:
                cognition.active_goals = []

            cognition.active_goals = [
                g for g in cognition.active_goals if g.get("plan_id") != plan.plan_id
            ]
            if plan.plan_id in self._active_plans:
                cognition.active_goals.append(
                    {
                        "plan_id": plan.plan_id,
                        "goal": plan.goal[:80],
                        "status": plan.status,
                        "steps_done": len(plan.succeeded_steps),
                        "steps_total": len(plan.steps),
                    }
                )
        except (ImportError, AttributeError, RuntimeError) as e:
            record_degradation("autonomous_task_engine", e)
            logger.debug("State goal update failed: %s", e)

    # ── Default tools ─────────────────────────────────────────────────────────

    def _register_default_tools(self) -> None:
        """Register the core tool set that the engine can always use."""
        from core.agency.task_procedure_transforms import OBSERVED_PROCEDURE_TRANSFORMS, observed_procedure_result_ports
        from core.cognition.floor_execution import FLOOR_TASK_TOOL

        async def _prove_floor(problem: str | ObservedFileText) -> dict[str, Any]:
            """Compile the admitted goal again and hand the observation to the shared proof worker."""
            from core.cognition.floor_execution import FloorInputDeferred, read_floor_input, work_out_floor_problem

            from core.cognition.native_problem import (
                OBSERVED_PROBLEM_CHARS, work_out_native_directive, work_out_native_problem,
            )
            from core.runtime.chat_delivery_journal import canonical_request_hash

            roots = frozenset()
            origin = "task-floor-request"
            if isinstance(problem, ObservedFileText):
                roots = frozenset({"file-reading:" + canonical_request_hash(problem.model_dump())})
                origin, problem = "task-floor-file", problem.text
            if not isinstance(problem, str):
                return {"ok": False, "error": "The proof needs a supplied problem or an observed text file"}
            if roots:
                native = await work_out_native_problem(
                    problem, within_s=60.0, source_roots=tuple(sorted(roots)),
                    max_chars=OBSERVED_PROBLEM_CHARS, activity_task="task_engine",
                )
            else:
                native = await work_out_native_directive(problem, within_s=60.0, activity_task="task_engine")
            if native is not None:
                if native.receipt["status"] == "deferred":
                    return {"ok": False, "status": "deferred", "reason": native.text}
                if not native.complete:
                    return {"ok": False, "error": native.text, "summary": native.text,
                            "computation_receipt": native.receipt}
                return {"ok": True, "verified": True, "summary": native.text, "computation_receipt": native.receipt}
            try:
                admitted = await read_floor_input(problem)
            except FloorInputDeferred as exc:
                return {"ok": False, "status": "deferred", "reason": str(exc)}
            if admitted is None:
                return {"ok": False, "error": "No complete integer problem could be bound"}
            answer = await work_out_floor_problem(problem, admitted, task="task_engine", origin=origin, source_roots=roots)
            if answer is None:
                return {"ok": False, "error": "No proof was established for the admitted input"}
            receipt = answer.receipt or {}
            if answer.deferred:
                return {"ok": False, "status": "deferred", "reason": answer.text}
            if not answer.complete:
                return {"ok": False, "error": answer.text}
            return {
                "ok": True, "verified": True, "summary": answer.text, "proof_sha256": receipt["receipt_sha256"],
                "source_sha256": admitted.source_sha256, "source_root": next(iter(roots), origin),
                "computation_receipt": receipt,
            }

        async def _web_search(query: str, **kwargs) -> Any:
            """Search the web for information."""
            try:

                orch = resolve_orchestrator()
                if orch:
                    origin = _normalize_origin(kwargs.get("origin"))
                    payload_context = kwargs.get("payload_context")
                    if origin:
                        return await orch.execute_tool(
                            "web_search",
                            {"query": query},
                            origin=origin,
                            payload_context=(
                                dict(payload_context)
                                if isinstance(payload_context, dict)
                                else None
                            ),
                        )
                    return await orch.execute_tool(
                        "web_search",
                        {"query": query},
                        origin="autonomous_task_engine",
                        payload_context={
                            "origin": "autonomous_task_engine",
                            "objective": "autonomous task research",
                        },
                    )
            except (ImportError, AttributeError, RuntimeError) as e:
                record_degradation("autonomous_task_engine", e)
                return {"ok": False, "error": str(e) or type(e).__name__}
            return {"ok": False, "error": "Search tool unavailable"}

        async def _local_reference_search(
            query: str, limit: int = 5, collection: str = "", **kwargs,
        ) -> Any:
            orchestrator = resolve_orchestrator()
            if orchestrator is None:
                return {"ok": False, "error": "Local reference capability unavailable"}
            return await orchestrator.execute_tool(
                "local_reference_search", {"query": query, "limit": limit, "collection": collection},
                origin=_normalize_origin(kwargs.get("origin")) or "autonomous_task_engine",
                payload_context=kwargs.get("payload_context"),
            )

        async def _run_python(code: str, **kwargs) -> Any:
            """Execute Python code in a sandboxed environment."""
            try:

                orch = resolve_orchestrator()
                if orch and hasattr(orch, "execute_tool"):
                    origin = _normalize_origin(kwargs.get("origin"))
                    payload_context = kwargs.get("payload_context")
                    if origin:
                        result = await orch.execute_tool(
                            "run_python",
                            {"code": code},
                            origin=origin,
                            payload_context=(
                                dict(payload_context)
                                if isinstance(payload_context, dict)
                                else None
                            ),
                        )
                    else:
                        result = await orch.execute_tool("run_python", {"code": code})
                    return result
            except (ImportError, AttributeError, RuntimeError) as e:
                record_degradation("autonomous_task_engine", e)
                return {"ok": False, "error": str(e) or type(e).__name__}
            return {"ok": False, "error": "Python execution unavailable"}

        async def _governed_file_operation(arguments: dict[str, Any], **kwargs) -> Any:
            """Use the normal file authority and retain its execution evidence."""
            try:
                orch = resolve_orchestrator()
                if orch and hasattr(orch, "execute_tool"):
                    origin = _normalize_origin(kwargs.get("origin")) or (
                        "autonomous_task_engine"
                    )
                    payload_context = kwargs.get("payload_context")
                    return await orch.execute_tool(
                        "file_operation",
                        arguments,
                        origin=origin,
                        payload_context=(
                            dict(payload_context)
                            if isinstance(payload_context, dict)
                            else {
                                "origin": origin,
                                "objective": "autonomous task file operation",
                            }
                        ),
                    )
            except (ImportError, AttributeError, RuntimeError) as e:
                record_degradation("autonomous_task_engine", e)
                return {"ok": False, "error": str(e) or type(e).__name__}
            return {"ok": False, "error": "Governed file capability unavailable"}

        async def _write_file(path: str, content: str, **kwargs) -> Any:
            """Write through the canonical governed file capability."""
            return await _governed_file_operation({"action": "write", "path": path, "content": content}, **kwargs)

        async def _read_file(path: str, **kwargs) -> Any:
            """Read through the same bounded, governed capability as other file work."""
            result = await _governed_file_operation({"action": "read", "path": path}, **kwargs)
            if isinstance(result, Mapping) and result.get("ok") is True:
                if result.get("path") != path:
                    return {"ok": False, "error": "The file observation belongs to a different path"}
                if result.get("truncated") is True:
                    return {**result, "ok": False, "verified": False, "error": "The file read exceeded its output budget"}
            return result

        async def _remember(
            content: str,
            verified: bool = False,
            type: str = "observation",
            metadata: dict[str, Any] | None = None,
            **kwargs,
        ) -> dict[str, Any]:
            """Store something in Aura's knowledge graph."""
            if self._looks_technical_fact(content) and not verified:
                raise ValueError(
                    "Technical memory writes require verified=true after a live read or tool-backed check"
                )
            try:
                from core.container import ServiceContainer

                kg = ServiceContainer.get("knowledge_graph", default=None)
                if kg:
                    write = await asyncio.to_thread(
                        kg.add_knowledge_observed,
                        content=content,
                        type=str(type or "observation"),
                        source=str(kwargs.get("source", "task_engine") or "task_engine"),
                        metadata=metadata or {},
                    )
                    if not write.committed:
                        return {"ok": False, "error": "Memory write was not authorized"}
                    return {
                        "ok": True,
                        "verified": True,
                        "knowledge_id": write.node_id,
                        "content_sha256": write.content_sha256,
                        "summary": f"Remembered: {content[:80]}",
                    }
            except (ImportError, AttributeError, OSError, RuntimeError, sqlite3.Error) as e:
                record_degradation("autonomous_task_engine", e)
                return {"ok": False, "error": str(e) or type(e).__name__}
            return {"ok": False, "error": "Knowledge graph unavailable"}

        _web_search.effect_scope = "read_only"
        # What an earlier step found can be what is looked up next.
        _web_search.result_input_types = _local_reference_search.result_input_types = {"query": NamedText}
        _web_search.result_ports = {"source_text": ResultPort(AttributedSourceText, search_source_text)}
        _local_reference_search.effect_scope = "read_only"
        _local_reference_search.result_ports = {"source_text": ResultPort(AttributedSourceText, local_corpus_source_text)}
        _read_file.effect_scope = "read_only"
        _read_file.result_ports = {"file_text": ResultPort(ObservedFileText, observed_file_text)}
        _prove_floor.effect_scope = "pure_compute"
        _prove_floor.result_input_types = {"problem": ObservedFileText}
        _prove_floor.result_ports = {"source_text": ResultPort(AttributedSourceText, checked_floor_source_text)}
        _prove_floor.result_transform = ResultTransform("solve", "problem", "Solve the supplied formal problem using its registered contract.")
        _write_file.step_output_fields = frozenset({"content"})
        _remember.step_output_fields = frozenset({"content"})
        _write_file.result_input_types = {"content": AttributedSourceText}
        _remember.result_input_types = {"content": AttributedSourceText}
        self._tool_registry["web_search"] = _web_search
        self._tool_registry["local_reference_search"] = _local_reference_search
        self._tool_registry["run_python"] = _run_python
        self._tool_registry["write_file"] = _write_file
        self._tool_registry["read_file"] = _read_file
        self._tool_registry[FLOOR_TASK_TOOL] = _prove_floor
        self._tool_registry["remember"] = _remember
        for transform, adapter, input_types in OBSERVED_PROCEDURE_TRANSFORMS:
            adapter.effect_scope = "pure_compute"
            adapter.result_input_types = input_types
            adapter.result_ports = observed_procedure_result_ports(adapter)
            adapter.result_transform = transform
            self._tool_registry[adapter.__name__] = adapter

        logger.debug("TaskEngine: %d default tools registered", len(self._tool_registry))


# ── Singleton ─────────────────────────────────────────────────────────────────

_engine: AutonomousTaskEngine | None = None


def get_task_engine(kernel: Any = None, force_reset: bool = False) -> AutonomousTaskEngine:
    global _engine
    # Issue ATE-002: Handle stale kernel reference with force_reset
    if _engine is None or force_reset:
        if kernel is None:
            from core.container import ServiceContainer

            kernel = ServiceContainer.get("aura_kernel", default=None) or ServiceContainer.get(
                "kernel", default=None
            )
        _engine = AutonomousTaskEngine(kernel)
    return _engine


def reset_task_engine() -> None:
    """Force-reset the singleton (use on kernel hot-reload)."""
    global _engine
    _engine = None
