"""Autonomy Mixin for RobustOrchestrator.
Extracts autonomous thought, impulse, and agency pulse logic.
"""

import asyncio
import json
import logging
import time
import uuid
from collections.abc import Awaitable
from typing import Any

from core.health.degraded_events import record_degraded_event
from core.runtime.background_policy import THOUGHT_BACKGROUND_POLICY, background_activity_reason
from core.runtime.errors import record_degradation
from core.runtime.safe_mode import runtime_mode_value
from core.utils.exceptions import capture_and_log

from ...container import ServiceContainer

logger = logging.getLogger(__name__)

_AUTONOMY_RECOVERABLE_ERRORS = (
    ImportError,
    AttributeError,
    RuntimeError,
    TypeError,
    ValueError,
)


def _agency_execution_succeeded(result: object) -> bool:
    """Require explicit, non-contradictory positive execution evidence."""
    if result is None:
        return False
    if isinstance(result, bool):
        return result
    if isinstance(result, (list, tuple)):
        return bool(result)
    if isinstance(result, dict):
        if result.get("error"):
            return False
        status = str(result.get("status", "") or "").strip().lower()
        if status in {
            "blocked",
            "cancelled",
            "deferred",
            "denied",
            "error",
            "failed",
            "refused",
            "timeout",
        }:
            return False
        positive = [
            result[key]
            for key in ("ok", "success", "verified_success", "succeeded")
            if key in result and isinstance(result[key], bool)
        ]
        if positive:
            return all(positive)
        return status in {"accepted", "complete", "completed", "ok", "success", "succeeded"}
    succeeded = getattr(result, "succeeded", None)
    return succeeded if isinstance(succeeded, bool) else False


def _agency_execution_summary(result: object) -> str:
    if isinstance(result, dict):
        for key in ("summary", "message", "error", "status"):
            if result.get(key):
                return str(result[key])[:600]
    for key in ("summary", "error"):
        value = getattr(result, key, None)
        if value:
            return str(value)[:600]
    return str(result or "")[:600]


def _record_autonomy_degradation(
    error: BaseException,
    *,
    action: str,
    severity: str = "warning",
) -> None:
    record_degradation("autonomy", error, severity=severity, action=action)


class AutonomyMixin:
    """Handles autonomous cognition, impulses, boredom, and agency core pulsing."""

    def _autonomous_boredom_seconds(self) -> float:
        """Return the current idle interval for autonomous reflection."""
        now = time.time()
        start_time = (
            getattr(self, "_last_thought_time", 0.0)
            or getattr(getattr(self, "status", None), "start_time", 0.0)
            or now
        )
        return max(0.0, now - start_time)

    @staticmethod
    def _initiative_evidence(authority_decision: object | None) -> dict[str, Any]:
        """Bind completed initiative preflight evidence into downstream execution."""
        if authority_decision is None:
            return {}
        return {
            "executive_intent_id": str(
                getattr(authority_decision, "executive_intent_id", "") or ""
            ),
            "substrate_receipt_id": str(
                getattr(authority_decision, "substrate_receipt_id", "") or ""
            ),
            "will_receipt_id": str(
                getattr(authority_decision, "will_receipt_id", "") or ""
            ),
            "reason": str(getattr(authority_decision, "reason", "") or "")[:240],
            "domain": str(getattr(authority_decision, "domain", "") or ""),
            "source": str(getattr(authority_decision, "source", "") or ""),
            "preflight_complete": True,
        }

    def _schedule_authorized_agency_work(
        self,
        awaitable: Awaitable[Any],
        *,
        name: str,
        authority_decision: object | None,
    ) -> object | None:
        """Schedule governed work and preserve a failed-scheduling receipt."""
        task = self._fire_and_forget(awaitable, name=name)
        if task is None:
            record_degraded_event(
                "orchestrator",
                "agency_execution_not_scheduled",
                detail=name[:160],
                severity="error",
                classification="background_degraded",
                context={"initiative": self._initiative_evidence(authority_decision)},
            )
        return task

    async def _execute_agency_skill(
        self,
        *,
        action: dict[str, Any],
        skill_name: str,
        params: dict[str, Any],
        authority_decision: object | None,
    ) -> None:
        """Execute Aura's structured choice without re-routing it through prose."""
        source = str(action.get("source", "agency_core") or "agency_core")
        objective = str(
            action.get("objective")
            or action.get("query")
            or action.get("message")
            or f"Execute {skill_name}"
        )
        context = {
            "origin": "autonomy",
            "intent_source": "autonomy",
            "proposal_source": source,
            "requested_by": "aura",
            "requested_via": "agency_core",
            "autonomous": True,
            "foreground_request": False,
            "objective": objective,
            "agency_action_id": str(action.get("id", "") or ""),
            "agency_action_type": str(action.get("type", "") or ""),
            "initiative_preflight": self._initiative_evidence(authority_decision),
        }
        result: object = None
        success = False
        error = ""
        try:
            result = await self.execute_tool(
                skill_name,
                params,
                origin="autonomy",
                payload_context=context,
            )
            success = _agency_execution_succeeded(result)
            if not success:
                error = _agency_execution_summary(result) or "agency skill returned no success evidence"
                record_degraded_event(
                    "orchestrator",
                    "agency_skill_execution_failed",
                    detail=f"{skill_name}:{error[:160]}",
                    severity="warning",
                    classification="background_degraded",
                    context={"skill": skill_name, "source": source},
                )
        except _AUTONOMY_RECOVERABLE_ERRORS as exc:
            error = f"{type(exc).__name__}: {exc}"
            _record_autonomy_degradation(
                exc,
                action=f"recorded failed direct agency execution for {skill_name}",
                severity="error",
            )

    async def _execute_agency_goal(
        self,
        *,
        action: dict[str, Any],
        goal: dict[str, Any],
        description: str,
        execution_id: str,
        authority_decision: object | None,
    ) -> None:
        """Plan and execute a self-chosen goal, then commit its real outcome."""
        result: object = None
        success = False
        error = ""
        try:
            from core.agency.autonomous_task_engine import get_task_engine

            kernel = ServiceContainer.get("aura_kernel", default=None) or ServiceContainer.get(
                "kernel", default=None
            )
            result = await get_task_engine(kernel).execute_goal(
                description,
                context={
                    "origin": "autonomous_task_engine",
                    "intent_source": "autonomous_task_engine",
                    "proposal_source": str(action.get("source", "agency_core") or "agency_core"),
                    "requested_by": "aura",
                    "requested_via": "agency_core",
                    "autonomous": True,
                    "foreground_request": False,
                    "objective": description,
                    "goal_id": str(goal.get("id", "") or ""),
                    "agency_action_id": str(action.get("id", "") or ""),
                    "agency_execution_id": execution_id,
                    "initiative_preflight": self._initiative_evidence(authority_decision),
                },
            )
            success = _agency_execution_succeeded(result)
            error = "" if success else _agency_execution_summary(result)
        except asyncio.CancelledError:
            error = "agency goal execution cancelled before a terminal receipt"
            raise
        except _AUTONOMY_RECOVERABLE_ERRORS as exc:
            error = f"{type(exc).__name__}: {exc}"
            _record_autonomy_degradation(
                exc,
                action="kept autonomous goal retryable after task execution failed",
                severity="error",
            )
        finally:
            agency = getattr(self, "_agency_core", None)
            updater = getattr(agency, "settle_goal_execution", None)
            lifecycle_status = None
            try:
                if callable(updater):
                    evidence = list(getattr(result, "evidence", []) or [])[:8]
                    lifecycle_status = updater(
                        goal,
                        execution_id=execution_id,
                        succeeded=success,
                        execution_result={
                            "summary": _agency_execution_summary(result),
                            "error": error,
                            "evidence": evidence,
                            "plan_id": str(getattr(result, "plan_id", "") or ""),
                            "trace_id": str(getattr(result, "trace_id", "") or ""),
                        },
                    )
            except _AUTONOMY_RECOVERABLE_ERRORS as exc:
                _record_autonomy_degradation(
                    exc,
                    action="left autonomous goal claim recoverable after lifecycle settlement failed",
                    severity="error",
                )
            if lifecycle_status is None:
                record_degraded_event(
                    "orchestrator",
                    "agency_goal_settlement_failed",
                    detail=f"{description[:120]}:{execution_id[:40]}",
                    severity="error",
                    classification="background_degraded",
                    context={"goal_id": str(goal.get("id", "") or "")},
                )
            if not success:
                record_degraded_event(
                    "orchestrator",
                    "agency_goal_execution_failed",
                    detail=f"{description[:120]}:{error[:120]}",
                    severity="warning",
                    classification="background_degraded",
                    context={
                        "goal_id": str(goal.get("id", "") or ""),
                        "execution_id": execution_id,
                        "lifecycle_status": lifecycle_status,
                        "initiative": self._initiative_evidence(authority_decision),
                    },
                )

    async def _on_her_own_time(self) -> bool:
        """Give the idle moment to what she chooses for herself (core/agency/her_own_time.py). The parts of her that can do
        something offer it, she draws among them on her record of what such acts came to, her Will lets it or not, and what
        came of it is kept. True where she did something; where she would rather rest, or her own time is not up, the moment
        drifts.

        Until 7 December 2026 her model was asked here to form an interest or intent. The tool calls it returned were run, and
        what it gave to "speak" was sent to the person, so it chose what she did with the moment, and nothing of what came of
        it was kept: her knowledge graph holds no thought under its source. Her own time kept 400 choices over the nine days
        to 7 December, each with what it was chosen over and what came of it, and something came of 132 of them. It chooses
        only among what a part of her offers, where her model could name any interest at all; a topic she was talking about
        reaches it as something she wants to find out (core/conation/what_she_wants.py)."""
        hers = ServiceContainer.get("her_own_time", default=None)
        once = getattr(hers, "once", None)
        if not callable(once):
            return False
        try:
            done = await once()
        except (AttributeError, OSError, RuntimeError, TypeError, ValueError) as exc:
            _record_autonomy_degradation(exc, action="let the idle moment drift after her own time failed")
            return False
        if not done:
            return False
        self.boredom = 0
        self._last_thought_time = time.time()
        return True

    # ── Deep Agency Pulse ──────────────────────────
    async def sample_body_heartbeat(self) -> None:
        """Advance the existing body integration without calling the action loop."""
        from core.runtime.background_policy import background_loop_start_reason

        if background_loop_start_reason("metabolic.body_observation"):
            return
        from core.affect.phenomenal_integration import get_phenomenal_integrator

        integrator = await get_phenomenal_integrator()
        agency = getattr(self, "_agency_core", None)
        await asyncio.to_thread(
            integrator.heartbeat_if_due, orchestrator=self,
            person_key=getattr(agency, "current_user_key", None),
        )

    async def _pulse_agency_core(self):
        """Evaluate all 7 agency pathways and dispatch the winning action."""
        # ── UNIFIED WILL GATE ────────────────────────────────────────
        try:
            from core.will import ActionDomain, get_will

            _will_decision = get_will().decide(
                content="agency_core_pulse",
                source="agency_core",
                domain=ActionDomain.INITIATIVE,
                priority=0.4,
            )
            if not _will_decision.is_approved():
                logger.debug("Unified Will deferred agency pulse: %s", _will_decision.reason)
                return
        except (ImportError, AttributeError, RuntimeError) as _will_err:
            _record_autonomy_degradation(
                _will_err,
                action="skipped agency pulse after Will gate became unavailable",
                severity="error",
            )
            logger.debug("Unified Will agency gate degraded: %s", _will_err)
            return
        # ─────────────────────────────────────────────────────────────

        # Spontaneous Contact Guard (REMOVED)
        # AgencyCore should be free to act when it has actions to perform.

        agency = getattr(self, "_agency_core", None)
        if not agency:
            return

        try:
            raw_action = await agency.pulse()
            if not raw_action:
                return

            action = self._normalize_to_dict(raw_action)
            action_type = action.get("type")

            if action_type == "genesis_goal":
                # AgencyCore has already kept the goal. Its own lifecycle supplies the next action.
                self._emit_thought_stream(f"Agency: Formed a research goal about {action.get('topic', '')}")
                return

            async def _authorize_agency_dispatch(
                tag: str, detail: str = ""
            ) -> tuple[bool, object | None]:
                try:
                    from core.constitution import get_constitutional_core

                    allowed, reason, authority_decision = await get_constitutional_core(
                        self
                    ).approve_initiative(
                        f"agency_core.{tag}:{detail[:160]}",
                        source=str(action.get("source", "agency_core") or "agency_core"),
                        urgency=max(0.2, min(1.0, float(action.get("priority", 0.5) or 0.5))),
                    )
                except (ImportError, AttributeError, RuntimeError) as exc:
                    _record_autonomy_degradation(
                        exc,
                        action="blocked agency dispatch after constitutional approval gate failed",
                        severity="error",
                    )
                    record_degraded_event(
                        "orchestrator",
                        "agency_dispatch_gate_failed",
                        detail=f"{tag}:{type(exc).__name__}",
                        severity="warning",
                        classification="background_degraded",
                        context={"action_type": action_type, "detail": detail[:160]},
                        exc=exc,
                    )
                    return False, None

                if not allowed:
                    record_degraded_event(
                        "orchestrator",
                        "agency_dispatch_blocked",
                        detail=f"{tag}:{detail[:160]}",
                        severity="warning",
                        classification="background_degraded",
                        context={"action_type": action_type, "reason": reason},
                    )
                    return False, authority_decision
                return True, authority_decision

            # Internal monologue — just emit to thought stream
            if action.get("internal_only"):
                self._emit_thought_stream(f"{action.get('thought', '')}")
                return

            from core.agency.agency_core import EXPRESSION_ACTION_TYPES

            message = action.get("message")
            if action_type in EXPRESSION_ACTION_TYPES:
                if isinstance(action.get("expression_reading"), dict):
                    from core.conversation.sitting import current_desk_conversation

                    conversation = current_desk_conversation()
                    pending = getattr(agency, "_expression_task", None)
                    if conversation is None or (pending is not None and not pending.done()):
                        await agency.settle_expression(raw_action, None)
                        return
                    task = self._fire_and_forget(
                        self._express_agency_reading(agency, raw_action, action, conversation),
                        name="agency.expression",
                    )
                    agency._expression_task = task
                    if task is None:
                        await agency.settle_expression(raw_action, None)
                    return
                decision = None
                try:
                    if message:
                        source = action.get("source") or "unspecified"
                        modality = action.get("modality", "chat")
                        decision = await self.emit_spontaneous_message(
                            message, origin=f"agency_core.{source}",
                            modality=modality,
                            **({"metadata": {"keep_in_transcript": True, "visible_presence": True}}
                               if modality == "chat" else {}),
                        )
                finally:
                    await agency.settle_expression(raw_action, decision)
                return

            if action_type == "autonomous_research":
                # Trigger a web search skill
                query = action.get("query")
                if query:
                    allowed, authority_decision = await _authorize_agency_dispatch(
                        "autonomous_research", query
                    )
                    if not allowed:
                        return
                    self._emit_thought_stream(f"Agency: Curiosity-driven research: {query}")
                    self._schedule_authorized_agency_work(
                        self._execute_agency_skill(
                            action=action,
                            skill_name="web_search",
                            params={"query": query},
                            authority_decision=authority_decision,
                        ),
                        name="orchestrator.agency.research.web_search",
                        authority_decision=authority_decision,
                    )

            # Direct autonomous actions (Bypasses LLM Intent Routing)
            elif action_type == "autonomous_action":
                tool = action.get("skill")
                params = action.get("params", {})
                desc = action.get("source", "agency_core")
                if not isinstance(tool, str) or not tool.strip() or not isinstance(params, dict):
                    record_degraded_event(
                        "orchestrator",
                        "agency_action_invalid",
                        detail=f"skill={tool!r}; params_type={type(params).__name__}",
                        severity="warning",
                        classification="background_degraded",
                        context={"source": str(desc)},
                    )
                    return
                tool = tool.strip()
                allowed, authority_decision = await _authorize_agency_dispatch(
                    "autonomous_action", tool
                )
                if not allowed:
                    return

                self._emit_thought_stream(f"Agency: Autonomous Action ({desc}) -> {tool}")
                self._schedule_authorized_agency_work(
                    self._execute_agency_skill(
                        action=action,
                        skill_name=tool,
                        params=params,
                        authority_decision=authority_decision,
                    ),
                    name=f"orchestrator.agency.skill.{tool}",
                    authority_decision=authority_decision,
                )

            elif action_type == "pursue_goal":
                goal = action.get("goal", {})
                if not isinstance(goal, dict):
                    record_degraded_event(
                        "orchestrator",
                        "agency_goal_invalid",
                        detail=f"goal_type={type(goal).__name__}",
                        severity="warning",
                        classification="background_degraded",
                        context={"source": str(action.get("source", "agency_core"))},
                    )
                    return
                desc = str(
                    goal.get("text")
                    or goal.get("description")
                    or goal.get("objective")
                    or ""
                ).strip()
                if not desc:
                    record_degraded_event(
                        "orchestrator",
                        "agency_goal_invalid",
                        detail="goal description is empty",
                        severity="warning",
                        classification="background_degraded",
                        context={"source": str(action.get("source", "agency_core"))},
                    )
                    return
                allowed, authority_decision = await _authorize_agency_dispatch(
                    "pursue_goal", desc
                )
                if not allowed:
                    return
                # The policy was checked when AgencyCore began its pulse, but
                # model admission can change before the selected action is
                # dispatched. Recheck at the side-effect boundary so a new
                # foreground quiet window leaves the durable goal pending
                # instead of claiming it, obtaining an empty planner reply,
                # and recording that planned deferral as a failed attempt.
                dispatch_defer_reason = background_activity_reason(
                    self,
                    profile=THOUGHT_BACKGROUND_POLICY,
                    require_conversation_ready=True,
                )
                if dispatch_defer_reason:
                    logger.info(
                        "Agency goal dispatch deferred before claim for '%s' (%s).",
                        desc[:80],
                        dispatch_defer_reason,
                    )
                    return
                execution_id = f"agency-goal-{uuid.uuid4().hex}"
                claimer = getattr(agency, "claim_goal_for_execution", None)
                if not callable(claimer) or not claimer(
                    goal,
                    execution_id=execution_id,
                ):
                    record_degraded_event(
                        "orchestrator",
                        "agency_goal_claim_failed",
                        detail=desc[:160],
                        severity="warning",
                        classification="background_degraded",
                        context={
                            "goal_id": str(goal.get("id", "") or ""),
                            "execution_id": execution_id,
                        },
                    )
                    return
                self._emit_thought_stream(f"Agency: Pursuing persistent goal: {desc}")
                scheduled = self._schedule_authorized_agency_work(
                    self._execute_agency_goal(
                        action=action,
                        goal=goal,
                        description=desc,
                        execution_id=execution_id,
                        authority_decision=authority_decision,
                    ),
                    name="orchestrator.agency.goal.execute",
                    authority_decision=authority_decision,
                )
                if scheduled is None:
                    settler = getattr(agency, "settle_goal_execution", None)
                    if callable(settler):
                        settler(
                            goal,
                            execution_id=execution_id,
                            succeeded=False,
                            execution_result={
                                "error": "agency execution could not be scheduled"
                            },
                        )

        except (ImportError, AttributeError, RuntimeError) as e:
            _record_autonomy_degradation(
                e,
                action="ended agency pulse without dispatch after agency core failed",
                severity="error",
            )
            logger.warning("Agency pulse error (non-fatal): %s", e)

    async def _trigger_autonomous_thought(self, has_message: bool):
        """Trigger idle-time search for autonomous goals."""
        if not self.cognitive_engine or has_message:
            return

        is_thinking = (task := self._current_thought_task) is not None and not task.done()
        if not is_thinking:
            idle = time.time() - self._last_thought_time

            # Singularity Acceleration
            now = time.time()
            # Standard threshold is 45s. Factor (e.g. 1.5x) compresses this.
            sm = getattr(self, "singularity_monitor", None)
            factor = float(getattr(sm, "acceleration_factor", 1.0)) if sm else 1.0
            if hasattr(self.cognitive_engine, "singularity_factor"):
                factor = float(self.cognitive_engine.singularity_factor)

            configured_min_interval = float(
                runtime_mode_value(self, "autonomous_thought_interval_s", 15.0)
            )
            threshold = max(configured_min_interval, 15.0 / max(1.0, factor))

            # Social Cooling: Brief pause after social interaction before autonomous thought
            _since_user = now - getattr(self, "_last_user_interaction_time", 0)
            if _since_user < 20:  # 20 second social window
                logger.debug(
                    "Autonomous thought suppressed (Social Cooling: %.0fs left)",
                    20 - _since_user,
                )
                return

            block_reason = background_activity_reason(
                self,
                min_idle_seconds=max(threshold, 180.0),
                max_memory_percent=72.0,
                max_failure_pressure=0.08,
                require_conversation_ready=False,
            )
            if block_reason:
                logger.debug("Autonomous thought suppressed: %s", block_reason)
                return

            if idle >= threshold:
                # Boredom increases linearly with idle time
                self.boredom = int(idle)
                logger.info(
                    "Accelerated Thought (Factor: %.1fx, Threshold: %.1fs)", factor, threshold
                ) if factor > 1.0 else None
                self._current_task_is_autonomous = True  # v47: flag for interruption logic
                from core.utils.task_tracker import get_task_tracker

                self._current_thought_task = get_task_tracker().create_task(
                    self._perform_autonomous_thought(),
                    name="autonomy.autonomous_thought",
                )

    async def _advance_hierarchy_goal(self) -> bool:
        """Give a retained goal to the task engine and require a verified result."""
        from core.agency.autonomous_task_engine import get_task_engine
        from core.constitution import get_constitutional_core

        hierarchy = getattr(self, "goal_hierarchy", None)
        if hierarchy is None:
            return False
        goal = await asyncio.to_thread(hierarchy.get_next_goal)
        if goal is None:
            return False
        source = "legacy_goal_hierarchy"
        task_id = f"hierarchy:{goal.id}"
        read_goal = getattr(ServiceContainer.peek("goal_engine", default=None), "get_goal", None)
        if not callable(read_goal):
            return False
        prior = await asyncio.to_thread(read_goal, task_id)
        resume_plan_id = None
        if prior:
            if prior.get("source") != source or prior.get("objective") != goal.description:
                return False
            status = prior.get("status")
            plan_id = prior.get("plan_id")
            if (status == "completed" and plan_id and prior.get("evidence")
                    and 0 < prior.get("steps_total", 0) == prior.get("steps_done")):
                await asyncio.to_thread(hierarchy.mark_complete, goal.id)
                return True
            if status in {"completed", "failed", "abandoned"}:
                return False
            if plan_id or prior.get("steps_done"):
                if not plan_id:
                    return False
                # Reconcile or resume the precise plan if work may already have started.
                resume_plan_id = plan_id

        allowed, reason, decision = await get_constitutional_core(self).approve_initiative(
            f"autonomous_goal_execution:{goal.description}",
            source="autonomous_volition",
            urgency=0.78,
            state=getattr(getattr(self, "state_repo", None), "_current", None),
        )
        if not allowed:
            record_degraded_event(
                "autonomy", "goal_execution_blocked", detail=goal.id,
                severity="warning", classification="background_degraded", context={"reason": reason},
            )
            return False
        result = await get_task_engine().execute_goal(
            goal.description,
            context={"origin": "autonomous_task_engine", "source": source, "requested_by": "aura",
                     "autonomous": True, "foreground_request": False, "goal_id": task_id, "task_id": task_id,
                     "requires_grounded_action": True,
                     "resume_plan_id": resume_plan_id,
                     "initiative_preflight": self._initiative_evidence(decision)},
        )
        if (not result.succeeded or not result.evidence or not result.plan_id
                or result.goal != goal.description or not 0 < result.steps_total == result.steps_completed):
            return False
        await asyncio.to_thread(hierarchy.mark_complete, goal.id)
        return True

    async def _perform_autonomous_thought(self):
        """Perform a cycle of autonomous thought."""
        try:
            from ...thought_stream import get_emitter

            emitter = get_emitter()

            boredom = self._autonomous_boredom_seconds()
            logger.debug("Autonomous thought triggered (boredom=%.1fs idle)", boredom)
            block_reason = background_activity_reason(
                self,
                min_idle_seconds=180.0,
                max_memory_percent=72.0,
                max_failure_pressure=0.08,
                require_conversation_ready=False,
            )
            if block_reason:
                logger.debug("Autonomous thought aborted after wake: %s", block_reason)
                return
            emitter.emit(
                "Autonomous Drift",
                f"Idle for {boredom:.0f}s. Scanning goals, loose threads, and internal pressure.",
                level="info",
                category="Autonomy",
            )

            if await self._advance_hierarchy_goal():
                self.boredom = 0
                self._last_thought_time = time.time()
                return

            # 3. Dream/REM cycle when deeply bored (Priority 2)
            # Don't dream within 30s of last user interaction.
            # Dreams send large prompts to the LLM which can delay user responses.
            _last_user_t = getattr(self, "_last_user_interaction_time", 0)
            _since_user = time.time() - _last_user_t
            if _since_user < 30:
                logger.debug("Dream suppressed — user active %.0fs ago", _since_user)
                self._last_thought_time = time.time()
                return

            # v10.1 HARDENING: Protected boredom substrate check
            try:
                ls = getattr(self, "liquid_state", None)
                curiosity = (
                    getattr(ls.current, "curiosity", 1.0) if ls and hasattr(ls, "current") else 1.0
                )
                if curiosity < 0.3:
                    logger.info("Aura is bored. Entering dream state...")
                    emitter.emit(
                        "Sleep",
                        "Entering full sleep cycle (Archive → Metabolism → Integrity → Consolidation → Dream)...",
                        level="info",
                    )

                    # Wire DreamerV2 for full biological sleep cycle
                    try:
                        if (
                            hasattr(self, "knowledge_graph")
                            and self.knowledge_graph
                            and self.cognitive_engine
                        ):
                            from core.sleep.dreamer_v2 import DreamerV2

                            dreamer = DreamerV2(
                                self.cognitive_engine,
                                self.knowledge_graph,
                                vector_memory=getattr(self, "vector_memory", None),
                                belief_graph=getattr(self, "belief_graph", None),
                            )
                            result = await dreamer.engage_sleep_cycle()
                            dream_result = result.get("dream", {})
                            if dream_result and dream_result.get("dreamed"):
                                emitter.emit(
                                    "Sleep Complete",
                                    f"Dream Insight: {dream_result.get('insight', 'processed')[:150]}",
                                    level="info",
                                )
                            else:
                                emitter.emit(
                                    "Sleep Complete",
                                    "Maintenance done. Dream drifted — no new insights.",
                                    level="info",
                                )
                    except (ImportError, AttributeError, RuntimeError) as dream_err:
                        _record_autonomy_degradation(
                            dream_err,
                            action="continued autonomous thought after dream cycle failed",
                            severity="error",
                        )
                        logger.error("Sleep cycle failed: %s", dream_err)
                        emitter.emit("Sleep Error", str(dream_err)[:100], level="warning")

                    if ls:
                        # Fix: LiquidSubstrate.update() is async
                        try:
                            upd = ls.update(delta_curiosity=0.2)
                            if asyncio.iscoroutine(upd):
                                self._fire_and_forget(upd, name="orchestrator.liquid_state.update")
                        except (RuntimeError, ValueError):
                            logger.debug("Impulse handler bypass check passed.")
                    self._last_thought_time = time.time()
                    return
            except (ImportError, AttributeError, RuntimeError) as e:
                _record_autonomy_degradation(
                    e,
                    action="continued autonomous thought after boredom substrate check failed",
                )
                logger.debug("Boredom substrate check failed: %s", e)

            # 4. Reflective autonomous thought (Priority 3)
            cog = ServiceContainer.get("cognitive_integration", default=None)
            if cog and cog.is_active:
                self._emit_thought_stream("Phase 7: Driving autonomous inquiry...")
                response = await cog.process_autonomous()

                if response:
                    # Reset boredom if she generates an insight
                    self.boredom = 0
                    self._last_thought_time = time.time()

                    # Store as insight
                    await self._store_autonomous_insight(response, kind="reflection", source="autonomous_thought")

                    # Logic to speak if appropriate (determined by LanguageCenter in the turn)
                    # For now, we rely on the process_autonomous calling process_turn internally.
                    # If it returns a string, it means it already ran the pipeline.
                return

            if await self._on_her_own_time():
                return

            # Until 9 December 2026 a coin decided these two before anything of hers did: seven idle moments in ten
            # with no goal went to firming up an opinion, and four in ten to weighing her growth ladder. They take a
            # moment now only when nothing she chose for herself did.
            opinion_engine = ServiceContainer.get("opinion_engine", default=None)
            if opinion_engine:
                emitter.emit("Introspection", "Refining durable opinions and value-positions.", level="info")
                _op_state = getattr(self.state_repo, "_current", None) if hasattr(self, "state_repo") else None
                _discourse_topic = getattr(getattr(_op_state, "cognition", None), "discourse_topic", "") or ""
                await opinion_engine.autonomous_formation_tick(context=_discourse_topic)
                self._last_thought_time = time.time()
                return

            ladder = ServiceContainer.get("growth_ladder", default=None)
            if ladder:
                await ladder.evaluate_advancement()

            # Tool execution (Self-correction via Drives)
            if (
                self.drives
                and not getattr(self.drives, "called", False)
                and hasattr(self.drives, "satisfy")
            ):
                try:
                    await self.drives.satisfy("thinking", 0.05)
                except (RuntimeError, AttributeError, TypeError, ValueError) as e:
                    _record_autonomy_degradation(
                        e,
                        action="continued autonomous drift after drive satisfaction failed",
                    )
                    capture_and_log(e, {"module": __name__})

            emitter.emit(
                "Autonomous Drift",
                "No sharp impulse crystallized. Letting the mind wander, cool off, and keep incubating.",
                level="info",
                category="Autonomy",
            )
            self._last_thought_time = time.time()
        except (ImportError, AttributeError, RuntimeError) as e:
            _record_autonomy_degradation(
                e,
                action="ended autonomous thought cycle after unrecoverable setup failure",
                severity="error",
            )
            logger.error("Autonomous thought failed: %s", e)
            # Don't crash the loop

    async def _store_autonomous_insight(self, response: str, *, kind: str, source: str):
        """Keep a thought of hers from her own time in her knowledge as the kind of thought its caller says it is, and
        hold open the questions about the world it raises until her sources settle them
        (core/cognition/what_she_wonders.py).

        Until 7 December 2026 the kind was guessed from words in a label its caller passed ("dream", "rem", "reflect",
        "wonder", "curious", "explore", "goal", "execute"), and a person's message beginning "[System" was passed here
        as such a label. Each caller now says what its thought is.
        """
        content = str(response or "").strip()
        kg = getattr(self, "knowledge_graph", None)
        if not kg or not content:
            return
        try:
            await asyncio.to_thread(kg.add_knowledge, content=content[:500], type=kind, source=source, confidence=0.7)
            logger.info("Autonomous insight stored: [%s] %s", kind, content[:80])
            from core.cognition.what_she_wonders import hold_what_she_wonders

            await hold_what_she_wonders(
                content, knowledge=kg, inquiries=ServiceContainer.get("inquiry_engine", default=None),
            )
        except (RuntimeError, AttributeError, TypeError, ValueError, OSError, ImportError) as e:
            _record_autonomy_degradation(
                e,
                action="skipped autonomous insight write after knowledge graph storage failed",
            )
            logger.debug("Autonomous insight storage failed: %s", e)

    async def handle_impulse(self, impulse: str) -> bool:
        """A drive her consciousness core integrates has crossed its threshold (core/consciousness/drive_integration.py),
        so the moment goes to her own time: what she does with it is chosen there, among what the parts of her offer, on her
        record of what such acts came to. True where she did something.

        Until 7 December 2026 the drive's name was turned into a fixed sentence ("I'm curious about something in my
        knowledge base. I should explore it.") and sent into her input for her model to act on, so her model chose the act
        and nothing of what came of it was kept. The constitutional gate stays in front of it."""
        logger.info("Impulse %s: the moment goes to her own time", impulse)
        try:
            from core.constitution import get_constitutional_core

            allowed, reason, _authority_decision = await get_constitutional_core(
                self
            ).approve_initiative(
                f"consciousness_impulse:{impulse}",
                source="impulse",
                urgency=0.55,
                state=getattr(getattr(self, "state_repo", None), "_current", None),
            )
            if not allowed:
                record_degraded_event(
                    "autonomy",
                    "impulse_processing_blocked",
                    detail=str(impulse)[:160],
                    severity="warning",
                    classification="background_degraded",
                    context={"reason": reason},
                )
                return False
        except (ImportError, AttributeError, RuntimeError) as exc:
            _record_autonomy_degradation(
                exc,
                action="blocked impulse after constitutional gate failed",
                severity="error",
            )
            record_degraded_event(
                "autonomy",
                "impulse_processing_gate_failed",
                detail=str(impulse)[:160],
                severity="warning",
                classification="background_degraded",
                context={"error": type(exc).__name__},
                exc=exc,
            )
            return False
        return await self._on_her_own_time()

    async def _express_agency_reading(self, agency, raw_action, action, conversation) -> None:
        """Put the already selected reading into words under its original conversation. It is of her and not of what she
        was asked to do, so while that is under way it is not said, and what moved her to it still stands."""
        from core.brain.her_unprompted_turn import her_turn_at_the_desk
        from core.conversation.sitting import bind_desk_conversation, current_desk_conversation
        from core.conversation.unbacked_work_claims import unbacked_work_claims
        from core.runtime.foreground_guard import foreground_activity_reason
        from core.runtime.work_somebody_asked_for import under_way

        decision = None
        try:
            with bind_desk_conversation(conversation):
                if current_desk_conversation() != conversation or foreground_activity_reason() or under_way():
                    return
                reading = {"purpose": action["type"], **action["expression_reading"]}
                message = await her_turn_at_the_desk("SELECTED EXPRESSION", json.dumps(reading, ensure_ascii=False), least_s=5.0)
                if (not message or current_desk_conversation() != conversation or foreground_activity_reason()
                        or under_way()):
                    return
                if (await asyncio.to_thread(unbacked_work_claims, message)
                        or current_desk_conversation() != conversation or foreground_activity_reason() or under_way()):
                    return
                decision = await self.emit_spontaneous_message(
                    message, origin=f"agency_core.{action['source']}", modality="chat",
                    metadata={"keep_in_transcript": True, "visible_presence": True},
                )
        finally:
            await agency.settle_expression(raw_action, decision)

    async def emit_spontaneous_message(
        self,
        message: str,
        modality: str = "chat",
        origin: str = "system",
        *,
        urgency: float | None = None,
        metadata=None,
    ):
        """Eject a message to the user outside of the standard prompt-response loop."""
        from contextlib import nullcontext

        from core.conversation.said_unasked import new_remark_id
        from core.conversation.sitting import (
            bind_desk_conversation,
            current_desk_conversation,
            desk_context,
        )

        release_urgency = max(
            0.0,
            min(
                1.0,
                float(
                    urgency
                    if urgency is not None
                    else (0.9 if modality in ("voice", "both") else 0.82)
                ),
            ),
        )
        extra_metadata = dict(metadata or {})
        conversation = None
        if extra_metadata.get("keep_in_transcript") is True and not extra_metadata.get("transcript_exchange_id"):
            current = current_desk_conversation()
            bound = desk_context()
            conversation = bound.conversation if bound is not None else current
            if conversation is None or conversation != current:
                return {
                    "ok": False, "action": "suppressed", "reason": "no_current_desk_exchange",
                    "target": "discarded", "source": origin,
                }
            extra_metadata["transcript_exchange_id"] = conversation.exchange_id
            extra_metadata["transcript_remark_id"] = new_remark_id()
        visible_presence = bool(
            extra_metadata.get("visible_presence")
            or extra_metadata.get("overt_presence")
            or extra_metadata.get("initiative_activity")
        )
        # ── UNIFIED WILL GATE — All spontaneous expressions pass through ──
        try:
            from core.will import ActionDomain, get_will

            _will_decision = get_will().decide(
                content=message[:200],
                source=f"spontaneous:{origin}",
                domain=ActionDomain.EXPRESSION,
                priority=0.5,
            )
            if not _will_decision.is_approved():
                logger.debug("Unified Will refused spontaneous emission: %s", _will_decision.reason)
                return {
                    "ok": False,
                    "action": "suppressed",
                    "reason": "will_refused",
                    "target": "discarded",
                    "source": origin,
                }
        except (ImportError, AttributeError, RuntimeError) as _will_err:
            _record_autonomy_degradation(
                _will_err,
                action="suppressed spontaneous emission after Will gate failed",
                severity="error",
            )
            logger.debug("Unified Will spontaneous gate degraded: %s", _will_err)
            return {
                "ok": False,
                "action": "suppressed",
                "reason": "will_gate_failed",
                "target": "discarded",
                "source": origin,
            }
        # ───────────────────────────────────────────────────────────────────

        # ── CONSTITUTIONAL APPROVAL GATE ──
        autonomous_origin = origin not in ("user", "voice", "admin")
        if autonomous_origin:
            try:
                from core.constitution import get_constitutional_core

                approved, reason, _authority_decision = await get_constitutional_core(
                    self
                ).approve_expression(
                    message,
                    source=origin,
                    urgency=release_urgency,
                )
                if not approved:
                    if visible_presence and str(reason or "").startswith(
                        "temporal_obligation_active:"
                    ):
                        logger.debug(
                            "Constitutional preflight deferred visible presence routing for %s (%s).",
                            origin,
                            reason,
                        )
                    else:
                        logger.info(
                            "Constitutional preflight suppressed spontaneous emission for %s (%s).",
                            origin,
                            reason,
                        )
                        return {
                            "ok": False,
                            "action": "suppressed",
                            "reason": f"constitution_blocked:{reason}",
                            "target": "discarded",
                            "source": origin,
                        }
            except (ImportError, AttributeError, RuntimeError) as exc:
                _record_autonomy_degradation(
                    exc,
                    action="suppressed spontaneous emission after constitutional preflight failed",
                    severity="error",
                )
                logger.warning(
                    "emit_spontaneous_message: constitutional preflight failed for %s: %s",
                    origin,
                    exc,
                )
                try:
                    from core.health.degraded_events import record_degraded_event

                    record_degraded_event(
                        "orchestrator",
                        "autonomous_emission_constitution_failed",
                        detail=f"{origin}:{type(exc).__name__}",
                        severity="warning",
                        classification="background_degraded",
                        context={"origin": origin},
                        exc=exc,
                    )
                except (ImportError, AttributeError, RuntimeError) as degraded_exc:
                    _record_autonomy_degradation(
                        degraded_exc,
                        action="returned constitutional spontaneous-emission suppression after degraded-event logging failed",
                    )
                    logger.debug(
                        "emit_spontaneous_message degraded-event logging failed: %s", degraded_exc
                    )
                return {
                    "ok": False,
                    "action": "suppressed",
                    "reason": "constitution_failed",
                    "target": "discarded",
                    "source": origin,
                }
        # ─────────────────────────────
        if autonomous_origin and hasattr(self, "_flow_controller"):
            snap = self._flow_controller.snapshot(self)
            if snap.overloaded:
                logger.info(
                    "FlowControl: Suppressing spontaneous emission under load (load=%.2f, q=%d/%d).",
                    snap.load,
                    snap.queue_depth,
                    snap.queue_capacity,
                )
                return {
                    "ok": False,
                    "action": "suppressed",
                    "reason": "flow_overloaded",
                    "target": "discarded",
                    "source": origin,
                }

        # AgencyBus gate — prevents triple-fire from multiple autonomous systems
        from core.agency_bus import AgencyBus

        priority_class = "duty" if extra_metadata.get("initiative_activity") else "drive"
        if not AgencyBus.get().submit(
            {"origin": "spontaneous", "priority_class": priority_class, "text": message[:80]}
        ):
            return {
                "ok": False,
                "action": "suppressed",
                "reason": "agency_bus_cooldown",
                "target": "discarded",
                "source": origin,
            }

        if autonomous_origin:
            try:
                from core.consciousness.executive_authority import get_executive_authority

                with bind_desk_conversation(conversation) if conversation is not None else nullcontext():
                    decision = await get_executive_authority(self).release_expression(
                        message,
                        source=origin,
                        urgency=release_urgency,
                        metadata={
                            "voice": modality in ("voice", "both"),
                            "trigger": "emit_spontaneous_message",
                            **extra_metadata,
                        },
                    )
                action = decision.get("action") if isinstance(decision, dict) else None
                if action not in ("released", "suppressed", "deferred"):
                    raise RuntimeError("The executive returned no recognized expression decision")
                if action == "released":
                    target = decision.get("target")
                    if target not in ("primary", "secondary"):
                        raise RuntimeError("The executive did not identify the expression route")
                    if target == "primary":
                        receipt = decision.get("output_receipt_id")
                        if not isinstance(receipt, str) or not receipt:
                            raise RuntimeError("The executive did not confirm user-visible delivery")
                        self._last_self_initiated_contact = time.time()
                return decision
            except (ImportError, AttributeError, RuntimeError) as exc:
                _record_autonomy_degradation(
                    exc,
                    action="suppressed spontaneous emission after executive route failed",
                    severity="error",
                )
                logger.warning(
                    "emit_spontaneous_message: executive routing failed for %s: %s", origin, exc
                )
                try:
                    from core.health.degraded_events import record_degraded_event

                    record_degraded_event(
                        "orchestrator",
                        "autonomous_emission_route_failed",
                        detail=f"{origin}:{type(exc).__name__}",
                        severity="warning",
                        classification="background_degraded",
                        context={"origin": origin},
                        exc=exc,
                    )
                except (ImportError, AttributeError, RuntimeError) as degraded_exc:
                    _record_autonomy_degradation(
                        degraded_exc,
                        action="returned executive-route spontaneous-emission suppression after degraded-event logging failed",
                    )
                    logger.debug(
                        "emit_spontaneous_message degraded-event logging failed: %s", degraded_exc
                    )
                return {
                    "ok": False,
                    "action": "suppressed",
                    "reason": "executive_route_failed",
                    "target": "discarded",
                    "source": origin,
                }

        metadata = {
            "autonomous": autonomous_origin,
            "voice": modality in ("voice", "both"),
            "spontaneous": True,
            "force_user": True,
            **extra_metadata,
        }
        await self.output_gate.emit(message, origin=origin, target="primary", metadata=metadata)
        return {
            "ok": True,
            "action": "released",
            "reason": "fallback_primary",
            "target": "primary",
            "source": origin,
        }
