"""Operationally: this measures which of the available actions is selected and records what was chosen over what. 'Volition' names the selection, not a claim about freedom.
"""

import asyncio
import itertools
import json
import logging
import os
import time
import uuid
from typing import Any

from core.config import config
from core.runtime.errors import FallbackClassification, record_degradation

logger = logging.getLogger("Kernel.Volition")

# Monotonic per-process counter so goals created within the same second (or by
# concurrent paths) never share an identifier. Integer-timestamp IDs collided
# across connection, repair, reflection, curiosity, roadmap, and inquiry goals.
_GOAL_ID_COUNTER = itertools.count(1)


def _unique_goal_id(prefix: str) -> str:
    return f"{prefix}_{int(time.time())}_{next(_GOAL_ID_COUNTER)}_{uuid.uuid4().hex[:6]}"


_MAX_OBJECTIVE_TASK_LEN = 300

# Private key carrying the state changes a candidate goal should apply IF it is
# actually admitted (selected AND authorized). Generation sites must never
# mutate volition state directly — see _commit_goal_effects. Stripped from the
# goal before it is returned so it never reaches downstream consumers.
_COMMIT_EFFECTS_KEY = "_volition_commit_effects"


# Explicit goal-selection ranks (lower wins). These make the ordering — a
# project's next task > a measured gap in a faculty of hers > a task list's
# next line > inquiry — a property of the SELECTOR rather than an
# accident of the order _search_for_autonomous_goals appends candidates in.
_GOAL_PRIORITY_STRATEGIC = 0
_GOAL_PRIORITY_DEFAULT = 3
_GOAL_ORIGIN_RANKS: dict[str, int] = {
    "intrinsic_duty_strategic": _GOAL_PRIORITY_STRATEGIC,
    # Her competence drive, on a measured gap
    "intrinsic_competence": 1,
    # Idle-time work from her task lists
    "intrinsic_duty": 3,
    # Long-horizon background pulls
    "intrinsic_inquiry": 5,
}

def _sanitize_task_text(text: str, *, limit: int = _MAX_OBJECTIVE_TASK_LEN) -> str:
    """Bound and neutralize file-derived text before it becomes objective text.

    Project descriptions and task.md checklist lines are mutable, unsigned
    content. Collapsing them to a single bounded line strips control
    characters and embedded newlines that could otherwise smuggle additional
    instructions into an autonomous objective.
    """
    cleaned = " ".join(str(text or "").split())
    cleaned = "".join(ch for ch in cleaned if ch == " " or ord(ch) >= 32)
    if len(cleaned) > limit:
        cleaned = cleaned[: max(0, limit - 1)].rstrip() + "…"
    return cleaned


_VOLITION_RECOVERABLE_ERRORS = (
    AttributeError,
    TypeError,
    ValueError,
    RuntimeError,
    OSError,
    ImportError,
    LookupError,
    json.JSONDecodeError,
)


def _record_volition_degradation(
    subsystem: str,
    error: BaseException,
    *,
    action: str,
    severity: str = "degraded",
    classification: FallbackClassification = FallbackClassification.SAFE_FALLBACK,
    extra: dict[str, Any] | None = None,
):
    return record_degradation(
        subsystem,
        error,
        severity=severity,
        action=action,
        classification=classification,
        receipt_required=True,
        extra=extra,
    )


class VolitionEngine:
    """Goals from what of hers asks to be worked on: the next task of a project or a task list when she is idle, and
    a measured gap in one of her faculties when her competence drive presses.

    Until 8 December 2026 it also made goals from sentences written for her. Eight cycles in ten drew an impulse at
    random from eighteen fixed lines ("Share a random interesting fact I know about {topic}"), each with a paragraph
    telling her model to speak only from her real state. Idle, it drew a reflection from six more lines or a curiosity
    goal ("Investigate the paradox of {topic} and its implications") about one of nine topics written in for her
    ("rating horror movie logic"). Her connection drive set "Reach out to the user — say something genuine, not a
    check-in template"; her competence drive, with no gap measured, "Run a self-diagnosis"; and one cycle in twenty
    asked "What is the next logical step toward the Singularity?". From 29 November to 1 December two such goals stood
    among her nine. What she wants to find out, make or tell is offered by her own time
    (core/agency/what_she_could_do.py), from what she wants, and chosen there on what such acts came to.
    """

    def __init__(self, orchestrator):
        self.orchestrator = orchestrator
        self.brain = (
            orchestrator.cognitive_engine if hasattr(orchestrator, "cognitive_engine") else None
        )

        self.last_activity_time = time.monotonic()
        self.last_speak_time = 0.0  # Track when she last spoke spontaneously
        self.last_action_time = 0.0  # Track when she last took any autonomous action

        # --- AGENCY THRESHOLDS ---
        self.boredom_threshold = 45  # Seconds before boredom goals kick in
        self.speak_cooldown = 10  # Min seconds between spontaneous speech
        self.action_cooldown = 5  # Min seconds between autonomous actions

        # --- IDLE AWARENESS ---
        self.unanswered_speak_count = 0  # How many times Aura spoke without user response
        self.max_unanswered_before_silence = 8  # Generous limit before silence
        self.speak_backoff_multiplier = 1.0  # No aggressive backoff

        self.is_dreaming = False
        self._consecutive_idle_cycles = 0

        # --- GOAL COOLDOWN & DEDUPLICATION REGISTRY ---
        self._goal_cooldowns: dict[str, float] = {}

    async def tick(self, current_goal: Any) -> dict[str, Any] | None:
        """Process a single volition cycle to determine if action is needed."""
        # Check if we should even process this tick
        if self._should_skip_tick(current_goal):
            return None

        # ── UNIFIED WILL ADMISSION PROBE ─────────────────────────────
        # Cheap pre-gate: is autonomous initiative permitted AT ALL right now?
        # This is NOT the authorization for whatever action gets chosen — it
        # only avoids doing goal-search work while initiative is deferred.
        try:
            from core.will import ActionDomain, get_will

            _probe_decision = get_will().decide(
                content="volition_tick_admission_probe",
                source="volition_engine",
                domain=ActionDomain.INITIATIVE,
                priority=0.4,
            )
            if not _probe_decision.is_approved():
                logger.debug("Unified Will deferred volition tick: %s", _probe_decision.reason)
                return None
        except _VOLITION_RECOVERABLE_ERRORS as _will_err:
            _record_volition_degradation(
                "volition_will_gate",
                _will_err,
                action="suppressed autonomous volition tick because Unified Will was unavailable",
                severity="critical",
            )
            logger.debug("Unified Will volition gate failed closed: %s", _will_err)
            return None
        # ─────────────────────────────────────────────────────────────

        # 1. Search for potential autonomous goals
        potential_goals = await self._search_for_autonomous_goals()

        # 2. Select the best goal (no state advancement yet)
        selected_goal = self._select_and_parse_goal(potential_goals)
        if not selected_goal:
            return None

        # 3. AUTHORIZE THE CONCRETE ACTION. The probe above approved an
        #    abstract "tick" with a fixed priority — it never saw the
        #    objective, origin, or urgency of what was ultimately chosen, so
        #    the Will could not refuse a *particular* initiative (an outreach,
        #    a web search, a self-modifying duty). The binding decision is made
        #    here, against the real action, and its receipt travels with the
        #    goal so downstream effectors can prove what was authorized.
        if not self._authorize_selected_goal(selected_goal):
            return None

        # 4. Only now does volition state advance.
        self._commit_goal_effects(selected_goal)
        selected_goal.pop(_COMMIT_EFFECTS_KEY, None)
        return selected_goal

    def _authorize_selected_goal(self, goal: dict[str, Any]) -> bool:
        """Bind a Will decision to the concrete selected action."""
        objective = str(goal.get("objective", "") or "")
        origin = str(goal.get("origin", "") or "volition")
        try:
            priority = float(goal.get("complexity", 0.4) or 0.4)
        except (TypeError, ValueError):
            priority = 0.4
        if not (priority == priority) or priority in (float("inf"), float("-inf")):
            priority = 0.4
        priority = max(0.0, min(1.0, priority))

        try:
            from core.will import ActionDomain, get_will

            decision = get_will().decide(
                content=f"volition_action:{origin}:{objective[:400]}",
                source="volition_engine",
                domain=ActionDomain.INITIATIVE,
                priority=priority,
            )
            if not decision.is_approved():
                logger.debug(
                    "Unified Will refused volition action (%s): %s",
                    origin,
                    decision.reason,
                )
                self._record_action_log(
                    "goal",
                    f"VolitionEngine.{origin}",
                    "gen1_volition",
                    "will_refused",
                    str(decision.reason or "")[:200],
                )
                return False
            receipt_id = getattr(decision, "receipt_id", "")
            if receipt_id:
                goal["will_receipt"] = receipt_id
            else:
                # An approval nobody can look up later is indistinguishable
                # from no approval at all once the logs roll. The action
                # still proceeds — the Will DID approve it, and discarding a
                # real approval over missing bookkeeping would be its own
                # failure — but the gap is recorded and, more importantly,
                # carried ON THE GOAL, so anything that later asks "under
                # what authority did she do this?" gets an answer instead of
                # an absent key that reads like an unauthorized action.
                goal["will_receipt"] = ""
                goal["will_unaudited"] = True
                _record_volition_degradation(
                    "volition_action_authorization",
                    RuntimeError("will approval carried no receipt id"),
                    action=(
                        "proceeded with an approved volition action that has "
                        "no durable receipt"
                    ),
                    severity="critical",
                    extra={"goal": str(goal.get("description") or goal.get("goal") or "")[:160]},
                )
            return True
        except _VOLITION_RECOVERABLE_ERRORS as exc:
            _record_volition_degradation(
                "volition_action_authorization",
                exc,
                action="suppressed the selected volition action because the Will could not authorize it",
                severity="critical",
            )
            return False

    def _should_skip_tick(self, current_goal: Any) -> bool:
        """Determine if we should skip the volition check."""
        # Sleep / Standby Check
        if hasattr(self.orchestrator, "status") and not self.orchestrator.status.running:
            return True

        # If actively working on a user-given goal, just reset timers
        if current_goal:
            self.last_activity_time = time.monotonic()
            self._consecutive_idle_cycles = 0
            return True

        return False

    def _seconds_since_activity(self, now_monotonic: float | None = None) -> float:
        """Support legacy wall-clock timestamps and current monotonic timestamps."""
        now_monotonic = time.monotonic() if now_monotonic is None else now_monotonic
        idle_time = now_monotonic - self.last_activity_time
        if idle_time >= 0:
            return idle_time

        wall_idle_time = time.time() - self.last_activity_time
        if wall_idle_time >= 0:
            return wall_idle_time
        return 0.0

    async def _search_for_autonomous_goals(self) -> list[dict[str, Any]]:
        """The goals her records ask for now: a measured gap in a faculty, and a task when she has been idle."""
        potential_goals = []

        soul_goal = self._check_soul_drives()
        if soul_goal:
            potential_goals.append(soul_goal)

        self._consecutive_idle_cycles += 1
        if self._seconds_since_activity() > self.boredom_threshold:
            duty_goal = await self._generate_duty_goal()
            if duty_goal:
                potential_goals.append(duty_goal)

        return potential_goals

    def _select_and_parse_goal(
        self, potential_goals: list[dict[str, Any]]
    ) -> dict[str, Any] | None:
        """Select the highest priority goal and ensure correct formatting.
        Priority Selection: a project's next task > a measured faculty gap > a task list's next line.
        """
        if not potential_goals:
            return None

        now = time.monotonic()
        # Clean up stale cooldowns to keep dictionary small
        self._goal_cooldowns = {obj: t for obj, t in self._goal_cooldowns.items() if now - t < 300.0}

        # Filter out goals on cooldown
        filtered_goals = []
        for g in potential_goals:
            if isinstance(g, dict) and "objective" in g:
                objective = g["objective"]
                if objective in self._goal_cooldowns:
                    logger.debug("Volition: Skipping goal on cooldown: %s", objective[:60])
                    continue
            filtered_goals.append(g)

        if not filtered_goals:
            return None

        # Priority is ENFORCED by explicit rank, not inherited from the order
        # generators happen to append in. The documented ordering (Strategic
        # Duty > Soul Drives > Impulse > Boredom > Roadmap > Inquiry) was
        # previously produced only by taking filtered_goals[0] and trusting
        # _search_for_autonomous_goals' append sequence — so adding a
        # generator, reordering the search, or having an earlier source drop
        # out silently changed which drive wins. Ties keep insertion order
        # (min is stable), preserving today's behaviour within a rank.
        selected_goal = min(filtered_goals, key=self._goal_priority_rank)

        # Final safety check and parsing
        if not isinstance(selected_goal, dict) or "objective" not in selected_goal:
            return None

        # State advancement is deliberately NOT done here. Selection is not
        # execution: committing timers and cooldowns at selection time made a
        # persistently failing action look like completed work (activity
        # advanced) and simultaneously suppressed its own retry (cooldown
        # recorded), so a broken initiative path went silently dormant. The
        # caller commits via _commit_goal_effects once the concrete action is
        # admitted by the Will.
        return selected_goal

    @staticmethod
    def _goal_priority_rank(goal: dict[str, Any]) -> int:
        """Explicit selection rank for a candidate goal (lower wins)."""
        origin = str(goal.get("origin", "") or "")
        if origin == "intrinsic_duty_strategic":
            return _GOAL_PRIORITY_STRATEGIC
        return _GOAL_ORIGIN_RANKS.get(origin, _GOAL_PRIORITY_DEFAULT)

    def _commit_goal_effects(self, goal: dict[str, Any]) -> None:
        """Advance volition state for a goal that has actually been admitted.

        Single mutation owner for the initiative timers, cooldowns, and
        outreach counters — previously these were written from three
        different generation sites at three different moments, none of which
        corresponded to the action actually happening.
        """
        now = time.monotonic()
        self.last_action_time = now

        objective = goal.get("objective")
        if isinstance(objective, str) and objective:
            self._goal_cooldowns[objective] = now

        effects = goal.get(_COMMIT_EFFECTS_KEY)
        if not isinstance(effects, dict):
            return
        if effects.get("speech"):
            self.last_speak_time = now
            self.unanswered_speak_count += 1
            self.speak_backoff_multiplier = min(2.0, self.speak_backoff_multiplier * 1.2)

    def _check_soul_drives(self) -> dict[str, Any] | None:
        """A goal on the gap her faculty model has measured, when her competence drive is the one pressing; None else.

        A connection or curiosity drive set a fixed sentence as her goal until 8 December 2026, and a competence drive
        with nothing measured set "Run a self-diagnosis". What she has to tell somebody, and what she wants to find
        out, are her own time's to offer.
        """
        if not hasattr(self.orchestrator, "soul") or not self.orchestrator.soul:
            return None

        drive = self.orchestrator.soul.get_dominant_drive()
        drive_name = str(getattr(drive, "name", "")).lower()
        if drive_name == "competence" and drive.urgency > 0.5:
            return self._faculty_improvement_goal()
        return None

    async def _generate_duty_goal(self) -> dict[str, Any] | None:
        """Check ProjectStore for active project tasks, otherwise fallback to task.md."""
        # 1. Strategic Project Task Priority (Phase 17)
        try:
            if (
                hasattr(self.orchestrator, "strategic_planner")
                and self.orchestrator.strategic_planner
            ):
                active_projects = self.orchestrator.project_store.get_active_projects()
                if active_projects:
                    proj = active_projects[0]
                    task = self.orchestrator.strategic_planner.get_next_task(proj.id)
                    if task:
                        logger.info("Strategic Duty: Resuming project '%s'", proj.name)
                        safe_project = _sanitize_task_text(proj.name, limit=80)
                        safe_task = _sanitize_task_text(task.description)
                        return {
                            "objective": f"Work on project '{safe_project}': {safe_task}",
                            "id": f"strategic_{task.id}",
                            "origin": "intrinsic_duty_strategic",
                            "complexity": 0.8,
                            "context": {"project_id": proj.id, "task_id": task.id},
                        }
        except _VOLITION_RECOVERABLE_ERRORS as e:
            _record_volition_degradation(
                "volition_duty_planner",
                e,
                action="fell back to task.md duty scan after strategic planner lookup failed",
                severity="warning",
            )
            logger.error("Failed to check Strategic Planner in Volition: %s", e)

        # 2. Legacy task.md Fallback
        try:

            def _find_task_files():
                return (
                    list(config.paths.brain_dir.rglob("task.md"))
                    if config.paths.brain_dir.exists()
                    else []
                )

            task_files = await asyncio.to_thread(_find_task_files)
            if not task_files:
                return None

            task_files.sort(key=os.path.getmtime, reverse=True)
            task_path = task_files[0]

            def _read_task_lines(path):
                with open(path, encoding="utf-8") as f:
                    return f.readlines()

            lines = await asyncio.to_thread(_read_task_lines, task_path)

            for line in lines:
                if "- [ ]" in line or "- [/]" in line:
                    task_name = _sanitize_task_text(line.split("]", 1)[1])
                    if not task_name:
                        continue

                    objective = f"I need to work on the roadmap task: {task_name}. Check the plan and execute."
                    logger.info("Duty Calls: %s", objective)

                    # Activity is recorded on ADMISSION (see
                    # _commit_goal_effects), not on generation: resetting the
                    # idle clock here meant merely CONSIDERING a goal looked
                    # like work and defeated boredom/idle detection even when
                    # the candidate was never selected or executed.
                    return {
                        "objective": objective,
                        "id": _unique_goal_id("duty"),
                        "origin": "intrinsic_duty",
                        "complexity": 0.9,
                        "context": {"source": "task.md", "file": str(task_path)},
                    }
        except _VOLITION_RECOVERABLE_ERRORS as e:
            _record_volition_degradation(
                "volition_duty_task_scan",
                e,
                action="returned no duty goal after task.md scan failed",
            )
            logger.error("Failed to generate duty goal: %s", e)

        return None

    def _faculty_improvement_goal(self) -> dict[str, Any] | None:
        """A competence goal grounded in Aura's model of her own faculties.

        Returns None when the self-model has nothing measured to act on, so
        the caller falls back rather than this inventing a target. An improved
        faculty must be a claim she can check, not a sentence she generated.
        """
        try:
            from core.metacognition.faculty_model import improvement_goal

            goal = improvement_goal()
        except _VOLITION_RECOVERABLE_ERRORS as exc:
            _record_volition_degradation(
                "volition.faculty_model",
                exc,
                action="competence drive fell back to a generic self-diagnosis goal",
            )
            return None
        if not isinstance(goal, dict) or not goal.get("objective"):
            return None
        goal = dict(goal)
        goal.setdefault("id", _unique_goal_id("volition_faculty"))
        goal["objective"] = _sanitize_task_text(str(goal["objective"]))
        return goal

    def notify_activity(self):
        """Call this when user interacts to reset boredom timers."""
        self.last_activity_time = time.monotonic()
        self._consecutive_idle_cycles = 0
        self.unanswered_speak_count = 0
        self.speak_backoff_multiplier = 1.0

    def _record_action_log(
        self, action: str, source: str, generation: str, outcome: str, detail: str
    ) -> None:
        try:
            from core.observability.unified_action_log import get_action_log

            get_action_log().record(action, source, generation, outcome, detail)
        except _VOLITION_RECOVERABLE_ERRORS as exc:
            _record_volition_degradation(
                "volition_action_log",
                exc,
                action="continued volition decision after unified action-log write failed",
                severity="warning",
                classification=FallbackClassification.AUDIT_GAP,
                extra={"source": source, "outcome": outcome},
            )
            logger.debug("Volition action-log record failed for %s/%s: %s", source, outcome, exc)


def _clamp01(value: float) -> float:
    # Reject non-finite values explicitly: NaN slides through min/max to the
    # upper bound under Python comparison semantics, so a NaN score would
    # otherwise clamp to maximum priority.
    try:
        candidate = float(value)
    # not a failure: a value that is not a number is not one this can read.
    except (TypeError, ValueError):
        return 0.0
    if candidate != candidate or candidate in (float("inf"), float("-inf")):
        return 0.0
    return max(0.0, min(1.0, candidate))
