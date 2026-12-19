"""How the goal store is brought back into agreement with what is being done.

A plan the engine lost while she runs leaves its goal blocked. What was left
open before this run and has ended is ended, and a goal she turns from is put
down (core/goals/what_ends_a_goal.py).

Two open records of one goal used to be told apart by which had changed last.
Marking the others changed them, so the next pass kept another, and the five
copies of one goal were still trading places three months later.

Lifted whole out of `goal_engine`. Every name taken from it is imported at
CALL time: that module imports this one to build the class, and a test that
patches a name on it has to reach the code that reads it.
"""
from __future__ import annotations

import json
from dataclasses import replace
from typing import TYPE_CHECKING

from core.goals.what_ends_a_goal import (
    HER_OBJECTIVE,
    Ending,
    Holding,
    ended_elsewhere,
    endings,
    goal_scope,
    held,
    its_work_ended,
    put_down,
    taken_up_at,
    worded,
)

if TYPE_CHECKING:
    from .goal_engine import GoalRecord


class _GoalReconciliationMixin:
    """Lifted whole out of GoalEngine; see goal_engine.py."""

    def _active_task_engine_plan_ids(self) -> set[str] | None:
        from .goal_engine import (
            FallbackClassification,
            ServiceContainer,
            _record_goal_degradation,
            logger,
        )

        try:
            task_engine = ServiceContainer.get("task_engine", default=None)
        # not a failure: no service here, so the caller falls back to its own default.
        except (ImportError, AttributeError, RuntimeError):
            task_engine = None

        if task_engine is None or not hasattr(task_engine, "get_active_plans"):
            return None

        try:
            snapshot = list(task_engine.get_active_plans() or [])
        except (RuntimeError, AttributeError, TypeError, ValueError) as exc:
            _record_goal_degradation(
                exc,
                severity="warning",
                action="skipped task-engine active plan reconciliation for this cycle",
                classification=FallbackClassification.SILENT_LOSS_OF_CAPABILITY,
                extra={"phase": "active_task_engine_plan_ids"},
            )
            logger.debug("GoalEngine task-engine plan snapshot skipped: %s", exc)
            return None

        active_ids: set[str] = set()
        for item in snapshot:
            if not isinstance(item, dict):
                continue
            for key in ("plan_id", "task_id"):
                value = str(item.get(key, "") or "").strip()
                if value:
                    active_ids.add(value)
        return active_ids

    def _reconcile_stale_task_engine_records(self) -> None:
        from .goal_engine import (
            ACTIVE_GOAL_STATUSES,
            GoalRecord,
            GoalStatus,
            asdict,
        )

        now = self._now()
        active_plan_ids = self._active_task_engine_plan_ids()
        if active_plan_ids is None:
            return
        active_records = self._fetch_records(statuses=ACTIVE_GOAL_STATUSES, limit=500)

        for record in active_records:
            if str(record.source or "") != "task_engine":
                continue
            plan_id = str(record.plan_id or record.task_id or "").strip()
            if not plan_id or plan_id in active_plan_ids:
                continue
            age_s = max(0.0, now - float(record.updated_at or record.created_at or now))
            if age_s < 15.0:
                continue

            metadata = dict(record.metadata or {})
            if metadata.get("reconciled_stale_plan"):
                continue
            metadata["reconciled_stale_plan"] = True
            metadata["reconciled_at"] = now
            metadata["last_known_plan_id"] = plan_id

            summary = str(record.summary or "")
            if not summary:
                summary = "Interrupted before completion. No active task-engine plan still owns this goal."
            error = str(record.error or "")
            if not error:
                error = "Task engine plan interrupted or lost ownership before completion."

            repaired_payload = asdict(record)
            repaired_payload.update(
                {
                    "status": GoalStatus.BLOCKED.value,
                    "summary": summary[:2400],
                    "error": error[:2400],
                    "metadata": metadata,
                    "updated_at": now,
                }
            )
            repaired = GoalRecord(**repaired_payload)
            self._write_record(repaired, expected_revision=record.updated_at)

    def _what_holds_her_goals(self) -> Holding:
        """What each part of her that can hold a goal holds now; None for a part that is not there to ask."""
        from .goal_engine import logger

        plans = self._active_task_engine_plan_ids()
        try:
            from core.agency.commitment_engine import CommitmentStatus, get_commitment_engine

            promises = frozenset(str(one.id) for one in list(get_commitment_engine()._commitments.values())
                                 if one.status == CommitmentStatus.ACTIVE)
        # not a failure: with her promises not there to ask, a goal that rests on one is left.
        except (ImportError, AttributeError, RuntimeError, OSError) as exc:
            logger.debug("her promises could not be asked what they hold: %s", exc)
            promises = None
        state = getattr(self.state_repo, "_current", None)
        modifiers = getattr(getattr(state, "cognition", None), "modifiers", None)
        objective = None
        if isinstance(modifiers, dict):
            objective = frozenset({str(modifiers.get("current_goal_id") or "")} - {""})
        return Holding(plans=None if plans is None else frozenset(plans), promises=promises, objective=objective)

    def _shown_done(self, since: float) -> dict[tuple[str, ...], tuple[float, str]]:
        """Completion evidence keyed by goal wording, horizon, and scope."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, name, objective, completed_at, horizon, project_id, parent_goal_id, intention_id, "
                "commitment_id, plan_id, task_id FROM goals WHERE status = 'completed' AND completed_at > ? "
                "AND steps_total > 0 AND steps_done >= steps_total", (since,)).fetchall()
        done: dict[tuple[str, ...], tuple[float, str]] = {}
        for row in rows:
            wording = worded(row["objective"] or row["name"])
            if wording:
                key = (wording, str(row["horizon"] or ""), *goal_scope(dict(row)),
                       str(row["plan_id"] or ""), str(row["task_id"] or ""))
                done[key] = max(done.get(key, (0.0, "")), (float(row["completed_at"]), str(row["id"])))
        return done

    def _bring_out(self, found: list[Ending], as_read: dict[str, GoalRecord]) -> list[Ending]:
        """Each goal brought out as ``found`` says, where it is still as it was read. What ended it is kept on it."""
        from .goal_engine import TERMINAL_GOAL_STATUSES, logger

        now = self._now()
        written: list[Ending] = []
        rows = []
        for ending in found:
            goal = as_read[ending.goal_id]
            kept = {**(goal.metadata or {}), "brought_out": {"because": ending.because, "by": ending.by,
                                                             "from": goal.status, "at": now}}
            rows.append((ending, goal, json.dumps(kept, sort_keys=True)))
        with self._lock:
            for ending, goal, metadata_json in rows:
                over = now if ending.status in TERMINAL_GOAL_STATUSES else None
                if self._conn.execute(
                    "UPDATE goals SET status = ?, summary = ?, metadata_json = ?, updated_at = ?, completed_at = ? "
                    "WHERE id = ? AND status = ? AND updated_at = ?",
                    (ending.status, ending.why, metadata_json, now, over, ending.goal_id, goal.status, goal.updated_at),
                ).rowcount:
                    written.append(ending)
            self._conn.commit()
        if written:
            self._snapshot_cache_at = 0.0
            logger.info("%d goal(s) brought out: %s", len(written),
                        ", ".join(f"{one.goal_id} {one.status} ({one.because})" for one in written[:12]))
        return written

    def end_what_was_left_open(self) -> list[Ending]:
        """End what was left open before this run and has ended (core/goals/what_ends_a_goal.py).

        Asked on her tick, when her state is back and says what she is on. Reading her goals as she starts, it would
        have found her on nothing. It is asked again until every part of her that can hold a goal could be asked, and
        not after that: what changes while she runs is ended by what changes it.
        """
        from .goal_engine import ACTIVE_GOAL_STATUSES

        if self._conn is None or self._left_open_was_ended:
            return []
        holding = self._what_holds_her_goals()
        open_goals = self._fetch_records(statuses=ACTIVE_GOAL_STATUSES, limit=None)
        first = min((taken_up_at(goal) for goal in open_goals), default=self._now())
        found = endings(open_goals, self._shown_done(first), holding, left_before=self._began)
        written = self._bring_out(found, {goal.id: goal for goal in open_goals})
        self._left_open_was_ended = holding.all_asked
        return written

    def changed_at(self) -> tuple[float, int]:
        """When a goal in her store last changed, and how many goals it holds. What it says has ended holds until this
        changes."""
        if self._conn is None:
            return (0.0, 0)
        with self._lock:
            last, count = self._conn.execute("SELECT MAX(updated_at), COUNT(*) FROM goals").fetchone()
        return (float(last or 0.0), int(count or 0))

    def ended_and_open_nowhere(self, said: list[str], *, since: float = 0.0) -> dict[str, str]:
        """Of what was said, what her store holds as ended and nowhere open: each, as said, to a goal that ended it.

        Words kept short where they were restored (core/continuity.py keeps 200 characters) are matched as far as they go.
        With ``since``, only a goal that ended at or after it counts: what was said again after it ended is not ended.
        """
        from .goal_engine import ACTIVE_GOAL_STATUSES

        asked = {text: worded(text) for text in said if worded(text)}
        if self._conn is None or not asked:
            return {}
        with self._lock:
            rows = self._conn.execute("SELECT id, name, objective, status, updated_at FROM goals").fetchall()
        ended: dict[str, str] = {}
        open_now: set[str] = set()
        for goal_id, name, objective, status, updated_at in rows:
            wording = worded(objective or name)
            for text, words in asked.items():
                if wording == words or (len(text) >= 200 and wording.startswith(words)):
                    if status in ACTIVE_GOAL_STATUSES:
                        open_now.add(text)
                    elif float(updated_at or 0.0) >= since:
                        ended.setdefault(text, str(goal_id))
        return {text: goal_id for text, goal_id in ended.items() if text not in open_now}

    def what_set_it_holds_no_more(self, said: str, *, source: str) -> list[Ending]:
        """Each open goal in the words ``said`` that ``source`` set, brought out because what set it no longer holds."""
        from .goal_engine import ACTIVE_GOAL_STATUSES

        words = worded(said)
        if self._conn is None or not words:
            return []
        gone = [goal for goal in self._fetch_records(statuses=ACTIVE_GOAL_STATUSES, limit=None)
                if goal.source == source and worded(goal.objective or goal.name) == words]
        return self._bring_out([its_work_ended(goal) for goal in gone], {goal.id: goal for goal in gone})

    def turned_to(self, goal_id: str) -> list[Ending]:
        """She has turned to ``goal_id`` as her objective, or to none where it is empty: every other goal she had as
        her objective, and that nothing holds, is put down."""
        from .goal_engine import ACTIVE_GOAL_STATUSES

        if self._conn is None:
            return []
        now_on = replace(self._what_holds_her_goals(), objective=frozenset({str(goal_id or "")} - {""}))
        hers = [goal for goal in self._fetch_records(statuses=ACTIVE_GOAL_STATUSES, limit=None)
                if goal.source == HER_OBJECTIVE and goal.status == "in_progress"
                and held(goal, now_on) is False and not ended_elsewhere(goal)]
        return self._bring_out([put_down(goal) for goal in hers], {goal.id: goal for goal in hers})

    def _maybe_reconcile_runtime_records(self) -> None:
        from .goal_engine import (
            FallbackClassification,
            _record_goal_degradation,
            logger,
        )

        if self._conn is None or self._reconciling:
            return
        now = self._now()
        if (now - float(self._last_reconcile_at or 0.0)) < self._reconcile_interval_s:
            return

        self._reconciling = True
        try:
            self._reconcile_stale_task_engine_records()
            self._last_reconcile_at = now
        except (RuntimeError, AttributeError, TypeError, ValueError) as exc:
            _record_goal_degradation(
                exc,
                severity="degraded",
                action="left existing goal records unchanged after reconciliation failure",
                classification=FallbackClassification.SILENT_LOSS_OF_CAPABILITY,
                extra={"phase": "runtime_reconcile"},
            )
            logger.debug("GoalEngine reconciliation skipped: %s", exc)
        finally:
            self._reconciling = False

