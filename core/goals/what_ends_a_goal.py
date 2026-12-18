"""What ends a goal, worked out from her goals and from what of hers still holds each one.

Bryan, 30 November 2026: "anything else she can do or clear should be cleared instead of hanging around or coming back.
it's ok for her to be done with a goal. generally."

A goal was ended by whatever did its work, and by nothing else. Where that was cut off by a restart, put off and never
asked for again, or left when she turned to something else, the goal stayed open. LIVE that day 40 were open. 21 had been
taken up as her objective, and 20 of those had nothing done toward them; the oldest was 146 days old. An open goal is
one she may take up again on her own time, and one of those she has when she is asked about herself.

Five things end one:

- every step it has was done;
- it was done already, under another record, after she last took it up;
- it is a copy of another open goal, which is kept;
- it was given work, and nothing of hers holds that work any more;
- it was her objective, she turned to something else, and nothing had been done toward it. Where something had been, it
  is set aside, and she can take it up again.

None of these is how old a goal is. Each is asked only of a goal nothing holds. Where something that might hold it
cannot be asked, the goal is left. A goal she always has, and one that is part of a project or of another goal, is not
ended here. A goal counts as done only where something on it shows that it was. What ends one is kept on it.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = ["COPY", "DONE", "DONE_ALREADY", "HER_OBJECTIVE", "PUT_DOWN", "WORK_GONE", "Ending", "Holding", "ended_elsewhere",
           "endings", "held", "its_work_ended", "put_down", "shown_done", "something_done", "taken_up_at", "worded"]

DONE, DONE_ALREADY, COPY = "done", "done already", "a copy of another"
WORK_GONE, PUT_DOWN = "its work is gone", "put down"

_WHY = {
    DONE: "Every step of it was done.",
    DONE_ALREADY: "Done already, under another record of the same goal.",
    COPY: "A copy of another open goal, which is kept.",
    WORK_GONE: "Interrupted: what it was given to ended before it was done, and nothing holds that work any more.",
    PUT_DOWN: "Put down: she turned to something else, and nothing had been done toward it.",
}
_SET_ASIDE = "Set aside: she turned to something else. What was done toward it is kept."

#: Who makes a goal of what she has taken up as her objective (core/consciousness/executive_authority.py).
HER_OBJECTIVE = "executive_authority"


@dataclass(frozen=True)
class Holding:
    """What each part of her that can hold a goal holds now, by id; None for one that cannot be asked."""

    plans: frozenset[str] | None = None
    promises: frozenset[str] | None = None
    objective: frozenset[str] | None = None

    @property
    def all_asked(self) -> bool:
        return None not in (self.plans, self.promises, self.objective)


@dataclass(frozen=True)
class Ending:
    """How a goal comes out, what shows it, and the record that stands in its place where one does."""

    goal_id: str
    because: str
    status: str
    why: str
    by: str = ""


def something_done(goal: Any) -> bool:
    """Whether anything on a goal shows that something was done toward it. Its ``progress`` is not asked: until 30
    November 2026 it could be raised by what she said."""
    return int(goal.steps_done or 0) > 0 or any(str(one).strip() for one in goal.evidence or [])


def shown_done(goal: Any) -> bool:
    """Whether what is on a goal shows that the whole of it was done: every step it has."""
    steps = int(goal.steps_total or 0)
    return steps > 0 and int(goal.steps_done or 0) >= steps


def taken_up_at(goal: Any) -> float:
    """When a goal was last taken up. One from before that was kept was taken up when it was made."""
    return max(float(goal.created_at or 0.0), float((goal.metadata or {}).get("taken_up_at") or 0.0))


def held(goal: Any, holding: Holding) -> bool | None:
    """Whether something of hers holds a goal; None where something that might cannot be asked."""
    unknown = False
    for ties, what_is_held in (((goal.id,), holding.objective), ((goal.plan_id, goal.task_id), holding.plans),
                               ((goal.commitment_id,), holding.promises)):
        named = {str(tie) for tie in ties if tie}
        if not named:
            continue
        if what_is_held is None:
            unknown = True
        elif named & what_is_held:
            return True
    return None if unknown else False


def ended_elsewhere(goal: Any) -> bool:
    """Whether something else says when a goal is over: one she always has, or part of a project or of another goal."""
    metadata = goal.metadata or {}
    return bool(metadata.get("default_goal") or metadata.get("manual_reconciliation_required")
                or goal.project_id or goal.parent_goal_id or goal.intention_id)


def put_down(goal: Any) -> Ending:
    """How a goal comes out when she turns from it: done where that is shown, set aside where some of it was done, and
    otherwise let go."""
    if shown_done(goal):
        return Ending(goal.id, DONE, "completed", _WHY[DONE])
    if something_done(goal):
        return Ending(goal.id, PUT_DOWN, "paused", _SET_ASIDE)
    return Ending(goal.id, PUT_DOWN, "abandoned", _WHY[PUT_DOWN])


def its_work_ended(goal: Any) -> Ending:
    """How a goal comes out when what set it no longer holds: what it was given to do has ended before it was done."""
    return Ending(goal.id, WORK_GONE, "abandoned", _WHY[WORK_GONE])


def worded(text: Any) -> str:
    """A goal as it is worded, whatever its capitals, its spacing and the mark it closes with. Two goals are one where
    this is the same. No word is left out: a goal is ended on it, and "turn it on" is not "turn it"."""
    return " ".join(str(text or "").casefold().split()).rstrip(" .,:;!?")


def goal_scope(goal: Mapping[str, Any]) -> tuple[str, ...]:
    return tuple(str(goal.get(field) or "") for field in (
        "project_id", "parent_goal_id", "intention_id", "commitment_id",
    ))


def endings(open_goals: Iterable[Any], done: Mapping[tuple[str, ...], tuple[float, str]], holding: Holding,
            *, left_before: float) -> list[Ending]:
    """What ends of her open goals, of those last changed before ``left_before``. ``done`` is, for the wording of each
    goal shown to be done, when it was done and its id."""
    open_goals = list(open_goals)
    of_hold = {goal.id: held(goal, holding) for goal in open_goals}
    loose = [goal for goal in open_goals
             if of_hold[goal.id] is False and not ended_elsewhere(goal) and float(goal.updated_at or 0.0) < left_before]
    may_end = {goal.id for goal in loose}
    out: dict[str, Ending] = {}

    for goal in loose:
        key = (worded(goal.objective or goal.name), str(goal.horizon or ""), *goal_scope(vars(goal)),
               str(goal.plan_id or ""), str(goal.task_id or ""))
        when, by = done.get(key, (0.0, ""))
        if shown_done(goal):
            out[goal.id] = Ending(goal.id, DONE, "completed", _WHY[DONE])
        elif by and when > taken_up_at(goal):
            out[goal.id] = Ending(goal.id, DONE_ALREADY, "abandoned", _WHY[DONE_ALREADY], by)

    alike: dict[tuple[str, ...], list[Any]] = {}
    for goal in open_goals:
        if goal.id not in out and (wording := worded(goal.objective or goal.name)):
            alike.setdefault((str(goal.horizon or ""), wording, *goal_scope(vars(goal))), []).append(goal)
    for same in alike.values():
        # Nothing this sweep writes can change which is kept: what may be held or ends elsewhere, then the furthest
        # on, then the first made.
        kept = min(same, key=lambda goal: (of_hold[goal.id] is False and not ended_elsewhere(goal),
                                           -int(goal.steps_done or 0), -len(goal.evidence or []),
                                           float(goal.created_at or 0.0), goal.id))
        for goal in same:
            if (goal.id in may_end and goal.id != kept.id
                    and (not goal.plan_id or goal.plan_id == kept.plan_id)
                    and (not goal.task_id or goal.task_id == kept.task_id)):
                out[goal.id] = Ending(goal.id, COPY, "abandoned", _WHY[COPY], kept.id)

    for goal in loose:
        if goal.id in out:
            continue
        if goal.plan_id or goal.task_id:
            out[goal.id] = Ending(goal.id, WORK_GONE, "abandoned", _WHY[WORK_GONE])
        elif goal.source == HER_OBJECTIVE and goal.status == "in_progress":
            out[goal.id] = put_down(goal)
    return list(out.values())
