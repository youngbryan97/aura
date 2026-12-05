"""How she goes about what she is doing: her plan of it, made and changed by her while she does it.

Bryan, 29 November 2026: "Another part is for Aura to plan and strategize and consider what she may need to do and where
to go and what part of herself to invoke WHILE she's doing the task as well. All intellectually, organized".

A plan records the task's objective, the capability decision for its
present state, and the methods that helped on earlier instances. A task
offers the methods actually bound to its current situation. The whole-mind
decision and its evidence supply the planned next step. Execution checks
the state again when a capability is actually invoked.
"""
from __future__ import annotations

import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from core.cognition.invoking_herself import KIND, AWay, Concern, came_to_before, considered

logger = logging.getLogger("Aura.Cognition.HowSheGoesAboutIt")

__all__ = ["Plan", "helped_before", "over", "plan_of", "think_over"]


@dataclass(frozen=True)
class Plan:
    """Her plan of what she is doing, as she made it, and when."""

    task: str
    after: str = ""
    steps: tuple[str, ...] = ()
    needs: tuple[str, ...] = ()
    considered: tuple[str, ...] = ()
    standing: tuple[tuple[str, float], ...] = ()
    decision_id: str = ""
    unresolved: str = ""
    #: Of the parts of herself she expects to need, those her record says came to what this needed before.
    helped_before: tuple[str, ...] = ()
    at: float = 0.0
    situation: str = ""

    def says(self) -> str:
        """The plan as she would say it."""
        parts = [f"I'm after {self.after.rstrip('.')}" if self.after else ""]
        if self.steps:
            parts.append("from here: " + "; then ".join(s.rstrip(".") for s in self.steps))
        needs = list(dict.fromkeys([*self.needs, *self.helped_before]))
        if needs:
            parts.append("I expect to turn to " + ", ".join(needs))
        if self.unresolved:
            parts.append("The next step is open because " + self.unresolved.rstrip("."))
        return ". ".join(p[:1].upper() + p[1:] for p in parts if p) + "." if any(parts) else ""


#: Her plans, each by what it is a plan of: the sort of thing, and which one of its sort. By the sort alone, a plan of
#: one project was the plan of any other, until 29 November 2026.
_PLANS: dict[tuple[str, str], Plan] = globals().get("_PLANS", {})


def plan_of(task: str, instance: str = "") -> Plan | None:
    """Her plan of this one ``task`` as it stands, where she has made one."""
    return _PLANS.get((task, instance))


def return_to_plan(task: str, instance: str, plan: Plan) -> None:
    """Restore a plan at its existing undertaking without replaying its public announcement."""
    if instance and plan.task == task:
        _PLANS.setdefault((task, instance), plan)


def helped_before(task: str, names: Sequence[str]) -> list[str]:
    """Of ``names``, the ways that came to what ``task`` needed more often than not when she turned to them in it."""
    record = came_to_before(task)
    return [n for n in names if n in record and 2 * record[n][0] > record[n][1]]


async def think_over(concern: Concern, offered: tuple[AWay, ...] = (), *, situation: str = "",
                     say: Callable[[str], Any] | None = None) -> Plan | None:
    """Record the grounded next step and any unresolved decision."""
    chosen, heard = await considered(concern, offered)
    if heard is None:
        return None
    options = heard.asked.options
    plan = Plan(
        task=concern.task,
        after=" ".join((concern.to_do or concern.what).split())[:300],
        steps=(chosen.what_for,) if chosen is not None else (),
        needs=(chosen.name,) if chosen is not None else (),
        considered=options, standing=tuple(heard.standing.items()), decision_id=heard.asked.id, unresolved=heard.why,
        helped_before=tuple(helped_before(concern.task, options)), at=time.time(), situation=situation[:400],
    )
    _PLANS[concern.task, concern.instance] = plan
    said = plan.says()
    if concern.private:
        logger.info("her plan of %s is held, with %d executable option(s)", concern.task, len(options))
    else:
        logger.info("her plan of %s: %s", concern.task, said[:600])
        _publish(plan)
    if say is not None and said:
        say(said)
    return plan


def _publish(plan: Plan) -> None:
    from core.cognition.a_decision_asked_of_her_mind import _publish as into_the_stream

    into_the_stream("how_she_goes_about_it", {"schema": "aura.her_plan.v1", "task": plan.task, "after": plan.after,
                                              "steps": list(plan.steps), "needs": list(plan.needs),
                                              "helped_before": list(plan.helped_before),
                                              "considered": list(plan.considered), "standing": dict(plan.standing),
                                              "decision_id": plan.decision_id,
                                              "unresolved": plan.unresolved}, f"her plan of {plan.task}")


def over(task: str, instance: str) -> None:
    """This one ``task`` is over, and so is her plan of it. Where there is only ever one of its sort, its plan is kept
    for the next, as it was."""
    if instance:
        _PLANS.pop((task, instance), None)


def reset_for_test() -> None:
    _PLANS.clear()


def _plan_of(asked: Any) -> Plan | None:
    return plan_of(str(asked.situation.get("task") or ""), str(asked.situation.get("instance") or ""))


def _register() -> None:
    from core.cognition.a_decision_asked_of_her_mind import WHAT_CAME_OF_IT, Answer, answers

    @answers("what helped before", kinds=(KIND,), rests_on=(WHAT_CAME_OF_IT,))
    def helped(asked: Any) -> Answer | None:
        """Each way her plan says came to what this needed before, for or against by her record of what it came to in
        this task: by how much more often than not it did, or less. It is the same outcomes her memory of her own
        decisions has, so it does not count beside that as another thing."""
        plan = _plan_of(asked)
        if plan is None:
            return None
        record = came_to_before(plan.task)
        favours = {n: 2.0 * record[n][0] / record[n][1] - 1.0 for n in plan.helped_before if n in asked.options and n in record}
        return Answer("what helped before", favours, because="what each came to in this task before") if favours else None


_register()
