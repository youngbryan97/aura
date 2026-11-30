"""How she goes about what she is doing: her plan of it, made and changed by her while she does it.

Bryan, 29 November 2026: "Another part is for Aura to plan and strategize and consider what she may need to do and where
to go and what part of herself to invoke WHILE she's doing the task as well. All intellectually, organized".

A plan is what she is after in what she is doing, where she goes from here, the parts of herself she expects to need,
and what would change it. It is made from two things. Her record: of the ways she turned to in this task before, those
that came to what it needed more often than not (core/cognition/invoking_herself.py keeps it). And her model, reading
what she is doing, how it stands, how she is, and her plan before against her ways and what each is for, in a form held
to them: it can name only ways she has.

The plan decides nothing. Where her whole mind weighs which part of herself to turn to, what she planned is one more of
its faculties, and its word counts for what its word has come to before. Whether she stops to make or change a plan at
all, rather than go on, is weighed with everything else she could do at that moment (core/agency/in_the_middle_of_something.py),
and what came of the plan is what the task came to.
"""
from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from core.cognition.invoking_herself import KIND, AWay, Concern, came_to_before, her_ways

logger = logging.getLogger("Aura.Cognition.HowSheGoesAboutIt")

__all__ = ["Plan", "helped_before", "over", "plan_of", "think_over"]


@dataclass(frozen=True)
class Plan:
    """Her plan of what she is doing, as she made it, and when."""

    task: str
    after: str = ""
    steps: tuple[str, ...] = ()
    needs: tuple[str, ...] = ()
    watch_for: tuple[str, ...] = ()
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
        if self.watch_for:
            parts.append("I'd change course if " + "; or if ".join(w.rstrip(".") for w in self.watch_for))
        return ". ".join(p[:1].upper() + p[1:] for p in parts if p) + "." if any(parts) else ""


#: Her plans, each by what it is a plan of: the sort of thing, and which one of its sort. By the sort alone, a plan of
#: one project was the plan of any other, until 29 November 2026.
_PLANS: dict[tuple[str, str], Plan] = {}


def plan_of(task: str, instance: str = "") -> Plan | None:
    """Her plan of this one ``task`` as it stands, where she has made one."""
    return _PLANS.get((task, instance))


def helped_before(task: str, names: Sequence[str]) -> list[str]:
    """Of ``names``, the ways that came to what ``task`` needed more often than not when she turned to them in it."""
    record = came_to_before(task)
    return [n for n in names if n in record and 2 * record[n][0] > record[n][1]]


def _form(names: list[str]) -> Any:
    from typing import Literal

    from pydantic import BaseModel, Field, create_model

    one = Literal[tuple(names)]  # type: ignore[valid-type]
    form: type[BaseModel] = create_model(
        "HowSheGoesAboutIt",
        after=(str, Field(default="", description="What she is after in what she is doing, in a sentence.")),
        steps=(list[str], Field(default_factory=list, description="Where she goes from here, in order.")),
        needs=(list[one], Field(default_factory=list, description="The parts of herself she expects to turn to for it.")),
        watch_for=(list[str], Field(default_factory=list, description="What, if it came about, would change this plan.")),
    )
    return form


async def think_over(concern: Concern, offered: tuple[AWay, ...] = (), *, situation: str = "",
                     state: Sequence[tuple[str, float]] = (), say: Callable[[str], Any] | None = None) -> Plan | None:
    """Her plan of ``concern.task``, made or changed now: from her record of what her ways came to in it, and her
    model's reading of it against her ways. None where neither has anything to go on."""
    from core.rebuilding.her_model import ask_her_model

    ways = her_ways(concern, offered)
    names = [w.name for w in ways]
    if not names:
        return None
    helped = helped_before(concern.task, names)
    before = plan_of(concern.task, concern.instance)
    record = came_to_before(concern.task)
    facts = (
        f"What she is doing: {concern.task}\nHow it stands: {situation or json.dumps(dict(concern.situation), default=str)}\n"
        f"What she is thinking about: {concern.what}\nSeconds she has for it: {concern.has_s:.0f}\n"
        f"How she is, furthest from her usual first (spreads from her mean, a whole one at the bar): "
        f"{', '.join(f'{n} {v:+.2f}' for n, v in state) or 'as usual'}\n"
        f"Her plan before{f', made {time.time() - before.at:.0f} s ago' if before else ''}: "
        f"{before.says() if before else 'none'}\n"
        f"What her ways came to in this before (came to what it needed, of times turned to): "
        f"{json.dumps({w: f'{g} of {n}' for w, (g, n) in record.items() if w in names}) or 'nothing yet'}\n"
        f"Her ways, and what each is for: {json.dumps({w.name: w.what_for for w in ways})[:12000]}")
    read = await ask_her_model(facts, _form(names), 700)
    if read is None and not helped:
        return None
    plan = Plan(
        task=concern.task,
        after=" ".join(str(getattr(read, "after", "") or "").split())[:300],
        steps=tuple(" ".join(str(s).split())[:200] for s in list(getattr(read, "steps", None) or [])[:len(names)] if str(s).strip()),
        needs=tuple(dict.fromkeys(n for n in list(getattr(read, "needs", None) or []) if n in names)),
        watch_for=tuple(" ".join(str(s).split())[:200] for s in list(getattr(read, "watch_for", None) or []) if str(s).strip()),
        helped_before=tuple(helped), at=time.time(), situation=situation[:400])
    _PLANS[concern.task, concern.instance] = plan
    said = plan.says()
    if concern.private:
        # Her plan of a conversation can carry its words (core/cognition/invoking_herself.Concern.private).
        logger.info("her plan of %s is made: %d step(s), %d way(s) she may need", concern.task, len(plan.steps), len(plan.needs))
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
                                              "watch_for": list(plan.watch_for)}, f"her plan of {plan.task}")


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
    from core.cognition.a_decision_asked_of_her_mind import HER_MODEL, WHAT_CAME_OF_IT, Answer, answers

    @answers("what she planned", kinds=(KIND,), rests_on=(HER_MODEL,))
    def planned(asked: Any) -> Answer | None:
        """For the ways her plan of what she is doing expects to need, which her model made with her: half her support
        each, as meeting the bar is for her sense of what a way is for. It is her model's judgement, so it is heard and
        scored, and decides nothing."""
        plan = _plan_of(asked)
        favours = {n: 0.5 for n in plan.needs if n in asked.options} if plan is not None else {}
        return Answer("what she planned", favours, because=plan.says()[:200]) if favours else None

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
