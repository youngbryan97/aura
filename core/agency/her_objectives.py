"""An objective of her own: something she sets out to bring about over days, in steps she can take, each done when what takes
it says so.

LIVE 27 November 2026 her own time had for days offered her what her drives named. "Acting on relief: stabilize" was worked
seventeen times and came to less than nothing each time, and nothing she did on her own reached past the act it was. Bryan:
"We need better strategic intelligence as well. In terms of being able to independently construct and sustain a complex
strategic objective."

Most of what that takes she had, used elsewhere or not at all:

- The project ledger (core/agency/projects.py) keeps an objective across her restarts, with its steps, every pass at them
  and every revision. Nothing had used it.
- Each step is an act she can already do, taken by the part of her that does it: finding something out is an inquiry
  (core/agency/her_inquiries.py), making something is a request of hers carried out as anybody's is
  (core/understanding/carrying_out.py), and a change to her own source is a goal of hers at work
  (core/agency/her_goal_at_work.py). So a step is done when that part says it is: every question answered or let go with
  one answered, everything asked of a thing checked and so, a change landed or ended with what came of it. What she says
  of a step does not finish it.
- Independent acceptance checks are kept with the objective that they establish. Each check belongs to the part
  that observed the result. Legacy acceptance conditions written only in prose remain pending a check.

A step can wait on others, and what they came to is given to it.

She sets out from what she has measured she falls short in (core/agency/bettering_herself.py). Her results say what that
is, and what could make it so. They say whether a change bettered it, and when to stop. Until 30 November 2026 she was
asked too whether there was something she wanted to bring about, and her model's answer was the objective: its steps,
what would end it, and which of her goals to let go of. It was asked whether she went on with it as well. Nothing it gave
was ever kept, since no objective of hers could be (core/agency/projects.py). Bryan, that day: "The point is for the
system to be the authority and direction. Not the model". So it is asked none of that now. What else she wants to bring
about waits for a way to set out on it that is hers.

Where a step comes to nothing again, it and what waits on it are set aside, and the rest is gone on with. Completion
requires independent acceptance checks.
"""
from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import json
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from core.agency.her_inquiries import LET_GO_AFTER
from core.agency.her_own_time import HerOwnTime
from core.agency.projects import Lifecycle, Milestone, Project, ProjectLedger, get_ledger
from core.agency.what_she_does_next import CameOf, Option

__all__ = ["DONE", "Doers", "GOING", "KINDS", "ObjectiveStep", "WAITS", "all_standing", "go_on_or_not", "objectives_of_hers",
           "see_whether_it_is_so", "set_out", "standing", "take_a_step"]

#: The sorts of step she can take, and what shows each done, as the part of her that takes it reads it.
KINDS: dict[str, str] = {
    "find_out": "every question it came to answered from a page that says so, or let go, with one answered at least",
    "make": "everything asked of it checked and so",
    "change": "a change to her own source landed, or ended with what came of it",
    "act": "every step of it came back done, each by the word of what did it",
}
#: How a step stands, read from what takes it.
DONE, WAITS, GOING = "done", "waits", "going"
#: An objective she is pursuing.
STANDING = (Lifecycle.APPROVED, Lifecycle.ACTIVE, Lifecycle.BLOCKED)
#: How long what she writes of one may run, and something of hers in a shape, in tokens: a page of prose, as her advice on
#: making is given (core/making/consulting.py), and a dozen parts.
WRITES, SHAPES = 700, 900
@dataclass(frozen=True, slots=True)
class ObjectiveStep:
    """The objective and milestone that own an admitted pass."""

    project_id: str
    milestone_id: str
    purpose: str
    description: str
    key: str = ""
    given: tuple[str, ...] = ()

    @property
    def identity(self) -> str:
        source = json.dumps([self.project_id, self.milestone_id], separators=(",", ":"))
        return "objective:" + hashlib.sha256(source.encode()).hexdigest()

    @property
    def action_basis(self) -> str:
        """The milestone and exact inputs of its durable action."""
        source = json.dumps([self.identity, self.purpose, self.description, self.given], separators=(",", ":"))
        return hashlib.sha256(source.encode()).hexdigest()


#: One pass at a step, to its carrier's record and the observed result.
Does = Callable[[ObjectiveStep], Awaitable[tuple[str, CameOf]]]
#: How a step stands, by what takes it: DONE, WAITS or GOING, and what shows it.
Stands = Callable[[str, str], tuple[str, str]]
def _nothing_asks(_drive: str) -> float:
    return 0.0


@dataclass(frozen=True)
class Doers:
    """What takes each sort of step, and what reads how one stands."""

    does: Mapping[str, Does]
    stands: Stands
    #: How much a drive is asking now, 0 to 1.
    asking: Callable[[str], float] = _nothing_asks
    #: How long a pass of each sort takes, in seconds, as far as is known.
    cost_s: Mapping[str, float] = field(default_factory=dict)
    #: How many steps are offered at once.
    most: int = 4
    observe_step: Callable[[str, ObjectiveStep], tuple[str, str]] | None = None

    def read_step(self, kind: str, step: ObjectiveStep) -> tuple[str, str]:
        if self.observe_step is not None:
            return self.observe_step(kind, step)
        return self.stands(kind, step.key)


def _short(words: str, most: int = 120) -> str:
    words = " ".join(str(words).split())
    return words if len(words) <= most else words[:most].rsplit(" ", 1)[0] + "…"


def all_standing(ledger: ProjectLedger) -> list[Project]:
    """What she is pursuing now, in the order she set out on it."""
    return sorted((p for p in ledger.all() if p.lifecycle in STANDING), key=lambda p: p.started_at)


def standing(ledger: ProjectLedger) -> Project | None:
    """The objective she set out on first of those that still stand."""
    return next(iter(all_standing(ledger)), None)


def _ended(ledger: ProjectLedger) -> list[Project]:
    return sorted((p for p in ledger.all() if p.lifecycle in (Lifecycle.COMPLETED, Lifecycle.ABANDONED)), key=lambda p: p.started_at)


async def set_out(hers: HerOwnTime, *, ledger: ProjectLedger | None = None) -> CameOf:
    """Set out to better what she has measured she falls short in, where there is anything she can tell a change of."""
    from core.agency.bettering_herself import set_out_to_better

    ledger = ledger or await asyncio.to_thread(get_ledger)
    return await set_out_to_better(hers, ledger) or CameOf(
        got=0.0, what="she has measured nothing she falls short in that she could tell a change of", declined=True)


def _waits_on(project: Project, milestone: Milestone) -> list[str]:
    """What the steps it waits on came to, for it to go on from."""
    before = [m for m in project.milestones if m.id in set(milestone.after)]
    return [f"{m.description}: {m.came[-1]}" for m in before if m.came]


async def take_a_step(project_id: str, milestone_id: str, doers: Doers, *, ledger: ProjectLedger | None = None) -> CameOf:
    """One pass at a step of what she set out to do, by what takes it, and how it stands after, as that reads it."""
    ledger = ledger or await asyncio.to_thread(get_ledger)
    project = ledger.get(project_id)
    milestone = next((m for m in project.milestones if m.id == milestone_id), None) if project is not None else None
    if project is None or project.lifecycle not in STANDING or milestone is None or milestone not in _ready(project):
        return CameOf(got=0.0, what="there was no such step left to take")
    scope = project.milestone_scope(milestone)
    kind = milestone.kind
    step = ObjectiveStep(project_id, milestone_id, project.thesis, milestone.description,
                         milestone.key, tuple(_waits_on(project, milestone)))
    if step.key:
        standing, artifact = await asyncio.to_thread(doers.read_step, kind, step)
        if standing == DONE:
            settled = await asyncio.to_thread(
                ledger.settle_milestone_pass, project_id, milestone_id, scope=scope, key=step.key,
                attempted=False, advanced=False, completed_artifact=artifact,
            )
            if not settled:
                return CameOf(put_down=True, what="the objective changed while its step was being checked")
            return CameOf(got=1.0, what="the step was already checked and complete")
        if standing == WAITS:
            return CameOf(put_down=True, what="the carrier is waiting before this step can continue")
    key, came = await doers.does[kind](step)
    stands, shown = await asyncio.to_thread(doers.read_step, kind, dataclasses.replace(step, key=key or step.key))
    settled = await asyncio.to_thread(
        ledger.settle_milestone_pass, project_id, milestone_id, scope=scope, key=key,
        attempted=not came.put_down, advanced=came.got > 0.0 or came.advanced, report=came.what,
        completed_artifact=(shown or came.what) if stands == DONE else None,
    )
    if not settled:
        return CameOf(put_down=True, what="the objective changed before this pass could be recorded")
    if stands == DONE:
        return CameOf(got=1.0, worth=came.worth, what=f"{came.what}; the step is done", seconds=came.seconds)
    return came


def _to_think_over(project: Project) -> str:
    """What recorded lack of progress warrants setting a step aside."""
    stuck = next((m for m in _open(project) if m.fruitless >= LET_GO_AFTER), None)
    return f"“{_short(stuck.description)}” came to nothing {stuck.fruitless} passes in a row" if stuck is not None else ""


def _open(project: Project) -> list[Milestone]:
    return [m for m in project.milestones if m.completed_at is None and not m.set_aside]


def _ready(project: Project) -> list[Milestone]:
    """Only completed prerequisites admit a dependent step."""
    finished = {m.id for m in project.milestones if m.completed_at is not None}
    return [m for m in _open(project) if set(m.after) <= finished]


async def go_on_or_not(project_id: str, why_now: str, *, ledger: ProjectLedger | None = None) -> CameOf:
    """Set aside steps that repeatedly made no progress, along with their dependants."""
    ledger = ledger or await asyncio.to_thread(get_ledger)
    project = ledger.get(project_id)
    if project is None:
        return CameOf(got=0.0, what="there was no such objective")
    stuck = [m for m in _open(project) if m.fruitless >= LET_GO_AFTER]
    aside = {m.id for m in stuck}
    while more := {m.id for m in _open(project) if m.id not in aside and aside & set(m.after)}:
        aside |= more
    left = [m for m in _open(project) if m.id not in aside]
    if not aside:
        return CameOf(got=0.0, declined=True, what="no step has met the conditions for setting it aside")
    if not left and not any(m.completed_at is not None for m in project.milestones):
        def ended() -> None:
            # Why is kept on it, where what comes of one is read.
            ledger.revise(project_id, reason=why_now, diff={"to_think_over": ""})
            ledger.abandon(project_id, reason=why_now)

        await asyncio.to_thread(ended)
        return CameOf(got=1.0, what=f"she went no further with {_short(project.thesis, 80)}: {_short(why_now, 200)}")
    milestones = [dataclasses.replace(m, set_aside=why_now if m in stuck else "it waits on one that was set aside") if m.id in aside else m
                  for m in project.milestones]
    await asyncio.to_thread(ledger.revise, project_id, reason=why_now, diff={"milestones": milestones})
    return CameOf(got=1.0, what=f"she set aside {len(aside)} of its steps and goes on with the rest: {_short(why_now, 200)}")


async def see_whether_it_is_so(project_id: str, *, ledger: ProjectLedger | None = None) -> CameOf:
    """Keep work with prose-only acceptance conditions pending independent verification."""
    ledger = ledger or await asyncio.to_thread(get_ledger)
    project = ledger.get(project_id)
    if project is None or project.measured or _open(project):
        return CameOf(got=0.0, declined=True, what="there is no unchecked objective ready for review")
    await asyncio.to_thread(ledger.wait_for_acceptance, project_id, scope=project.acceptance_scope())
    return CameOf(got=0.0, declined=True, what="the steps are recorded and the acceptance criteria still need independent checks")


async def objectives_of_hers(hers: HerOwnTime, doers: Doers, *, ledger: ProjectLedger | None = None) -> list[Option]:
    """What she could do of all she set out to do: the next steps of each, seeing to one that may not be worth going on
    with, or seeing whether one is done; and where there is nothing she can do of any now, and none is being measured,
    setting out on another.

    There was one at a time until 30 November 2026. One that waits, for Bryan's word or for what it is measured by to come,
    can wait for weeks, and she could set out on nothing else. How many there are has no bound of its own: one more is set
    out on only where the rest all wait."""
    ledger = ledger or await asyncio.to_thread(get_ledger)
    out: list[Option] = []
    for project in await asyncio.to_thread(all_standing, ledger):
        if project.measured:
            # By what has come since, and with no model asked, it may be done, or its steps changed, or ended.
            from core.agency.bettering_herself import settled

            if await asyncio.to_thread(settled, project, hers, ledger):
                now = ledger.get(project.project_id)
                if now is None or now.lifecycle not in STANDING:
                    continue
                project = now
        out += await _of_one(project, doers, ledger)
    # One at a time is measured. Another's change would come in what this one is measured by, and it could be the same one.
    if out or any(project.measured for project in all_standing(ledger)):
        return out
    ended, going = _ended(ledger), len(all_standing(ledger))
    done = sum(p.lifecycle == Lifecycle.COMPLETED and bool(p.completion_checks) for p in ended)
    return [Option("objective:new", "objective", "set out over the coming days to better something she has measured she falls short in",
                   f"{len(ended)} set out on before, {done} of them done" + (f"; {going} more that nothing can be done of now" if going else ""),
                   known={"set_out": len(ended) / (len(ended) + 2.0), "done": done / max(1, len(ended)), "waiting": going / (going + 1.0)},
                   drives={"competence": doers.asking("competence"), "curiosity": doers.asking("curiosity")},
                   cost_s=doers.cost_s.get("objective", 240.0), does=lambda: set_out(hers, ledger=ledger))]


async def _of_one(project: Project, doers: Doers, ledger: ProjectLedger) -> list[Option]:
    """What she could do now of one thing she set out to do; [] where it waits."""
    want = {"competence": doers.asking("competence"), "curiosity": doers.asking("curiosity")}
    pid, of_it = project.project_id, f"what she set out to do, {_short(project.thesis, 80)}"
    finished = sum(1 for m in project.milestones if m.completed_at is not None)
    known = {"done": finished / max(1, len(project.milestones)), "revised": len(project.revisions) / (len(project.revisions) + 2.0)}
    # What was set out on from what she measured is settled by measuring it, above.
    why_now = "" if project.measured else _to_think_over(project)
    if why_now:
        return [Option(f"objective:{pid}:over", "objective", f"see to {of_it}", why_now, known=known, drives=want,
                       cost_s=doers.cost_s.get("objective", 240.0), does=lambda: go_on_or_not(pid, why_now, ledger=ledger))]
    if not _open(project) and not project.measured:
        if project.lifecycle == Lifecycle.BLOCKED:
            return []
        return [Option(f"objective:{pid}:end", "objective", f"see whether {of_it} is so", "every step of it is taken", known=known, drives=want,
                       cost_s=doers.cost_s.get("objective", 240.0), does=lambda: see_whether_it_is_so(pid, ledger=ledger))]
    out: list[Option] = []
    for milestone in (m for m in _ready(project) if m.kind in doers.does):
        scope = project.milestone_scope(milestone)
        step = ObjectiveStep(pid, milestone.id, project.thesis, milestone.description,
                             milestone.key, tuple(_waits_on(project, milestone)))
        stands, shown = await asyncio.to_thread(doers.read_step, milestone.kind, step) if milestone.key else (GOING, "")
        if stands == DONE:
            # Done since it was last taken, by what takes it.
            await asyncio.to_thread(
                ledger.settle_milestone_pass, pid, milestone.id, scope=scope, key=milestone.key,
                attempted=False, advanced=False, completed_artifact=shown or "done",
            )
            continue
        if stands == WAITS:
            continue
        place = project.milestones.index(milestone) + 1
        out.append(Option(f"objective:{pid}:{milestone.id}", "objective", f"go on with {of_it}: {_short(milestone.description)}",
                          f"step {place} of {len(project.milestones)}, for {_short(project.origin_drive, 80) or 'itself'}",
                          known={**known, "tried": milestone.tries / (milestone.tries + 2.0)},
                          drives={(drive := "curiosity" if milestone.kind == "find_out" else "competence"): want[drive]},
                          cost_s=doers.cost_s.get(milestone.kind, 240.0),
                          does=lambda m=milestone.id: take_a_step(pid, m, doers, ledger=ledger)))
        if len(out) >= doers.most:
            break
    return out
