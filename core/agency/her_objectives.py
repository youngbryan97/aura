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
- An approach is held with what would end it, named when it is taken up (core/agency/standing_strategy.py does this on a
  screen). Her reader of words (core/self/how_her_words_stand.py) reads that against what her steps came to after every
  pass, and holds what will be so when it is done against what they came to at the end.

A step can wait on others, and what they came to is given to it.

She sets out from what she has measured she falls short in (core/agency/bettering_herself.py). Her results say what that
is, and what could make it so. They say whether a change bettered it, and when to stop. Until 30 November 2026 she was
asked too whether there was something she wanted to bring about, and her model's answer was the objective: its steps,
what would end it, and which of her goals to let go of. It was asked whether she went on with it as well. Nothing it gave
was ever kept, since no objective of hers could be (core/agency/projects.py). Bryan, that day: "The point is for the
system to be the authority and direction. Not the model". So it is asked none of that now. What else she wants to bring
about waits for a way to set out on it that is hers.

Where what would end one is so, it is ended. Where a step comes to nothing again, it and what waits on it are set aside,
and the rest is gone on with. Her model only puts what came of one into words.
"""
from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import json
import logging
import time
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from core.agency.her_inquiries import LET_GO_AFTER
from core.agency.her_own_time import HerOwnTime
from core.agency.projects import Lifecycle, Milestone, Project, ProjectLedger, get_ledger
from core.agency.what_she_does_next import CameOf, Option
from core.runtime.errors import record_degradation

logger = logging.getLogger("Aura.HerObjectives")

__all__ = ["DONE", "Doers", "GOING", "KINDS", "Thinks", "WAITS", "all_standing", "go_on_or_not", "objectives_of_hers",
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
#: How many of what a step's passes came to are kept on it, the latest last.
KEPT_CAME = 8
THE_QUESTION_AT_THE_END = "What came of what you set out to do, and what would you do another way?"


#: Her cortex, asked a question from some facts: what she wrote as she thought it, and that written in a shape where one is
#: given; None where her model could not be asked.
Thinks = Callable[[str, str, "type[BaseModel] | None"], Awaitable["tuple[str, BaseModel | None] | None"]]
#: One pass at a step: from what the step is known by so far ("" before its first pass), what it says, and what the steps it
#: waits on came to; to what it is known by now and what the pass came to.
Does = Callable[[str, str, list[str]], Awaitable[tuple[str, CameOf]]]
#: How a step stands, by what takes it: DONE, WAITS or GOING, and what shows it.
Stands = Callable[[str, str], tuple[str, str]]
#: Whether some words say a statement is so, by her reader of words: above nothing they do, below it they say it is not,
#: nothing where they say neither; None without the reader.
BearsOut = Callable[[str, str], "float | None"]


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


def _her_reader() -> BearsOut:
    from core.self.how_her_words_stand import what_her_words_say_of

    def says(words: str, statement: str) -> float | None:
        read = what_her_words_say_of(words, statement)
        return None if read is None else float(read)

    return says


def _short(words: str, most: int = 120) -> str:
    words = " ".join(str(words).split())
    return words if len(words) <= most else words[:most].rsplit(" ", 1)[0] + "…"


#: What a record of hers that cannot be read throws.
_READ_FAILS = (ImportError, AttributeError, KeyError, OSError, RuntimeError, TypeError, ValueError)


def all_standing(ledger: ProjectLedger) -> list[Project]:
    """What she is pursuing now, in the order she set out on it."""
    return sorted((p for p in ledger.all() if p.lifecycle in STANDING), key=lambda p: p.started_at)


def standing(ledger: ProjectLedger) -> Project | None:
    """The objective she set out on first of those that still stand."""
    return next(iter(all_standing(ledger)), None)


def _ended(ledger: ProjectLedger) -> list[Project]:
    return sorted((p for p in ledger.all() if p.lifecycle in (Lifecycle.COMPLETED, Lifecycle.ABANDONED)), key=lambda p: p.started_at)


def _as_she_reads_it(project: Project) -> dict[str, Any]:
    """An objective of hers, as facts for her to read."""
    return {"what": project.thesis, "for": project.origin_drive, "why": project.why, "done_when": _done_when(project),
            "not_worth_it_if": project.not_worth_it_if,
            "steps": [{"step": i + 1, "what": m.description, "sort": m.kind,
                       "stands": "done" if m.completed_at else f"set aside: {m.set_aside}" if m.set_aside else "not done",
                       "passes": m.tries, "came_to": m.came[-3:]} for i, m in enumerate(project.milestones)],
            "ended": project.lifecycle.value, "what_came_of_it": project.reflections[-1:] or [r.reason for r in project.revisions[-1:]]}


def _done_when(project: Project) -> str:
    """What she said will be so when it is done: kept as its first measure of being done."""
    return project.acceptance_criteria[0] if project.acceptance_criteria else ""


def answers_kept_at() -> Path:
    """Every answer she gave when asked of what she sets out to do, as she wrote it and in its shape, with what came of it."""
    from core.runtime.state_ownership import state_root

    return Path(state_root()) / "her_objectives" / "answers.jsonl"


async def _keep_her_answer(question: str, words: str, shaped: Any, came: CameOf) -> None:
    """Keep what she said when she was asked: LIVE 27 November 2026, 23:35, she wrote 571 tokens and then an answer in its
    shape, it came to nothing, and nothing kept either."""
    from core.runtime.her_writes import governed

    line = json.dumps({"at": time.time(), "question": question, "words": words,
                       "shaped": shaped.model_dump() if isinstance(shaped, BaseModel) else None, "came": came.what},
                      ensure_ascii=False) + "\n"
    path = answers_kept_at()
    try:
        await asyncio.to_thread(governed, "ensure_directory", path.parent, source="her_objectives.answers")
        await asyncio.to_thread(governed, "append_text", path, line, source="her_objectives.answers")
    except (OSError, RuntimeError, ValueError) as exc:
        record_degradation("her_objectives", exc, severity="warning", action="what she answered was not kept")


async def set_out(hers: HerOwnTime, *, ledger: ProjectLedger | None = None) -> CameOf:
    """Set out to better what she has measured she falls short in, where there is anything she can tell a change of."""
    from core.agency.bettering_herself import set_out_to_better

    return await set_out_to_better(hers, ledger or get_ledger()) or CameOf(
        got=0.0, what="she has measured nothing she falls short in that she could tell a change of", declined=True)


def _what_they_came_to(project: Project) -> str:
    """What the steps came to, as was seen of each, for her reader to read."""
    lines = []
    for m in project.milestones:
        shown = "; ".join(m.artifacts[-3:])
        lines += [f"{m.description}: {came}" for came in m.came[-3:]] + ([f"{m.description}: shown by {shown}"] if shown else [])
    return " ".join(line.rstrip(" .") + "." for line in lines)


def _waits_on(project: Project, milestone: Milestone) -> list[str]:
    """What the steps it waits on came to, for it to go on from."""
    before = [m for m in project.milestones if m.id in set(milestone.after)]
    return [f"{m.description}: {m.came[-1]}" for m in before if m.came]


def _not_worth_it_now(project: Project, came: str, bears_out: BearsOut) -> str:
    """What she said would tell her it is not worth going on with, where what a pass came to bears it out; "" otherwise.
    Read against each pass as it comes, so what she went on with knowing is not read again as though it were new."""
    said = project.not_worth_it_if.strip()
    if not said or not came.strip():
        return ""
    read = bears_out(came, said)
    return f"what a step came to bears out what she said would tell her it is not worth going on with: {said}" if read is not None and read > 0.0 else ""


async def take_a_step(project_id: str, milestone_id: str, doers: Doers, *, ledger: ProjectLedger | None = None,
                      bears_out: BearsOut | None = None) -> CameOf:
    """One pass at a step of what she set out to do, by what takes it, and how it stands after, as that reads it."""
    ledger = ledger or get_ledger()
    bears_out = bears_out or _her_reader()
    project = ledger.get(project_id)
    milestone = next((m for m in project.milestones if m.id == milestone_id), None) if project is not None else None
    if project is None or milestone is None or milestone.completed_at is not None:
        return CameOf(got=0.0, what="there was no such step left to take")
    key, came = await doers.does[milestone.kind](milestone.key, milestone.description, _waits_on(project, milestone))
    stands, shown = await asyncio.to_thread(doers.stands, milestone.kind, key)
    # A pass something else stopped is not one that came to nothing.
    counted = not came.put_down
    fruitless = 0 if came.got > 0.0 or stands == DONE or not counted else milestone.fruitless + 1

    def keep() -> None:
        ledger.milestone_changed(project_id, milestone_id, key=key, tries=milestone.tries + int(counted), fruitless=fruitless,
                                 came=[*milestone.came, came.what][-KEPT_CAME:])
        if stands == DONE:
            ledger.complete_milestone(project_id, milestone_id, artifacts=[shown or came.what])
        # One set out on from what she measured is ended by what is measured (core/agency/bettering_herself.py).
        ending = "" if project.measured else _not_worth_it_now(project, f"{came.what} {shown}", bears_out)
        if ending:
            ledger.revise(project_id, reason=ending, diff={"to_think_over": ending})

    await asyncio.to_thread(keep)
    if stands == DONE:
        return CameOf(got=1.0, worth=came.worth, what=f"{came.what}; the step is done", seconds=came.seconds)
    return came


def _to_think_over(project: Project) -> str:
    """Why what she set out to do is to be thought over before it is gone on with; "" where it is not: what a step came to
    bore out what she said would end it, its steps are taken and what she said will be so is not, or a step came to nothing
    twice in a row, as a question nothing answered twice is let go (core/agency/her_inquiries.py)."""
    if project.to_think_over:
        return project.to_think_over
    stuck = next((m for m in _open(project) if m.fruitless >= LET_GO_AFTER), None)
    return f"“{_short(stuck.description)}” came to nothing {stuck.fruitless} passes in a row" if stuck is not None else ""


def _open(project: Project) -> list[Milestone]:
    return [m for m in project.milestones if m.completed_at is None and not m.set_aside]


def _ready(project: Project) -> list[Milestone]:
    """Steps not done whose waits are: done, or set aside."""
    finished = {m.id for m in project.milestones if m.completed_at is not None or m.set_aside}
    return [m for m in _open(project) if set(m.after) <= finished]


async def go_on_or_not(project_id: str, why_now: str, *, ledger: ProjectLedger | None = None) -> CameOf:
    """What becomes of what she set out to do where something says it may not be worth going on with, by what its steps
    have come to. Where what would end it is so, or what was to be so at the end is not, it is ended. Where a step came to
    nothing again, it is set aside with all that waits on it. The rest is gone on with, and it is ended where that
    leaves nothing and none of it was done."""
    ledger = ledger or get_ledger()
    project = ledger.get(project_id)
    if project is None:
        return CameOf(got=0.0, what="there was no such objective")
    stuck = [] if project.to_think_over else [m for m in _open(project) if m.fruitless >= LET_GO_AFTER]
    aside = {m.id for m in stuck}
    while more := {m.id for m in _open(project) if m.id not in aside and aside & set(m.after)}:
        aside |= more
    left = [m for m in _open(project) if m.id not in aside]
    if not aside or not left and not any(m.completed_at is not None for m in project.milestones):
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


async def see_whether_it_is_so(project_id: str, thinks: Thinks, *, ledger: ProjectLedger | None = None,
                               bears_out: BearsOut | None = None) -> CameOf:
    """Every step taken: whether what she said will be so when it is done is so, by what the steps came to, read by her
    reader of words. Where it is, it is done, and she says what came of it, or what they came to says it where her model
    cannot be asked. Where it is not, it is ended."""
    ledger = ledger or get_ledger()
    bears_out = bears_out or _her_reader()
    project = ledger.get(project_id)
    if project is None:
        return CameOf(got=0.0, what="there was no such objective")
    came, done_when = _what_they_came_to(project), _done_when(project)
    read = await asyncio.to_thread(bears_out, came, done_when) if came and done_when else None
    if read is not None and read <= 0.0:
        why = f"its steps are taken and what they came to does not bear out that {done_when}"
        await asyncio.to_thread(ledger.revise, project_id, reason=why, diff={"to_think_over": why})
        return CameOf(got=0.0, what=f"its steps are taken and what they came to does not bear out “{_short(done_when)}”")
    looked = await thinks(json.dumps({"what_you_set_out_to_do": _as_she_reads_it(project)}, ensure_ascii=False), THE_QUESTION_AT_THE_END, None)
    words = (looked[0].strip() if looked is not None else "") or came

    def finish() -> Project:
        if not project.artifacts:
            ledger.attach_artifact(project_id, came)
        return ledger.mark_completed(project_id, reflection=words)

    try:
        await asyncio.to_thread(finish)
    except ValueError as exc:
        return CameOf(got=0.0, what=f"it could not be called done: {exc}")
    came = CameOf(got=1.0, what=f"what she set out to do is done: {_short(project.thesis, 100)}; {_short(words, 200)}")
    await _keep_her_answer(THE_QUESTION_AT_THE_END, words, None, came)
    return came


async def objectives_of_hers(hers: HerOwnTime, doers: Doers, thinks: Thinks, *, ledger: ProjectLedger | None = None,
                             bears_out: BearsOut | None = None) -> list[Option]:
    """What she could do of all she set out to do: the next steps of each, seeing to one that may not be worth going on
    with, or seeing whether one is done; and where there is nothing she can do of any now, and none is being measured,
    setting out on another.

    There was one at a time until 30 November 2026. One that waits, for Bryan's word or for what it is measured by to come,
    can wait for weeks, and she could set out on nothing else. How many there are has no bound of its own: one more is set
    out on only where the rest all wait."""
    ledger = ledger or get_ledger()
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
        out += await _of_one(project, doers, thinks, ledger, bears_out)
    # One at a time is measured. Another's change would come in what this one is measured by, and it could be the same one.
    if out or any(project.measured for project in all_standing(ledger)):
        return out
    ended, going = _ended(ledger), len(all_standing(ledger))
    done = sum(p.lifecycle == Lifecycle.COMPLETED for p in ended)
    return [Option("objective:new", "objective", "set out over the coming days to better something she has measured she falls short in",
                   f"{len(ended)} set out on before, {done} of them done" + (f"; {going} more that nothing can be done of now" if going else ""),
                   known={"set_out": len(ended) / (len(ended) + 2.0), "done": done / max(1, len(ended)), "waiting": going / (going + 1.0)},
                   drives={"competence": doers.asking("competence"), "curiosity": doers.asking("curiosity")},
                   cost_s=doers.cost_s.get("objective", 240.0), does=lambda: set_out(hers, ledger=ledger))]


async def _of_one(project: Project, doers: Doers, thinks: Thinks, ledger: ProjectLedger, bears_out: BearsOut | None) -> list[Option]:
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
        return [Option(f"objective:{pid}:end", "objective", f"see whether {of_it} is so", "every step of it is taken", known=known, drives=want,
                       cost_s=doers.cost_s.get("objective", 240.0), does=lambda: see_whether_it_is_so(pid, thinks, ledger=ledger, bears_out=bears_out))]
    out: list[Option] = []
    for milestone in (m for m in _ready(project) if m.kind in doers.does):
        stands, shown = await asyncio.to_thread(doers.stands, milestone.kind, milestone.key) if milestone.key else (GOING, "")
        if stands == DONE:
            # Done since it was last taken, by what takes it.
            await asyncio.to_thread(ledger.complete_milestone, pid, milestone.id, artifacts=[shown or "done"])
            continue
        if stands == WAITS:
            continue
        place = project.milestones.index(milestone) + 1
        out.append(Option(f"objective:{pid}:{milestone.id}", "objective", f"go on with {of_it}: {_short(milestone.description)}",
                          f"step {place} of {len(project.milestones)}, for {_short(project.origin_drive, 80) or 'itself'}",
                          known={**known, "tried": milestone.tries / (milestone.tries + 2.0)},
                          drives={(drive := "curiosity" if milestone.kind == "find_out" else "competence"): want[drive]},
                          cost_s=doers.cost_s.get(milestone.kind, 240.0),
                          does=lambda m=milestone.id: take_a_step(pid, m, doers, ledger=ledger, bears_out=bears_out)))
        if len(out) >= doers.most:
            break
    return out


def key_of_an_inquiry(what: str) -> str:
    """What an inquiry a step of hers began is known by: the same step said the same way is the same inquiry."""
    return "objective:" + hashlib.sha256(" ".join(what.split()).casefold().encode()).hexdigest()[:12]
