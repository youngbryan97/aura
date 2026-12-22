"""Objectives of hers that begin from what she has measured of herself, and are done when it is measured better (F22).

Asked of her model, setting out on something had come to nothing four times by 29 November 2026. Bryan, 28 November:
"aura shouldnt be reduce to her model"; 29 November: "if something can be exact and general and reliable, we should
build that". What she could better, the steps to it, and whether it is better are worked out here. No model is asked.

- What there is to better is where her own record says she falls short (core/agency/where_she_falls_short.py). Which of
  them she sets out on is a decision of her whole mind (core/cognition/a_decision_asked_of_her_mind.py). What each costs
  her of her time speaks, and so does what came of setting out on it before. What was said is kept with the objective, so each
  faculty can be told how it came out, however many times she has been restarted by then.
- The steps are worked back from the end. It is better when it is measured so. It is measured once something has
  changed, what is changed is whatever makes it happen most, and what it is held against is measured before anything
  does. Each cause that could be is found when she sets out.
- A sort of act is measured afresh first, since what is found because its record is bad is found in part by bad luck.
  Where it is not so when it is measured again, there is nothing to better, and the objective ends with nothing changed.
- A change is a goal of hers at work in her own source, through every gate it goes through. Then she waits for as many
  outcomes as were settled beforehand, and it is looked at once. Where it happens less often beyond chance, the
  objective is done. Where it was not shown to, or the change came to nothing, its steps are changed to the next cause.
  With no cause left it is ended, and why is said. Every cause tried shares one chance of being wrong.
- Her code is changed by others as well while she waits. So what is said is that it is better since her change, which
  is what was measured, and not that her change made it so.
- One objective stands for each act, or way of failing, at a time: two set out on the same one would each be judged by
  what the other changed. One of another act may be set out on while one waits on what it is measured by. LIVE 13 to 17
  December 2026 an objective waited for 33 fresh outcomes of an act that came about three times a day, and while it
  did she could set out on nothing else.

What she sets out on becomes goals, and goals become commits that anybody can read. So a cause is named by the kind of
thing it is, as her own code names it, and nothing of what anybody asked or said is in it.
"""
from __future__ import annotations

import asyncio
import dataclasses
import logging
import time
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from statistics import median
from typing import Any

from core.agency.her_inquiries import LET_GO_AFTER
from core.agency.projects import (
    CriterionCheck,
    Lifecycle,
    Milestone,
    Project,
    ProjectChanged,
    ProjectLedger,
)
from core.agency.what_she_does_next import CameOf
from core.agency.where_she_falls_short import (
    ACT,
    EXPECTS,
    PART,
    SLOWER,
    WAY,
    WORSE,
    WRONG,
    Outcome,
    Shortfall,
    acts_that_fall_short,
    can_be_told,
    enough_to_go_by,
    goals_to_tell,
    happened,
    happens_less,
    is_so,
    least_that_is_so,
    outcomes_of,
    ways_that_fall_short,
    when_it_began,
)
from core.runtime.errors import record_degradation

logger = logging.getLogger("Aura.BetteringHerself")

__all__ = ["AFRESH", "BETTER", "CHANGE", "Cause", "MEASURED", "NOT_BETTER", "NOT_YET", "WHICH", "causes_of", "how_it_stands",
           "set_out_to_better", "settled", "what_she_could_better"]

#: The kind of decision which of her shortfalls to better is, as her whole mind is asked it.
WHICH = "which of what she falls short in she sets out to better"
#: The sorts of step: measuring it afresh before anything changes, a change to her own source, and waiting until it can
#: be told whether what was to change has.
AFRESH, CHANGE, MEASURED = "measured afresh", "change", "measured"
#: How a shortfall stands since something was changed. ``NOT_BETTER`` is that it was not shown to be.
BETTER, NOT_BETTER, NOT_YET = "better", "not better", "not yet"
#: What an act of each sort is, as a goal of hers names it.
ACTS: dict[str, str] = {
    "carry_on": "going on with what somebody asked for", "find_out": "finding something out", "look_up": "looking into a goal",
    "goal": "working on a goal in my own source", "make": "making something of my own", "tell": "telling somebody what I found",
}
_READ_FAILS = (AttributeError, ImportError, KeyError, OSError, RuntimeError, TypeError, ValueError)


@dataclass(frozen=True)
class Cause:
    """Something that could make a shortfall happen: the goal it becomes, and how much of the shortfall it accounts for."""

    goal: str
    happened: int


# ── what there is to better ─────────────────────────────────────────────────


def _her_outcomes(hers: Any) -> list[Outcome]:
    """What every act of hers that is kept came to. One chosen before what it was for was kept with it is told by the
    request it went on with, where that is still kept."""
    outcomes = outcomes_of(hers.chooser.outcomes())
    if all(outcome.about for outcome in outcomes if outcome.kind == "carry_on"):
        return outcomes
    from core.agency.what_she_could_do import kind_of_request
    from core.understanding.requests_of_her import get_requests_of_her

    try:
        asked_of_her = get_requests_of_her()
        went_on_with = {choice.at: asked_of_her.get(str(choice.id).partition(":")[2])
                        for choice in hers.chooser.choices(last=1_000_000) if choice.kind == "carry_on"}
    except _READ_FAILS as exc:
        record_degradation("bettering_herself", exc, severity="info", action="what kinds of request got nowhere was not read")
        return outcomes
    return [outcome if outcome.kind != "carry_on" or outcome.about
            else dataclasses.replace(outcome, about=kind_of_request(went_on_with.get(outcome.at))) for outcome in outcomes]


def _goal_records() -> list[Any]:
    from core.agency import her_goal_at_work as goals

    return list(goals.all_records())


def what_she_could_better(hers: Any) -> list[Shortfall]:
    """Each shortfall her record shows, with the most frequent first."""
    outcomes: list[Outcome] = []
    found: list[Shortfall] = []

    def acts() -> list[Shortfall]:
        outcomes.extend(_her_outcomes(hers))
        return acts_that_fall_short(outcomes)

    def ways() -> list[Shortfall]:
        took = [outcome.seconds for outcome in outcomes if outcome.kind == "goal" and outcome.seconds > 0.0]
        return ways_that_fall_short(_goal_records(), a_pass_s=float(median(took)) if took else 0.0)

    for read in (acts, ways):
        try:
            found += read()
        except _READ_FAILS as exc:
            record_degradation("bettering_herself", exc, severity="info", action="one sort of shortfall was not read this time")
    return sorted(found, key=lambda shortfall: (-shortfall.lost_s, -shortfall.a_day))


def _said(measure: str, act: str, *, about: str = "", mark: float = 0.0) -> str:
    """What happens too often, by how it is measured, said of the act it is of."""
    if measure == SLOWER:
        return f"{act} take longer than {mark:.0f} seconds, which half of all of them did not"
    if measure == EXPECTS:
        return f"what I expect to come of {act} further from what comes of it than the average of what had"
    return f"{act} get nowhere" + (f" where it is for something of the kind {about!r}" if about else "")


def causes_of(shortfall: Shortfall, outcomes: Iterable[Outcome]) -> list[Cause]:
    """What could make a shortfall happen, the likeliest first.

    - The change in how it is done since which it happens more, where it does beyond chance (``when_it_began``).
    - Each kind of thing it happens for more often than it does for the rest, by how many more: what happens most for a
      kind that is asked for most says nothing of the kind.
    - The act itself, looked at whole. Where none of the rest was it, what makes it happen is still to be found.

    Every cause tried takes its share of the one chance of being wrong, so none is there that nothing says it could be.
    """
    if shortfall.measure == WAY:
        from core.agency.what_keeps_failing_her import AWayShefails, the_goal_of

        way = AWayShefails(shortfall.of, (), (), 0.0)
        return [Cause(the_goal_of(way), round(shortfall.stands * shortfall.said_by))]
    act, mark = ACTS.get(shortfall.of, shortfall.of), shortfall.mark
    of_it = [outcome for outcome in outcomes if outcome.kind == shortfall.of]
    held = [(outcome, one) for outcome in of_it
            if (one := happened(shortfall.measure, outcome, mark=mark, about=shortfall.about)) is not None]
    failed, says = sum(one for _outcome, one in held), _said(shortfall.measure, act, about=shortfall.about, mark=mark)
    out: list[Cause] = []

    began = when_it_began(shortfall.measure, of_it, mark=mark, about=shortfall.about)
    if began is not None:
        (then, of_then), (now, of_now) = began.before, began.since
        out.append(Cause(f"Find which change to how {act} is done makes {says}, and mend it. It began with a change that came to be used "
                         f"between {_when(began.last_before)} and {_when(began.first_after)}: it happened {then} times of {of_then} "
                         f"before, and {now} of {of_now} since.", now))
    if shortfall.measure != PART:
        kinds = Counter(outcome.about for outcome, one in held if one and outcome.about)
        more: list[tuple[float, str, int, int]] = []
        for kind, count in kinds.items():
            these, rest = (sum(outcome.about == kind for outcome, _one in held), sum(outcome.about != kind for outcome, _one in held))
            over = count - these * (failed - count) / rest if rest else 0.0
            if over > 0.0:
                more.append((over, kind, count, these))
        for _over, kind, count, these in sorted(more, reverse=True):
            out.append(Cause(f"Find what in my own code makes {_said(shortfall.measure, act, mark=mark)} where it is for something of the kind "
                             f"{kind!r}, and mend it: it happened {count} times of {these}, and {failed - count} of {len(held) - these} "
                             "for the rest.", count))
    out.append(Cause(f"Find what in my own code makes {says}, and mend it: it happened {failed} times of {len(held)}.", failed))
    return out


def _when(at: float) -> str:
    """A day and a time, as they are on the clock here."""
    return time.strftime("%Y-%m-%d %H:%M", time.localtime(at))


# ── which of them ───────────────────────────────────────────────────────────


def _ended_on(ledger: ProjectLedger) -> dict[str, tuple[int, int]]:
    """Of the objectives she ended on each shortfall: how many came out better, of how many."""
    out: dict[str, tuple[int, int]] = {}
    for project in ledger.all():
        if project.lifecycle == Lifecycle.COMPLETED and not project.completion_checks:
            continue
        key = str((project.measured or {}).get("key") or "")
        judged = project.lifecycle == Lifecycle.COMPLETED or any(m.kind == CHANGE and (m.completed_at or m.set_aside) for m in project.milestones)
        if key and "least" in project.measured and judged and project.lifecycle in (Lifecycle.COMPLETED, Lifecycle.ABANDONED):
            better, of = out.get(key, (0, 0))
            out[key] = better + int(project.lifecycle == Lifecycle.COMPLETED), of + 1
    return out


async def _which(found: Sequence[Shortfall], ledger: ProjectLedger) -> tuple[Shortfall | None, Any]:
    from core.cognition.a_decision_asked_of_her_mind import Asked, ask_her_mind

    heard = await ask_her_mind(Asked(kind=WHICH, options=tuple(one.key for one in found), asks_her_sources=False, situation={
        "costs_a_day_s": {one.key: one.lost_s for one in found}, "ended_on": _ended_on(ledger)}))
    # Left open, it is the one that costs her most of those that are open to her. Where every one is ruled out, none is:
    # a choice nobody could make and a choice nobody may make are not the same.
    return next((one for one in found if one.key == heard.chosen),
                next((one for one in found if one.key in heard.standing), None)), heard


def being_bettered(ledger: ProjectLedger) -> set[str]:
    """The acts, and ways of failing, that an objective she has set out on and not ended is measured by."""
    standing = (Lifecycle.APPROVED, Lifecycle.ACTIVE, Lifecycle.BLOCKED)
    return {str(project.measured["of"]) for project in ledger.all()
            if project.lifecycle in standing and (project.measured or {}).get("of")}


def _heard_as_kept(heard: Any) -> dict[str, Any]:
    return {"id": heard.asked.id, "key": heard.asked.key, "options": list(heard.asked.options),
            "answers": [{"faculty": one.faculty, "favours": dict(one.favours), "rules_out": sorted(one.rules_out),
                         # What its record is kept by is of when it spoke: the model it was is not always the one she has
                         # by the time what came of it is known.
                         "record": one.record, "rests_on": sorted(one.rests_on),
                         "reads_words": one.reads_words} for one in heard.answers]}


def _told_what_came_of_it(project: Project, better: bool) -> None:
    """Each faculty that spoke for setting out on it is told how it came out."""
    from core.cognition.a_decision_asked_of_her_mind import Answer, Asked, Heard, came_of_it

    kept, key = dict(project.measured.get("heard") or {}), str(project.measured.get("key") or "")
    if not kept or not key:
        return
    # The same decision as was made then, by its id, so that told again it is not counted again.
    asked = Asked(kind=WHICH, options=tuple(kept.get("options") or (key,)), key=str(kept.get("key") or ""), asks_her_sources=False,
                  **({"id": str(kept["id"])} if kept.get("id") else {}))
    answers = [Answer(str(one["faculty"]), dict(one.get("favours") or {}), frozenset(one.get("rules_out") or ()),
                      rests_on=frozenset(one.get("rests_on") or ()), record=str(one.get("record") or ""),
                      reads_words=one.get("reads_words") is True) for one in kept.get("answers") or []]
    try:
        came_of_it(Heard(asked, answers, key, "as it was kept"), key, better)
    except _READ_FAILS as exc:
        record_degradation("bettering_herself", exc, severity="info", action="what came of it was not told to what chose it")


# ── setting out ─────────────────────────────────────────────────────────────


def _steps_for(cause: Cause, better_said: str, first: int, *, after: Sequence[str] = ()) -> list[Milestone]:
    """The steps for one cause, worked back from its being measured better: that waits on the change, and the change on
    whatever it is to be held against."""
    change, measured = f"MS-{first}", f"MS-{first + 1}"
    return [Milestone(id=change, description=cause.goal, kind=CHANGE, after=list(after)),
            Milestone(id=measured, description=f"See by what comes next whether {better_said}.", kind=MEASURED, after=[change])]


def _better_said(shortfall: Shortfall) -> str:
    act = ACTS.get(shortfall.of, shortfall.of)
    if shortfall.measure == WAY:
        return "it has stopped stopping my goals"
    if shortfall.measure == SLOWER:
        return f"{act} takes longer than {shortfall.mark:.0f} seconds less often than it did"
    if shortfall.measure == EXPECTS:
        return f"what I expect of {act} is further off than its average less often than it was"
    return f"{act} gets nowhere less often than it did" + (f" for things of the kind {shortfall.about!r}" if shortfall.about else "")


def _wanted(shortfall: Shortfall) -> str:
    act = ACTS.get(shortfall.of, shortfall.of)
    return {WAY: f"I want to stop {shortfall.of!r} from stopping my goals", SLOWER: f"I want {act} to take no longer than it did",
            EXPECTS: f"I want to know better what will come of {act}", WORSE: f"I want {act} to get somewhere as often as it did",
            PART: f"I want {act} to get somewhere for things of the kind {shortfall.about!r} as it does for the rest",
            ACT: f"I want {act} to get somewhere more often"}[shortfall.measure]


async def set_out_to_better(hers: Any, ledger: ProjectLedger) -> CameOf | None:
    """Set out to better one of her shortfalls; None where her record shows none she could tell had changed."""
    found = await asyncio.to_thread(what_she_could_better, hers)
    if not found:
        return None
    bettering = await asyncio.to_thread(being_bettered, ledger)
    found = [one for one in found if one.of not in bettering]
    if not found:
        return CameOf(got=0.0, declined=True, what="an objective of hers already stands for each act she falls short in")
    chosen, heard = await _which(found, ledger)
    if chosen is None:
        return CameOf(got=0.0, declined=True, what="each of what she falls short in was ruled out, so she set out on none of them")
    causes = await asyncio.to_thread(lambda: causes_of(chosen, _her_outcomes(hers)))
    better = _better_said(chosen)
    failed = round(chosen.stands * chosen.said_by)
    # However many causes are tried, being wrong is one chance between them.
    wrong = Fraction(str(WRONG)) / len(causes)
    measured = {**dataclasses.asdict(chosen), "beside": list(chosen.beside), "failed": failed, "better": better,
                "causes": [cause.goal for cause in causes], "at_cause": 0, "heard": _heard_as_kept(heard), "wrong": str(wrong),
                "fresh": 0, "tries": 0, "least": 0}
    if chosen.measure == WAY:
        measured["tries"] = await asyncio.to_thread(lambda: goals_to_tell(failed, chosen.said_by, wrong=wrong))
        steps = _steps_for(causes[0], better, 0)
    else:
        measured["fresh"] = measured["tries"] = await asyncio.to_thread(
            lambda: enough_to_go_by(failed, chosen.said_by, wrong=wrong, beside=chosen.beside))
        measured["least"] = least_that_is_so(measured["fresh"], chosen.beside)
        if not measured["fresh"]:
            logger.info("%s falls short, and more than she does would be needed to tell whether it changed.", chosen.key)
            return None
        steps = [Milestone(id="MS-0", kind=AFRESH, description=f"Measure it afresh, by the next {measured['fresh']}, before anything is changed."),
                 *_steps_for(causes[0], better, 1, after=["MS-0"])]
    what = _wanted(chosen)

    def keep() -> Project:
        project = ledger.propose(
            origin_drive="competence", thesis=what, milestones=steps,
            acceptance_criteria=[f"it is measured, beyond chance, that {better}"],
            why=f"it happened {failed} times of {chosen.said_by}, {chosen.a_day:.2g} times a day"
                + (f", and cost {chosen.lost_s / 60.0:.2g} minutes a day" if chosen.lost_s > 0.0 else ""),
            not_worth_it_if="measured afresh it is not so, or each cause found has been tried and it was not shown to be better",
            measured=measured)
        return ledger.transition(project.project_id, Lifecycle.ACTIVE, reason="she set out on it from what she measured")

    project = await asyncio.to_thread(keep)
    logger.info("She set out to better %s, which happened %d times of %d, from %d possible causes.", chosen.key, failed, chosen.said_by, len(causes))
    return CameOf(got=1.0, what=f"she set out, from what she measured, so that {better}: {len(causes)} possible causes, the likeliest first ({project.project_id})")


# ── whether it is better ────────────────────────────────────────────────────


def _came_since(measured: dict[str, Any], since: float, hers: Any) -> list[bool]:
    """Whether what an objective is measured by happened, in each act since a time that says anything of it, oldest first."""
    read = ((happened(str(measured["measure"]), outcome, mark=float(measured.get("mark") or 0.0), about=str(measured.get("about") or "")))
            for outcome in _her_outcomes(hers) if outcome.kind == measured["of"] and outcome.at > since)
    return [one for one in read if one is not None]


@dataclass(frozen=True)
class _Measurement:
    stands: str
    description: str
    failures: int
    observations: int


def _measure_since(measured: dict[str, Any], since: float, hers: Any) -> _Measurement:
    of, failed, total = str(measured["of"]), int(measured["failed"]), int(measured["said_by"])
    tries, wrong = int(measured["tries"]), Fraction(str(measured["wrong"]))
    if measured["measure"] == WAY:
        from core.agency.her_goal_at_work import DONE, MERGED, STALLED
        from core.agency.what_keeps_failing_her import ways_she_fails

        begun = sorted((r for r in _goal_records() if float(getattr(r, "started_at", 0.0) or 0.0) > since), key=lambda r: r.started_at)[:tries]
        finished = sum(record.status in (DONE, MERGED, STALLED) for record in begun)
        again = sum(len(way.goals) for way in ways_she_fails(begun, same_way=1) if way.how == of)
        said = f"it stopped {failed} of {total} goals, and {again} of the {len(begun)} begun since, of {tries} to tell by"
        # A recorded recurrence refutes the criterion immediately. Absence requires resolved work throughout the cohort.
        stands = NOT_BETTER if again else BETTER if tries and finished == tries else NOT_YET
        return _Measurement(stands, said, again, finished)
    came = _came_since(measured, since, hers)[:tries]
    again = sum(came)
    said = f"it happened {failed} times of {total} before anything changed, and {again} of the {len(came)} since, of {tries} to tell by"
    if not tries or len(came) < tries:
        return _Measurement(NOT_YET, said, again, len(came))
    least = int(measured.get("least") or 0)
    stands = BETTER if happens_less(failed, total, again, len(came), wrong=wrong, least=least) else NOT_BETTER
    return _Measurement(stands, said, again, len(came))


def how_it_stands(measured: dict[str, Any], since: float, hers: Any) -> tuple[str, str]:
    """Report the outcome of the first prospectively selected cohort after the change."""
    result = _measure_since(measured, since, hers)
    return result.stands, result.description


def _ended(project: Project, ledger: ProjectLedger, why: str, *, told: bool = False) -> None:
    """End an objective that came to nothing; with ``told``, what chose it is told that it was not bettered."""
    ledger.abandon(project.project_id, reason=why)
    if told:
        _told_what_came_of_it(project, False)
    logger.info("She ended what she set out to better (%s).", project.measured.get("key"))


def _measured_afresh(project: Project, step: Milestone, hers: Any, ledger: ProjectLedger) -> str:
    """Once as many fresh outcomes have come as were settled, they are what a change is held against, and where they do
    not show it, there is nothing to better. They were not picked for being bad, as those it was found by were. They are
    held against only where they are bad enough, and what a change is judged by allows for that (``happens_less``)."""
    measured, fresh = dict(project.measured), int(project.measured["fresh"])
    came = _came_since(measured, project.started_at, hers)[:fresh]
    if len(came) < fresh:
        return ""
    again, beside = sum(came), tuple(measured.get("beside") or (0, 0))
    said = (f"measured afresh, it happened {again} times of {fresh}, where it had {measured['failed']} of {measured['said_by']}"
            + (f", and {beside[0]} of {beside[1]} in what it was worse than" if beside[1] else ""))
    if not is_so(again, fresh, beside):
        ledger.complete_milestone(project.project_id, step.id, artifacts=[said])
        # It was not a shortfall, so nothing was bettered and nothing failed to be.
        _ended(project, ledger, f"it is not so when it is measured again: {said}")
        return "it was not so"
    tries = int(measured["tries"])
    if not can_be_told(again, fresh, tries, wrong=Fraction(str(measured["wrong"])), least=int(measured.get("least") or 0)):
        _ended(project, ledger, f"more than she does would be needed to tell whether it changed: {said}")
        return "it could not be told"
    ledger.revise(project.project_id, reason=said, diff={"measured": {
        **measured, "found_by": [measured["failed"], measured["said_by"]], "failed": again, "said_by": fresh}})
    ledger.complete_milestone(project.project_id, step.id, artifacts=[said])
    logger.info("What she set out to better (%s) is measured afresh, and a change to it is judged by the %d after it.", measured.get("key"), tries)
    return "it was measured afresh"


def _next_cause(project: Project, ledger: ProjectLedger, why: str) -> None:
    """The steps from here changed to the next cause, or the objective ended where there is none left."""
    at, causes = int(project.measured.get("at_cause") or 0) + 1, list(project.measured.get("causes") or [])
    kept = [m if m.completed_at is not None or m.set_aside else dataclasses.replace(m, set_aside=why) for m in project.milestones]
    if at >= len(causes):
        ledger.revise(project.project_id, reason=why, diff={"milestones": kept})
        _ended(project, ledger, f"{why}; each of the {len(causes)} causes found has been tried", told=True)
        return
    steps = _steps_for(Cause(causes[at], 0), str(project.measured["better"]), len(project.milestones))
    ledger.revise(project.project_id, reason=why, diff={"milestones": [*kept, *steps], "measured": {**project.measured, "at_cause": at}})
    logger.info("What she set out to better (%s) goes on to cause %d of %d: %s", project.measured.get("key"), at + 1, len(causes), why)


def settled(project: Project, hers: Any, ledger: ProjectLedger) -> str:
    """Where an objective she set out on from what she measured stands by now, and whatever that calls for done: it is
    finished, its steps are changed to the next cause, or it is ended. What was done, "" where nothing is to be. Not on
    the event loop."""
    if "least" not in project.measured:
        # It was set out on before 30 November 2026, by a test that called better too often what had not changed. What it
        # would come to says nothing either way, so it is ended, and nothing that chose it is told it came out badly.
        _ended(project, ledger, "it was set out on by a test that could not tell whether it changed")
        return "it could not be told"
    afresh = next((m for m in project.milestones if m.kind == AFRESH), None)
    if afresh is not None and afresh.completed_at is None:
        return _measured_afresh(project, afresh, hers, ledger)
    change = next((m for m in reversed(project.milestones) if m.kind == CHANGE and not m.set_aside), None)
    measured = next((m for m in reversed(project.milestones) if m.kind == MEASURED and not m.set_aside), None)
    if change is None or measured is None or measured.completed_at is not None:
        return ""
    if change.completed_at is None:
        if change.fruitless < LET_GO_AFTER:
            return ""
        _next_cause(project, ledger, f"the change came to nothing {change.fruitless} passes in a row")
        return "its steps were changed"
    if not any(one.startswith("commit ") for one in change.artifacts):
        _next_cause(project, ledger, "looking for what makes it happen ended with nothing changed")
        return "its steps were changed"
    criteria = (f"it is measured, beyond chance, that {project.measured['better']}",)
    if tuple(project.acceptance_criteria) != criteria:
        ledger.wait_for_acceptance(project.project_id, scope=project.acceptance_scope())
        return ""
    scope = project.acceptance_scope()
    result = _measure_since(project.measured, float(change.completed_at), hers)
    stands, said = result.stands, result.description
    if stands == NOT_YET:
        return ""
    if stands == NOT_BETTER:
        _next_cause(project, ledger, f"it was not shown to be better once this was changed: {said}")
        return "its steps were changed"
    since = "; ".join(one for one in change.artifacts if one.startswith("commit "))
    check = CriterionCheck(criteria[0], "agency.bettering_herself", (
        ("measure", str(project.measured["key"])), ("since", float(change.completed_at)),
        ("baseline_failures", int(project.measured["failed"])), ("baseline_count", int(project.measured["said_by"])),
        ("observed_failures", result.failures), ("observed_count", result.observations),
        ("risk_budget", str(project.measured["wrong"])), ("change", since),
    ))
    try:
        ledger.mark_completed(project.project_id, scope=scope, checks=(check,), last_step=(measured.id, said),
                              reflection=f"Since {since}, it is measured that {project.measured['better']}: {said}. "
                                         "Her code was open to other changes meanwhile, so it is better since hers, and "
                                         "whether hers is why was not tested.")
    except ProjectChanged:
        return ""
    _told_what_came_of_it(project, True)
    logger.info("What she set out to better is measured better (%s): %s", project.measured.get("key"), said)
    return "it is done"


# ── how her whole mind weighs which ─────────────────────────────────────────


def _register() -> None:
    from core.cognition.a_decision_asked_of_her_mind import Answer, answers

    @answers("what it costs her", kinds=(WHICH,))
    def what_it_costs(asked: Any) -> Answer | None:
        """For each whose cost is known, by how much of her time it takes a day, beside the one that takes most. Of one
        whose cost is not known it has no view."""
        costs = {option: float(asked.situation.get("costs_a_day_s", {}).get(option) or 0.0) for option in asked.options}
        most = max(costs.values(), default=0.0)
        if most <= 0.0 or len(costs) < 2:
            return None
        return Answer("what it costs her", {option: one / most for option, one in costs.items() if one > 0.0}, because="her time, a day")

    @answers("what came of setting out on it", kinds=(WHICH,))
    def before(asked: Any) -> Answer | None:
        """For those she set out on before and bettered, and against those she did not, by how many times."""
        ended = {option: pair for option, pair in dict(asked.situation.get("ended_on") or {}).items() if option in asked.options and pair[1]}
        if not ended:
            return None
        return Answer("what came of setting out on it", {option: (2.0 * better - of) / (of + 1.0) for option, (better, of) in ended.items()},
                      because="what came of it before")


_register()
