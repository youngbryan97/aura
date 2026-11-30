"""Objectives of hers that begin from what she has measured of herself, and are done when it is measured better (F22).

Asked of her model, setting out on something had come to nothing four times by 29 November 2026. Bryan, 28 November:
"aura shouldnt be reduce to her model"; 29 November: "if something can be exact and general and reliable, we should
build that". What she could better, the steps to it, and whether it is better are worked out here. No model is asked.

- What there is to better is where her own record says she falls short (core/agency/where_she_falls_short.py). Which of
  them she sets out on is a decision of her whole mind (core/cognition/a_decision_asked_of_her_mind.py). How often each
  happens speaks, and so does what came of setting out on it before. What was said is kept with the objective, so each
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

What she sets out on becomes goals, and goals become commits that anybody can read. So a cause is named by the kind of
thing it is, as her own code names it, and nothing of what anybody asked or said is in it.
"""
from __future__ import annotations

import asyncio
import dataclasses
import logging
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from core.agency.her_inquiries import LET_GO_AFTER
from core.agency.projects import Lifecycle, Milestone, Project, ProjectLedger
from core.agency.what_she_does_next import CameOf
from core.agency.where_she_falls_short import (
    WRONG,
    Outcome,
    Shortfall,
    acts_that_fall_short,
    enough_to_go_by,
    goals_to_tell,
    happens_less,
    outcomes_of,
    tries_to_tell,
    ways_that_fall_short,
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


def _all_choices(hers: Any) -> list[Any]:
    return list(hers.chooser.choices(last=1_000_000))


def _goal_records() -> list[Any]:
    from core.agency import her_goal_at_work as goals

    return list(goals.all_records())


def what_she_could_better(hers: Any) -> list[Shortfall]:
    """Each shortfall her record shows, with the most frequent first."""
    found: list[Shortfall] = []
    for read in (lambda: acts_that_fall_short(outcomes_of(_all_choices(hers))), lambda: ways_that_fall_short(_goal_records())):
        try:
            found += read()
        except _READ_FAILS as exc:
            record_degradation("bettering_herself", exc, severity="info", action="one sort of shortfall was not read this time")
    return sorted(found, key=lambda shortfall: -shortfall.lost_a_day)


def _kind_of_request(choice_id: str, asked_of_her: Any) -> str:
    """What kind of thing a request gone on with was for, as her own code names the kinds; "" where it is not known."""
    from core.understanding.effects import BY_NAME

    request = asked_of_her.get(choice_id.partition(":")[2])
    kind = str(getattr(request, "effect", "") or "")
    return kind if kind in BY_NAME else ""


def causes_of(shortfall: Shortfall, choices: Iterable[Any]) -> list[Cause]:
    """What could make a shortfall happen, with what accounts for most of it first. The last is always the act itself,
    looked at whole: where none of the rest was it, what makes it happen is still to be found."""
    if shortfall.measure == "way":
        from core.agency.what_keeps_failing_her import AWayShefails, the_goal_of

        way = AWayShefails(shortfall.of, (), (), 0.0)
        return [Cause(the_goal_of(way), round(shortfall.stands * shortfall.said_by))]
    act = ACTS.get(shortfall.of, shortfall.of)
    nowhere = {outcome.at for outcome in outcomes_of(choices) if outcome.kind == shortfall.of and outcome.nowhere}
    failed = [choice for choice in choices if choice.kind == shortfall.of and float(choice.at) in nowhere]
    out: list[Cause] = []
    if shortfall.of == "carry_on":
        from core.understanding.requests_of_her import get_requests_of_her

        try:
            asked_of_her = get_requests_of_her()
            kinds = Counter(kind for choice in failed if (kind := _kind_of_request(str(choice.id), asked_of_her)))
        except _READ_FAILS as exc:
            record_degradation("bettering_herself", exc, severity="info", action="what kinds of request got nowhere was not read")
            kinds = Counter()
        out += [Cause(f"Find what in my own code makes {act} get nowhere where the request is of the kind {kind!r}, and mend it: "
                      f"{count} of {len(failed)} that got nowhere were.", count) for kind, count in kinds.most_common()]
    out.append(Cause(f"Find what in my own code makes {act} get nowhere, and mend it: {len(failed)} of {shortfall.said_by} did.", len(failed)))
    return out


# ── which of them ───────────────────────────────────────────────────────────


def _ended_on(ledger: ProjectLedger) -> dict[str, tuple[int, int]]:
    """Of the objectives she ended on each shortfall: how many came out better, of how many."""
    out: dict[str, tuple[int, int]] = {}
    for project in ledger.all():
        key = str((project.measured or {}).get("key") or "")
        judged = project.lifecycle == Lifecycle.COMPLETED or any(m.kind == CHANGE and (m.completed_at or m.set_aside) for m in project.milestones)
        if key and "wrong" in project.measured and judged and project.lifecycle in (Lifecycle.COMPLETED, Lifecycle.ABANDONED):
            better, of = out.get(key, (0, 0))
            out[key] = better + int(project.lifecycle == Lifecycle.COMPLETED), of + 1
    return out


async def _which(found: Sequence[Shortfall], ledger: ProjectLedger) -> tuple[Shortfall | None, Any]:
    from core.cognition.a_decision_asked_of_her_mind import Asked, ask_her_mind

    heard = await ask_her_mind(Asked(kind=WHICH, options=tuple(one.key for one in found), asks_her_sources=False, situation={
        "times_a_day": {one.key: one.lost_a_day for one in found}, "ended_on": _ended_on(ledger)}))
    # Left open, it is the one that happens most of those that are open to her. Where every one is ruled out, none is:
    # a choice nobody could make and a choice nobody may make are not the same.
    return next((one for one in found if one.key == heard.chosen),
                next((one for one in found if one.key in heard.standing), None)), heard


def _heard_as_kept(heard: Any) -> dict[str, Any]:
    return {"id": heard.asked.id, "key": heard.asked.key, "options": list(heard.asked.options),
            "answers": [{"faculty": one.faculty, "favours": dict(one.favours), "rules_out": sorted(one.rules_out)} for one in heard.answers]}


def _told_what_came_of_it(project: Project, better: bool) -> None:
    """Each faculty that spoke for setting out on it is told how it came out."""
    from core.cognition.a_decision_asked_of_her_mind import Answer, Asked, Heard, came_of_it

    kept, key = dict(project.measured.get("heard") or {}), str(project.measured.get("key") or "")
    if not kept or not key:
        return
    # The same decision as was made then, by its id, so that told again it is not counted again.
    asked = Asked(kind=WHICH, options=tuple(kept.get("options") or (key,)), key=str(kept.get("key") or ""), asks_her_sources=False,
                  **({"id": str(kept["id"])} if kept.get("id") else {}))
    answers = [Answer(str(one["faculty"]), dict(one.get("favours") or {}), frozenset(one.get("rules_out") or ())) for one in kept.get("answers") or []]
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
    if shortfall.measure == "way":
        return "it has stopped stopping my goals"
    return f"{ACTS.get(shortfall.of, shortfall.of)} gets nowhere less often than it did"


async def set_out_to_better(hers: Any, ledger: ProjectLedger) -> CameOf | None:
    """Set out to better one of her shortfalls; None where her record shows none she could tell had changed."""
    found = await asyncio.to_thread(what_she_could_better, hers)
    if not found:
        return None
    chosen, heard = await _which(found, ledger)
    if chosen is None:
        return CameOf(got=0.0, declined=True, what="each of what she falls short in was ruled out, so she set out on none of them")
    causes = await asyncio.to_thread(lambda: causes_of(chosen, _all_choices(hers)))
    better = _better_said(chosen)
    failed = round(chosen.stands * chosen.said_by)
    # However many causes are tried, being wrong is one chance between them.
    wrong = Fraction(str(WRONG)) / len(causes)
    measured = {**dataclasses.asdict(chosen), "failed": failed, "better": better, "causes": [cause.goal for cause in causes],
                "at_cause": 0, "heard": _heard_as_kept(heard), "wrong": str(wrong), "fresh": 0, "tries": 0}
    if chosen.measure == "way":
        measured["tries"] = await asyncio.to_thread(lambda: goals_to_tell(failed, chosen.said_by, wrong=wrong))
        steps = _steps_for(causes[0], better, 0)
    else:
        measured["fresh"] = await asyncio.to_thread(lambda: enough_to_go_by(failed, chosen.said_by, wrong=wrong))
        if not measured["fresh"]:
            logger.info("%s falls short, and more than she does would be needed to tell whether it changed.", chosen.key)
            return None
        steps = [Milestone(id="MS-0", kind=AFRESH, description=f"Measure it afresh, by the next {measured['fresh']}, before anything is changed."),
                 *_steps_for(causes[0], better, 1, after=["MS-0"])]
    what = (f"I want to stop {chosen.of!r} from stopping my goals" if chosen.measure == "way"
            else f"I want {ACTS.get(chosen.of, chosen.of)} to get somewhere more often")

    def keep() -> Project:
        project = ledger.propose(
            origin_drive="competence", thesis=what, milestones=steps,
            acceptance_criteria=[f"it is measured, beyond chance, that {better}"],
            why=f"it happened {failed} times of {chosen.said_by}, {chosen.lost_a_day:.2g} times a day",
            not_worth_it_if="measured afresh it is not so, or each cause found has been tried and it was not shown to be better",
            measured=measured)
        return ledger.transition(project.project_id, Lifecycle.ACTIVE, reason="she set out on it from what she measured")

    project = await asyncio.to_thread(keep)
    logger.info("She set out to better %s, which happened %d times of %d, from %d possible causes.", chosen.key, failed, chosen.said_by, len(causes))
    return CameOf(got=1.0, what=f"she set out, from what she measured, so that {better}: {len(causes)} possible causes, the likeliest first ({project.project_id})")


# ── whether it is better ────────────────────────────────────────────────────


def _came_since(of: str, since: float, until: float, hers: Any) -> list[Outcome]:
    """What acts of a sort came to after one time and up to another, oldest first."""
    return [outcome for outcome in outcomes_of(_all_choices(hers)) if outcome.kind == of and since < outcome.at <= until]


def how_it_stands(measured: dict[str, Any], since: float, hers: Any) -> tuple[str, str]:
    """How a shortfall stands by what has come since ``since``: BETTER, NOT_BETTER or NOT_YET, and by what.

    It is NOT_YET until as many have come as were settled beforehand. Those and no others are what it is judged by, so it
    comes to the same whenever it is looked at, and however often."""
    of, failed, total = str(measured["of"]), int(measured["failed"]), int(measured["said_by"])
    tries, wrong = int(measured["tries"]), Fraction(str(measured["wrong"]))
    if measured["measure"] == "way":
        from core.agency.what_keeps_failing_her import ways_she_fails

        begun = sorted((r for r in _goal_records() if float(getattr(r, "started_at", 0.0) or 0.0) > since), key=lambda r: r.started_at)[:tries]
        again = sum(len(way.goals) for way in ways_she_fails(begun, same_way=1) if way.how == of)
        said = f"it stopped {failed} of {total} goals, and {again} of the {len(begun)} begun since, of {tries} to tell by"
        # One is enough to say that it has not stopped, and as many as it takes have to go by without it to say it has.
        return (NOT_BETTER if again else BETTER if tries and len(begun) >= tries else NOT_YET), said
    came = _came_since(of, since, float("inf"), hers)[:tries]
    nowhere = sum(outcome.nowhere for outcome in came)
    said = f"{failed} of {total} got nowhere before anything changed, and {nowhere} of the {len(came)} since, of {tries} to tell by"
    if not tries or len(came) < tries:
        return NOT_YET, said
    return (BETTER if happens_less(failed, total, nowhere, len(came), wrong=wrong) else NOT_BETTER), said


def _ended(project: Project, ledger: ProjectLedger, why: str, *, told: bool = False) -> None:
    """End an objective that came to nothing; with ``told``, what chose it is told that it was not bettered."""
    ledger.abandon(project.project_id, reason=why)
    if told:
        _told_what_came_of_it(project, False)
    logger.info("She ended what she set out to better (%s).", project.measured.get("key"))


def _measured_afresh(project: Project, step: Milestone, hers: Any, ledger: ProjectLedger) -> str:
    """Once as many fresh outcomes have come as were settled, they are what a change is held against. They were not
    picked for being bad, as those it was found by were; and where they do not show it, there is nothing to better."""
    measured, fresh = dict(project.measured), int(project.measured["fresh"])
    came = _came_since(str(measured["of"]), project.started_at, float("inf"), hers)[:fresh]
    if len(came) < fresh:
        return ""
    nowhere = sum(outcome.nowhere for outcome in came)
    said = f"measured afresh, {nowhere} of {fresh} got nowhere, where {measured['failed']} of {measured['said_by']} had"
    if 2 * nowhere <= fresh:
        ledger.complete_milestone(project.project_id, step.id, artifacts=[said])
        # It was not a shortfall, so nothing was bettered and nothing failed to be.
        _ended(project, ledger, f"it is not so when it is measured again: {said}")
        return "it was not so"
    tries = tries_to_tell(nowhere, fresh, wrong=Fraction(str(measured["wrong"])))
    if tries:
        # By those that came afresh alone it can be too few, where they happened to be worse than it is. With at least as
        # many after as before, what was halved is found as often as was settled, whatever they happened to be.
        tries = max(tries, fresh)
    if not tries:
        _ended(project, ledger, f"more than she does would be needed to tell whether it changed: {said}")
        return "it could not be told"
    ledger.revise(project.project_id, reason=said, diff={"measured": {
        **measured, "found_by": [measured["failed"], measured["said_by"]], "failed": nowhere, "said_by": fresh, "tries": tries}})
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
    if "wrong" not in project.measured:
        # It was set out on before 30 November 2026, by a test that called better what had not changed. What it would
        # come to says nothing either way, so it is ended, and nothing that chose it is told it came out badly.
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
    stands, said = how_it_stands(project.measured, float(change.completed_at), hers)
    if stands == NOT_YET:
        return ""
    if stands == NOT_BETTER:
        _next_cause(project, ledger, f"it was not shown to be better once this was changed: {said}")
        return "its steps were changed"
    ledger.complete_milestone(project.project_id, measured.id, artifacts=[said])
    since = "; ".join(one for one in change.artifacts if one.startswith("commit "))
    ledger.mark_completed(project.project_id, reflection=f"Since {since}, it is measured that {project.measured['better']}: {said}. "
                                                         "Her code was open to other changes meanwhile, so it is better since hers, and "
                                                         "whether hers is why was not tested.")
    _told_what_came_of_it(project, True)
    logger.info("What she set out to better is measured better (%s): %s", project.measured.get("key"), said)
    return "it is done"


# ── how her whole mind weighs which ─────────────────────────────────────────


def _register() -> None:
    from core.cognition.a_decision_asked_of_her_mind import Answer, answers

    @answers("how often it happens", kinds=(WHICH,))
    def how_often(asked: Any) -> Answer | None:
        """For each by how often it happens a day, beside the one that does most."""
        times = {option: float(asked.situation.get("times_a_day", {}).get(option) or 0.0) for option in asked.options}
        most = max(times.values(), default=0.0)
        if most <= 0.0 or len(times) < 2:
            return None
        return Answer("how often it happens", {option: one / most for option, one in times.items()}, because="times a day")

    @answers("what came of setting out on it", kinds=(WHICH,))
    def before(asked: Any) -> Answer | None:
        """For those she set out on before and bettered, and against those she did not, by how many times."""
        ended = {option: pair for option, pair in dict(asked.situation.get("ended_on") or {}).items() if option in asked.options and pair[1]}
        if not ended:
            return None
        return Answer("what came of setting out on it", {option: (2.0 * better - of) / (of + 1.0) for option, (better, of) in ended.items()},
                      because="what came of it before")


_register()
