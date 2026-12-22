"""She sets out to better what she has measured she falls short in, and it is done when it is measured better (F22).

Asked of her model, setting out on something came to nothing four times. Here no model is asked at any point. Every
choice, goal and request is made up.
"""
from __future__ import annotations

import ast
import asyncio
import inspect
from types import SimpleNamespace

import pytest

from core.agency import bettering_herself as better
from core.agency import her_objectives as objectives
from core.agency.her_inquiries import LET_GO_AFTER
from core.agency.her_objectives import DONE, GOING, Doers
from core.agency.projects import Lifecycle, ProjectLedger
from core.agency.what_she_does_next import CameOf, Done
from core.agency.where_she_falls_short import Shortfall

pytestmark = pytest.mark.unit

SOMEBODYS = "the blue gate by the harbour"


def _choices(kind: str, nowhere: list[bool], *, start: float = 0.0, ids: list[str] | None = None, seconds: float = 0.0,
             about: str = "", way: str = "") -> list:
    return [SimpleNamespace(at=start + i, kind=kind, id=(ids[i] if ids else f"{kind}:{i}"), reward=-1.0 if one else 0.2, what=SOMEBODYS,
                            got=0.0 if one else 0.6, seconds=seconds, about=about, way=way) for i, one in enumerate(nowhere)]


def _as_kept(choices: list) -> list[Done]:
    """What is kept of each for good: none of the words of what it was."""
    return [Done(one.at, one.kind, one.way, one.about, one.got, one.seconds, one.reward, 0.0) for one in choices]


@pytest.fixture
def her(monkeypatch, tmp_path):
    """Her record of choices and goals, her ledger on disk, and every goal worked on and what it comes to."""
    held = SimpleNamespace(choices=_choices("carry_on", [True] * 17 + [False] * 2 + [True, False, True, False]), goals=[], worked=[], ends=[],
                           path=tmp_path / "projects.jsonl", told=[], now=1000.0)
    # When each thing happened is what tells what came since a change, so the ledger's clock is this one.
    monkeypatch.setattr("core.agency.projects.time", SimpleNamespace(time=lambda: held.now))
    held.chooser = SimpleNamespace(choices=lambda last=40: list(held.choices)[-last:], outcomes=lambda: _as_kept(held.choices))
    monkeypatch.setattr(better, "_goal_records", lambda: list(held.goals))

    async def ask_her_mind(asked):
        # Nobody speaks for any of them, and none is ruled out.
        return SimpleNamespace(asked=asked, answers=[], chosen=None, why="", standing=dict.fromkeys(asked.options, 0.0))

    from core.cognition import a_decision_asked_of_her_mind as mind

    monkeypatch.setattr(mind, "ask_her_mind", ask_her_mind)
    monkeypatch.setattr(mind, "came_of_it", lambda heard, option, good: held.told.append((option, good)))

    async def change(step):
        held.worked.append(step.description)
        return f"goal-{held.worked.index(step.description)}", CameOf(got=0.5, what="some way on")

    held.stands = (GOING, "")
    held.doers = Doers(does={"change": change, "find_out": change}, stands=lambda kind, key: held.stands)
    return held


def _offered(her, ledger):
    return asyncio.run(objectives.objectives_of_hers(her, her.doers, ledger=ledger))


def _options(her, ledger):
    """What she could do of what she set out on. While it all waits, setting out on something else is offered beside it."""
    return [option for option in _offered(her, ledger) if option.id != "objective:new"]


def _take(her, ledger):
    """Take what she is offered of it, and what came of it."""
    option = _offered(her, ledger)[0]
    return asyncio.run(option.does())


# ── one objective, from the first measurement to the last ───────────────────


def _as_settled(ledger):
    measured = objectives.standing(ledger).measured
    return measured["fresh"], measured["tries"]


def _measure_afresh(her, ledger, nowhere: float = 0.8) -> None:
    """As many fresh outcomes as were settled, of which that share got nowhere."""
    fresh, _tries = _as_settled(ledger)
    her.choices += _choices("carry_on", [i < round(nowhere * fresh) for i in range(fresh)], start=her.now + 1.0)
    her.now += fresh + 10.0


def _set_out(her, monkeypatch, *causes: str, afresh: bool = True) -> ProjectLedger:
    monkeypatch.setattr(better, "causes_of", lambda *_: [better.Cause(cause, 9) for cause in causes])
    ledger = ProjectLedger(her.path)
    _take(her, ledger)
    if afresh:
        _measure_afresh(her, ledger)
    return ledger


def test_it_is_measured_afresh_changed_to_the_next_cause_and_done_by_what_is_measured_across_restarts(her, monkeypatch):
    ledger = _set_out(her, monkeypatch, "Mend the first thing it could be.", "Mend the second.", afresh=False)
    project = objectives.standing(ledger)
    assert [m.kind for m in project.milestones] == [better.AFRESH, better.CHANGE, better.MEASURED]
    assert [m.after for m in project.milestones] == [[], ["MS-0"], ["MS-1"]]
    assert (project.measured["failed"], project.measured["said_by"], project.measured["wrong"]) == (19, 23, "1/40"), "two causes share the chance"

    # Nothing is changed until it has been measured afresh.
    fresh, _ = _as_settled(ledger)
    her.choices += _choices("carry_on", [True] * (fresh - 1), start=her.now + 1.0)
    assert fresh > 10 and _options(her, ledger) == [] and her.worked == []
    # While it waits she may set out on another, of another act: here there is none.
    (another,) = _offered(her, ledger)
    assert another.id == "objective:new" and asyncio.run(another.does()).declined
    assert len(objectives.all_standing(ledger)) == 1
    her.choices += _choices("carry_on", [False], start=her.now + fresh)
    her.now += 1000.0
    _take(her, ledger)
    assert her.worked == ["Mend the first thing it could be."]
    measured = objectives.standing(ledger).measured
    assert (measured["failed"], measured["said_by"], measured["found_by"]) == (fresh - 1, fresh, [19, 23])
    tries = measured["tries"]
    assert tries == fresh and measured["least"] == fresh // 2 + 1, "settled when she set out, and not by what came afresh"

    her.stands = (DONE, "commit abc1234")
    assert _options(her, ledger) == []
    landed = objectives.standing(ledger).milestones[1].completed_at
    assert landed == her.now

    # She is restarted. What it is held against, and by how many it is judged, are as they were settled.
    ledger = ProjectLedger(her.path)
    assert objectives.standing(ledger).measured == measured

    # However they fall, it is not judged by fewer than were settled.
    her.choices += _choices("carry_on", [True] * (tries - 1), start=landed + 1.0)
    for _ in range(3):
        assert _options(her, ledger) == []
    assert len(objectives.standing(ledger).revisions) == 1, "that it was measured afresh"

    # It was not shown to be better: its steps are changed to the next cause.
    her.choices += _choices("carry_on", [True], start=landed + tries)
    her.now, her.stands = landed + 1000.0, (GOING, "")
    offered = _options(her, ledger)
    project = objectives.standing(ledger)
    assert len(offered) == 1 and "Mend the second." in offered[0].what
    assert f"{tries} of the {tries} since" in project.revisions[-1].reason
    assert [m.kind for m in project.milestones][3:] == [better.CHANGE, better.MEASURED] and project.milestones[2].set_aside
    assert (project.measured["failed"], project.measured["said_by"], project.measured["tries"]) == (fresh - 1, fresh, tries), "held against the same"

    _take(her, ledger)
    her.now, her.stands = her.now + 10.0, (DONE, "commit def5678")
    ledger = ProjectLedger(her.path)
    assert _options(her, ledger) == []
    landed = objectives.standing(ledger).milestones[3].completed_at
    her.choices += _choices("carry_on", [False] * (tries - 1), start=landed + 1.0)
    assert _options(her, ledger) == []
    her.choices += _choices("carry_on", [False], start=landed + tries)
    _options(her, ledger)
    done = ProjectLedger(her.path).get(project.project_id)
    assert done.lifecycle == Lifecycle.COMPLETED and her.told == [("act:carry_on", True)]
    (check,) = done.completion_checks
    assert check.criterion == done.acceptance_criteria[0]
    assert dict(check.observations)["observed_count"] == tries
    assert dict(check.observations)["observed_failures"] == 0
    assert dict(check.observations)["change"] == "commit def5678"
    said = done.reflections[0]
    assert said.startswith("Since commit def5678, it is measured") and f"0 of the {tries} since" in said
    # Others change her code too, so what it does not say is that hers is why.
    assert "whether hers is why was not tested" in said


def test_while_one_waits_to_be_measured_she_sets_out_on_another_act_and_never_on_the_same_one(her, monkeypatch):
    """LIVE 13 to 17 December 2026 an objective waited for 33 fresh outcomes of an act that came about three times a day,
    and while it did she could set out on nothing else."""
    her.choices += _choices("find_out", [True] * 17 + [False] * 2 + [True, False, True, False], start=100.0)
    ledger = _set_out(her, monkeypatch, "Mend what it could be.", afresh=False)
    (first,) = objectives.all_standing(ledger)
    (another,) = _offered(her, ledger)
    assert another.id == "objective:new", "it waits on what it is measured by, so she may set out on another"
    assert asyncio.run(another.does()).got == 1.0
    acts = sorted(project.measured["of"] for project in objectives.all_standing(ledger))
    assert acts == ["carry_on", "find_out"] and first.measured["of"] in acts
    assert better.being_bettered(ledger) == set(acts)

    # Both wait now. Setting out is still offered, and comes to nothing: each act she falls short in has one.
    (again,) = _offered(her, ledger)
    came = asyncio.run(again.does())
    assert came.declined and "already stands" in came.what
    assert len(objectives.all_standing(ledger)) == 2

    # Once one is ended, its act is open to her again.
    ledger.abandon(first.project_id, reason="a test")
    assert better.being_bettered(ledger) == set(acts) - {first.measured["of"]}


def test_what_stands_for_an_act_is_what_her_objectives_pursue():
    assert {better.Lifecycle.APPROVED, better.Lifecycle.ACTIVE, better.Lifecycle.BLOCKED} == set(objectives.STANDING)


def test_where_it_is_not_so_when_measured_afresh_nothing_is_changed_and_nothing_is_held_against_what_chose_it(her, monkeypatch):
    ledger = _set_out(her, monkeypatch, "Mend it.", afresh=False)
    project = objectives.standing(ledger)
    _measure_afresh(her, ledger, nowhere=0.4)
    assert better.settled(project, her, ledger) == "it was not so"
    ended = ProjectLedger(her.path).get(project.project_id)
    assert ended.lifecycle == Lifecycle.ABANDONED and her.worked == [] and her.told == []
    assert better._ended_on(ledger) == {}


def test_where_every_cause_has_been_tried_it_is_ended_and_says_so(her, monkeypatch):
    ledger = _set_out(her, monkeypatch, "The only thing it could be.")
    _take(her, ledger)
    her.stands = (DONE, "commit abc1234")
    _options(her, ledger)
    project = objectives.standing(ledger)
    her.choices += _choices("carry_on", [True] * project.measured["tries"], start=her.now + 1.0)
    better.settled(project, her, ledger)
    ended = ProjectLedger(her.path).get(project.project_id)
    assert ended.lifecycle == Lifecycle.ABANDONED and her.told == [("act:carry_on", False)]
    assert objectives.standing(ledger) is None and better._ended_on(ledger) == {"act:carry_on": (0, 1)}


@pytest.mark.parametrize("ends", ["nothing changed", "came to nothing"])
def test_a_change_that_changed_nothing_is_not_waited_on(her, monkeypatch, ends):
    ledger = _set_out(her, monkeypatch, "The first.", "The second.")
    _take(her, ledger)
    project = objectives.standing(ledger)
    if ends == "nothing changed":
        ledger.complete_milestone(project.project_id, "MS-1", artifacts=["ended with nothing to change"])
    else:
        ledger.milestone_changed(project.project_id, "MS-1", fruitless=LET_GO_AFTER)
    assert better.settled(project, her, ledger) == "its steps were changed"
    assert objectives.standing(ledger).measured["at_cause"] == 1 and her.told == []


def test_a_change_still_going_is_left_to_go_on(her, monkeypatch):
    ledger = _set_out(her, monkeypatch, "Mend it.")
    _take(her, ledger)
    assert better.settled(objectives.standing(ledger), her, ledger) == ""


@pytest.mark.parametrize("also", [{}, {"wrong": "1/20", "fresh": 25, "tries": 25}])
def test_one_set_out_on_by_a_test_before_this_one_is_ended_and_says_nothing_either_way(her, also):
    ledger = ProjectLedger(her.path)
    old = ledger.propose(origin_drive="competence", thesis="t", acceptance_criteria=["c"], milestones=["m"],
                         measured={"key": "act:carry_on", "measure": "act", "of": "carry_on", "failed": 17, "said_by": 23, "better": "b", **also})
    ledger.transition(old.project_id, Lifecycle.ACTIVE)
    ledger.complete_milestone(old.project_id, "MS-0")
    assert better.settled(old, her, ledger) == "it could not be told"
    assert ledger.get(old.project_id).lifecycle == Lifecycle.ABANDONED and her.told == [] and better._ended_on(ledger) == {}


# ── how it stands ───────────────────────────────────────────────────────────

WAS = {"measure": "act", "of": "carry_on", "failed": 20, "said_by": 25, "tries": 10, "wrong": "1/20"}


@pytest.mark.parametrize(("since", "stands"), [
    ([], better.NOT_YET), ([False] * 9, better.NOT_YET), ([True] * 9, better.NOT_YET), ([False] * 10, better.BETTER),
    ([True] * 10, better.NOT_BETTER), ([True] * 7 + [False] * 3, better.NOT_BETTER),
    # It is judged by those that were settled, so what comes after them changes nothing.
    ([False] * 10 + [True] * 30, better.BETTER), ([True] * 10 + [False] * 30, better.NOT_BETTER),
])
def test_it_is_judged_once_by_as_many_as_were_settled(her, since, stands):
    her.choices += _choices("carry_on", since, start=1000.0) + _choices("make", [False] * 20, start=1000.0)
    assert better.how_it_stands(WAS, 999.0, her)[0] == stands


def test_a_way_of_failing_that_happens_once_more_has_not_stopped(her):
    def goal(n, why=""):
        return SimpleNamespace(goal=f"goal {n}", slug=f"g{n}", status="stalled" if why else "merged", offer={}, started_at=1000.0 + n,
                               last_check={"why": why, "at": 1.0} if why else {})

    was = {"measure": "way", "of": "its test did not fail first", "failed": 6, "said_by": 90, "tries": 57, "wrong": "1/20"}
    her.goals = [goal(n) for n in range(56)]
    assert better.how_it_stands(was, 999.0, her)[0] == better.NOT_YET
    pending = goal(56)
    pending.status = "working"
    her.goals.append(pending)
    assert better.how_it_stands(was, 999.0, her)[0] == better.NOT_YET
    pending.status = "merged"
    assert better.how_it_stands(was, 999.0, her)[0] == better.BETTER
    her.goals.append(goal(57, "its test did not fail first"))
    assert better.how_it_stands(was, 999.0, her)[0] == better.BETTER, "judged by the 57, and the next is for the next time it is found"
    her.goals = her.goals[:57]
    her.goals[3] = goal(3, "its test did not fail first")
    assert better.how_it_stands(was, 999.0, her)[0] == better.NOT_BETTER
    assert better.how_it_stands(was, 1004.5, her)[0] == better.NOT_YET, "what came before it changed says nothing"


def test_a_choice_nobody_may_make_is_not_made_for_them(her, monkeypatch):
    from core.cognition import a_decision_asked_of_her_mind as mind

    async def all_ruled_out(asked):
        return SimpleNamespace(asked=asked, answers=[], chosen=None, why="every option was ruled out", standing={})

    monkeypatch.setattr(mind, "ask_her_mind", all_ruled_out)
    ledger = ProjectLedger(her.path)
    came = asyncio.run(better.set_out_to_better(her, ledger))
    assert came.declined and ledger.all() == []

    async def one_left(asked):
        return SimpleNamespace(asked=asked, answers=[], chosen=None, why="level", standing={"way:b": 0.0})

    monkeypatch.setattr(mind, "ask_her_mind", one_left)
    found = [Shortfall("act:a", "act", "a", 1.0, 9, 9.0), Shortfall("way:b", "way", "b", 0.1, 60, 0.1)]
    assert asyncio.run(better._which(found, ledger))[0].key == "way:b", "the one that happens most is ruled out"


# ── what it could be, and whose words are in it ─────────────────────────────


def test_a_kind_is_a_cause_where_it_fails_more_than_the_rest_and_not_where_it_is_only_asked_for_most(her, monkeypatch):
    from core.understanding import requests_of_her

    # Those that got somewhere are spread among the rest. Were they all the last, she would be getting better already.
    nowhere = [i % 4 != 3 for i in range(23)]
    nowhere[0] = False
    kinds = iter(["program"] * 9 + ["found"] * 5 + [SOMEBODYS] * 3)
    asked = {f"r{i}": SimpleNamespace(effect=next(kinds) if one else "program", said=SOMEBODYS) for i, one in enumerate(nowhere)}
    assert sum(nowhere) == 17
    monkeypatch.setattr(requests_of_her, "get_requests_of_her", lambda: asked)
    # They were chosen before what each was for was kept with it, so the requests they went on with are what tells it.
    her.choices = _choices("carry_on", nowhere, ids=[f"carry_on:r{i}" for i in range(23)])
    found = better.what_she_could_better(her)
    assert [one.key for one in found] == ["act:carry_on"]
    causes = better.causes_of(found[0], better._her_outcomes(her))
    # Most that got nowhere were programs. But 9 of 15 programs did, and all 8 of the rest, so being one is no cause.
    assert [cause.happened for cause in causes] == [5, 17]
    assert "'found'" in causes[0].goal and "5 times of 5, and 12 of 18 for the rest" in causes[0].goal
    # It becomes a goal, and a goal becomes a commit anybody can read. What is not one of her own kinds is not named.
    assert not any(SOMEBODYS in cause.goal for cause in causes)


def test_what_each_was_for_is_read_from_what_was_kept_with_it(her, monkeypatch):
    from core.understanding import requests_of_her

    monkeypatch.setattr(requests_of_her, "get_requests_of_her", lambda: pytest.fail("it was kept"))
    her.choices = _choices("carry_on", [True] * 6, about="found") + _choices("carry_on", [True, False], start=50.0, about="program")
    assert {outcome.about for outcome in better._her_outcomes(her)} == {"found", "program"}


def test_the_change_it_began_with_is_the_first_place_to_look(her):
    her.choices = (_choices("tell", [False] * 8, seconds=30.0, way="a") + _choices("tell", [False] * 8, start=50.0, seconds=99.0, way="b"))
    found = better.what_she_could_better(her)
    assert [one.key for one in found] == ["slower:tell"]
    causes = better.causes_of(found[0], better._her_outcomes(her))
    assert len(causes) == 2 and "0 times of 8 before, and 8 of 8 since" in causes[0].goal
    assert causes[0].goal.startswith("Find which change to how telling somebody what I found is done")
    assert "take longer than" in causes[1].goal


@pytest.mark.parametrize("measure", ["worse", "part", "slower", "expects"])
def test_each_way_of_falling_short_is_set_out_on_measured_afresh_and_judged_by_what_it_is(her, monkeypatch, measure):
    """The whole way round for each, with what would be counted by any other measure left as it was."""
    of, about, beside, mark = "carry_on", "found" if measure == "part" else "", (1, 20) if measure in {"worse", "part"} else (0, 0), 50.0 * (measure == "slower")
    found = Shortfall(f"{measure}:{of}", measure, of, 0.9, 20, 3.0, 60.0, about, mark, beside)
    monkeypatch.setattr(better, "what_she_could_better", lambda _hers: [found])
    monkeypatch.setattr(better, "causes_of", lambda *_: [better.Cause("Mend it.", 18)])
    kept: list[Done] = []
    her.chooser.outcomes = lambda: list(kept)

    def came(happens: list[bool]) -> None:
        for one in happens:
            her.now += 1.0
            # Others of its sort that say nothing of this measure, which are not counted.
            if measure == "part":
                kept.append(Done(her.now - 0.5, of, "", "program", 0.0, 30.0, -1.0, 0.0))
            got = 0.0 if one and measure in {"worse", "part"} else 0.6
            plain, expected = (0.2, -0.9) if one else (-0.9, 0.2)
            kept.append(Done(her.now, of, "", about, got, 99.0 if one and measure == "slower" else 30.0, 0.2, expected,
                             plain if measure == "expects" else None))

    ledger = ProjectLedger(her.path)
    asyncio.run(better.set_out_to_better(her, ledger))
    project = objectives.standing(ledger)
    fresh = project.measured["fresh"]
    assert fresh and project.thesis == better._wanted(found) and "cost 1 minutes a day" in project.why
    came([True] * (fresh - 1))
    assert better.settled(project, her, ledger) == ""
    came([True])
    assert better.settled(project, her, ledger) == "it was measured afresh"
    project = objectives.standing(ProjectLedger(her.path))
    assert (project.measured["failed"], project.measured["said_by"], tuple(project.measured["beside"])) == (fresh, fresh, beside)

    ledger = ProjectLedger(her.path)
    ledger.complete_milestone(project.project_id, "MS-1", artifacts=["commit abc1234"])
    came([False] * (fresh - 1))
    assert better.settled(objectives.standing(ledger), her, ledger) == ""
    came([False])
    assert better.settled(objectives.standing(ledger), her, ledger) == "it is done"
    assert better._better_said(found) in ledger.get(project.project_id).reflections[0]


def test_what_is_no_worse_than_what_it_was_held_to_be_worse_than_is_not_so(her, monkeypatch):
    monkeypatch.setattr(better, "what_she_could_better", lambda _hers: [Shortfall("worse:goal", "worse", "goal", 0.6, 15, 2.0, beside=(3, 15))])
    monkeypatch.setattr(better, "causes_of", lambda *_: [better.Cause("Mend it.", 9)])
    ledger = ProjectLedger(her.path)
    asyncio.run(better.set_out_to_better(her, ledger))
    project = objectives.standing(ledger)
    fresh = project.measured["fresh"]
    her.choices = _choices("goal", [i % 4 == 0 for i in range(fresh)], start=her.now + 1.0)
    assert better.settled(project, her, ledger) == "it was not so"
    assert "and 3 of 15 in what it was worse than" in her.path.read_text(encoding="utf-8"), "why it ended is kept"
    assert her.worked == [] and her.told == []


def test_nothing_anybody_said_is_in_what_she_sets_out_on(her):
    ledger = ProjectLedger(her.path)
    _take(her, ledger)
    assert SOMEBODYS not in her.path.read_text(encoding="utf-8")


def test_a_way_her_work_keeps_failing_is_the_goal_it_already_is(her):
    from core.agency.what_keeps_failing_her import AWayShefails, the_goal_of

    way = Shortfall("way:it broke", "way", "it broke", 0.1, 60, 0.5)
    assert better.causes_of(way, []) == [better.Cause(the_goal_of(AWayShefails("it broke", (), (), 0.0)), 6)]


def test_what_is_kept_in_her_record_is_read_whole_however_long_it_is(her):
    her.choices = _choices("carry_on", [True] * 60) + _choices("tell", [False] * 60, start=100.0)
    assert [one.key for one in better.what_she_could_better(her)] == ["act:carry_on"], "the last forty are all of another sort"


def test_where_she_falls_short_in_nothing_she_sets_out_on_nothing_and_her_model_is_not_asked(her):
    her.choices = _choices("carry_on", [False] * 10)
    ledger = ProjectLedger(her.path)
    option = asyncio.run(objectives.objectives_of_hers(her, her.doers, ledger=ledger))[0]
    assert asyncio.run(option.does()).declined and ProjectLedger(her.path).all() == []


# ── which of them, by her whole mind ────────────────────────────────────────


def _said(faculty: str, **situation):
    from core.cognition import a_decision_asked_of_her_mind as mind

    answerer = next(fn for (name, kinds), (fn, _costly, _own) in mind._ANSWERERS.items() if name == faculty and kinds and better.WHICH in kinds)
    return answerer(mind.Asked(kind=better.WHICH, options=("act:a", "way:b"), situation=situation))


def test_what_each_costs_and_what_came_of_each_before_both_speak():
    assert _said("what it costs her", costs_a_day_s={"act:a": 4.0, "way:b": 1.0}).favours == {"act:a": 1.0, "way:b": 0.25}
    assert _said("what it costs her", costs_a_day_s={"act:a": 4.0, "way:b": 0.0}).favours == {"act:a": 1.0}, "what is not known is not nothing"
    assert _said("what it costs her", costs_a_day_s={}) is None
    assert _said("what came of setting out on it", ended_on={"act:a": (0, 2), "way:b": (1, 1)}).favours == {
        "act:a": pytest.approx(-2 / 3), "way:b": pytest.approx(0.5)}
    assert _said("what came of setting out on it", ended_on={}) is None


def test_what_was_heard_is_kept_and_each_faculty_is_told_of_it_after_a_restart(her, monkeypatch):
    from core.cognition import a_decision_asked_of_her_mind as mind
    from core.runtime.evidence_ancestry import MODEL_ROOT

    told = []

    async def ask_her_mind(asked):
        return mind.Heard(asked, [
            mind.Answer("how often it happens", {asked.options[0]: 1.0},
                        rests_on=frozenset({"retained:outcomes"})),
            mind.Answer("advisory interpretation", {asked.options[0]: 0.2},
                        rests_on=frozenset({MODEL_ROOT, "retained:outcomes"}),
                        record="advisory interpretation, by the original model", reads_words=True),
        ], asked.options[0], "")

    monkeypatch.setattr(mind, "ask_her_mind", ask_her_mind)
    monkeypatch.setattr(mind, "came_of_it", lambda heard, option, good: told.append((heard, option, good)))
    _take(her, ProjectLedger(her.path))
    again = objectives.standing(ProjectLedger(her.path))
    better._told_what_came_of_it(again, True)
    heard, option, good = told[0]
    assert (option, good) == ("act:carry_on", True) and heard.asked.kind == better.WHICH and heard.asked.options == ("act:carry_on",)
    measured, advisory = heard.answers
    assert measured.favours == {"act:carry_on": 1.0} and measured.decides
    assert measured.rests_on == frozenset({"retained:outcomes"})
    assert advisory.rests_on == frozenset({MODEL_ROOT, "retained:outcomes"})
    assert advisory.record == "advisory interpretation, by the original model"
    assert advisory.reads_words and not advisory.decides


def test_no_model_is_asked_for_any_of_it():
    imported = {name for node in ast.walk(ast.parse(inspect.getsource(better))) if isinstance(node, (ast.Import, ast.ImportFrom))
                for name in ([node.module or ""] if isinstance(node, ast.ImportFrom) else [alias.name for alias in node.names])}
    assert not [name for name in imported if name.startswith(("core.brain", "core.rebuilding", "core.self"))]
