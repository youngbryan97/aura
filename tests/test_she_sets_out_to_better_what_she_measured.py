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
from core.agency.what_she_does_next import CameOf
from core.agency.where_she_falls_short import Shortfall

pytestmark = pytest.mark.unit

SOMEBODYS = "the blue gate by the harbour"


def _choices(kind: str, nowhere: list[bool], *, start: float = 0.0, ids: list[str] | None = None) -> list:
    return [SimpleNamespace(at=start + i, kind=kind, id=(ids[i] if ids else f"{kind}:{i}"), reward=-1.0 if one else 0.2, what=SOMEBODYS,
                            came={"got": 0.0 if one else 0.6, "what": SOMEBODYS}) for i, one in enumerate(nowhere)]


@pytest.fixture
def her(monkeypatch, tmp_path):
    """Her record of choices and goals, her ledger on disk, and every goal worked on and what it comes to."""
    held = SimpleNamespace(choices=_choices("carry_on", [True] * 17 + [False] * 2 + [True, False, True, False]), goals=[], worked=[], ends=[],
                           path=tmp_path / "projects.jsonl", told=[], now=1000.0)
    # When each thing happened is what tells what came since a change, so the ledger's clock is this one.
    monkeypatch.setattr("core.agency.projects.time", SimpleNamespace(time=lambda: held.now))
    held.chooser = SimpleNamespace(choices=lambda last=40: list(held.choices)[-last:])
    monkeypatch.setattr(better, "_goal_records", lambda: list(held.goals))

    async def ask_her_mind(asked):
        # Nobody speaks for any of them, and none is ruled out.
        return SimpleNamespace(asked=asked, answers=[], chosen=None, why="", standing=dict.fromkeys(asked.options, 0.0))

    from core.cognition import a_decision_asked_of_her_mind as mind

    monkeypatch.setattr(mind, "ask_her_mind", ask_her_mind)
    monkeypatch.setattr(mind, "came_of_it", lambda heard, option, good: held.told.append((option, good)))

    async def change(key, what, given):
        held.worked.append(what)
        return f"goal-{held.worked.index(what)}", CameOf(got=0.5, what="some way on")

    held.stands = (GOING, "")
    held.doers = Doers(does={"change": change, "find_out": change}, stands=lambda kind, key: held.stands)
    return held


async def _never(*_asked, **_how):
    raise AssertionError("her model was asked")


def _options(her, ledger):
    return asyncio.run(objectives.objectives_of_hers(her, her.doers, _never, ledger=ledger, bears_out=lambda *_: pytest.fail("her reader was asked")))


def _take(her, ledger):
    """Take what she is offered of it, and what came of it."""
    option = _options(her, ledger)[0]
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
    her.choices += _choices("carry_on", [False], start=her.now + fresh)
    her.now += 1000.0
    _take(her, ledger)
    assert her.worked == ["Mend the first thing it could be."]
    measured = objectives.standing(ledger).measured
    assert (measured["failed"], measured["said_by"], measured["found_by"]) == (fresh - 1, fresh, [19, 23])
    tries = measured["tries"]
    assert tries >= fresh, "judged by no fewer than it is held against"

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
    said = done.reflections[0]
    assert said.startswith("Since commit def5678, it is measured") and f"0 of the {tries} since" in said
    # Others change her code too, so what it does not say is that hers is why.
    assert "whether hers is why was not tested" in said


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


def test_one_set_out_on_by_the_test_before_this_one_is_ended_and_says_nothing_either_way(her):
    ledger = ProjectLedger(her.path)
    old = ledger.propose(origin_drive="competence", thesis="t", acceptance_criteria=["c"], milestones=["m"],
                         measured={"key": "act:carry_on", "measure": "act", "of": "carry_on", "failed": 17, "said_by": 23, "better": "b"})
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
    her.goals.append(goal(56))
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


def test_the_kind_of_request_that_got_nowhere_most_is_tried_first_and_the_act_as_a_whole_last(her, monkeypatch):
    from core.understanding import requests_of_her

    # Those that got somewhere are spread among the rest. Were they all the last, she would be getting better already.
    nowhere = [i % 4 != 3 for i in range(23)]
    nowhere[0] = False
    kinds = iter(["program"] * 9 + ["found"] * 5 + [SOMEBODYS] * 3)
    asked = {f"r{i}": SimpleNamespace(effect=next(kinds) if one else "program", said=SOMEBODYS) for i, one in enumerate(nowhere)}
    assert sum(nowhere) == 17
    monkeypatch.setattr(requests_of_her, "get_requests_of_her", lambda: asked)
    her.choices = _choices("carry_on", nowhere, ids=[f"carry_on:r{i}" for i in range(23)])
    causes = better.causes_of(better.what_she_could_better(her)[0], her.choices)
    assert [cause.happened for cause in causes] == [9, 5, 17]
    assert "'program'" in causes[0].goal and "9 of 17" in causes[0].goal and "'found'" in causes[1].goal
    # It becomes a goal, and a goal becomes a commit anybody can read. What is not one of her own kinds is not named.
    assert not any(SOMEBODYS in cause.goal for cause in causes)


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


def test_where_she_falls_short_in_nothing_she_is_asked_what_she_wants_as_before(her):
    her.choices, asked = _choices("carry_on", [False] * 10), []

    async def thinks(*_asked):
        asked.append(1)

    option = asyncio.run(objectives.objectives_of_hers(her, her.doers, thinks, ledger=ProjectLedger(her.path)))[0]
    her.found, her.chooser.how_she_chooses = [], dict
    assert asyncio.run(option.does()).put_down and asked == [1]


# ── which of them, by her whole mind ────────────────────────────────────────


def _said(faculty: str, **situation):
    from core.cognition import a_decision_asked_of_her_mind as mind

    answerer = next(fn for (name, kinds), (fn, _costly, _own) in mind._ANSWERERS.items() if name == faculty and kinds and better.WHICH in kinds)
    return answerer(mind.Asked(kind=better.WHICH, options=("act:a", "way:b"), situation=situation))


def test_how_often_each_happens_and_what_came_of_each_before_both_speak():
    assert _said("how often it happens", times_a_day={"act:a": 4.0, "way:b": 1.0}).favours == {"act:a": 1.0, "way:b": 0.25}
    assert _said("how often it happens", times_a_day={}) is None
    assert _said("what came of setting out on it", ended_on={"act:a": (0, 2), "way:b": (1, 1)}).favours == {
        "act:a": pytest.approx(-2 / 3), "way:b": pytest.approx(0.5)}
    assert _said("what came of setting out on it", ended_on={}) is None


def test_what_was_heard_is_kept_and_each_faculty_is_told_of_it_after_a_restart(her, monkeypatch):
    from core.cognition import a_decision_asked_of_her_mind as mind

    told = []

    async def ask_her_mind(asked):
        return mind.Heard(asked, [mind.Answer("how often it happens", {asked.options[0]: 1.0})], asked.options[0], "")

    monkeypatch.setattr(mind, "ask_her_mind", ask_her_mind)
    monkeypatch.setattr(mind, "came_of_it", lambda heard, option, good: told.append((heard, option, good)))
    _take(her, ProjectLedger(her.path))
    again = objectives.standing(ProjectLedger(her.path))
    better._told_what_came_of_it(again, True)
    heard, option, good = told[0]
    assert (option, good) == ("act:carry_on", True) and heard.asked.kind == better.WHICH and heard.asked.options == ("act:carry_on",)
    assert [(a.faculty, dict(a.favours)) for a in heard.answers] == [("how often it happens", {"act:carry_on": 1.0})]


def test_no_model_is_asked_for_any_of_it():
    imported = {name for node in ast.walk(ast.parse(inspect.getsource(better))) if isinstance(node, (ast.Import, ast.ImportFrom))
                for name in ([node.module or ""] if isinstance(node, ast.ImportFrom) else [alias.name for alias in node.names])}
    assert not [name for name in imported if name.startswith(("core.brain", "core.rebuilding", "core.self"))]
