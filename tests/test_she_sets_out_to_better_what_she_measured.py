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
        return SimpleNamespace(asked=asked, answers=[], chosen=None, why="", standing={})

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


def test_it_is_set_out_on_changed_to_the_next_cause_and_done_by_what_is_measured_across_restarts(her, monkeypatch):
    monkeypatch.setattr(better, "causes_of", lambda *_: [better.Cause("Mend the first thing it could be.", 9), better.Cause("Mend the second.", 5)])
    ledger = ProjectLedger(her.path)
    came = _take(her, ledger)
    assert came.got == 1.0 and "2 possible causes" in came.what
    project = objectives.standing(ledger)
    assert [m.kind for m in project.milestones] == ["change", "measured"] and project.milestones[1].after == [project.milestones[0].id]
    assert project.measured["failed"] == 19 and project.measured["said_by"] == 23

    # The first cause is worked, and its change lands. Then there is nothing to do but to wait for what comes.
    _take(her, ledger)
    assert her.worked == ["Mend the first thing it could be."]
    her.stands = (DONE, "commit abc1234")
    assert _options(her, ledger) == []
    landed = objectives.standing(ledger).milestones[0].completed_at
    assert landed is not None

    # She is restarted. What she set out from is there, which is all that can say whether it is better.
    ledger = ProjectLedger(her.path)
    assert objectives.standing(ledger).measured == project.measured

    # A few outcomes say nothing yet, whichever way they fell.
    her.choices += _choices("carry_on", [True] * 4, start=landed + 1.0)
    assert _options(her, ledger) == [] and len(objectives.standing(ledger).revisions) == 0

    # It is as it was, beyond chance: its steps are changed to the next cause.
    her.choices += _choices("carry_on", [True] * 2, start=landed + 10.0)
    her.stands = (GOING, "")
    offered = _options(her, ledger)
    project = objectives.standing(ledger)
    assert len(offered) == 1 and "Mend the second." in offered[0].what
    assert len(project.revisions) == 1 and "as it was once this was changed: 19 of 23 got nowhere, and 6 of the 6 since" in project.revisions[0].reason
    assert project.milestones[1].set_aside and [m.kind for m in project.milestones] == ["change", "measured"] * 2
    assert project.measured["at_cause"] == 1

    _take(her, ledger)
    assert her.worked[-1] == "Mend the second."
    her.now, her.stands = 2000.0, (DONE, "commit def5678")
    ledger = ProjectLedger(her.path)
    assert _options(her, ledger) == []
    landed = objectives.standing(ledger).milestones[2].completed_at
    assert landed == 2000.0

    # What came before this change says nothing of it. What has come since says it is better.
    her.choices += _choices("carry_on", [False] * 2, start=landed + 1.0)
    assert _options(her, ledger) == []
    her.choices += _choices("carry_on", [False] * 4, start=landed + 10.0)
    _options(her, ledger)
    done = ProjectLedger(her.path).get(project.project_id)
    assert done.lifecycle == Lifecycle.COMPLETED
    assert "19 of 23 got nowhere, and 0 of the 6 since" in done.reflections[0] and "commit def5678" in done.reflections[0]
    assert her.told == [("act:carry_on", True)]


def test_where_every_cause_has_been_tried_it_is_ended_and_says_so(her, monkeypatch):
    monkeypatch.setattr(better, "causes_of", lambda *_: [better.Cause("The only thing it could be.", 9)])
    ledger = ProjectLedger(her.path)
    _take(her, ledger)
    _take(her, ledger)
    her.stands = (DONE, "commit abc1234")
    _options(her, ledger)
    project = objectives.standing(ledger)
    her.choices += _choices("carry_on", [True] * 6, start=project.milestones[0].completed_at + 1.0)
    better.settled(project, her, ledger)
    ended = ProjectLedger(her.path).get(project.project_id)
    assert ended.lifecycle == Lifecycle.ABANDONED and her.told == [("act:carry_on", False)]
    assert objectives.standing(ledger) is None


@pytest.mark.parametrize("ends", ["nothing changed", "came to nothing"])
def test_a_change_that_changed_nothing_is_not_waited_on(her, monkeypatch, ends):
    monkeypatch.setattr(better, "causes_of", lambda *_: [better.Cause("The first.", 9), better.Cause("The second.", 5)])
    ledger = ProjectLedger(her.path)
    _take(her, ledger)
    project = objectives.standing(ledger)
    if ends == "nothing changed":
        ledger.complete_milestone(project.project_id, "MS-0", artifacts=["ended with nothing to change"])
    else:
        ledger.milestone_changed(project.project_id, "MS-0", fruitless=LET_GO_AFTER)
    assert better.settled(project, her, ledger) == "its steps were changed"
    assert objectives.standing(ledger).measured["at_cause"] == 1 and her.told == []


def test_a_change_still_going_is_left_to_go_on(her):
    ledger = ProjectLedger(her.path)
    _take(her, ledger)
    assert better.settled(objectives.standing(ledger), her, ledger) == ""


# ── how it stands ───────────────────────────────────────────────────────────

WAS = {"measure": "act", "of": "carry_on", "failed": 17, "said_by": 23}


@pytest.mark.parametrize(("since", "stands"), [
    ([], better.NOT_YET), ([False] * 2, better.NOT_YET), ([False] * 3, better.BETTER), ([True] * 4, better.NOT_YET),
    ([True] * 5, better.NOT_BETTER), ([True, False] * 4, better.NOT_YET),
])
def test_it_is_called_better_or_as_it_was_only_beyond_chance(her, since, stands):
    her.choices += _choices("carry_on", since, start=1000.0) + _choices("make", [False] * 20, start=1000.0)
    assert better.how_it_stands(WAS, 999.0, her)[0] == stands


def test_a_way_of_failing_that_happens_once_more_has_not_stopped(her):
    def goal(n, why=""):
        return SimpleNamespace(goal=f"goal {n}", slug=f"g{n}", status="stalled" if why else "merged", offer={}, started_at=1000.0 + n,
                               last_check={"why": why, "at": 1.0} if why else {})

    was = {"measure": "way", "of": "its test did not fail first", "failed": 6, "said_by": 90}
    her.goals = [goal(n) for n in range(43)]
    assert better.how_it_stands(was, 999.0, her)[0] == better.NOT_YET
    her.goals.append(goal(43))
    assert better.how_it_stands(was, 999.0, her)[0] == better.BETTER
    her.goals.append(goal(44, "its test did not fail first"))
    assert better.how_it_stands(was, 999.0, her)[0] == better.NOT_BETTER
    assert better.how_it_stands(was, 1044.5, her)[0] == better.NOT_YET, "what came before it changed says nothing"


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
