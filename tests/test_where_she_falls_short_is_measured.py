"""Where she falls short is read from what came of what she did, and so is whether it has changed (F22).

Bryan, 28 November 2026: "aura shouldnt be reduce to her model. real systems engineering to find solutions for issues
and gaps first." Asked of her model, setting out on something had come to nothing four times.
"""
from __future__ import annotations

import ast
import inspect
from types import SimpleNamespace

import pytest

from core.agency import where_she_falls_short as short
from core.agency.where_she_falls_short import Outcome

pytestmark = pytest.mark.unit

DAY = 86400.0


def _acts(kind: str, worths: list[float], *, a_day: float = 4.0) -> list[Outcome]:
    return [Outcome(i * DAY / a_day, kind, worth) for i, worth in enumerate(worths)]


STUCK = [-0.8, -0.6, -0.7, -0.5, -0.9, -0.6, -0.7, -0.8, -0.5, -0.7]
BETTERING = [-1.0, -0.9, -1.0, -0.8, -0.9, -0.2, -0.1, 0.0, -0.2, 0.1]
GOOD = [0.3, 0.1, 0.2, 0.4, 0.0, 0.2, 0.3, 0.1]


def test_a_sort_of_act_that_comes_to_little_and_is_not_getting_better_falls_short():
    found = short.acts_that_fall_short([*_acts("carry_on", STUCK), *_acts("make", BETTERING), *_acts("tell", GOOD)])
    assert [shortfall.key for shortfall in found] == ["act:carry_on"]
    assert found[0].stands == pytest.approx(sum(STUCK) / len(STUCK)) and found[0].said_by == len(STUCK)


def test_what_is_lost_a_day_is_how_far_short_times_how_often():
    often, seldom = _acts("carry_on", STUCK, a_day=8.0), _acts("goal", STUCK, a_day=2.0)
    found = short.acts_that_fall_short([*seldom, *often])
    assert [shortfall.of for shortfall in found] == ["carry_on", "goal"]
    assert found[0].lost_a_day > found[1].lost_a_day > 0.0


def test_a_few_outcomes_say_nothing_and_setting_out_is_not_a_sort_to_better():
    # LIVE 29 November 2026, by a t-test, three outcomes of about -1.00 said looking things up fell short. Four below
    # nothing in a row come by chance one time in sixteen, and five one in thirty-two.
    assert short.acts_that_fall_short(_acts("look_up", [-1.0, -1.0, -0.9999999999999999])) == []
    assert short.acts_that_fall_short(_acts("look_up", [-1.0] * 4)) == []
    assert [s.of for s in short.acts_that_fall_short(_acts("look_up", [-1.0] * 5))] == ["look_up"]
    assert short.acts_that_fall_short(_acts("objective", [-1.0] * 6)) == []


def test_an_act_put_down_or_never_read_says_nothing_of_its_sort():
    choices = [SimpleNamespace(at=2.0, kind="make", reward=0.4), SimpleNamespace(at=1.0, kind="make", reward=None),
               SimpleNamespace(at=3.0, kind="make", reward=float("nan")), SimpleNamespace(at=0.0, kind="goal", reward=-1.0)]
    assert short.outcomes_of(choices) == [Outcome(0.0, "goal", -1.0), Outcome(2.0, "make", 0.4)]


def test_it_has_improved_only_where_what_came_since_is_better_beyond_chance():
    assert short.has_improved(STUCK, [0.1, 0.0, 0.2, -0.1, 0.1])
    assert not short.has_improved(STUCK, [-0.6, -0.8, -0.5, -0.7, -0.6]), "much as it was"
    assert not short.has_improved(STUCK, [0.9]), "one outcome above ten comes by chance one time in eleven"
    assert not short.has_improved([-1.0] * 6, [-1.0] * 6) and not short.has_improved(STUCK, [])
    assert not short.has_improved(GOOD, STUCK), "worse is not better"


def test_a_way_of_failing_has_stopped_once_its_absence_would_be_unlikely():
    # It stopped 6 of her 90 goals: 43 without it could be chance, and 44 could not.
    share = 6 / 90
    assert not short.has_stopped(share, 43) and short.has_stopped(share, 44)
    assert not short.has_stopped(share, 0) and not short.has_stopped(0.0, 100)


def test_a_way_her_work_keeps_failing_falls_short_by_the_share_of_her_goals_it_stopped():
    def record(n: int, why: str = ""):
        return SimpleNamespace(goal=f"mend {n}", slug=f"mend-{n}", status="stalled" if why else "merged", offer={},
                               last_check={"why": why, "at": float(n)} if why else {}, started_at=n * DAY)

    found = short.ways_that_fall_short([*(record(n, "the test passed before the mend") for n in range(3)), *(record(n) for n in range(3, 12))])
    assert [(s.key, s.said_by) for s in found] == [("way:the test passed before the mend", 12)]
    assert found[0].stands == pytest.approx(3 / 12)
    assert short.ways_that_fall_short([]) == []


def test_no_model_is_asked_where_she_falls_short():
    imported = {name for node in ast.walk(ast.parse(inspect.getsource(short))) if isinstance(node, (ast.Import, ast.ImportFrom))
                for name in ([node.module or ""] if isinstance(node, ast.ImportFrom) else [alias.name for alias in node.names])}
    assert not [name for name in imported if name.startswith(("core.brain", "core.understanding", "core.rebuilding"))]
