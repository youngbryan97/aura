"""Where she falls short is read from what came of what she did, and so is whether it has changed (F22).

Bryan, 28 November 2026: "aura shouldnt be reduce to her model. real systems engineering to find solutions for issues
and gaps first." Asked of her model, setting out on something had come to nothing four times.
"""
from __future__ import annotations

import ast
import inspect
import math
from types import SimpleNamespace

import pytest

from core.agency import where_she_falls_short as short
from core.agency.where_she_falls_short import Outcome

pytestmark = pytest.mark.unit

DAY = 86400.0


def _acts(kind: str, nowhere: list[bool], *, a_day: float = 4.0) -> list[Outcome]:
    return [Outcome(i * DAY / a_day, kind, one) for i, one in enumerate(nowhere)]


NO, YES = True, False  # whether an act got nowhere
#: As going on with what people asked stood on 29 November 2026, 17 of 23, and finding out, 6 of 10 and getting better.
STUCK = [NO] * 9 + [YES] * 2 + [NO] * 8 + [YES] * 4
BETTERING = [NO] * 10 + [YES] * 4
GOOD = [YES] * 8


def test_a_sort_of_act_that_mostly_gets_nowhere_and_is_not_getting_better_falls_short():
    found = short.acts_that_fall_short([*_acts("carry_on", STUCK), *_acts("make", BETTERING), *_acts("tell", GOOD)])
    assert [shortfall.key for shortfall in found] == ["act:carry_on"]
    assert found[0].stands == pytest.approx(17 / 23) and found[0].said_by == 23
    # Getting better already: 10 of 14 got nowhere, and all four that got somewhere are among the last seven.
    assert short.has_improved(BETTERING[:7], BETTERING[7:]) and not short.has_improved(STUCK[:11], STUCK[11:])


def test_what_is_lost_a_day_is_how_many_got_nowhere_in_one():
    often, seldom = _acts("carry_on", STUCK, a_day=8.0), _acts("goal", STUCK, a_day=2.0)
    found = short.acts_that_fall_short([*seldom, *often])
    assert [shortfall.of for shortfall in found] == ["carry_on", "goal"]
    assert found[0].lost_a_day == pytest.approx(17 / (22 / 8.0)) and found[1].lost_a_day == pytest.approx(17 / (22 / 2.0))


def test_a_few_say_nothing_and_setting_out_is_not_a_sort_to_better():
    # Four of four come by chance one time in sixteen, and five of five one in thirty-two.
    assert short.acts_that_fall_short(_acts("look_up", [NO] * 3)) == []
    assert short.acts_that_fall_short(_acts("look_up", [NO] * 4)) == []
    assert [s.of for s in short.acts_that_fall_short(_acts("look_up", [NO] * 5))] == ["look_up"]
    assert short.acts_that_fall_short(_acts("find_out", [NO] * 6 + [YES] * 4)) == [], "6 of 10 is not beyond chance"
    assert short.acts_that_fall_short(_acts("objective", [NO] * 6)) == []


def test_getting_somewhere_slowly_is_not_getting_nowhere():
    """An act that did a fifth of what was left comes to -0.6, and by their worths fell short as one that did nothing."""
    slowly = [SimpleNamespace(at=float(i), kind="carry_on", reward=-0.6, came={"got": 0.2}) for i in range(20)]
    assert short.acts_that_fall_short(short.outcomes_of(slowly)) == []
    nowhere = [SimpleNamespace(at=float(i), kind="carry_on", reward=-0.6, came={"got": 0.0}) for i in range(20)]
    assert [s.of for s in short.acts_that_fall_short(short.outcomes_of(nowhere))] == ["carry_on"]


def test_an_act_put_down_declined_or_never_read_says_nothing_of_its_sort():
    def chose(at, kind, reward, **came):
        return SimpleNamespace(at=at, kind=kind, reward=reward, came=came)

    choices = [chose(2.0, "make", 0.4, got=0.7), chose(1.0, "make", None, got=0.0), chose(3.0, "make", 0.1), chose(0.0, "goal", -1.0, got=0.0),
               chose(4.0, "make", -0.1, got=0.0, declined=True), chose(5.0, "goal", -1.0, got=0.0, put_down=True),
               chose(6.0, "goal", -1.0, got=float("nan")), SimpleNamespace(at=7.0, kind="goal", reward=-1.0)]
    assert short.outcomes_of(choices) == [Outcome(0.0, "goal", True), Outcome(2.0, "make", False)]


def test_it_has_improved_only_where_those_since_get_nowhere_less_often_beyond_chance():
    assert short.has_improved(STUCK, [YES] * 5)
    assert short.has_improved(STUCK, [YES] * 3) and not short.has_improved(STUCK, [YES] * 2), "two would be chance"
    assert not short.has_improved(STUCK, [NO, NO, NO, YES]), "much as it was"
    assert not short.has_improved([NO] * 6, [NO] * 6) and not short.has_improved(STUCK, []) and not short.has_improved([], STUCK)
    assert not short.has_improved(GOOD, STUCK), "worse is not better"


def test_what_is_just_at_chance_is_not_beyond_it_and_the_rest_is_as_it_is_known_to_be():
    from fractions import Fraction

    from scipy.stats import fisher_exact

    # One way in twenty exactly: 15 of the 300 ways two could be drawn. In floating point this was beyond chance.
    assert Fraction(math.comb(6, 2), math.comb(25, 2)) == Fraction(1, 20)
    assert not short.has_improved([NO] * 19 + [YES] * 4, [YES] * 2) and short.has_improved([NO] * 19 + [YES] * 4, [YES] * 3)
    for before in range(1, 13):
        for failed in range(before + 1):
            for since in range(1, 9):
                for again in range(since + 1):
                    p = float(fisher_exact([[again, since - again], [failed, before - failed]], alternative="less").pvalue)
                    if abs(p - short.WRONG) > 1e-9:
                        assert short.has_improved([NO] * failed + [YES] * (before - failed), [NO] * again + [YES] * (since - again)) == (p < short.WRONG)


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
