"""Where she falls short is read from what came of what she did, and so is whether it has changed (F22).

Bryan, 28 November 2026: "aura shouldnt be reduce to her model. real systems engineering to find solutions for issues
and gaps first." Asked of her model, setting out on something had come to nothing four times.
"""
from __future__ import annotations

import ast
import inspect
import math
import random
from fractions import Fraction
from functools import lru_cache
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


def test_a_way_of_failing_is_said_to_have_stopped_once_as_many_goals_as_that_takes_have_gone_by():
    # It stopped 6 of her 90 goals. Taking that share for exactly what it was seen to be, 44 goals were enough, and that
    # says it has stopped where it has not 11% to 12% of the time.
    assert short.goals_to_tell(6, 90) == 57
    assert short.happens_less(6, 90, 0, 57) and not short.happens_less(6, 90, 0, 56)
    assert short.goals_to_tell(0, 90) == 0 and short.goals_to_tell(3, 3) >= 1
    assert short.goals_to_tell(6, 90, wrong=Fraction(1, 60)) > 57


def test_how_many_it_takes_is_settled_before_any_has_come_and_is_the_fewest_that_would_show_it():
    fresh = short.enough_to_go_by(17, 23)
    tries = short.tries_to_tell(18, fresh)
    assert (fresh, tries) == (25, short.tries_to_tell(18, 25)) and 15 <= tries <= 25

    def found(tries: int) -> float:
        most = short._most_that_shows_it(18, 25, tries, short.WRONG)
        return sum(short._chance_of(k, tries, 18 / 25 * short.WORTH_HAVING) for k in range(most + 1))

    assert found(tries) >= short.FOUND and all(found(fewer) < short.FOUND for fewer in range(1, tries))
    # More causes to be wrong about takes more to tell by, and what would take too many is not waited on.
    assert short.enough_to_go_by(17, 23, wrong=Fraction(1, 60)) > fresh
    assert short.tries_to_tell(1, 60) == 0 and short.tries_to_tell(0, 10) == 0 and short.enough_to_go_by(0, 10) == 0


_fresh, _tries = lru_cache(None)(short.enough_to_go_by), lru_cache(None)(short.tries_to_tell)


def _came_to(pick: random.Random, rate: float, causes: int, *, changed_to: float | None = None) -> str:
    """What one made-up act comes to, from being found to its end: "better" or "not better" where it is judged, "ended"
    where measured afresh it is not so or could not be told, and "" where it is not found, so she never sets out on it."""
    came: list[bool] = []
    while not short.acts_that_fall_short(_acts("carry_on", came)):
        if len(came) == 60:
            return ""
        came.append(pick.random() < rate)
    wrong = Fraction(str(short.WRONG)) / causes
    fresh = _fresh(sum(came), len(came), wrong=wrong)
    before = sum(pick.random() < rate for _ in range(fresh))
    tries, after = _tries(before, fresh, wrong=wrong), rate if changed_to is None else changed_to
    if 2 * before <= fresh or not tries:
        return "ended"
    tries = max(tries, fresh)
    return "better" if any(short.happens_less(before, fresh, sum(pick.random() < after for _ in range(tries)), tries, wrong=wrong)
                           for _ in range(causes)) else "not better"


@pytest.mark.parametrize("causes", [1, 3])
@pytest.mark.parametrize("rate", [0.5, 0.6, 0.74, 0.9])
def test_what_never_changed_is_hardly_ever_called_better(rate, causes):
    """Looked at after each outcome, against the record it was found in, it was called better 72% of the time at a rate of
    a half, and 99% with three causes."""
    pick = random.Random(17)
    set_out = [came for _ in range(2500) if (came := _came_to(pick, rate, causes))]
    assert len(set_out) >= 300, "what is never set out on says nothing"
    assert set_out.count("better") / len(set_out) <= short.WRONG


def test_what_did_change_is_found_about_as_often_as_was_settled():
    pick = random.Random(23)
    set_out = [came for _ in range(3000) if (came := _came_to(pick, 0.74, 1, changed_to=0.37))]
    # Of 12,000, with each of three seeds, 81.8% to 82.1% of those judged were found, and 6.2% to 6.7% were not judged.
    # Three thousand say either to within two in a hundred.
    judged = [came for came in set_out if came != "ended"]
    assert judged.count("better") / len(judged) >= short.FOUND
    assert len(judged) / len(set_out) >= 0.91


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
