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
from core.agency.what_she_does_next import OUTCOMES_KEPT, Done
from core.agency.where_she_falls_short import Outcome

pytestmark = pytest.mark.unit

DAY = 86400.0


def _done(at: float, kind: str, *, got: float, reward: float, seconds: float = 0.0, expected: float = 0.0, plain: float | None = None,
          declined: bool = False) -> Done:
    return Done(at, kind, "", "", got, seconds, reward, expected, plain, declined)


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
    assert found[0].a_day == pytest.approx(17 / (22 / 8.0)) and found[1].a_day == pytest.approx(17 / (22 / 2.0))
    assert [shortfall.lost_s for shortfall in found] == [0.0, 0.0], "how long they took is not known"


def test_what_costs_her_the_most_time_comes_first_and_not_what_happens_most_often():
    # Telling somebody takes 99 seconds where it took 37, often. Going on with a request gets nowhere in nine minutes, less often.
    slower = [Outcome(i * DAY / 20.0, "tell", False, 37.0 if i < 11 else 99.0) for i in range(22)]
    stuck = [Outcome(i * DAY / 5.0, "carry_on", one, 540.0) for i, one in enumerate(STUCK)]
    first, second = short.acts_that_fall_short([*slower, *stuck])
    assert (first.key, second.key) == ("act:carry_on", "slower:tell") and second.a_day > first.a_day
    assert first.lost_s == pytest.approx(17 * 540.0 / (22 / 5.0))
    assert second.lost_s == pytest.approx((99.0 - 37.0) * 11 / 1.0), "its later half took less than a day, and is told as one"


def test_a_few_say_nothing_and_setting_out_is_not_a_sort_to_better():
    # Four of four come by chance one time in sixteen, and five of five one in thirty-two.
    assert short.acts_that_fall_short(_acts("look_up", [NO] * 3)) == []
    assert short.acts_that_fall_short(_acts("look_up", [NO] * 4)) == []
    assert [s.of for s in short.acts_that_fall_short(_acts("look_up", [NO] * 5))] == ["look_up"]
    assert short.acts_that_fall_short(_acts("find_out", [NO] * 6 + [YES] * 4)) == [], "6 of 10 is not beyond chance"
    assert short.acts_that_fall_short(_acts("objective", [NO] * 6)) == []


def test_getting_somewhere_slowly_is_not_getting_nowhere():
    """An act that did a fifth of what was left comes to -0.6, and by their worths fell short as one that did nothing."""
    slowly = [_done(float(i), "carry_on", got=0.2, reward=-0.6) for i in range(20)]
    assert short.acts_that_fall_short(short.outcomes_of(slowly)) == []
    nowhere = [_done(float(i), "carry_on", got=0.0, reward=-0.6) for i in range(20)]
    assert [s.of for s in short.acts_that_fall_short(short.outcomes_of(nowhere))] == ["carry_on"]


def test_what_was_expected_of_an_act_is_held_beside_the_average_of_its_sort_until_then():
    def off(expected, plain, reward=0.2):
        return short.outcomes_of([_done(0.0, "make", got=0.6, reward=reward, expected=expected, plain=plain)])[0].further_off

    assert off(0.1, -0.5) is False and off(-0.5, 0.1) is True
    assert off(0.1, None) is None and off(0.1, 0.3) is None, "with none before, or neither nearer, it says nothing"


def test_one_she_chose_to_do_nothing_of_says_nothing_of_how_far_it_gets_and_something_of_what_she_expects():
    outcome = short.outcomes_of([_done(1.0, "make", got=0.0, reward=0.0, expected=0.9, plain=0.1, declined=True)])[0]
    assert outcome.nowhere is None and outcome.further_off is True
    assert [short.happened(measure, outcome) for measure in (short.ACT, short.WORSE, short.SLOWER, short.EXPECTS)] == [None, None, None, True]
    assert short.outcomes_of([_done(1.0, "make", got=float("nan"), reward=0.1)]) == []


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


def test_how_many_it_takes_is_settled_before_any_has_come():
    size = short.enough_to_go_by(17, 23)
    assert short._found_by(size, 18 / 25, short.WRONG, (0, 0)) >= short.FOUND > short._found_by(size // 2, 18 / 25, short.WRONG, (0, 0))
    # More causes to be wrong about takes more to tell by, and what would take too many is not waited on.
    assert short.enough_to_go_by(17, 23, wrong=Fraction(1, 60)) > size
    assert short.enough_to_go_by(1, 60) == 0 and short.enough_to_go_by(0, 10) == 0
    assert 2 * short.MOST_TRIES <= OUTCOMES_KEPT, "those a change is judged by are still kept when the last of them comes"


def test_five_of_five_is_not_taken_for_always():
    size = short.enough_to_go_by(5, 5)
    if_always = next(n for n in range(1, size + 1) if short._found_by(n, 1.0, short.WRONG, (0, 0)) >= short.FOUND)
    assert if_always < size and short._found_by(if_always, 6 / 7, short.WRONG, (0, 0)) < short.FOUND


def test_what_is_held_against_is_allowed_for_having_been_picked():
    # 13 of 25 is the fewest that would be held against, so 13 says nothing but that it was: none of those since can.
    least = short.least_that_is_so(25)
    assert least == 13 and short.happens_less(13, 25, 0, 25) and not short.can_be_told(13, 25, 25, least=least)
    assert short.can_be_told(20, 25, 25, least=least) and not short.happens_less(12, 25, 0, 25, least=least)
    for since in range(26):
        assert short._as_few(18, 25, since, 25, least=0) == short._as_few(18, 25, since, 25)
        if since <= 18:
            assert short._as_few(18, 25, since, 25, least=least) >= short._as_few(18, 25, since, 25)


def _called_less(size: int, rate: float, beside: tuple[int, int], *, allowed_for: bool = True) -> float:
    """Of what is held against, exactly how often it is said to happen less where nothing changed: every way ``size`` before
    and ``size`` since could fall, by how likely each is. Nothing is drawn."""
    chance = [math.comb(size, k) * rate ** k * (1.0 - rate) ** (size - k) for k in range(size + 1)]
    least = short.least_that_is_so(size, beside)
    less = sum(chance[before] * chance[since] for before in range(least, size + 1) for since in range(size + 1)
               if short.happens_less(before, size, since, size, least=least if allowed_for else 0))
    return less / sum(chance[least:]) if least <= size else 0.0


@pytest.mark.parametrize("size", [10, 25, 40])
@pytest.mark.parametrize("beside", [(0, 0), (1, 15), (4, 30)])
def test_of_what_is_changed_no_more_than_one_in_twenty_is_called_better_for_nothing(size, beside):
    """Held against without allowing for how it was picked, one in five of what was changed was called better for nothing,
    where it was found by being worse than something else."""
    for rate in (0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9):
        assert _called_less(size, rate, beside) <= short.WRONG, rate


def test_without_allowing_for_how_it_was_picked_it_would_be_more():
    assert max(_called_less(25, rate, (1, 15), allowed_for=False) for rate in (0.1, 0.2, 0.3)) > 2 * short.WRONG


# ── each way of falling short ───────────────────────────────────────────────


def _keys(outcomes: list[Outcome]) -> list[str]:
    return [shortfall.key for shortfall in short.acts_that_fall_short(outcomes)]


def test_one_that_gets_nowhere_more_often_than_it_did_falls_short_before_it_mostly_does():
    worse = short.acts_that_fall_short(_acts("goal", [YES] * 15 + [NO, YES] * 7 + [YES]))
    assert [(s.key, s.said_by, s.beside) for s in worse] == [("worse:goal", 15, (0, 15))]
    assert worse[0].stands == pytest.approx(7 / 15)
    assert _keys(_acts("goal", [YES, YES, NO] * 10)) == [] and _keys(_acts("goal", [NO, YES] * 7 + [YES] * 16)) == []


def test_one_that_mostly_gets_nowhere_is_one_shortfall_and_not_three():
    outcomes = [Outcome(float(i), "goal", i >= 5, about="found" if i % 2 else "program") for i in range(30)]
    assert _keys(outcomes) == ["act:goal"]


def test_one_that_gets_nowhere_for_one_kind_of_thing_and_not_the_rest_falls_short_for_that_kind():
    outcomes = [Outcome(float(i), "carry_on", i % 3 == 0 and i % 2 == 0, about="found" if i % 3 == 0 else "program") for i in range(60)]
    found = short.acts_that_fall_short(outcomes)
    assert [(s.key, s.of, s.about, s.said_by, s.beside) for s in found] == [("part:carry_on:found", "carry_on", "found", 20, (0, 40))]
    assert short.happened(short.PART, Outcome(0.0, "carry_on", True, about="program"), about="found") is None
    assert _keys([Outcome(float(i), "carry_on", i % 4 == 0, about="found" if i % 3 == 0 else "program") for i in range(60)]) == []


def test_one_that_takes_longer_than_it_did_falls_short_by_those_that_got_somewhere():
    then, now = [30.0, 12.0, 57.0, 24.0, 38.0, 50.0], [145.0, 97.0, 80.0, 108.0, 138.0, 99.0]
    found = short.acts_that_fall_short([Outcome(float(i), "tell", False, took) for i, took in enumerate([*then, *now])])
    assert [(s.key, s.stands, s.said_by) for s in found] == [("slower:tell", 1.0, 6)] and found[0].mark == pytest.approx((57 + 80) / 2)
    assert _keys([Outcome(float(i), "tell", False, took) for i, took in enumerate([*now, *then])]) == [], "quicker is not slower"
    # How long it takes to get nowhere, or where it is not known, says nothing.
    assert "slower:tell" not in _keys([Outcome(float(i), "tell", i >= 6, took) for i, took in enumerate([*then, *now])])
    assert _keys([Outcome(float(i), "tell", False) for i in range(12)]) == []


def test_one_she_expects_worse_of_than_its_average_falls_short_by_what_she_expects():
    assert _keys([Outcome(float(i), "make", False, further_off=i % 5 != 4) for i in range(20)]) == ["expects:make"]
    assert _keys([Outcome(float(i), "make", False, further_off=i % 2 == 0) for i in range(20)]) == []
    assert _keys([Outcome(float(i), "make", False, further_off=i < 12) for i in range(16)]) == [], "she is getting better at it"
    found = short.acts_that_fall_short([Outcome(float(i), "make", False, further_off=True) for i in range(6)])
    assert found[0].lost_s == 0.0, "what it cost is in what she did instead, which was never seen"


def test_where_it_began_is_the_change_in_how_it_is_done_it_is_clearest_at():
    def tell(ways: str, took: list[float]) -> list[Outcome]:
        return [Outcome(float(i), "tell", False, seconds, way=way) for i, (way, seconds) in enumerate(zip(ways, took, strict=True))]

    began = short.when_it_began(short.SLOWER, tell("aaaaaaabbbbcccc", [30.0] * 7 + [99.0] * 8), mark=60.0)
    assert (began.last_before, began.first_after, began.before, began.since) == (6.0, 7.0, (0, 7), (8, 8))
    assert short.when_it_began(short.SLOWER, tell("a" * 15, [30.0] * 7 + [99.0] * 8), mark=60.0) is None, "nothing changed"
    assert short.when_it_began(short.SLOWER, tell("aaaabbbb", [30.0, 99.0] * 4), mark=60.0) is None, "no more since than before"
    assert short.when_it_began(short.SLOWER, tell("aaaaabbbbb", [99.0] * 5 + [30.0] * 5), mark=60.0) is None, "less since"
    assert short.when_it_began(short.SLOWER, [], mark=60.0) is None


@lru_cache(None)
def _sizes(failed: int, of: int, wrong: Fraction) -> int:
    return short.enough_to_go_by(failed, of, wrong=wrong)


def _came_to(pick: random.Random, rate: float, causes: int, *, changed_to: float | None = None) -> str:
    """What one made-up act comes to, from being found to its end: "better" or "not better" where it is judged, "ended"
    where measured afresh it is not so or could not be told, and "" where it is not found, so she never sets out on it."""
    came: list[bool] = []
    while "act:carry_on" not in _keys(_acts("carry_on", came)):
        if len(came) == 60:
            return ""
        came.append(pick.random() < rate)
    wrong = Fraction(str(short.WRONG)) / causes
    size = _sizes(sum(came), len(came), wrong)
    least, before = short.least_that_is_so(size), sum(pick.random() < rate for _ in range(size))
    after = rate if changed_to is None else changed_to
    if before < least or not short.can_be_told(before, size, size, wrong=wrong, least=least):
        return "ended"
    return "better" if any(short.happens_less(before, size, sum(pick.random() < after for _ in range(size)), size, wrong=wrong, least=least)
                           for _ in range(causes)) else "not better"


@pytest.mark.parametrize("causes", [1, 3])
@pytest.mark.parametrize("rate", [0.6, 0.74, 0.9])
def test_from_being_found_to_its_end_what_never_changed_is_hardly_ever_called_better(rate, causes):
    """Looked at after each outcome, against the record it was found in, it was called better 72% of the time at a rate of
    a half, and 99% with three causes."""
    pick = random.Random(17)
    judged = [came for _ in range(1500) if (came := _came_to(pick, rate, causes)) not in {"", "ended"}]
    assert len(judged) >= 300, "what is never judged says nothing"
    # Two standard errors are allowed for how many were drawn. That it is no more than WRONG is worked out above, exactly.
    assert judged.count("better") / len(judged) <= short.WRONG + 2.0 * math.sqrt(short.WRONG * (1.0 - short.WRONG) / len(judged))


def test_what_did_change_is_found_three_times_in_four_or_more():
    for rate, found in ((0.74, 0.72), (0.9, 0.87)):
        pick = random.Random(23)
        judged = [came for _ in range(800) if (came := _came_to(pick, rate, 1, changed_to=rate / 2.0)) not in {"", "ended"}]
        # Of 2,443 and 2,500 judged, 76.5% and 91.6% were. Eight hundred say either to within four in a hundred or so.
        assert judged.count("better") / len(judged) >= found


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
