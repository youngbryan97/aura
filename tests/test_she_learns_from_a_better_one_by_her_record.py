"""She learns from a better one: the teacher is the judge her record shows foretells her endings best, among those
she can ask; what it says is put on her scale by the same record; she fits again as what she was told doubles; and
what she learned is kept only where the teacher judges the choices it leads her to as better."""
from __future__ import annotations

import math
import random

import pytest

from core.cognition.learning_from_a_better_one import (
    ChoicesJudged,
    LearningFromABetterOne,
    the_teacher,
)
from core.cognition.who_judges_better import WhoJudgesBetter

pytestmark = pytest.mark.unit


def _record(seed: int = 2, undertakings: int = 300) -> WhoJudgesBetter:
    """Her quick look sees each situation's standing through much noise, her longer look through less, and an outside
    judge through least, on a scale of its own."""
    rng = random.Random(seed)
    record = WhoJudgesBetter()
    for u in range(undertakings):
        standing = rng.gauss(0.0, 1.0)
        outcome = 1.0 if rng.random() < 1.0 / (1.0 + math.exp(-2.0 * standing)) else 0.0
        for _ in range(5):
            record.heard(u, {"quick": 100.0 * (standing + rng.gauss(0.0, 1.2)),
                             "longer": 100.0 * (standing + rng.gauss(0.0, 0.6)),
                             "outside": 40.0 * (standing + rng.gauss(0.0, 0.2))})
        record.came_to(u, outcome)
    return record


def test_the_teacher_is_the_best_on_her_record_of_those_she_can_ask():
    record = _record()
    assert the_teacher(record, "quick", {"quick", "longer", "outside"})[0] == "outside"
    # Where the world offers no other judge now, her own longer look is the better one.
    assert the_teacher(record, "quick", {"quick", "longer"})[0] == "longer"
    # And nothing teaches the best of them.
    assert the_teacher(record, "outside", {"quick", "longer", "outside"}) is None


def test_a_chosen_teachers_numbers_are_on_her_scale():
    learning = LearningFromABetterOne(record=_record())
    assert learning.choose("quick", {"outside", "longer"}) == "outside"
    # The outside judge's scale is 40 to her 100, and its curve is steeper for it sees through less noise: one of its
    # units is worth at least 100 / 40 of hers.
    assert learning.units > 2.5


def test_she_fits_again_as_what_she_was_told_doubles():
    learning = LearningFromABetterOne(record=_record())
    learning.choose("quick", {"outside"})
    learning.told(500)
    assert not learning.a_fit_is_due(1000)
    learning.told(600)
    assert learning.a_fit_is_due(1000)
    learning.to_be_tested({"a": "judgement"})
    learning.told(1000)
    assert not learning.a_fit_is_due(1000)
    learning.told(1200)
    assert learning.a_fit_is_due(1000)


def test_a_new_teacher_starts_the_count_again():
    learning = LearningFromABetterOne(record=_record())
    learning.choose("quick", {"longer"})
    learning.told(5000)
    learning.choose("quick", {"longer", "outside"})
    assert learning.teacher == "outside" and learning.asked == 0


def _tested(shift: float, seed: int = 7) -> tuple[str | None, int, LearningFromABetterOne]:
    rng = random.Random(seed)
    learning = LearningFromABetterOne(record=_record())
    learning.choose("quick", {"outside"})
    learning.told(2000)
    learning.to_be_tested({"a": "judgement"})
    said, n = None, 0
    while said is None:
        hers = rng.gauss(0.0, 50.0)
        said = learning.judged(hers if shift is None else hers + rng.gauss(shift, 20.0), hers)
        n += 1
    return said, n, learning


def test_what_she_learned_is_kept_only_where_the_teacher_finds_her_choices_better():
    said, n, learning = _tested(4.0)
    assert said == "kept" and learning.kept() == {"a": "judgement"} and learning.kept() is None
    said, n, learning = _tested(-4.0)
    assert said == "not kept" and learning.candidate is None
    said, n, learning = _tested(None)
    assert said == "not kept" and n == 2000 and learning.tried[-1]["alike"] == 2000


def test_a_test_looked_at_four_times_keeps_what_is_no_better_seldom():
    """Looked at four times against Pocock's bound, a judgement no better than hers is kept about one time in forty;
    looked at after every situation against two standard errors, far more often."""
    kept = sum(_tested(0.0, seed)[0] == "kept" for seed in range(200))
    every_look = 0
    for seed in range(200):
        rng, choices = random.Random(seed), ChoicesJudged()
        for n in range(2000):
            hers = rng.gauss(0.0, 50.0)
            choices.judged(hers + rng.gauss(0.0, 20.0), hers)
            if n >= 10 and choices.compared().better:
                every_look += 1
                break
    assert kept <= 12 and every_look > 4 * kept


def test_with_no_better_judge_on_her_record_she_learns_from_nobody():
    rng = random.Random(4)
    record = WhoJudgesBetter()
    for u in range(80):
        standing = rng.gauss(0.0, 1.0)
        record.heard(u, {"quick": 100 * standing, "outside": 100 * (standing + rng.gauss(0.0, 2.0))})
        record.came_to(u, 1.0 if standing > 0 else 0.0)
    learning = LearningFromABetterOne(record=record)
    assert learning.choose("quick", {"outside"}) is None
    learning.told(10_000)
    assert not learning.a_fit_is_due(1)


def test_what_she_has_of_it_is_kept_and_read_back():
    learning = LearningFromABetterOne(record=_record(undertakings=40))
    learning.choose("quick", {"outside", "longer"})
    learning.told(30)
    again = LearningFromABetterOne.from_dict(learning.as_dict())
    assert (again.teacher, again.units, again.asked) == (learning.teacher, learning.units, learning.asked)
    learning.to_be_tested({"a": [1.0, 2.0]})
    learning.judged(3.0, 1.0)
    again = LearningFromABetterOne.from_dict(learning.as_dict())
    assert again.candidate == {"a": [1.0, 2.0]} and again.testing.differences == [2.0]
    assert LearningFromABetterOne.from_dict(None).teacher is None


def test_a_teacher_stays_until_another_is_shown_better_than_it():
    """Two judges about as good trade the lowest error back and forth; the teacher she has stays. One far better
    takes its place."""
    rng = random.Random(9)
    record = WhoJudgesBetter()
    for u in range(300):
        standing = rng.gauss(0.0, 1.0)
        outcome = 1.0 if rng.random() < 1.0 / (1.0 + math.exp(-2.0 * standing)) else 0.0
        for _ in range(5):
            record.heard(u, {"quick": 100.0 * (standing + rng.gauss(0.0, 1.2)),
                             "one": 100.0 * (standing + rng.gauss(0.0, 0.40)),
                             "another": 100.0 * (standing + rng.gauss(0.0, 0.38)),
                             "far better": 100.0 * (standing + rng.gauss(0.0, 0.02))})
        record.came_to(u, outcome)
    learning = LearningFromABetterOne(record=record)
    assert learning.choose("quick", {"one"}) == "one"
    assert learning.choose("quick", {"one", "another"}) == "one"
    assert learning.choose("quick", {"one", "another", "far better"}) == "far better"
