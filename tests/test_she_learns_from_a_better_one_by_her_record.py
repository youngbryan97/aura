"""She learns from better ones: every judge her record shows foretells her endings better than her quick judgement,
among those she can ask, teaches; what each says is put on her scale by the same record; she fits again as what she
was told doubles; and what she learned from one of them is kept only where an examiner finds the choices it leads her
to better than hers and better than what the others taught."""
from __future__ import annotations

import math
import random

import pytest

from core.cognition.learning_from_a_better_one import (
    CHOICES_LOOKED_AT,
    ChoicesJudged,
    LearningFromABetterOne,
    the_teachers,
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


def test_every_judge_better_than_her_teaches_the_lowest_error_first():
    record = _record()
    assert the_teachers(record, "quick", {"quick", "longer", "outside"}) == ["outside", "longer"]
    # Where the world offers no other judge now, her own longer look teaches.
    assert the_teachers(record, "quick", {"quick", "longer"}) == ["longer"]
    # And nothing teaches the best of them.
    assert the_teachers(record, "outside", {"quick", "longer", "outside"}) == []


def test_each_teachers_numbers_are_on_her_scale():
    learning = LearningFromABetterOne(record=_record())
    assert learning.choose("quick", {"outside", "longer"}) == ["outside", "longer"]
    # The outside judge's scale is 40 to her 100, and its curve is steeper for it sees through less noise: one of its
    # units is worth at least 100 / 40 of hers. Her longer look's scale is hers, and steeper too.
    assert learning.units["outside"] > 2.5 and learning.units["longer"] > 1.0


def test_she_fits_again_as_what_she_was_told_doubles():
    learning = LearningFromABetterOne(record=_record())
    learning.choose("quick", {"outside"})
    learning.told(500)
    assert not learning.a_fit_is_due(1000)
    learning.told(600)
    assert learning.a_fit_is_due(1000)
    learning.to_be_tested({"outside": {"a": "judgement"}})
    learning.told(1000)
    assert not learning.a_fit_is_due(1000)
    learning.told(1200)
    assert learning.a_fit_is_due(1000)


def test_a_fit_made_another_way_than_she_fits_now_is_made_again_once_its_test_is_over():
    learning = LearningFromABetterOne(record=_record())
    learning.choose("quick", {"outside"})
    learning.told(1100)
    learning.to_be_tested({"outside": {"a": "judgement"}}, "the old way")
    learning.told(100)
    # Fitted the way she fits, nothing is due before what she was told doubles.
    assert not learning.a_fit_is_due(1000, "the old way")
    # Fitted another way, the test of what it made goes on to its end.
    assert not learning.a_fit_is_due(1000, "a new way")
    for better in (0.7, 0.8, 0.75, 0.72):
        learning.judged({"outside": (better, 0.5)}, looks=(4,))
    assert learning.testing is None and learning.tried[-1]["said"] == "kept"
    # Kept and not yet handed over, the fit waits for that too.
    assert not learning.a_fit_is_due(1000, "a new way")
    assert learning.kept() is not None
    assert learning.a_fit_is_due(1000, "a new way")
    learning.to_be_tested({"outside": {"a": "judgement"}}, "a new way")
    assert learning.fitted_at == 1200 and not learning.a_fit_is_due(1000, "a new way")
    # How it was fitted is read back as it was written, and a record that never kept it reads as unknown.
    assert LearningFromABetterOne.from_dict(learning.as_dict()).fitted_how == "a new way"
    held = learning.as_dict()
    del held["fitted_how"]
    assert LearningFromABetterOne.from_dict(held).fitted_how == ""
    # Asked with no way given, only the doubling counts, as before ways were kept.
    assert not LearningFromABetterOne.from_dict(held).a_fit_is_due(1000)


def test_a_test_of_what_was_fitted_on_half_of_what_she_was_told_gives_way_to_a_fit_on_all_of_it():
    learning = LearningFromABetterOne(record=_record())
    learning.choose("quick", {"outside"})
    learning.told(1100)
    learning.to_be_tested({"outside": {"a": "judgement"}})
    for _ in range(3):
        learning.judged({"outside": (0.6, 0.5)})
    # Told less than as much again as it was fitted on: the test goes on.
    learning.told(1000)
    assert not learning.a_test_given_way(1000) and set(learning.testing) == {"outside"}
    # As much again, but the test not yet looked at: it goes on to its first look.
    learning.told(100)
    assert not learning.a_test_given_way(1000, looks=(4, 8)) and set(learning.testing) == {"outside"}
    assert not learning.a_test_given_way(1000)
    # Looked at once and not decided: the test gives way, recorded as it stood, nothing is kept, and the fit on all
    # of it is due.
    assert learning.a_test_given_way(1000, looks=(3, 6))
    assert learning.testing is None and learning.candidates == {} and learning.kept() is None
    entry = learning.tried[-1]
    assert (entry["teacher"], entry["said"], entry["situations"], entry["judged"]) == ("outside", "given way", 1100, 3)
    assert entry["difference"] == pytest.approx(-0.1) and learning.a_fit_is_due(1000)
    # What gave way is read back as it was written.
    assert LearningFromABetterOne.from_dict(learning.as_dict()).tried[-1] == entry
    # With nothing on test, nothing gives way; a test of one situation is recorded with no error to give.
    assert not learning.a_test_given_way(1000, looks=(1, 2))
    learning.to_be_tested({"outside": {"a": "judgement"}})
    learning.judged({"outside": (0.6, 0.5)}, looks=(5,))
    learning.told(2200)
    assert learning.a_test_given_way(1000, looks=(1, 2)) and learning.tried[-1]["error"] is None


def test_a_judge_no_longer_better_teaches_no_more_and_what_it_taught_leaves_the_test():
    learning = LearningFromABetterOne(record=_record())
    learning.choose("quick", {"outside", "longer"})
    learning.told(5000)
    learning.to_be_tested({"outside": {"from": "outside"}, "longer": {"from": "longer"}})
    assert learning.choose("quick", {"longer"}) == ["longer"]
    assert set(learning.candidates) == set(learning.testing) == {"longer"} and set(learning.units) == {"longer"}
    # What she was told counts on: every judge was asked of every situation kept.
    assert learning.asked == 5000


def _tested(shifts: dict[str, float | None], seed: int = 7) -> tuple[str | None, int, LearningFromABetterOne]:
    """A test of a judgement learned from each judge in ``shifts``, whose choices the examiner finds better than hers
    by that much on average; None for choices that are always hers."""
    rng = random.Random(seed)
    learning = LearningFromABetterOne(record=_record())
    learning.choose("quick", set(shifts))
    learning.told(2000)
    learning.to_be_tested({judge: {"learned from": judge} for judge in shifts})
    said, n = None, 0
    while said is None:
        hers = rng.gauss(0.0, 50.0)
        said = learning.judged({judge: (hers if shift is None else hers + rng.gauss(shift, 20.0), hers)
                                for judge, shift in shifts.items()})
        n += 1
    return said, n, learning


def test_what_she_learned_is_kept_only_where_the_examiner_finds_her_choices_better():
    said, n, learning = _tested({"outside": 4.0})
    assert said == "kept" and learning.kept() == ("outside", {"learned from": "outside"}) and learning.kept() is None
    said, n, learning = _tested({"outside": -4.0})
    assert said == "not kept" and learning.candidates == {} and learning.kept() is None
    said, n, learning = _tested({"outside": None})
    assert said == "not kept" and n == 2000 and learning.tried[-1]["alike"] == 2000


def test_of_several_on_test_the_one_whose_choices_were_judged_best_is_kept():
    """Both pass at the first look; the one whose choices the examiner judged better is kept, whichever is first."""
    said, n, learning = _tested({"longer": 5.0, "outside": 8.0})
    assert said == "kept" and n == CHOICES_LOOKED_AT[0] and learning.kept()[0] == "outside"
    assert all(entry["difference"] < 0 and -entry["difference"] / entry["error"] > entry["bound"]
               for entry in learning.tried)
    verdicts = {entry["teacher"]: entry["said"] for entry in learning.tried}
    assert verdicts == {"longer": "not kept", "outside": "kept"}
    assert all(entry["on_test"] == 2 for entry in learning.tried)


def test_a_situation_that_leaves_one_on_test_out_is_not_counted():
    learning = LearningFromABetterOne(record=_record())
    learning.choose("quick", {"outside", "longer"})
    learning.to_be_tested({"outside": 1, "longer": 2})
    assert learning.judged({"outside": (1.0, 0.0)}) is None
    assert all(choices.differences == [] for choices in learning.testing.values())


def test_a_test_looked_at_four_times_keeps_what_is_no_better_seldom():
    """Looked at four times against the bound for those looks, one judgement no better than hers is kept about one
    time in forty, and so is one of two judgements no better; looked at after every situation against two standard
    errors, one judgement is kept far more often."""
    kept_one = sum(_tested({"outside": 0.0}, seed)[0] == "kept" for seed in range(200))
    kept_of_two = sum(_tested({"outside": 0.0, "longer": 0.0}, seed)[0] == "kept" for seed in range(200))
    every_look = 0
    for seed in range(200):
        rng, choices = random.Random(seed), ChoicesJudged()
        for n in range(CHOICES_LOOKED_AT[-1]):
            hers = rng.gauss(0.0, 50.0)
            choices.judged(hers + rng.gauss(0.0, 20.0), hers)
            if n >= 10 and choices.compared().better:
                every_look += 1
                break
    assert kept_one <= 12 and kept_of_two <= 12 and every_look > 4 * max(1, kept_one)


def test_the_bound_rises_with_the_judgements_on_test():
    learning = LearningFromABetterOne(record=_record())
    learning.choose("quick", {"outside", "longer"})
    learning.to_be_tested({"outside": 1})
    one = learning.bound()
    learning.to_be_tested({"outside": 1, "longer": 2})
    assert learning.bound() > one > 2.0


def test_with_no_better_judge_on_her_record_she_learns_from_nobody():
    rng = random.Random(4)
    record = WhoJudgesBetter()
    for u in range(80):
        standing = rng.gauss(0.0, 1.0)
        record.heard(u, {"quick": 100 * standing, "outside": 100 * (standing + rng.gauss(0.0, 2.0))})
        record.came_to(u, 1.0 if standing > 0 else 0.0)
    learning = LearningFromABetterOne(record=record)
    assert learning.choose("quick", {"outside"}) == []
    learning.told(10_000)
    assert not learning.a_fit_is_due(1)


def test_what_she_has_of_it_is_kept_and_read_back():
    learning = LearningFromABetterOne(record=_record(undertakings=40))
    learning.choose("quick", {"outside", "longer"})
    learning.told(30)
    again = LearningFromABetterOne.from_dict(learning.as_dict())
    assert (again.teachers, again.units, again.asked) == (learning.teachers, learning.units, learning.asked)
    learning.to_be_tested({"outside": {"a": [1.0, 2.0]}})
    learning.testing["outside"].by = "an examiner"
    learning.judged({"outside": (3.0, 1.0)})
    again = LearningFromABetterOne.from_dict(learning.as_dict())
    assert again.candidates == {"outside": {"a": [1.0, 2.0]}}
    assert again.testing["outside"].differences == [2.0] and again.testing["outside"].by == "an examiner"
    learning.chosen = ("outside", {"a": 1})
    assert LearningFromABetterOne.from_dict(learning.as_dict()).chosen == ("outside", {"a": 1})
    assert LearningFromABetterOne.from_dict(None).teachers == []


def test_what_was_kept_when_one_teacher_taught_at_a_time_is_read_as_that_teachers():
    held = {"record": _record(undertakings=20).as_dict(), "teacher": "outside", "units": 2.5, "asked": 7,
            "fitted_at": 5, "tried": [{"said": "not kept"}], "candidate": {"a": 1},
            "testing": {"differences": [0.5, -0.25], "alike": 1}}
    again = LearningFromABetterOne.from_dict(held)
    assert again.teachers == ["outside"] and again.units == {"outside": 2.5} and again.asked == 7
    assert again.candidates == {"outside": {"a": 1}} and again.testing["outside"].differences == [0.5, -0.25]
    assert LearningFromABetterOne.from_dict({**held, "teacher": None, "candidate": None}).testing is None
