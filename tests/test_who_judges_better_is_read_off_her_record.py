"""Which judge of her situations is the better one is read off her own record: what each judge said beside what the
undertakings came to, never what a judge is called."""
from __future__ import annotations

import math
import random

import pytest

from core.cognition.who_judges_better import Compared, WhoJudgesBetter


def _record(seed: int = 1, undertakings: int = 300, *, names=("clear", "blurred"), forced: bool = False):
    """Undertakings whose ending follows a hidden standing: one judge sees the standing nearly as it is, the other
    through a great deal of noise, on a scale three times as wide."""
    rng = random.Random(seed)
    record = WhoJudgesBetter()
    for u in range(undertakings):
        standing = rng.gauss(0.0, 1.0)
        outcome = 1.0 if rng.random() < 1.0 / (1.0 + math.exp(-2.0 * standing)) else 0.0
        for _ in range(6):
            seen = standing + rng.gauss(0.0, 0.2)
            clear = 100.0 * seen
            if forced and abs(seen) > 2.2:
                clear = math.copysign(999_999.0, seen)
            record.heard(u, {names[0]: clear, names[1]: 300.0 * (standing + rng.gauss(0.0, 1.5))})
        record.came_to(u, outcome)
    return record


def test_the_judge_that_foretold_the_endings_is_the_better_one():
    record = _record()
    better = record.better_than("blurred")
    assert [name for name, _ in better] == ["clear"]
    assert better[0][1].difference < 0
    assert record.better_than("clear") == []


def test_what_a_judge_is_called_changes_nothing():
    one = _record(names=("clear", "blurred")).compared("clear", "blurred")
    two = _record(names=("zzz", "aaa")).compared("zzz", "aaa")
    assert one.difference == pytest.approx(two.difference)
    assert one.error == pytest.approx(two.error)


def test_a_few_numbers_for_a_forced_end_do_not_bend_a_judge_flat():
    """A search that sees a forced end says so with the largest number it has. Held within the judge's own far-out
    fences, the judge's error is as it was without them."""
    plain = _record(forced=False)
    forced = _record(forced=True)
    error_plain = sum(plain.errors("clear").values()) / len(plain.errors("clear"))
    error_forced = sum(forced.errors("clear").values()) / len(forced.errors("clear"))
    assert error_forced < error_plain * 1.05
    assert [name for name, _ in forced.better_than("blurred")] == ["clear"]


def test_a_teachers_numbers_are_put_on_her_scale_by_what_her_record_shows_each_is_worth():
    rng = random.Random(3)
    record = WhoJudgesBetter()
    for u in range(400):
        standing = rng.gauss(0.0, 1.0)
        outcome = 1.0 if rng.random() < 1.0 / (1.0 + math.exp(-2.0 * standing)) else 0.0
        for _ in range(4):
            seen = standing + rng.gauss(0.0, 0.1)
            record.heard(u, {"hers": 100.0 * seen, "teacher": 250.0 * seen})
        record.came_to(u, outcome)
    # One of the teacher's units is worth 100 / 250 of hers.
    assert record.on_the_scale_of("teacher", "hers") == pytest.approx(0.4, rel=0.03)


def test_where_every_undertaking_ended_alike_no_judge_is_better():
    """Against a player who beats her every game, no judgement foretells anything: every judge reads alike."""
    rng = random.Random(5)
    record = WhoJudgesBetter()
    for u in range(60):
        standing = rng.gauss(0.0, 1.0)
        record.heard(u, {"clear": 100 * standing, "blurred": 300 * (standing + rng.gauss(0, 1.5))})
        record.came_to(u, 0.0)
    assert record.better_than("blurred") == []
    assert record.better_than("clear") == []
    assert record.on_the_scale_of("clear", "blurred") is None


def test_too_few_undertakings_decide_nothing():
    record = _record(undertakings=1)
    assert record.compared("clear", "blurred") == Compared(0.0, math.inf, 0)
    assert not record.compared("clear", "blurred").better


def test_the_record_is_kept_and_read_back_whole():
    record = _record(undertakings=40)
    again = WhoJudgesBetter.from_dict(record.as_dict())
    assert again.ended == record.ended
    assert again.compared("clear", "blurred") == record.compared("clear", "blurred")
    assert WhoJudgesBetter.from_dict(None).judges() == []


def test_a_judgement_is_read_as_the_chance_it_has_turned_out_worth():
    """The endings followed a hidden standing at 1 / (1 + e^(-2 x standing)), and the clear judge said a hundred for
    each unit of standing: its hundred is read as about what a standing of one came to."""
    record = _record(forced=True)
    chance = record.chance("clear")
    assert chance(0.0) == pytest.approx(0.5, abs=0.06)
    assert chance(100.0) == pytest.approx(1.0 / (1.0 + math.exp(-2.0)), abs=0.06)
    # A forced end is read as near certain, and counts for no more than certain.
    assert 0.99 < chance(999_999.0) <= 1.0 and 0.0 <= chance(-999_999.0) < 0.01


def test_a_judge_whose_numbers_go_against_the_endings_is_read_as_no_chance_at_all():
    rng = random.Random(5)
    record = WhoJudgesBetter()
    for u in range(200):
        standing = rng.gauss(0.0, 1.0)
        record.heard(u, {"against": -100.0 * standing})
        record.came_to(u, 1.0 if standing > 0 else 0.0)
    assert record.chance("against") is None
    assert WhoJudgesBetter().chance("against") is None


def test_held_out_scores_do_not_change_a_peers_calibration():
    record = _record(undertakings=30)
    original = record.errors("clear", among=("blurred",))[0]
    # Undertakings 0 and 10 share a held-out fold. Its score distribution is
    # unseen when fitting both the curve and the clipping limits for case 0.
    for _ in range(500):
        record.heard(10, {"clear": 5000.0, "blurred": 100.0})
    assert record.errors("clear", among=("blurred",))[0] == original


def test_unmatched_observations_do_not_change_comparison_or_scale():
    record = _record(undertakings=30)
    original = record.compared("clear", "blurred")
    scale = record.on_the_scale_of("clear", "blurred")
    for _ in range(500):
        record.heard(10, {"clear": 5000.0})
    assert record.compared("clear", "blurred") == original
    assert record.on_the_scale_of("clear", "blurred") == scale
