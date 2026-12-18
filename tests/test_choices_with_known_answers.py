"""The bench of choices with known answers scores any chooser on any situations: here, roads to a place, whose worth is
minutes saved, with no game in them."""
import itertools

import pytest

from core.cognition.choices_with_known_answers import (
    Answer,
    Case,
    kind_of,
    put_to,
    rank_agreement,
    regret,
)

ROADS = [
    Case("town", {"ring": 10.0, "high street": 2.0, "lanes": 0.0}, glance={"ring": 9.0, "high street": 3.0}, name="clear"),
    Case("bridge", {"north": 5.0, "south": 4.5}, glance={"north": 5.0, "south": 4.0}, name="close"),
    Case("hill", {"over": -6.0, "round": 3.0}, glance={"over": 8.0, "round": 1.0}, name="trap"),
]


def test_each_case_is_clear_close_or_a_trap_by_the_margin_given():
    assert [kind_of(case, close=1.0) for case in ROADS] == ["clear", "close", "trap"]
    # With a margin finer than the bridge's half minute, the bridge is clear too.
    assert kind_of(ROADS[1], close=0.25) == "clear"


def test_a_choice_costs_what_the_best_is_worth_beyond_it_and_an_unknown_option_counts_as_the_worst():
    assert regret(ROADS[0], "ring") == 0.0
    assert regret(ROADS[0], "lanes") == 10.0
    assert regret(ROADS[0], "a road nobody worked out") == 10.0


def test_ranks_alike_is_one_for_the_same_order_and_minus_one_for_the_reverse():
    worth = {"a": 3.0, "b": 2.0, "c": 1.0}
    assert rank_agreement({"a": 30.0, "b": 20.0, "c": 10.0}, worth) == pytest.approx(1.0)
    assert rank_agreement({"a": 1.0, "b": 2.0, "c": 3.0}, worth) == pytest.approx(-1.0)
    assert rank_agreement({"a": 1.0}, worth) is None


def test_a_chooser_that_takes_the_first_look_falls_into_the_trap_and_is_scored_for_it():
    by_glance = {case.situation: case for case in ROADS}

    def first_look(situation, _budget):
        case = by_glance[situation]
        return Answer(max(case.glance, key=case.glance.__getitem__), sure=1.0, worth=case.glance)

    (scored,) = put_to(ROADS, first_look, [1.0], close=1.0, costly=5.0)
    assert scored.cases == 3
    assert scored.by_kind["trap"]["regret"] == 9.0
    assert scored.by_kind["clear"]["regret"] == 0.0
    assert scored.by_kind["close"]["best"] == 1.0
    assert scored.costly == pytest.approx(1 / 3)
    assert scored.regret == pytest.approx(3.0)
    # Sure every time and wrong once in three: the Brier score is a third.
    assert scored.brier == pytest.approx(1 / 3)


def test_asked_twice_a_chooser_that_changes_its_mind_shows_its_noise():
    flips = itertools.cycle([0, 1])

    def unsteady(situation, _budget):
        options = sorted(next(c for c in ROADS if c.situation == situation).worth)
        return Answer(options[next(flips) % len(options)])

    (scored,) = put_to(ROADS, unsteady, [1.0], close=1.0, costly=5.0, twice=True)
    assert scored.differs_when_asked_again == 1.0
    assert scored.regret_differs_by > 0.0


def test_each_budget_is_scored_on_its_own():
    def better_with_time(situation, budget):
        case = next(c for c in ROADS if c.situation == situation)
        look = case.worth if budget >= 10 else case.glance
        return Answer(max(look, key=look.__getitem__), seconds=budget)

    quick, slow = put_to(ROADS, better_with_time, [0.1, 10.0], close=1.0, costly=5.0)
    assert quick.regret > slow.regret == 0.0
    assert (quick.budget, slow.budget, slow.seconds) == (0.1, 10.0, 10.0)


def test_margins_must_make_sense():
    with pytest.raises(ValueError):
        put_to(ROADS, lambda s, b: Answer("ring"), [1.0], close=1.0, costly=0.0)


def test_choosing_outside_the_legal_options_cannot_tie_for_best():
    tied = Case("roads", {"left": 4.0, "right": 4.0})
    (scored,) = put_to([tied], lambda *_: Answer("closed road", sure=1.0), [1], close=0.5, costly=2)
    assert scored.regret == 0.0
    assert scored.best == 0.0 and scored.costly == 1.0 and scored.brier == 1.0
    assert scored.outside_options == 1 and scored.by_kind["close"]["outside_options"] == 1
