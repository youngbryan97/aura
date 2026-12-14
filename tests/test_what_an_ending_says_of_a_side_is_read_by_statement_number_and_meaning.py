"""Terminal observations transfer by grammatical and score relations."""
from __future__ import annotations

from fractions import Fraction

import pytest

import core.skills.screen_pursuit_what_a_window_says_at_an_end as ends


@pytest.fixture(autouse=True)
def own_record(tmp_path, monkeypatch):
    monkeypatch.setenv("AURA_STATE_ROOT", str(tmp_path))

    def no_model(*_args, **_kwargs):
        raise AssertionError("her model is not asked how it ended")

    monkeypatch.setattr("core.cognition.what_things_are.asked_patiently", no_model)
    monkeypatch.setattr("core.epistemics.what_her_record_refutes.how_far_each_follows", no_model)


def _lost(app: str, words: list[str], end: str = "second won", times: int = 2) -> None:
    for _ in range(times):
        ends.noted(app, words, end)


QUIZ = ["Team Red", "Team Blue", "Question 1 of 10"]


def test_a_statement_of_one_named_side_is_read_of_the_other_before_she_has_seen_that_side_win() -> None:
    _lost("quiz", ["Team Blue wins!", "Thanks for playing!"])
    assert ends.said("quiz", ["Team Red wins!", "Thanks for playing!"], named=QUIZ) == ("first won", "Team Red wins!")
    assert ends.said("quiz", ["Team Blue wins!"], named=QUIZ)[0] == "second won"
    # Words that name no side say nothing while every ending she has seen was of one kind.
    assert ends.said("quiz", ["Thanks for playing!"], named=QUIZ) == ("", "")


def test_a_statement_of_one_reading_it_is_read_without_a_name() -> None:
    _lost("cards", ["CPU won the war!"], end="second won")
    assert ends.said("cards", ["You won the war!"], named=["You", "CPU", "Flip"])[0] == "first won"


def test_a_number_for_each_named_side_is_read_by_which_is_more_whichever_side_is_named_first() -> None:
    match = ["Home", "Away", "Q1 12:00"]
    _lost("match", ["Final: Away 110, Home 98"])
    assert ends.said("match", ["Final: Home 101, Away 95"], named=match)[0] == "first won"
    assert ends.said("match", ["Final: Away 120, Home 99"], named=match)[0] == "second won"
    # Where one side's number being more has only ever come with a win, the same numbers say neither won.
    assert ends.said("match", ["Final: Home 99, Away 99"], named=match)[0] == "drawn"


def test_more_is_not_assumed_to_be_the_one_who_won() -> None:
    # A side with the fewer strokes won, every time she has seen it.
    rounds = ["Ana", "Bo", "Hole 1"]
    _lost("strokes", ["Strokes: Ana 72, Bo 70"])
    assert ends.said("strokes", ["Strokes: Ana 69, Bo 71"], named=rounds)[0] == "first won"
    assert ends.said("strokes", ["Strokes: Ana 75, Bo 68"], named=rounds)[0] == "second won"


def test_numbers_named_by_their_place_alone_are_read_by_their_place() -> None:
    _lost("plain", ["0-1", "New round"])
    assert ends.said("plain", ["1-0", "New round"])[0] == "first won"
    assert ends.said("plain", ["1/2-1/2", "New round"])[0] == "drawn"


def test_numbers_that_came_with_one_ending_either_way_round_say_nothing() -> None:
    # A running count shown whoever won: once more on one side, once on the other, both at her losses.
    ends.noted("count", ["7 - 4"], "second won")
    ends.noted("count", ["7 - 4"], "second won")
    ends.noted("count", ["3 - 8"], "second won")
    ends.noted("count", ["3 - 8"], "second won")
    assert ends.said("count", ["5 - 2"]) == ("", "")


def test_which_is_more_is_worked_out_on_her_floor(monkeypatch) -> None:
    import core.cognition.the_floor_she_stands_on as floor

    ran = []
    real_run = floor.run

    def counted(code, *args, **kwargs):
        ran.append(code)
        return real_run(code, *args, **kwargs)

    monkeypatch.setattr(floor, "run", counted)
    assert ends._which_is_more(Fraction(1, 2), Fraction(1, 2)) == 0
    assert ends._which_is_more(Fraction(3), Fraction(1, 2)) == 1
    assert ends._which_is_more(Fraction(-2), Fraction(7, 3)) == -1
    assert len(ran) == 3


def test_a_predicate_transfers_by_inflection_without_a_model():
    _lost("quiz", ["Team Blue won!"])
    assert ends.said("quiz", ["Team Red wins!"], named=QUIZ) == ("first won", "Team Red wins!")


@pytest.mark.parametrize("near", [
    "Team Red did not win!",
    "Team Red might win!",
    "Team Red wins if Team Blue retires.",
    "“Team Red wins!”",
])
def test_a_modified_assertion_cannot_inherit_an_outcome(near):
    _lost("quiz", ["Team Blue wins!"])
    assert ends.said("quiz", [near], named=QUIZ) == ("", "")


def test_an_unestablished_statement_leaves_the_outcome_open():
    _lost("fleet", ["Your fleet was destroyed"])
    assert ends.said("fleet", ["Enemy fleet was sunk"],
                     named=["Your fleet", "Enemy fleet", "Fire"]) == ("", "")


def test_conflict_within_a_single_reader_cannot_be_discarded():
    _lost("quiz", ["Team Blue wins!", "Final: Team Red 1, Team Blue 3"])
    assert ends.said("quiz", ["Team Red wins!", "Team Blue wins!", "Final: Team Red 3, Team Blue 1"],
                     named=QUIZ) == ("", "")


def test_disagreement_between_statement_and_numbers_keeps_the_outcome_open():
    _lost("quiz", ["Team Blue wins!", "Final: Team Red 1, Team Blue 3"])
    assert ends.said("quiz", ["Team Red wins!", "Final: Team Red 1, Team Blue 4"], named=QUIZ) == ("", "")


@pytest.mark.parametrize("run", ["Home 2, Home 1", "Home 2, 1", "Home and Away 2, Home 1"])
def test_two_numbers_with_one_or_ambiguous_owners_cannot_be_read_by_position(run):
    assert ends.numbers_of_two(run, {"home": ("home",), "away": ("away",)}) is None
