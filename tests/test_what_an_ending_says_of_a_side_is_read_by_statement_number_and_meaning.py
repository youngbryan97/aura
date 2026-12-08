"""How a two-sided task ended is read from what a window's words say of a side, before endings of two kinds have been
seen (core/skills/screen_pursuit_what_a_window_says_at_an_end.py): as a statement like one in her record, as a number for
each side compared on her floor, and by what it means to her inference reader.

LIVE 7 December 2026 she lost to Stockfish, En Croissant read "0-1" and "Black wins" beside the board, and she could not
read it: every ending her rules had settled was a loss, and words were read only once endings of two kinds had been seen.
Nothing here is of a board or a game in particular: the worlds are a quiz, a match with a score, a duel and a fleet.
"""
from __future__ import annotations

from fractions import Fraction

import pytest

import core.skills.screen_pursuit_what_a_window_says_at_an_end as ends


@pytest.fixture(autouse=True)
def own_record(tmp_path, monkeypatch):
    monkeypatch.setenv("AURA_STATE_ROOT", str(tmp_path))
    ends._BORNE_OUT.clear()

    def no_model(*_args, **_kwargs):
        raise AssertionError("her model is not asked how it ended")

    monkeypatch.setattr("core.cognition.what_things_are.asked_patiently", no_model)


def _lost(app: str, words: list[str], end: str = "second won", times: int = 2) -> None:
    for _ in range(times):
        ends.noted(app, words, end)


def _reader(monkeypatch, table: dict[tuple[str, str], float]) -> list[tuple[str, tuple[str, ...]]]:
    """Her inference reader, as a table of how far each run bears out each sentence; 0 for what it does not hold."""
    asked: list[tuple[str, tuple[str, ...]]] = []

    def how_far_each_follows(premise: str, hypotheses: list[str]) -> list[float]:
        asked.append((premise, tuple(hypotheses)))
        return [table.get((premise, one), 0.0) for one in hypotheses]

    monkeypatch.setattr("core.epistemics.what_her_record_refutes.how_far_each_follows", how_far_each_follows)
    return asked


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


FLEET = ["Your fleet", "Enemy fleet", "Fire"]


def test_a_statement_never_seen_is_read_by_what_it_means_of_the_side_it_names(monkeypatch) -> None:
    asked = _reader(monkeypatch, {
        ("Your fleet was destroyed", "Your fleet lost."): 0.95,
        ("Your fleet was destroyed", "Your fleet won."): -0.9,
        ("Enemy fleet was sunk", "Enemy fleet lost."): 0.9,
        ("Enemy fleet was sunk", "Enemy fleet won."): -0.9,
    })
    _lost("fleet", ["Your fleet was destroyed", "Play again"])
    assert ends.said("fleet", ["Enemy fleet was sunk", "Play again"], named=FLEET) == ("first won", "Enemy fleet was sunk")
    # Her reader was asked what the words bear out; it was not asked who won.
    assert ("Enemy fleet was sunk", ("Enemy fleet won.", "Enemy fleet lost.", ends.NOBODY)) in asked


def test_an_ending_no_side_is_named_in_is_read_as_neither_by_what_it_means(monkeypatch) -> None:
    _reader(monkeypatch, {
        ("Your fleet was destroyed", "Your fleet lost."): 0.95,
        ("Both fleets were lost", ends.NOBODY): 0.8,
    })
    _lost("fleet", ["Your fleet was destroyed", "Play again"])
    assert ends.said("fleet", ["Both fleets were lost", "Play again"], named=FLEET)[0] == "drawn"


def test_her_reader_must_be_surer_than_it_was_of_a_reading_her_record_shows_wrong(monkeypatch) -> None:
    table = {
        ("Your fleet was destroyed", "Your fleet lost."): 0.95,
        # A button's words, seen at her losses, read by her reader as nobody winning: a wrong reading, this sure.
        ("Play again", ends.NOBODY): 0.6,
        ("The battle is over", ends.NOBODY): 0.5,
    }
    _reader(monkeypatch, table)
    _lost("fleet", ["Your fleet was destroyed", "Play again"])
    assert ends.said("fleet", ["The battle is over"], named=FLEET) == ("", "")
    table[("The battle is over", ends.NOBODY)] = 0.7
    ends._BORNE_OUT.clear()
    assert ends.said("fleet", ["The battle is over"], named=FLEET)[0] == "drawn"


def test_what_an_ending_is_made_of_and_nothing_more_takes_no_side_by_itself(monkeypatch) -> None:
    _reader(monkeypatch, {
        ("Morgana has fallen", "Morgana lost."): 0.9,
        ("Both wizards have fallen", "Wizards lost."): 0.9,
        ("Both wizards have fallen", ends.NOBODY): 0.3,
    })
    _lost("duel", ["Morgana has fallen"])
    # "Both wizards" is neither side the window named; what the reader is surest of is said of it, so the run says
    # nothing, and the weaker reading beside it is not taken instead.
    assert ends.said("duel", ["Both wizards have fallen"], named=["Morgana", "Elric", "Cast"]) == ("", "")


def test_without_her_record_her_reader_reads_nothing(monkeypatch) -> None:
    _reader(monkeypatch, {("It's a tie", ends.NOBODY): 0.99})
    assert ends.said("new", ["It's a tie"], named=QUIZ) == ("", "")


def test_readings_that_disagree_give_no_ending(monkeypatch) -> None:
    _reader(monkeypatch, {
        ("Team Blue wins!", "Team Blue won."): 0.9,
        ("Final: Team Red 3, Team Blue 1", "Team Red won."): 0.0,
    })
    _lost("quiz", ["Team Blue wins!", "Final: Team Red 1, Team Blue 3"])
    # The statement says the first side won and the numbers say the second did.
    assert ends.said("quiz", ["Team Red wins!", "Final: Team Red 1, Team Blue 4"], named=QUIZ) == ("", "")


def test_where_her_reader_cannot_be_had_the_other_readings_still_read() -> None:
    # The suite's reader is never loaded (tests/conftest.py): statements and numbers read as before.
    _lost("quiz", ["Team Blue wins!", "0-1"])
    assert ends.said("quiz", ["Team Red wins!", "1-0"], named=QUIZ)[0] == "first won"
