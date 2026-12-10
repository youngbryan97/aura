"""A game of pieces on a board of squares is read from its rules into the game piece of her engine (core/making/pieces/game.js),
and nothing of it is a game she was given.

Bryan, 9 December 2026: "those kits should be general. i didnt really want them of specific games. the idea is to be able to
build ANYTHING". The board kit held four games and read what was asked as the nearest of them: a chess explorer was built as
tiles to slide. Her reader (core/making/what_a_board_game_is.py) reads who plays, what is put down, how each kind of piece moves
and takes, where it begins and how it ends, each by entailment from a plain sentence of play, and names what it cannot read.
Her entailment reader is stood in for here; the grammar is her own.
"""
from __future__ import annotations

import asyncio

import pytest

from core.making import maker
from core.making import what_a_board_game_is as board_game
from core.making.design import Design
from core.making.kits import GAME, IN_TURNS, KITS, GameCourse, game_controls, kit_named
from core.understanding.workbench import Work


@pytest.fixture
def follows(monkeypatch):
    """Her entailment reader, stood in for: a hypothesis follows from a premise where the words beside each other in the list
    are in the premise and in the hypothesis."""
    from core.epistemics import what_her_record_refutes

    pairs: list[tuple[str, str]] = []

    def how_likely_each_follows(premise, hypotheses):
        return [0.9 if any(a in premise.lower() and b in h.lower() for a, b in pairs) else 0.1 for h in hypotheses]

    monkeypatch.setattr(what_her_record_refutes, "how_likely_each_follows", how_likely_each_follows)
    return pairs


def test_a_game_of_putting_pieces_down_is_read_with_its_board_and_its_end(follows):
    follows += [("two players", "two players play"), ("placing", "places a new piece"), ("7 by 7", "the board is 7 by 7."),
                ("five in a row", "gets 5 of their pieces in a row")]
    got = board_game.read("Two players take turns placing stones on a 7x7 board; five in a row wins.")
    assert got.gaps == [] and got.course is not None
    course = got.course
    assert (course["columns"], course["rows"], course["sides"]) == (7, 7, 2), "a size written 7x7 is read as 7 by 7"
    assert course["adds"] == [{"kind": "piece"}] and course["ends"] == [{"when": "line", "n": 5, "then": "wins"}]
    assert GameCourse.model_validate(course).columns == 7, "what is read is what the game piece takes"


def test_a_piece_is_read_a_clause_at_a_time_so_how_it_moves_and_how_it_takes_stay_apart(follows):
    """Read whole, "steps forward and captures diagonally forward" bore out moving diagonally (0.98) and not moving forward
    (0.01), 9 December 2026. Each clause is its own sentence with the kind doing it, read first for whether it is how it takes."""
    follows += [("5 by 5", "the board is 5 by 5."),
                ("steps one square forward", "moves one square forward."),
                ("captures one square diagonally", "captures an opponent's piece."),
                ("captures one square diagonally", "captures diagonally forward."),
                ("row nearest", "soldiers along the row nearest"), ("far side wins", "far side of the board wins")]
    got = board_game.read("On a 5 by 5 board each player begins with soldiers on the row nearest them. A soldier steps one square "
                          "forward and captures one square diagonally forward. Reaching the far side wins.")
    assert got.gaps == [], got.gaps
    soldier = next(k for k in got.course["kinds"] if k["name"] == "soldier")
    assert soldier["moves"] == [{"how": "step", "dirs": "forward", "to": "empty"}, {"how": "step", "dirs": "forward diagonal", "to": "rival"}], \
        "a way of taking beside the ways it moves is its own, and it moves only onto empty squares"
    assert {"kind": "soldier", "side": "both", "rows": 1, "squares": "all"} in got.course["start"]
    assert {"when": "reach", "then": "wins"} in got.course["ends"]


def test_what_it_does_said_of_they_is_said_of_the_kind_before(follows):
    follows += [("l shape", "in an l shape")]
    clauses = board_game._clauses(board_game._Rules("The knights stand in the corners. They move in an L shape."), "knight")
    assert "A knight move in an L shape." in clauses, clauses


def test_what_cannot_be_read_is_named_and_nothing_is_built(follows):
    got = board_game.read("Build a habit tracker app.")
    assert got.course is None
    assert "how big the board is" in got.gaps and any(g.startswith("any way to play") for g in got.gaps) and "how it ends" in got.gaps


def test_a_game_named_and_not_said_is_looked_up_and_none_found_is_a_gap(follows, monkeypatch):
    asked = []

    async def looked(what):
        asked.append(what)
        return []

    monkeypatch.setattr(board_game, "rules_looked_up", looked)
    got = asyncio.run(board_game.course_of("Make a game of Corners."))
    assert asked == ["Make a game of Corners."] and got.course is None and "its rules, which were not found" in got.gaps


def test_what_was_asked_that_says_how_it_is_played_is_not_looked_up(follows, monkeypatch):
    follows += [("dropping", "drop their pieces into the columns"), ("6 columns", "has 6 columns"), ("5 rows", "has 5 rows"),
                ("three in a row", "gets 3 of their pieces in a row")]

    async def looked(_what):
        raise AssertionError("rules given are not looked up")

    monkeypatch.setattr(board_game, "rules_looked_up", looked)
    got = asyncio.run(board_game.course_of("A dropping game with 6 columns and 5 rows where three in a row wins."))
    assert got.course is not None and got.course["adds"] == [{"kind": "piece", "drop": True}] and got.course["columns"] == 6


def test_the_game_kit_takes_only_what_can_be_played_and_says_how_it_is_pressed():
    assert KITS[IN_TURNS].name == GAME and kit_named("board") is not None, "the four-game board kit is kept for what was made on it"
    with pytest.raises(ValueError):
        GameCourse(columns=3, rows=3, kinds=[{"name": "piece"}], ends=[{"when": "full", "then": "draws"}])
    course = {"columns": 8, "rows": 8, "kinds": [{"name": "man", "moves": [{"how": "step", "dirs": "forward diagonal"}]}], "adds": [],
              "ends": [{"when": "no moves", "then": "loses"}]}
    assert game_controls(course) == [{"input": "pointer", "does": "chooses a piece of yours, then the square it goes to"}]
    assert KITS[IN_TURNS].painted(course) == ["man"], "the kinds that move are painted, and a counter put down is not"


def test_a_game_that_cannot_be_read_is_made_as_before_and_what_was_missing_said(tmp_path, monkeypatch):
    async def read(_asked):
        return board_game.Reading(None, gaps=["how big the board is"])

    monkeypatch.setattr(board_game, "course_of", read)
    work = Work("w", "x")
    made = maker._Maker("Make go.", ask=None, write=None, work=work, folder=tmp_path, browser=object())
    design = Design(name="Go", kind="game", about="x", played=IN_TURNS)
    assert asyncio.run(made._on_a_kit(design, KITS[IN_TURNS])) is design
