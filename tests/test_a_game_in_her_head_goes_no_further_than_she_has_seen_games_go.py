"""A game in her head stops where it goes further than she has seen a game in the world go, and its moves are kept
(core/agency/a_game_she_plays_unseen.py); the program asked through a game goes on with what it worked out in it, as
the world runs it (core/skills/a_judge_her_world_keeps.py).

LIVE 15 December 2026 she won a game in her head against the program at its strongest. Past fifty moves of an even
ending with nothing taken, the program held the game drawn and gave its rook away. Her rules had not learned that
draw.
"""
from __future__ import annotations

import dataclasses
import re
import stat
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace

import pytest

import core.agency.a_game_she_plays_unseen as unseen
from core.agency.pieces_by_their_kind import FIRST, moves
from core.skills.a_judge_her_world_keeps import AJudge, AsTheWorldRunsIt
from tests.fixtures.a_game_of_pieces_to_learn import CHESS

pytestmark = pytest.mark.unit


def _quiet(family, position):
    """A move that takes nothing, by a piece that can go back: one after which the count goes on."""
    legal = moves(family, position)
    for move in legal:
        _side, kind = position.cells[move.start]
        if move.end not in position.cells and not move.becomes and not family.kinds[kind].cannot_go_back:
            return move
    return legal[0]


def _to_a_quick_end(family, position):
    """The four moves that end a game soonest: each side's in turn, by how far the pawns have come."""
    moved = len(set(CHESS.the_start().cells) - set(position.cells))
    from_to = (((1, 5), (2, 5)), ((6, 4), (4, 4)), ((1, 6), (3, 6)), ((7, 3), (3, 7)))[moved]
    return next(move for move in moves(family, position) if (move.start, move.end) == from_to)


def _a_game(monkeypatch, family, went_on_count, way=_quiet):
    import core.agency.endings_on_their_time as endings_on_their_time
    import core.agency.playing_pieces_by_kind as pieces

    def her_turn(game, family, rehearsing, *, thinks, threads, prepared=None, endings=None, proof_record=""):
        return SimpleNamespace(move=way(family, game.believed), by="a look", score=0, mate=False)

    class NoEndings:
        def __init__(self, kept) -> None:
            pass

        def start(self, family_of, position, seconds) -> None:
            pass

        def stop(self) -> None:
            pass

        def into(self, endings):
            return endings

        def close(self) -> dict:
            return {}

    monkeypatch.setattr(unseen, "her_turn_with_nothing_to_see", her_turn)
    # What she does on their time is held to its own tests (test_she_plays_whole_games_in_her_head.py).
    monkeypatch.setattr(pieces, "_think_on_their_time", lambda *args: None)
    monkeypatch.setattr(endings_on_their_time, "EndingsOnTheirTime", NoEndings)
    rules = SimpleNamespace(start=dict(CHESS.the_start().cells), went_on_count=went_on_count)
    return unseen.a_game_unseen({"rules": rules}, None, family=family, first=FIRST,
                                answering=lambda position, earlier, legal: way(family, position),
                                against="a program", threads=1, called_away=lambda: False)


def test_a_game_further_than_games_in_the_world_were_seen_to_go_on_has_no_points(monkeypatch) -> None:
    """Where her rules give no count after which a game is drawn, past the most moves games went on at she does not
    know how the world scores it."""
    came = _a_game(monkeypatch, dataclasses.replace(CHESS, count_to_draw=0), went_on_count=3)
    assert came is not None and came.points is None and came.past_what_she_has_seen
    # It stopped at the first position past the count, both sides having moved quietly from the start.
    assert len(came.moves) == 4 and came.plies == 5


def test_rules_that_know_the_count_end_the_game_by_it(monkeypatch) -> None:
    came = _a_game(monkeypatch, CHESS, went_on_count=3)
    assert came is not None and not came.past_what_she_has_seen and came.points is not None


def test_a_game_within_what_she_has_seen_is_played_to_its_end(monkeypatch) -> None:
    came = _a_game(monkeypatch, dataclasses.replace(CHESS, count_to_draw=0), went_on_count=10_000,
                   way=_to_a_quick_end)
    assert came is not None and not came.past_what_she_has_seen
    assert came.points == 0.0 and came.plies == 4


def test_its_moves_are_kept_as_her_logs_name_them(monkeypatch) -> None:
    came = _a_game(monkeypatch, CHESS, went_on_count=3)
    assert came.moves and all(re.fullmatch(r"\d+,\d+-\d+,\d+\S*", move) for move in came.moves)
    assert len(came.moves) == came.plies


#: A program that counts the new games it is told of, and answers each move with that count.
_COUNTING = textwrap.dedent("""\
    #!{python}
    import sys
    new_games = 0
    for line in sys.stdin:
        words = line.split()
        if not words:
            continue
        if words[0] == "uci":
            print("uciok", flush=True)
        elif words[0] == "isready":
            print("readyok", flush=True)
        elif words[0] == "ucinewgame":
            new_games += 1
        elif words[0] == "go":
            print("info depth 1 score cp 0 pv a1a2", flush=True)
            print(f"bestmove n{{new_games}}", flush=True)
        elif words[0] == "quit":
            break
    """)


@pytest.fixture
def counting(tmp_path: Path) -> Path:
    path = tmp_path / "counting"
    path.write_text(_COUNTING.format(python=sys.executable))
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


def test_the_program_goes_on_with_a_game_it_is_asked_again(counting: Path) -> None:
    """Told of a new game only where the game it is asked is not the one it last answered in: the world's run tells it
    of none in a game."""
    told = AsTheWorldRunsIt(settings=(("Threads", "1"),), asked="go depth 1", took_at_most_s=1.0)
    start = "rbnk/4/4/RBNK w - - 0 1"
    judge = AJudge.started(counting)
    assert judge is not None
    try:
        assert judge.answered_as_told(told, start, []) == "n1"
        assert judge.answered_as_told(told, start, ["a1a2", "a4a3"]) == "n1"
        assert judge.answered_as_told(told, start, ["a1a2", "a4a3", "b1b2", "b4b3"]) == "n1"
        # Another game, or the same begun from elsewhere, is a new one.
        assert judge.answered_as_told(told, start, ["b1b2"]) == "n2"
        assert judge.answered_as_told(told, "rbn1/4/4/RBNK w - - 0 1", ["b1b2"]) == "n3"
        # Asked anything else between, it is not the game it was in.
        judge.asked(start, 10)
        assert judge.answered_as_told(told, "rbn1/4/4/RBNK w - - 0 1", ["b1b2", "a4a3"]) == "n4"
    finally:
        judge.close()
