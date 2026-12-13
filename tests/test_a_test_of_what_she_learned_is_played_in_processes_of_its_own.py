"""The openings that test what she learned are played in processes of their own
(core/agency/openings_in_processes_of_their_own.py), and counted as those played beside her mind are."""
from __future__ import annotations

import contextlib
import io
import json
import subprocess
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

import pytest

import core.agency.learning_from_a_better_one_at_a_board as board
import core.agency.lessons_in_processes_of_their_own as lessons
import core.agency.openings_in_processes_of_their_own as apart
from core.agency.games_against_another_player import paired_games
from core.agency.searching_by_kind import first_weights
from core.agency.what_a_better_one_told_her import ABetterOne
from tests.fixtures.a_game_of_pieces_to_learn import CHESS

pytestmark = pytest.mark.unit

WHERE = lessons.LessonsApart(app="app", start=dict(CHESS.start), royal=("K",), looks=(1500,), forced_end=1e6)
WEIGHTS = first_weights(CHESS)
OTHERWISE = replace(WEIGHTS, worth={kind: -worth for kind, worth in WEIGHTS.worth.items()})


@contextlib.contextmanager
def _plays_the_first_move(*_how):
    yield lambda _place, legal, _setting: 0 if legal else None


@contextlib.contextmanager
def _plays_nothing(*_how):
    yield lambda _place, _legal, _setting: None


def _asked(**how) -> dict:
    ways = {name: {"weights": json.loads(weights.as_json()), "nodes": 60}
            for name, weights in (("kept", WEIGHTS), ("on test", OTHERWISE))}
    return json.loads(json.dumps({
        **WHERE.written(), "rules": lessons.rules_written(CHESS), "player": "outside", "setting": 8.0, "ways": ways,
        "openings": [40, 46], "processes": 2, "seconds": 600.0, **how}))


def _found(monkeypatch, player) -> list[str]:
    closed: list[str] = []
    monkeypatch.setattr(apart, "judges_and_players_found",
                        lambda _asked: ({}, {"outside": player}, lambda: closed.append("closed")))
    return closed


def test_the_openings_shared_out_come_to_the_games_one_process_plays(monkeypatch):
    """No opening is played twice or left out, each is played with every way, and each comes to what it comes to played
    beside her mind."""
    pytest.importorskip("aura_board_search")
    from core.agency.searching_by_kind import search

    closed, written = _found(monkeypatch, _plays_the_first_move), [io.BytesIO(), io.BytesIO()]
    assert [apart.a_share(_asked(), number, out) for number, out in enumerate(written)] == [3, 3]
    assert closed == ["closed"] * 2
    read = dict(json.loads(line) for out in written for line in out.getvalue().splitlines())

    def way(weights):
        return lambda position, earlier: search(CHESS, position, seconds=60.0, nodes=60, weights=weights, threads=1,
                                                wary=position.turn, earlier=earlier).move

    beside = dict(paired_games(CHESS, range(40, 46), {"kept": way(WEIGHTS), "on test": way(OTHERWISE)},
                               _plays_the_first_move, 8.0))
    assert read == beside and len(read) == 6


def test_it_stops_where_the_player_answers_nothing_or_is_not_there_or_she_is_gone(monkeypatch):
    closed, out = _found(monkeypatch, _plays_nothing), io.BytesIO()
    assert apart.a_share(_asked(openings=[40, 4000]), 0, out) == 0 and out.getvalue() == b""
    assert apart.a_share(_asked(player="nobody"), 0, out) == 0
    _found(monkeypatch, _plays_the_first_move)
    assert apart.a_share(_asked(), 0, out, wanted=lambda: False) == 0
    assert apart.a_share(_asked(seconds=0.0), 0, out) == 0
    assert closed == ["closed"] * 2


def _writing(monkeypatch, *lines: str) -> list[dict]:
    """Each process stood in for by one that writes ``lines``; what each was asked."""
    asked: list[dict] = []

    def a_process(module: str, request: bytes, number: int):
        assert module == apart.__name__
        asked.append({**json.loads(request), "number": number})
        result = tempfile.TemporaryFile()
        return subprocess.Popen([sys.executable, "-c", f"import sys; sys.stdout.write({lines[number]!r})"],
                                stdout=result), result

    monkeypatch.setattr(lessons, "_begun", a_process)
    return asked


def test_what_the_processes_wrote_down_is_read_in_the_order_of_the_openings(monkeypatch):
    asked = _writing(monkeypatch, '[42, {"kept": 1.0}]\n[40, {"kept": 0.5}]\n', '[41, {"kept": 0.0}]\n[43, {"kep')
    played = WHERE.openings(CHESS, {"kept": (WEIGHTS, 30_000)}, "outside", 512.0, range(40, 50), processes=2,
                            seconds=20.0)
    assert played == [(40, {"kept": 0.5}), (41, {"kept": 0.0}), (42, {"kept": 1.0})], "one cut short is left out"
    assert [one["number"] for one in asked] == [0, 1]
    assert asked[0]["ways"]["kept"]["nodes"] == 30_000 and asked[0]["openings"] == [40, 50]
    assert lessons.rules_from(asked[0]["rules"]) == CHESS


class _Apart:
    """Stands in for the processes: what was asked of them, and every opening they were given, played."""

    def __init__(self, gives: bool = True) -> None:
        self.asked: list[tuple[float, range, float]] = []
        self.gives = gives

    def openings(self, _family, ways, player, setting, openings, *, processes, seconds, called_away):
        assert player == "outside" and processes == 4 and all(nodes > 0 for _weights, nodes in ways.values())
        self.asked.append((setting, openings, seconds))
        return [(n, {name: 1.0 if name != board._KEPT else float(n % 2) for name in ways})
                for n in openings] if self.gives else []


def _a_test(monkeypatch, where: _Apart, seconds: float = 1e6) -> tuple[str | None, ABetterOne, list[int]]:
    beside: list[int] = []

    def stand_in(_family, openings, ways, _player, setting, *, threads):
        beside.extend(openings)
        return [(n, {name: 1.0 if setting < 8 else float(n % 2) for name in ways}) for n in openings]

    monkeypatch.setattr(board, "paired_games", stand_in)
    monkeypatch.setattr(board, "_afforded_and_paces", lambda _f, _w, on_test, _first: (100, {j: 1.0 for j in on_test}))
    better = ABetterOne()
    better.learning.teachers = ["outside"]
    better.learning.to_be_tested({"outside": {"hidden": 8}})
    said = board._test_by_games(better, CHESS, WEIGHTS, "outside", object(), threads=4, seconds=seconds, seed=2,
                                apart=where)
    return said, better, beside


def test_the_openings_that_count_are_played_there_once_her_results_vary(monkeypatch):
    """Until then each batch decides the next one's setting, a few games at a time beside her mind. Then no more are
    played at one setting than there are results to say which it is."""
    where = _Apart()
    said, better, beside = _a_test(monkeypatch, where)
    assert said == "kept" and better.learning.tried[-1]["judged"] == board.GAMES_LOOKED_AT[0]
    assert len(beside) == 16, "four batches of four find where her results vary"
    assert [len(openings) for _setting, openings, _seconds in where.asked] == [16, 32, 64]
    every = [*beside, *(n for _setting, openings, _seconds in where.asked for n in openings)]
    assert every == list(range(2 * board.PARTS_AT_MOST, 2 * board.PARTS_AT_MOST + len(every))), "none is played twice"
    assert len(better.against) == 16 + board.GAMES_LOOKED_AT[0], "the openings after the decision are not counted"


def test_where_no_process_can_be_had_they_are_played_beside_her_mind(monkeypatch):
    where = _Apart(gives=False)
    _said, better, beside = _a_test(monkeypatch, where, seconds=0.05)
    assert len(where.asked) == 1 and len(beside) > 16
    assert better.learning.tried or better.learning.testing["outside"].differences


def test_a_round_gives_its_test_the_processes_its_lessons_have():
    """The test of a round is handed where to find them, as its lessons are."""
    import ast

    tree = ast.parse(Path(board.__file__).read_text(encoding="utf-8"))
    a_round = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "a_round")
    for called in ("_test_by_games", "_lessons"):
        call = next(node for node in ast.walk(a_round) if isinstance(node, ast.Call)
                    and getattr(node.func, "id", "") == called)
        assert any(word.arg == "apart" and getattr(word.value, "id", "") == "apart" for word in call.keywords), called
