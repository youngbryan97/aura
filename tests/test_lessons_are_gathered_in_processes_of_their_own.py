"""Lessons from a better one are gathered in processes of their own (core/agency/lessons_in_processes_of_their_own.py),
and kept as one gathered in hers would be."""
from __future__ import annotations

import contextlib
import io
import json
import math
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

import numpy as np
import pytest

import core.agency.learning_from_a_better_one_at_a_board as board
import core.agency.lessons_in_processes_of_their_own as apart
from core.agency.learning_from_a_better_one_at_a_board import ABetterOne, ALesson
from core.agency.searching_by_kind import first_weights
from tests.fixtures.a_game_of_pieces_to_learn import CHESS

pytestmark = pytest.mark.unit

SQUARES = CHESS.rows * CHESS.columns
ORDER = list(CHESS.kinds)


def _a_lesson(batch: int, positions: int = 5, *, order: list[str] = ORDER, seed: int = 0) -> ALesson:
    rng = np.random.default_rng((seed, batch))
    rows = [rng.integers(0, len(order) * 2 * SQUARES, size=rng.integers(3, 9)) for _ in range(positions)]
    return ALesson(batch=batch, order=list(order), pieces=board.side_by_side(rows),
                   glance=rng.normal(0, 100, positions).astype(np.float32),
                   said=rng.normal(0, 40, positions).astype(np.float32), games=rng.integers(0, 8, positions))


def _same(one: ALesson, other: ALesson) -> bool:
    return (one.batch, one.order) == (other.batch, other.order) and all(
        np.array_equal(getattr(one, name), getattr(other, name)) for name in ("pieces", "glance", "said", "games"))


def test_the_rules_are_read_back_as_they_were_written():
    assert apart.rules_from(json.loads(json.dumps(apart.rules_written(CHESS)))) == CHESS


def test_positions_kept_together_are_kept_as_one_by_one():
    """The kinds a batch numbers its pieces by are put in her store's own order, and a judge that said nothing of a
    position has nothing beside it."""
    together, singly = ABetterOne(), ABetterOne()
    lessons = [_a_lesson(1), _a_lesson(2, order=ORDER[::-1]), _a_lesson(3, positions=0)]
    for better in (together, singly):
        board._kept_from(better, {"kind_order": ORDER, "sample_cells": [[3, 70]], "sample_static": [5]}, 0,
                         {"another": 2.0, board.HER_LONGER_LOOK: 1.0}, 7, 0, SQUARES, CHESS.columns)
    for lesson in lessons:
        numbers = 10_000 + lesson.batch * 8 + lesson.games
        board._kept_together(together, lesson, "outside", numbers, 1, SQUARES, CHESS.columns)
        for i in range(len(lesson.said)):
            played = {"kind_order": lesson.order, "sample_cells": [row[row >= 0] for row in lesson.pieces],
                      "sample_static": lesson.glance}
            board._kept_from(singly, played, i, {"outside": float(lesson.said[i])}, int(numbers[i]), 1, SQUARES,
                             CHESS.columns)
    assert together.what_does_not_hold() == [] and together.positions() == 11
    one, other = together._latest(), singly._latest()
    assert np.array_equal(one.pieces, other.pieces) and np.array_equal(one.game, other.game)
    assert np.array_equal(one.glance, other.glance) and np.array_equal(one.labelled, other.labelled)
    assert set(one.said) == set(other.said) == {"another", "outside", board.HER_LONGER_LOOK}
    for judge, said in one.said.items():
        assert np.array_equal(said, other.said[judge], equal_nan=True), judge


def test_each_process_plays_batches_no_other_plays_and_half_of_them_against_the_other_player(monkeypatch):
    from core.agency import what_a_kind_is_worth
    from core.skills import a_judge_her_world_keeps as judges

    closed: list[str] = []
    monkeypatch.setattr(what_a_kind_is_worth, "_engine", lambda: SimpleNamespace())
    monkeypatch.setattr(judges, "judges_that_also_play",
                        lambda app, start, **_how: ({"outside": len}, {"outside": contextlib.nullcontext},
                                                    lambda: closed.append("closed")))
    played: list[tuple[int, bool, float | None, int]] = []

    def a_lesson(_engine, family, weights, _ask, *, batch, player, setting, first_part, **_how):
        assert family == CHESS and weights == first_weights(CHESS)
        played.append((batch, player is not None, setting, first_part))
        return _a_lesson(batch)

    monkeypatch.setattr(apart, "a_lesson", a_lesson)
    asked = {"rules": apart.rules_written(CHESS), "weights": json.loads(first_weights(CHESS).as_json()), "app": "app",
             "start": apart._start_written(CHESS.start), "royal": [], "looks": [1500], "forced_end": 1e6,
             "teacher": "outside", "against": "outside", "setting": 900.0, "seed": 4, "batches": [3, 23],
             "processes": 3, "seconds": 60.0}
    written = [io.BytesIO() for _ in range(3)]
    assert [apart.a_share(json.loads(json.dumps(asked)), n, out) for n, out in enumerate(written)] == [7, 7, 6]
    assert sorted(batch for batch, *_rest in played) == list(range(3, 23)), "a batch was played twice, or left out"
    assert len({part for *_rest, part in played}) == 20 and min(part for *_rest, part in played) >= board.GAMES_A_ROUND
    assert sum(meets for _batch, meets, *_rest in played) == 10
    assert {setting for _batch, meets, setting, _part in played if meets} == {900.0}
    assert closed == ["closed"] * 3
    read = [lesson for out in written for lesson in apart._read(out)]
    assert all(_same(lesson, _a_lesson(lesson.batch)) for lesson in read) and len(read) == 20
    # With no player it can meet, all of it is her practice games; asked of a judge not to be found, there is none.
    played.clear()
    assert apart.a_share({**asked, "against": None}, 0, io.BytesIO()) == 7
    assert not any(meets for _batch, meets, *_rest in played)
    assert apart.a_share({**asked, "teacher": "nobody"}, 0, io.BytesIO()) == 0
    assert apart.a_share(asked, 0, io.BytesIO(), wanted=lambda: False) == 0


def _writing(monkeypatch, *lines: str) -> list[subprocess.Popen]:
    """Each process of a lesson stood in for: one that writes down two batches, the second cut short, and then does
    ``lines``."""
    whole = io.BytesIO()
    apart._write(_a_lesson(1), whole)
    begun: list[subprocess.Popen] = []

    def a_process(_asked: bytes, number: int):
        result = tempfile.TemporaryFile()
        told = whole.getvalue() + whole.getvalue()[:-40]
        begun.append(subprocess.Popen(
            [sys.executable, "-c", "\n".join(["import sys, time, signal", f"sys.stdout.buffer.write({told!r})",
                                              "sys.stdout.flush()", *lines])], stdout=result))
        return begun[-1], result

    monkeypatch.setattr(apart, "_begun", a_process)
    return begun


WHERE = apart.LessonsApart(app="app", start=dict(CHESS.start), royal=(), looks=(1500,), forced_end=1e6)


def _lessons(**how):
    return WHERE.lessons(CHESS, first_weights(CHESS), "outside", against=None, setting=None, seed=1,
                         batches=range(1, 9), **{"processes": 2, "seconds": 30.0, **how})


def test_called_away_the_processes_end_and_what_they_wrote_down_is_kept(monkeypatch):
    from core.agency import cores_her_own_processes_kept_busy as busy

    monkeypatch.setattr(busy, "_KEPT_BUSY", [])
    begun = _writing(monkeypatch, "time.sleep(60)")
    began = time.monotonic()
    lessons = _lessons(called_away=lambda: time.monotonic() - began > 1.5)
    assert [(work.cores, work.ended is not None) for work in busy._KEPT_BUSY] == [(2, True)]
    assert time.monotonic() - began < 15 and all(child.returncode is not None for child in begun)
    assert len(lessons) == 2 and all(_same(lesson, _a_lesson(1)) for lesson in lessons)


def test_a_process_that_does_not_end_in_its_time_is_ended_and_said(monkeypatch):
    from core.runtime import errors

    said: list[tuple] = []
    monkeypatch.setattr(errors, "record_degradation", lambda *what, **how: said.append((what, how)))
    monkeypatch.setattr(apart, "TO_FINISH_S", 1.0)
    begun = _writing(monkeypatch, "signal.signal(signal.SIGTERM, signal.SIG_IGN)", "time.sleep(60)")
    assert len(_lessons(seconds=0.5)) == 2 and all(child.returncode is not None for child in begun)
    assert len(said) == 1
    # One that broke is said too, and one that ended of itself is not.
    _writing(monkeypatch, "sys.exit(3)")
    assert len(_lessons()) == 2 and len(said) == 2
    _writing(monkeypatch)
    assert len(_lessons()) == 2 and len(said) == 2


def test_a_lesson_gathered_apart_is_counted_and_no_second_one_is_played_here(monkeypatch):
    asked: list[dict] = []

    class Apart:
        def __init__(self, *lessons):
            self.given = list(lessons)

        def lessons(self, _family, _weights, teacher, **how):
            asked.append({"teacher": teacher, **how})
            return self.given

    here: list[int] = []

    def a_lesson(_engine, _family, _weights, _ask, *, batch, **_how):
        here.append(batch)
        now[0] += 10.0
        return _a_lesson(batch)

    now = [0.0]
    monkeypatch.setattr(board, "a_lesson", a_lesson)
    monkeypatch.setattr(board, "time", SimpleNamespace(monotonic=lambda: now[0]))
    engine, judges = SimpleNamespace(seen_as_practice_sees=None), {"outside": len}

    class Slow(Apart):
        def lessons(self, *args, **how):
            now[0] += 20.0
            return super().lessons(*args, **how)

    def told(gathers, better):
        return board._lessons(engine, CHESS, first_weights(CHESS), better, judges, ["outside"], {}, seed=2, threads=4,
                              player=contextlib.nullcontext, setting=900.0, first_batch=5, at_least_s=20.0,
                              apart=gathers, against="the examiner")

    better = ABetterOne()
    assert told(Slow(_a_lesson(5), _a_lesson(9)), better) == {"outside": 10} and not here
    assert (asked[0]["teacher"], asked[0]["against"], asked[0]["setting"]) == ("outside", "the examiner", 900.0)
    assert (asked[0]["processes"], asked[0]["seconds"], asked[0]["batches"].start) == (4, 20.0, 5)
    assert better.positions() == 10 and better.what_does_not_hold() == []
    assert {game // 8 for game in better.taught.game} == {(10_000 + batch * 8) // 8 for batch in (5, 9)}
    # Where no process gave any, the lesson is given here.
    assert told(Apart(), ABetterOne()) == {"outside": 10} and here == [5, 6]


def test_a_process_of_its_own_asks_the_judge_this_machine_keeps():
    """Whole, with the compiled search and a judge this machine keeps: what two processes tell in a few seconds."""
    from core.agency.what_a_kind_is_worth import _engine
    from core.skills.a_judge_her_world_keeps import judges_her_world_keeps

    app = "en-croissant"
    start, royal = dict(CHESS.start), tuple(letter for letter, kind in CHESS.kinds.items() if kind.royal)
    judges, close = judges_her_world_keeps(app, start, first=0, royal=set(royal), nodes=(1500,), forced_end=1e6)
    close()
    if not judges or not hasattr(_engine(), "seen_as_practice_sees"):
        pytest.skip("no judge, or no compiled search, on this machine")
    teacher = next(iter(judges))
    where = apart.LessonsApart(app=app, start=start, royal=royal, looks=(1500,), forced_end=1e6)
    lessons = where.lessons(CHESS, first_weights(CHESS), teacher, against=teacher, setting=1000.0, seed=3,
                            batches=range(1, 1_000), processes=2, seconds=4.0)
    assert {lesson.batch % 2 for lesson in lessons} == {0, 1}, "one of the two processes told nothing"
    better = ABetterOne()
    for lesson in lessons:
        board._kept_together(better, lesson, teacher, 10_000 + lesson.batch * 8 + lesson.games, 0, SQUARES, CHESS.columns)
    assert better.what_does_not_hold() == [] and better.positions() > 100
    assert not any(math.isnan(value) for value in better.said[teacher])
