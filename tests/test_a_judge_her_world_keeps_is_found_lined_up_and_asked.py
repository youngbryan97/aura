"""A judge her world keeps: a compiled program in an app's own folder, greeted in its protocol, her names lined up with
its own by the position both begin from, and asked what it makes of a position of hers."""
from __future__ import annotations

import os
import stat
import sys
import textwrap
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from core.skills.a_judge_her_world_keeps import (
    AJudge,
    Notation,
    Said,
    judges_her_world_keeps,
    judges_that_also_play,
    programs_an_app_keeps,
)

pytestmark = pytest.mark.unit

#: A world's start in her names: her sides 0 and 1, her kinds named by numbers, a board of four by four.
HER_START = {(0, 0): (0, "a"), (0, 1): (0, "b"), (0, 2): (0, "c"), (0, 3): (0, "d"),
             (3, 0): (1, "a"), (3, 1): (1, "b"), (3, 2): (1, "c"), (3, 3): (1, "d")}

#: A program that speaks the protocol: it says how it sets its start, and judges a position by the count of its
#: capitals less the rest, for the side to move.
_PROGRAM = textwrap.dedent("""\
    #!{python}
    import sys
    position = "rbnk/4/4/RBNK w - - 0 1"
    for line in sys.stdin:
        words = line.split()
        if not words:
            continue
        if words[0] == "uci":
            print("id name a judge", flush=True); print("uciok", flush=True)
        elif words[0] == "isready":
            print("readyok", flush=True)
        elif words[0] == "d":
            print("Fen: " + position, flush=True)
        elif words[:2] == ["position", "fen"]:
            position = " ".join(words[2:])
        elif words[0] == "go":
            board, turn = position.split()[0], position.split()[1]
            score = sum(ch.isupper() for ch in board) - sum(ch.islower() for ch in board)
            print(f"info depth 1 score cp {{(score if turn == 'w' else -score) * 100}} pv a1a2", flush=True)
            print("bestmove a1a2", flush=True)
        elif words[0] == "quit":
            break
    """)


@pytest.fixture
def program(tmp_path: Path) -> Path:
    path = tmp_path / "judge"
    path.write_text(_PROGRAM.format(python=sys.executable))
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


def test_only_compiled_programs_in_an_apps_folder_are_found(tmp_path: Path):
    folder = tmp_path / "app"
    (folder / "engines" / "one").mkdir(parents=True)
    compiled = folder / "engines" / "one" / "judge"
    compiled.write_bytes(b"\xcf\xfa\xed\xfe" + b"\0" * 60)
    script = folder / "engines" / "one" / "build.sh"
    script.write_text("#!/bin/sh\necho never run\n")
    not_runnable = folder / "engines" / "lib.dylib"
    not_runnable.write_bytes(b"\xcf\xfa\xed\xfe" + b"\0" * 60)
    for path in (compiled, script):
        path.chmod(path.stat().st_mode | stat.S_IXUSR)
    assert programs_an_app_keeps("anything", [folder]) == [compiled]


def test_her_names_are_lined_up_with_the_programs_however_she_sees_the_board():
    written = "rbnk/4/4/RBNK w - - 0 1"
    notation = Notation.lined_up(HER_START, written, first=0, royal={"d"})
    assert notation.letters == {"a": "R", "b": "B", "c": "N", "d": "K"} and notation.capitals == 0
    assert not notation.flip_rows and not notation.flip_columns
    # Seen from the other side, her rows and columns run the other way.
    turned = {(3 - r, 3 - c): (side, kind) for (r, c), (side, kind) in HER_START.items()}
    other = Notation.lined_up(turned, written, first=0, royal={"d"})
    assert other.capitals == 0 and other.flip_rows and other.flip_columns
    place = ([(r, c, side, kind) for (r, c), (side, kind) in turned.items()], 0, [], None, 0)
    assert other.written(place) == written


def test_which_side_moves_first_and_which_kind_is_royal_settle_a_start_that_lines_up_more_ways():
    """Seen mirrored left to right, her start lines up as it stands with her royal kind named as another; her royal
    kind settles it. Turned end to end, it lines up with her second side as the first; whose move it is settles that."""
    written = "rbnk/4/4/RBNK w - - 0 1"
    mirrored = {(r, 3 - c): (side, kind) for (r, c), (side, kind) in HER_START.items()}
    assert Notation.lined_up(mirrored, written, first=0).letters["d"] == "R"
    settled = Notation.lined_up(mirrored, written, first=0, royal={"d"})
    assert settled.flip_columns and settled.letters["d"] == "K"
    # Her second side moving first: the program's capitals are her side 1.
    assert Notation.lined_up(HER_START, written, first=1, royal={"d"}).capitals == 1
    assert Notation.lined_up(HER_START, written, first=0, royal={"b"}) is None


def test_a_start_that_cannot_be_lined_up_is_not():
    assert Notation.lined_up(HER_START, "rbnr/4/4/RBNK w - - 0 1") is None
    assert Notation.lined_up(HER_START, "rbn1/4/4/RBNK w - - 0 1") is None


def test_the_program_is_greeted_lined_up_and_asked(program: Path):
    judge = AJudge.started(program)
    assert judge is not None
    try:
        notation = Notation.lined_up(HER_START, judge.start_written(), first=0, royal={"d"})
        place = ([(0, 0, 0, "a"), (0, 3, 0, "d"), (3, 3, 1, "d")], 1, [], None, 3)
        written = notation.written(place)
        assert written == "3k/4/4/R2K b - - 3 1"
        said = judge.asked(written, 1000)
        # With what it makes of the position, the move it would play there.
        assert said == Said(score=-100.0) and said.best == "a1a2"
    finally:
        judge.close()


#: A program that looks until it is told to stop, and then plays the first move it was offered.
_SLOW = textwrap.dedent("""\
    #!{python}
    import sys
    offered = []
    for line in sys.stdin:
        words = line.split()
        if not words:
            continue
        if words[0] == "uci":
            print("id name a slow one", flush=True); print("uciok", flush=True)
        elif words[0] == "isready":
            print("readyok", flush=True)
        elif words[0] == "go":
            offered = words[words.index("searchmoves") + 1:] if "searchmoves" in words else []
        elif words[0] == "stop":
            print("bestmove " + (offered[0] if offered else "0000"), flush=True)
        elif words[0] == "quit":
            break
    """)


def test_a_program_whose_time_runs_out_is_stopped_and_its_search_so_far_is_its_choice(tmp_path: Path, monkeypatch):
    import core.skills.a_judge_her_world_keeps as module

    slow = tmp_path / "slow"
    slow.write_text(_SLOW.format(python=sys.executable))
    slow.chmod(slow.stat().st_mode | stat.S_IXUSR)
    judge = AJudge.started(slow)
    assert judge is not None
    monkeypatch.setattr(module, "ANSWERED_WITHIN_S", 0.3)
    try:
        assert judge.chose("3k/4/4/R2K w - - 0 1", ["a1a2", "a1b1"], 10 ** 9) == "a1a2"
    finally:
        judge.close()


def test_a_program_that_ended_is_started_again_when_it_is_next_asked(program: Path):
    judge = AJudge.started(program)
    try:
        assert judge.asked("rbnk/4/4/RBNK w - - 0 1", 10).score == 0.0
        judge._process.kill()
        judge._process.wait()
        assert judge.begun_again() and judge._process.poll() is None
        assert judge.chose("rbnk/4/4/RBNK w - - 0 1", ["a1a2"], 10) == "a1a2"
        judge._process.kill()
        judge._process.wait()
        assert judge.asked("rbn1/4/4/RBNK w - - 0 1", 10).score == 100.0
        # One that will not start again is asked no more.
        judge._process.kill()
        judge._process.wait()
        program.unlink()
        assert not judge.begun_again() and judge.chose("rbnk/4/4/RBNK w - - 0 1", ["a1a2"], 10) is None
        assert judge.asked("rbnk/4/4/RBNK w - - 0 1", 10).score is None
    finally:
        judge.close()


def test_a_program_that_does_not_answer_the_greeting_is_not_kept(tmp_path: Path):
    silent = tmp_path / "silent"
    silent.write_text(f"#!{sys.executable}\nimport sys\nfor line in sys.stdin:\n    pass\n")
    silent.chmod(silent.stat().st_mode | stat.S_IXUSR)
    import core.skills.a_judge_her_world_keeps as module

    saved = module.GREETED_WITHIN_S
    module.GREETED_WITHIN_S = 0.5
    try:
        assert AJudge.started(silent) is None
    finally:
        module.GREETED_WITHIN_S = saved
    assert os.access(silent, os.X_OK)


def test_a_judge_started_more_than_once_answers_as_many_asks_at_once(program: Path, monkeypatch):
    """Three asks from three threads are each answered by a copy no other ask holds, all three at the same time, and
    each gets its own position's answer."""
    import core.skills.a_judge_her_world_keeps as module

    monkeypatch.setattr(module, "programs_an_app_keeps", lambda app: [program])
    together, held, guard = threading.Barrier(3, timeout=20), set(), threading.Lock()
    asked = AJudge.asked

    def asked_together(self, written, nodes):
        with guard:
            assert id(self) not in held
            held.add(id(self))
        try:
            together.wait()
            return asked(self, written, nodes)
        finally:
            with guard:
                held.discard(id(self))

    monkeypatch.setattr(AJudge, "asked", asked_together)
    judges, close = judges_her_world_keeps("anything", HER_START, first=0, royal={"d"}, nodes=1000, forced_end=1e4,
                                           copies=3)
    try:
        (ask,) = judges.values()
        places = [([(0, 0, 0, "a"), (0, 3, 0, "d"), (3, 3, 1, "d")], turn, [], None, 3) for turn in (0, 1, 0)]
        with ThreadPoolExecutor(max_workers=3) as pool:
            assert list(pool.map(ask, places)) == [100.0, -100.0, 100.0]
    finally:
        close()


def test_a_program_is_a_judge_at_each_look_and_its_judges_share_its_copies(program: Path, monkeypatch):
    """Asked for two looks, one program is two judges, each named by its look and each asking it to look that long, and
    both take turns with the copies started of it: no more copies are started for a second look."""
    import core.skills.a_judge_her_world_keeps as module

    monkeypatch.setattr(module, "programs_an_app_keeps", lambda app: [program])
    started = AJudge.started
    copies: list[object] = []

    def counted(path):
        judge = started(path)
        copies.append(judge)
        return judge

    monkeypatch.setattr(AJudge, "started", classmethod(lambda _cls, path: counted(path)))
    looked: list[tuple[int, int]] = []
    asked = AJudge.asked

    def looking(self, written, nodes):
        looked.append((id(self), int(nodes)))
        return asked(self, written, nodes)

    monkeypatch.setattr(AJudge, "asked", looking)
    judges, close = judges_her_world_keeps("anything", HER_START, first=0, royal={"d"}, nodes=(30_000, 1_500),
                                           forced_end=1e4, copies=2)
    try:
        assert sorted(judges) == ["judge, looking at 1500 positions", "judge, looking at 30000 positions"]
        place = ([(0, 0, 0, "a"), (0, 3, 0, "d"), (3, 3, 1, "d")], 0, [], None, 3)
        assert judges["judge, looking at 1500 positions"](place) == judges["judge, looking at 30000 positions"](place)
        assert [nodes for _copy, nodes in looked] == [1_500, 30_000]
        assert len(copies) == 2 and {copy for copy, _nodes in looked} <= {id(c) for c in copies}
    finally:
        close()


def test_one_copy_of_a_program_is_asked_and_played_in_turn(program: Path, monkeypatch):
    import core.skills.a_judge_her_world_keeps as module

    monkeypatch.setattr(module, "programs_an_app_keeps", lambda app: [program])
    started, copies = AJudge.started, []
    monkeypatch.setattr(AJudge, "started", classmethod(lambda _cls, path: copies.append(started(path)) or copies[-1]))
    judges, players, close = judges_that_also_play("anything", HER_START, first=0, royal={"d"}, nodes=(1_500, 30_000),
                                                   forced_end=1e4)
    try:
        assert sorted(judges) == sorted(players) and len(judges) == 2 and len(copies) == 1
        place = ([(0, 0, 0, "a"), (0, 3, 0, "d"), (3, 3, 1, "d")], 0, [], None, 3)
        for name, ask in judges.items():
            assert ask(place) == 100.0
            with players[name]() as choose:
                # The program answers a1a2: her first side's piece one row on.
                assert choose(place, [((0, 3), (1, 3), None), ((0, 0), (1, 0), None)], 800.0) == 1
        assert judges["judge, looking at 1500 positions"](place) == 100.0
    finally:
        close()
    assert copies[0]._process.poll() is not None


#: A program that says how its look is going, and answers only once it is told to stop.
_SAYS_AS_IT_GOES = textwrap.dedent("""\
    #!{python}
    import sys
    for line in sys.stdin:
        words = line.split()
        if not words:
            continue
        if words[0] == "uci":
            print("id name one that says as it goes", flush=True); print("uciok", flush=True)
        elif words[0] == "isready":
            print("readyok", flush=True)
        elif words[0] == "go":
            print("info depth 7 score cp 35 nodes 9000 pv a1a2", flush=True)
        elif words[0] == "stop":
            print("bestmove a1a2", flush=True)
        elif words[0] == "quit":
            break
    """)


def test_a_program_asked_what_it_makes_of_a_position_says_what_its_search_held_when_its_time_ran_out(
        tmp_path: Path, monkeypatch):
    """LIVE 14 December 2026 a look sized to fifteen seconds ran past thirty, and what it had found was thrown away."""
    import core.skills.a_judge_her_world_keeps as module

    talker = tmp_path / "talker"
    talker.write_text(_SAYS_AS_IT_GOES.format(python=sys.executable))
    talker.chmod(talker.stat().st_mode | stat.S_IXUSR)
    judge = AJudge.started(talker)
    assert judge is not None
    monkeypatch.setattr(module, "ANSWERED_WITHIN_S", 0.3)
    try:
        said = judge.asked("3k/4/4/R2K w - - 0 1", 10 ** 9)
        assert said == Said(score=35.0) and said.best == "a1a2"
    finally:
        judge.close()

