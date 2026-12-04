"""She foretells the other side by running its program as the world does.

Where the other side is a program the world runs, and what the world says to it is kept as it was sent, a copy given
the same settings and asked to think the same way answers as the world's copy does, as often as the program repeats
itself. Her preparation then walks through the answers the copy gives, each followed by the share of asks that gave
it, where she has seen the other side give none.
"""
from __future__ import annotations

import json
import stat
import sys
import textwrap
from pathlib import Path

import pytest

from core.agency.games_against_another_player import answering_as, moves_between, place_of
from core.agency.pieces_by_their_kind import after, moves
from core.agency.playing_pieces_by_kind import _a_place, _named
from core.agency.searching_by_kind import Found, first_weights
from core.agency.thinking_before_it_comes import ASKED_AT_MOST, Prepared, _key
from core.agency.thinking_on_their_time import WhatTheyAnsweredWhere
from core.skills.a_judge_her_world_keeps import as_the_world_runs, others_as_the_world_runs_them
from tests.fixtures.a_game_of_pieces_to_learn import CHESS

pytestmark = pytest.mark.unit

THEIR_START = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"

#: A program that speaks the protocol and writes down every line it is sent. Asked to think, it answers by the last
#: move of the position it was given: e2e4 at the start, e7e5 to e2e4, b8c6 to g1f3, and nothing else.
_PROGRAM = textwrap.dedent("""\
    #!{python}
    import sys
    last = ""
    for line in sys.stdin:
        with open({log!r}, "a") as heard:
            heard.write(line)
        words = line.split()
        if not words:
            continue
        if words[0] == "uci":
            print("id name a player", flush=True); print("uciok", flush=True)
        elif words[0] == "isready":
            print("readyok", flush=True)
        elif words[0] == "d":
            print("Fen: {start}", flush=True)
        elif words[0] == "position":
            last = words[-1] if "moves" in words else ""
        elif words[0] == "go":
            print("bestmove " + {{"": "e2e4", "e2e4": "e7e5", "g1f3": "b8c6"}}.get(last, "(none)"), flush=True)
        elif words[0] == "quit":
            break
    """)


def _program(tmp_path: Path) -> tuple[Path, Path]:
    log = tmp_path / "heard.txt"
    path = tmp_path / "player"
    path.write_text(_PROGRAM.format(python=sys.executable, log=str(log), start=THEIR_START))
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path, log


def _conversation(tmp_path: Path, rows: list[tuple[str, str, str, str]]) -> Path:
    """A conversation kept as the recorder keeps it, from (session, at, said, line)."""
    path = tmp_path / "conversation.jsonl"
    path.write_text("".join(json.dumps({"at": at, "said": said, "line": line, "session": session}) + "\n"
                            for session, at, said, line in rows))
    return path


def _a_run(session: str, program: str, minute: int, asked: str, *, threads: str = "4") -> list[tuple[str, str, str, str]]:
    at = f"2026-12-01T10:{minute:02d}"
    return [(session, f"{at}:00.000+00:00", "began", program),
            (session, f"{at}:00.100+00:00", "to", "uci"),
            (session, f"{at}:00.200+00:00", "to", f"setoption name Threads value {threads}"),
            (session, f"{at}:00.300+00:00", "to", "setoption name Hash value 512"),
            (session, f"{at}:01.000+00:00", "to", "position fen " + THEIR_START + " moves e2e4"),
            (session, f"{at}:01.000+00:00", "to", asked),
            (session, f"{at}:03.500+00:00", "by", "bestmove e7e5"),
            (session, f"{at}:04.000+00:00", "to", "position fen " + THEIR_START + " moves e2e4 e7e5 g1f3"),
            (session, f"{at}:04.000+00:00", "to", "go infinite"),
            (session, f"{at}:09.000+00:00", "to", "stop"),
            (session, f"{at}:09.100+00:00", "by", "bestmove b8c6")]


def test_how_the_world_runs_a_program_is_read_from_what_it_was_told_last(tmp_path: Path) -> None:
    """The settings and request of the world's last run of a program of that name, the longest it took to answer that
    request in any run; a request that was stopped is not one the program answers by itself, and another program's
    runs are not this one's."""
    rows = [*_a_run("1", "/apps/x/player", 1, "go depth 12", threads="2"),
            *_a_run("2", "/apps/x/player", 2, "go depth 24"),
            *_a_run("3", "/apps/x/another", 3, "go depth 3")]
    told = as_the_world_runs(Path("/elsewhere/player"), _conversation(tmp_path, rows))
    assert told is not None and told.asked == "go depth 24"
    assert told.settings == (("Threads", "4"), ("Hash", "512"))
    assert told.took_at_most_s == pytest.approx(2.5)
    assert told.named == "go depth 24, Threads 4, Hash 512"
    assert as_the_world_runs(Path("/elsewhere/never-run"), _conversation(tmp_path, rows)) is None
    assert as_the_world_runs(Path("/elsewhere/player"), tmp_path / "missing.jsonl") is None


def test_a_copy_is_run_as_the_world_runs_it_and_its_answer_read_back_as_one_of_her_moves(tmp_path: Path,
                                                                                          monkeypatch) -> None:
    import core.skills.a_judge_her_world_keeps as module

    program, log = _program(tmp_path)
    monkeypatch.setattr(module, "programs_an_app_keeps", lambda app: [program])
    conversation = _conversation(tmp_path, _a_run("1", str(program), 1, "go depth 24"))
    others, close = others_as_the_world_runs_them("anything", dict(CHESS.start), first=0, royal={"K"},
                                                  conversation=conversation)
    try:
        assert list(others) == ["player, as the world runs it: go depth 24, Threads 4, Hash 512"]
        (answer,) = others.values()
        start = CHESS.the_start()
        e4 = next(m for m in moves(CHESS, start) if (m.start, m.end) == ((1, 4), (3, 4)))
        there = after(CHESS, start, e4)
        offered = [(m.start, m.end, m.becomes) for m in moves(CHESS, there)]
        chosen = answer(place_of(start), [(e4.start, e4.end, e4.becomes)], offered)
        assert offered[chosen][:2] == ((6, 4), (4, 4))
        # Where it answers nothing she has a name for, nothing.
        nc3 = next(m for m in moves(CHESS, start) if (m.start, m.end) == ((0, 1), (2, 2)))
        after_nc3 = [(m.start, m.end, m.becomes) for m in moves(CHESS, after(CHESS, start, nc3))]
        assert answer(place_of(start), [(nc3.start, nc3.end, nc3.becomes)], after_nc3) is None
    finally:
        close()
    heard = log.read_text().splitlines()
    # Its settings are sent once, and it forgets every position before each ask, as at the start of the world's run.
    assert heard.count("setoption name Threads value 4") == 1 and heard.count("ucinewgame") == 2
    assert f"position fen {THEIR_START} moves e2e4" in heard and heard.count("go depth 24") == 2


def test_a_copy_answers_a_move_of_hers_where_it_answers_one(tmp_path: Path, monkeypatch) -> None:
    import core.skills.a_judge_her_world_keeps as module

    program, _log = _program(tmp_path)
    monkeypatch.setattr(module, "programs_an_app_keeps", lambda app: [program])
    conversation = _conversation(tmp_path, _a_run("1", str(program), 1, "go depth 24"))
    others, close = others_as_the_world_runs_them("anything", dict(CHESS.start), first=0, royal={"K"},
                                                  conversation=conversation)
    try:
        answering = answering_as(next(iter(others.values())), CHESS)
        start = CHESS.the_start()
        e4 = next(m for m in moves(CHESS, start) if (m.start, m.end) == ((1, 4), (3, 4)))
        assert answering(start, [], moves(CHESS, start)) == e4
        p1 = after(CHESS, start, e4)
        e5 = next(m for m in moves(CHESS, p1) if (m.start, m.end) == ((6, 4), (4, 4)))
        p2 = after(CHESS, p1, e5)
        nf3 = next(m for m in moves(CHESS, p2) if (m.start, m.end) == ((0, 6), (2, 5)))
        p3 = after(CHESS, p2, nf3)
        assert moves_between(CHESS, [start, p1, p2, p3]) == [e4, e5, nf3]
        assert moves_between(CHESS, [start, p2]) is None
        # Asked with the game so far, from where it began: after e2e4 e7e5 g1f3 it answers b8c6.
        answered = answering(p3, [start, p1, p2], moves(CHESS, p3))
        assert (answered.start, answered.end) == ((7, 1), (5, 2))
    finally:
        close()


def _a_quick_look(searched: list) -> object:
    def search(family, position, *, seconds, weights=None, earlier=None, threads=1, **_):
        searched.append(_a_place(position))
        legal = sorted(moves(family, position), key=_named)
        mine = legal[0]
        replies = sorted(moves(family, after(family, position, mine)), key=_named)
        return Found(mine, 12, 9, 1000, [mine, replies[0]] if replies else [mine])
    return search


def _answering_in_turn(names: list[int], asked: list[str]):
    """A stand-in for the other side's program that answers, ask after ask, the move at each place of ``names`` in
    turn among the moves sorted by name."""
    given = iter(names * 100)

    def answering(position, earlier, legal):
        asked.append(_a_place(position))
        return sorted(legal, key=_named)[next(given)]
    return answering


def test_where_they_have_given_no_answer_she_asks_their_program_and_walks_its_answers() -> None:
    """She is the first side: her first move is worked out, their program is asked there until one answer comes
    twice, and her next look goes to the situation that answer leads to. A program that answers at once takes none
    of her looks."""
    start, weights = CHESS.the_start(), first_weights(CHESS)
    searched: list = []
    asked: list = []
    prepared = Prepared()
    done = prepared.prepare(CHESS, start, weights, positions=3, plies=6, search=_a_quick_look(searched),
                            answering=_answering_in_turn([3, 3], asked), answering_named="their program")
    assert len(searched) == 3 and done == 3 + len(prepared.foretold)
    mine = sorted(moves(CHESS, start), key=_named)[0]
    there = after(CHESS, start, mine)
    assert searched[0] == _a_place(start) and asked[:2] == [_a_place(there)] * 2
    theirs = sorted(moves(CHESS, there), key=_named)[3]
    assert searched[1] == _a_place(after(CHESS, there, theirs))
    held = prepared.foretold[_key(_a_place(there))]
    assert held["given"] == {_named(theirs): 2} and held["by"] == "their program"
    assert Prepared.from_bytes(prepared.as_bytes()).foretold == prepared.foretold


def test_a_program_that_answers_differently_is_asked_more_and_each_answer_followed_by_its_share() -> None:
    start, weights = CHESS.the_start(), first_weights(CHESS)
    asked: list = []
    prepared = Prepared()
    prepared.prepare(CHESS, start, weights, positions=2, plies=4, search=_a_quick_look([]),
                     answering=_answering_in_turn([1, 2, 3, 4], asked), answering_named="their program")
    there = after(CHESS, start, sorted(moves(CHESS, start), key=_named)[0])
    held = prepared.foretold[_key(_a_place(there))]
    assert sum(held["given"].values()) == ASKED_AT_MOST == asked.count(_a_place(there))
    assert held["given"] == {_named(m): 1 for m in sorted(moves(CHESS, there), key=_named)[1:5]}


def test_answers_foretold_by_a_copy_run_another_way_are_not_counted_and_answers_seen_are_counted_first() -> None:
    start, weights = CHESS.the_start(), first_weights(CHESS)
    prepared = Prepared()
    prepared.prepare(CHESS, start, weights, positions=2, plies=4, search=_a_quick_look([]),
                     answering=_answering_in_turn([3, 3], []), answering_named="their program at depth 12")
    asked: list = []
    prepared.prepare(CHESS, start, weights, positions=1, plies=4, search=_a_quick_look([]),
                     answering=_answering_in_turn([5, 5], asked), answering_named="their program at depth 24")
    assert asked, "a copy run another way is asked again"
    # Where they have answered in her games, their program is not asked.
    mine = sorted(moves(CHESS, start), key=_named)[0]
    there = after(CHESS, start, mine)
    seen = WhatTheyAnsweredWhere()
    seen.they_answered(_a_place(there), _named(sorted(moves(CHESS, there), key=_named)[7]))
    more: list = []
    Prepared().prepare(CHESS, start, weights, they_answered=seen, positions=2, plies=4, search=_a_quick_look([]),
                       answering=_answering_in_turn([5, 5], more), answering_named="their program at depth 24")
    assert _a_place(there) not in more


def test_a_program_that_answers_nothing_her_rules_allow_ends_the_round() -> None:
    start, weights = CHESS.the_start(), first_weights(CHESS)
    searched: list = []
    done = Prepared().prepare(CHESS, start, weights, positions=4, plies=4, search=_a_quick_look(searched),
                              answering=lambda position, earlier, legal: None, answering_named="silent")
    assert done == 1 and len(searched) == 1


def test_at_the_board_she_thinks_on_their_time_about_the_answer_their_program_gave_where_they_gave_none() -> None:
    import core.agency.playing_pieces_by_kind as playing
    from core.agency.how_the_pieces_move import HowThePiecesMove
    from core.agency.pieces_by_their_kind import Move
    from core.agency.thinking_before_it_comes import among

    game = playing._Game(learned=HowThePiecesMove.from_the_start(8, 8, CHESS.start), believed=CHESS.the_start())
    mine = Move((1, 4), (3, 4))
    made = after(CHESS, game.believed, mine)
    foretold = next(m for m in moves(CHESS, made) if (m.start, m.end) == ((6, 2), (4, 2)))
    other = next(m for m in moves(CHESS, made) if (m.start, m.end) == ((6, 4), (4, 4)))
    prepared = Prepared()
    prepared.foretold[_key(_a_place(made))] = {"given": {_named(other): 1, _named(foretold): 2},
                                               "among": among(moves(CHESS, made)), "by": "their program"}

    class _Found:
        line = [mine, other]
        by = "compiled"

    playing._expect_back(game, CHESS, mine, _Found(), prepared)
    assert game.expected is not None and game.expected[0] == foretold
    # Asked among other choices than she has there, what the copy gave does not count: her search's expectation does.
    prepared.foretold[_key(_a_place(made))]["among"] = "other choices"
    playing._expect_back(game, CHESS, mine, _Found(), prepared)
    assert game.expected[0] == other


def test_where_the_other_side_moves_first_the_copys_board_is_lined_up_with_it(tmp_path: Path, monkeypatch) -> None:
    """Her side is the first of her model always. Where theirs moves first, the program's first side is theirs: its
    opening move is read back as a move of their side, from their end of her board."""
    import core.skills.a_judge_her_world_keeps as module
    from core.agency.pieces_by_their_kind import SECOND, Position

    program, _log = _program(tmp_path)
    monkeypatch.setattr(module, "programs_an_app_keeps", lambda app: [program])
    conversation = _conversation(tmp_path, _a_run("1", str(program), 1, "go depth 24"))
    others, close = others_as_the_world_runs_them("anything", dict(CHESS.start), first=SECOND, royal={"K"},
                                                  conversation=conversation)
    try:
        answering = answering_as(next(iter(others.values())), CHESS)
        start = Position(cells=dict(CHESS.start), turn=SECOND, unmoved=frozenset(CHESS.start))
        answered = answering(start, [], moves(CHESS, start))
        assert answered is not None and (answered.start, answered.end) == ((6, 4), (4, 4))
    finally:
        close()


def test_an_ask_that_takes_time_costs_the_share_of_a_look_it_takes() -> None:
    """Asked of a program that thinks as long as one of her looks, an ask costs a look."""
    import time as clock

    start, weights = CHESS.the_start(), first_weights(CHESS)
    searched: list = []

    def slow(position, earlier, legal):
        clock.sleep(0.05)
        return sorted(legal, key=_named)[3]

    Prepared().prepare(CHESS, start, weights, positions=3, plies=6, seconds=0.05, search=_a_quick_look(searched),
                       answering=slow, answering_named="a slow program")
    assert len(searched) < 3


def test_preparing_finds_the_kept_conversation_and_goes_on_where_the_world_keeps_no_program(monkeypatch) -> None:
    """LIVE 3 December 2026 her first practice round after the restart failed: the place the conversation is kept was
    asked of the wrong part of her configuration. Where her world keeps no program that was seen running, preparing
    goes on with her own expectation."""
    import core.agency.practising_between_games as practice
    import core.skills.a_judge_her_world_keeps as module
    from core.config import config

    kept = practice._conversations_kept()
    assert kept == config.paths.project_root / "data" / "board_games" / "engine_conversation.jsonl"
    monkeypatch.setattr(module, "programs_an_app_keeps", lambda app: [])

    class _Rules:
        start = dict(CHESS.start)

    answering, named, close = practice._the_other_side_as_the_world_runs_it({"rules": _Rules(), "app": "anything"},
                                                                             "anything-board-of-pieces", CHESS, 0)
    close()
    assert answering is None and named == ""
