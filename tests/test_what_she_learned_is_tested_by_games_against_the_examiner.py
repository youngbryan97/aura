"""What she learned, tested by games against the examiner: the program her world keeps chooses among the moves her
rules allow, her rules referee every game, each opening is played with the judgement she keeps and with each one on
test, and the test counts her points opening by opening, at the strength where her results against it vary."""
from __future__ import annotations

import contextlib
import io
import stat
import sys
import textwrap
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import core.agency.learning_from_a_better_one_at_a_board as board
from core.agency.games_against_another_player import a_game, an_opening, paired_games, place_of
from core.agency.pieces_by_their_kind import Move, moves
from core.agency.searching_by_kind import first_weights
from core.agency.what_a_better_one_told_her import ABetterOne
from core.agency.what_a_kind_is_worth import LONGER_LOOK_NODES
from core.cognition.learning_from_a_better_one import LearningFromABetterOne
from core.skills.a_judge_her_world_keeps import Notation, players_her_world_keeps
from tests.fixtures.a_game_of_pieces_to_learn import CHESS

pytestmark = pytest.mark.unit

THEIR_START = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"

#: A program that speaks the protocol and writes down every line it is sent. Asked to choose, it plays the move at
#: the place in the list it is offered that the count of positions it is to look at comes to, or none where it is
#: offered none, or where it is the kind that plays nothing.
_PROGRAM = textwrap.dedent("""\
    #!{python}
    import sys
    plays = {plays}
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
        elif words[0] == "go":
            nodes = int(words[words.index("nodes") + 1])
            offered = words[words.index("searchmoves") + 1:] if "searchmoves" in words else []
            print("bestmove " + (offered[nodes % len(offered)] if plays and offered else "(none)"), flush=True)
        elif words[0] == "quit":
            break
    """)


def _program(tmp_path: Path, *, plays: bool = True) -> tuple[Path, Path]:
    log = tmp_path / "heard.txt"
    path = tmp_path / "player"
    path.write_text(_PROGRAM.format(python=sys.executable, plays=plays, log=str(log), start=THEIR_START))
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path, log


def _the(position, start, end) -> Move:
    return next(m for m in moves(CHESS, position) if (m.start, m.end) == (start, end))


def test_a_move_of_hers_is_written_as_the_program_writes_moves_however_she_sees_the_board():
    notation = Notation.lined_up(dict(CHESS.start), THEIR_START, first=0, royal={"K"})
    assert notation.move_written((1, 4), (3, 4)) == "e2e4"
    assert notation.move_written((6, 0), (7, 0), "Q") == "a7a8q"
    assert notation.move_written((6, 0), (7, 0), "a kind they have no name for") is None
    turned = {(7 - r, c): held for (r, c), held in CHESS.start.items()}
    notation = Notation.lined_up(turned, THEIR_START, first=0, royal={"K"})
    assert notation.flip_rows and notation.move_written((6, 4), (4, 4)) == "e2e4"


def test_the_program_chooses_only_among_the_moves_her_rules_allow_at_the_strength_set(tmp_path: Path, monkeypatch):
    import core.skills.a_judge_her_world_keeps as module

    program, log = _program(tmp_path)
    monkeypatch.setattr(module, "programs_an_app_keeps", lambda app: [program])
    players, close = players_her_world_keeps("anything", dict(CHESS.start), first=0, royal={"K"}, named_at=30_000)
    try:
        assert list(players) == ["player, looking at 30000 positions"]
        (player,) = players.values()
        start = CHESS.the_start()
        offered = [(m.start, m.end, m.becomes) for m in moves(CHESS, start)]
        with player() as choose:
            assert choose(place_of(start), offered, 3) == 3
            assert choose(place_of(start), offered, 7.4) == 7
            # A move into a kind the program has no name for is not offered it; the rest keep their places.
            assert choose(place_of(start), [offered[0], (*offered[1][:2], "unnamed"), offered[2]], 1) == 2
        with player() as choose:
            pass
    finally:
        close()
    heard = log.read_text().splitlines()
    assert heard.count("ucinewgame") == 2 and heard.index("ucinewgame") < heard.index(f"position fen {THEIR_START}")
    assert any(line.startswith("go nodes 3 searchmoves ") and len(line.split()) == 4 + len(offered) for line in heard)


def test_a_program_that_plays_none_of_the_moves_offered_plays_nothing(tmp_path: Path, monkeypatch):
    import core.skills.a_judge_her_world_keeps as module

    program, _log = _program(tmp_path, plays=False)
    monkeypatch.setattr(module, "programs_an_app_keeps", lambda app: [program])
    players, close = players_her_world_keeps("anything", dict(CHESS.start), first=0, royal={"K"}, named_at=1)
    try:
        start = CHESS.the_start()
        with next(iter(players.values()))() as choose:
            assert choose(place_of(start), [(m.start, m.end, m.becomes) for m in moves(CHESS, start)], 5) is None
            assert choose(place_of(start), [], 5) is None
    finally:
        close()


def test_her_rules_referee_every_game_and_say_how_it_ended():
    """The quickest end her rules know, played out from either side: she wins it as the second side and loses it as
    the first."""
    lines = {0: [((1, 5), (2, 5)), ((1, 6), (3, 6))], 1: [((6, 4), (4, 4)), ((7, 3), (3, 7))]}

    def scripted(side):
        made = iter(lines[side])

        def move(position, *_rest):
            return _the(position, *next(made))
        return move

    start = CHESS.the_start()
    assert a_game(CHESS, start, [], hers=1, her_way=scripted(1), their_way=scripted(0), plies_at_most=4, unfinished_points=None) == 1.0
    assert a_game(CHESS, start, [], hers=0, her_way=scripted(0), their_way=scripted(1)) == 0.0


def test_a_move_her_rules_do_not_allow_ends_the_game_uncounted_and_one_no_side_ends_counts_half():
    start = CHESS.the_start()
    first = lambda position, *_rest: moves(CHESS, position)[0]  # noqa: E731
    not_a_move = Move(start=(0, 0), end=(5, 5))
    assert a_game(CHESS, start, [], hers=0, her_way=first, their_way=lambda _p, _l: not_a_move) is None
    assert a_game(CHESS, start, [], hers=0, her_way=first, their_way=lambda _p, _l: None) is None
    last = lambda _p, legal: legal[-1]  # noqa: E731
    assert a_game(CHESS, start, [], hers=0, her_way=first, their_way=last, plies_at_most=6) == 0.5
    assert a_game(CHESS, start, [], hers=0, her_way=first, their_way=last, plies_at_most=6,
                  unfinished_points=None) is None


def test_each_opening_is_played_with_every_way_of_hers_from_one_side_or_the_other_in_turn():
    """Two ways of hers that choose alike play the same games, opening by opening; she is the first side in openings
    of an even seed and the second in odd ones, and an opening is the same position each time it is asked for."""
    from contextlib import contextmanager

    turns: dict[tuple[str, int], int] = {}

    def way(name):
        def move(position, earlier):
            turns.setdefault((name, len(earlier)), position.turn)
            return moves(CHESS, position)[len(earlier) % len(moves(CHESS, position))]
        return move

    @contextmanager
    def player():
        yield lambda _place, offered, setting: int(setting) % len(offered)

    openings = [4, 5, 6]
    paired = paired_games(CHESS, openings, {"one": way("one"), "other": way("other")}, player, 3, threads=2,
                          plies_at_most=40)
    assert [seed for seed, _points in paired] == openings
    assert all(points["one"] == points["other"] for _seed, points in paired)
    assert an_opening(CHESS, 5)[0].cells == an_opening(CHESS, 5)[0].cells
    assert an_opening(CHESS, 5)[0].cells != an_opening(CHESS, 6)[0].cells
    plies = len(an_opening(CHESS, 4)[1])
    assert turns[("one", plies)] == 0 and turns[("one", plies + 1)] == 1


def test_each_game_played_gives_every_position_a_move_was_asked_for_under_its_opening_and_way():
    from contextlib import contextmanager

    asked: dict[str, int] = {"one": 0, "other": 0}

    def way(name):
        def move(position, earlier):
            asked[name] += 1
            return moves(CHESS, position)[0]
        return move

    @contextmanager
    def player():
        yield lambda _place, offered, _setting: 0

    met: dict = {}
    paired = paired_games(CHESS, [4, 5], {"one": way("one"), "other": way("other")}, player, 3, threads=2,
                          plies_at_most=10, met=met)
    assert [seed for seed, _points in paired] == [4, 5]
    assert set(met) == {(4, "one"), (4, "other"), (5, "one"), (5, "other")}
    assert all(len(positions) == 10 for positions in met.values())
    # Hers and the player's: she was asked for half of them.
    assert sum(1 for (_seed, name), positions in met.items() for _p in positions if name == "one") == 20
    assert asked == {"one": 10, "other": 10}
    assert met[(4, "one")][0].cells == an_opening(CHESS, 4)[0].cells


def test_a_test_by_games_gives_every_position_its_games_came_to_once_numbered_by_the_first_game_there(monkeypatch):
    start = an_opening(CHESS, 4)[0]
    later = an_opening(CHESS, 5)[0]

    def stand_in(_family, openings, ways, _player, setting, *, threads, met=None):
        for seed in openings:
            for name in ways:
                # Every way's game from an opening passes its first position; only one goes on to another.
                met[(seed, name)] = [start, *([later] if name == board._KEPT and seed == openings[0] else [])]
        return [(seed, {name: float(seed % 2) for name in ways}) for seed in openings]

    monkeypatch.setattr(board, "paired_games", stand_in)
    monkeypatch.setattr(board, "_afforded_and_paces", lambda _f, _w, on_test, _first: (100, {j: 1.0 for j in on_test}))
    better = _on_test()
    better.against = [(5.0, 1.0), (5.0, 0.0)]
    calls = {"n": 0}

    def away() -> bool:
        calls["n"] += 1
        return calls["n"] > 2

    met: list = []
    board._test_by_games(better, CHESS, first_weights(CHESS), "outside", object(), threads=2, seconds=1e6, seed=1,
                         called_away=away, met=met)
    assert [(game, position.key()) for game, position in met] == [(0, start.key()), (1, later.key())]


def test_a_test_by_games_is_looked_at_as_its_looks_say():
    learning = LearningFromABetterOne()
    learning.to_be_tested({"taught": {"hidden": 8}})
    said = [learning.judged({"taught": (1.0, 0.5 if n % 2 else 0.0)}, looks=(6, 12, 24, 48)) for n in range(6)]
    assert said == [None] * 5 + ["kept"] and learning.tried[-1]["judged"] == 6
    learning.to_be_tested({"taught": {"hidden": 8}})
    assert [learning.judged({"taught": (1.0, 0.0)}) for _ in range(6)] == [None] * 6


def _on_test() -> ABetterOne:
    better = ABetterOne()
    better.learning.teachers = ["outside"]
    better.learning.to_be_tested({"outside": {"hidden": 8}})
    return better


def test_a_test_by_games_plays_where_her_results_vary_and_counts_no_pair_before(monkeypatch):
    """Her games with the judgement she keeps climb the examiner's strength until they go both ways, and only then are
    the judgements on test played beside it; what she learned is kept on the pairs of games after that alone."""
    asked: list[tuple[int, float]] = []

    def stand_in(_family, openings, ways, _player, setting, *, threads):
        asked.append((len(ways), setting))
        points = []
        for seed in openings:
            hers = 1.0 if setting < 8 else float(seed % 2)
            points.append((seed, {name: hers if name == board._KEPT else 1.0 for name in ways}))
        return points

    monkeypatch.setattr(board, "paired_games", stand_in)
    monkeypatch.setattr(board, "_afforded_and_paces", lambda _f, _w, on_test, _first: (100, {j: 1.0 for j in on_test}))
    better = _on_test()
    said = board._test_by_games(better, CHESS, first_weights(CHESS), "outside", object(), threads=4, seconds=1e6,
                                seed=1)
    assert said == "kept" and asked[:4] == [(1, 1.0), (1, 2.0), (1, 4.0), (1, 8.0)]
    assert {ways for ways, _setting in asked[4:]} == {2}
    assert better.learning.tried[-1]["examiner"] == "outside, in games"
    assert better.learning.tried[-1]["judged"] == board.GAMES_LOOKED_AT[0]
    assert len(better.against) == 4 * len(asked)


def test_a_test_by_games_stops_when_she_is_called_away_and_counts_none_of_what_it_stopped(monkeypatch):
    calls = {"batches": 0}

    def stand_in(_family, openings, ways, _player, _setting, *, threads):
        calls["batches"] += 1
        return [(seed, {name: float(seed % 2) for name in ways}) for seed in openings]

    monkeypatch.setattr(board, "paired_games", stand_in)
    monkeypatch.setattr(board, "_afforded_and_paces", lambda _f, _w, on_test, _first: (100, {j: 1.0 for j in on_test}))
    better = _on_test()
    better.against = [(5.0, 1.0), (5.0, 0.0)]
    said = board._test_by_games(better, CHESS, first_weights(CHESS), "outside", object(), threads=4, seconds=1e6,
                                seed=1, called_away=lambda: calls["batches"] >= 1)
    assert said is None and calls["batches"] == 1 and better.against == [(5.0, 1.0), (5.0, 0.0)]
    assert better.learning.testing["outside"].differences == []


def test_her_games_against_the_examiner_are_kept_and_read_back():
    better = ABetterOne(against=[(3.0, 1.0), (6.0, 0.5)], looked=30_000)
    back = ABetterOne.from_bytes(better.as_bytes())
    assert back.against == [(3.0, 1.0), (6.0, 0.5)] and back.looked == 30_000
    assert ABetterOne.from_bytes(ABetterOne().as_bytes()).looked is None


def _as_kept_before(better: ABetterOne) -> bytes:
    """As a record was written before it said how many positions she looked at for a move in its games."""
    held = dict(np.load(io.BytesIO(better.as_bytes()), allow_pickle=False))
    del held["looked"]
    kept = io.BytesIO()
    np.savez(kept, **held)
    return kept.getvalue()


def test_each_judgement_on_test_looks_at_as_many_positions_as_her_longer_look_at_its_own_pace(monkeypatch):
    """LIVE 13 December 2026: half a second a move, a round of two minutes played nine openings and a judgement fitted on
    9.2 million positions was still undecided after six hours."""
    asked: list[tuple[Any, int]] = []
    monkeypatch.setattr(board, "_afforded_and_paces", lambda _f, _w, on_test, _first: (900_000, {"outside": 0.5}))
    monkeypatch.setattr(board, "search", lambda *_a, nodes, weights, **_k: asked.append((weights.learned, nodes)))

    def stand_in(_family, openings, ways, _player, _setting, *, threads):
        for way in ways.values():
            with contextlib.suppress(AttributeError):
                way(CHESS.the_start(), [])
        return [(seed, {name: float(seed % 2) for name in ways}) for seed in openings]

    monkeypatch.setattr(board, "paired_games", stand_in)
    better = _on_test()
    better.against, better.looked = [(5.0, 1.0), (5.0, 0.0)], board.LOOKS_OF_A_GAME
    board._test_by_games(better, CHESS, first_weights(CHESS), "outside", object(), threads=2, seconds=0.05, seed=1)
    assert asked[:2] == [(None, LONGER_LOOK_NODES), ({"hidden": 8}, LONGER_LOOK_NODES // 2)]


def test_results_found_at_another_length_of_look_do_not_set_the_examiners_strength(monkeypatch):
    """The setting her results vary at falls with the positions she looks at: kept from longer looks, it would put every
    game where she loses, and tell nothing. What is on test keeps the pairs it was judged on."""
    settings: list[float] = []

    def stand_in(_family, openings, ways, _player, setting, *, threads):
        settings.append(setting)
        return [(seed, {name: 1.0 if setting < 8 else float(seed % 2) for name in ways}) for seed in openings]

    monkeypatch.setattr(board, "paired_games", stand_in)
    monkeypatch.setattr(board, "_afforded_and_paces", lambda _f, _w, on_test, _first: (100, {j: 1.0 for j in on_test}))
    before = _on_test()
    before.against = [(4000.0, 1.0), (4000.0, 0.0)]
    before.learning.testing["outside"].judged(1.0, 0.0)
    before.learning.testing["outside"].by = "outside" + board._IN_GAMES
    better = ABetterOne.from_bytes(_as_kept_before(before))
    assert better.looked == 0 and better.against == before.against
    for _round in range(2):
        board._test_by_games(better, CHESS, first_weights(CHESS), "outside", object(), threads=4, seconds=0.02, seed=1)
    assert settings[:4] == [1.0, 2.0, 4.0, 8.0] and 4000.0 not in settings
    assert settings.count(1.0) == 1, "found once, and gone on from"
    assert better.looked == board.LOOKS_OF_A_GAME
    assert better.learning.testing is None or better.learning.testing["outside"].differences[0] == 1.0


def test_a_small_gain_is_found_before_the_test_ends():
    """MEASURED 13 December 2026: a fit on twice the positions is worth some 0.045 a game, at a spread of 0.54 between the
    two games of an opening. Looked at four times, to 480 openings, it was kept one time in three."""
    rng = np.random.default_rng(5)
    kept = {"no better": 0, "better": 0}
    for which, gain in (("no better", 0.0), ("better", 0.045)):
        for _ in range(60):
            learning = LearningFromABetterOne()
            learning.to_be_tested({"outside": {"hidden": 8}})
            said = None
            for points in rng.normal(gain, 0.54, board.GAMES_LOOKED_AT[-1]):
                said = learning.judged({"outside": (points, 0.0)}, looks=board.GAMES_LOOKED_AT)
                if said is not None:
                    break
            kept[which] += said == "kept"
    assert kept["better"] >= 54 and kept["no better"] <= 6


def test_a_program_plays_under_the_name_of_each_look_it_judges_at(tmp_path: Path, monkeypatch):
    """The judge her record shows best is found playing at whichever look it judged at: the program is one player,
    named at each, and plays at the setting a game gives it."""
    import core.skills.a_judge_her_world_keeps as module

    program, _log = _program(tmp_path)
    monkeypatch.setattr(module, "programs_an_app_keeps", lambda app: [program])
    players, close = players_her_world_keeps("anything", dict(CHESS.start), first=0, royal={"K"},
                                             named_at=(30_000, 1_500))
    try:
        assert sorted(players) == ["player, looking at 1500 positions", "player, looking at 30000 positions"]
        assert len(set(players.values())) == 1
    finally:
        close()
