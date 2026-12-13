"""Her search's habits moved by trying them in the world she is in (core/agency/how_she_looks_set_by_trying.py): only
the habits a look of a fixed length can feel, each moved toward the side of it that did better, and what a run found
kept only where the sequential test finds it better than what she has.

LIVE 26 November 2026 her search's habits stood where they were set by hand on 22 November, measured in one world,
and nothing she did moved them.
"""
from __future__ import annotations

import math

import pytest

import core.agency.how_she_looks_set_by_trying as trying
from core.agency.pieces_by_their_kind import after, moves
from core.agency.searching_by_kind import _compiled, first_weights
from tests.fixtures.a_game_of_pieces_to_learn import NOBODYS_GAME

pytestmark = pytest.mark.unit

needs_the_compiled_search = pytest.mark.skipif(
    _compiled() is None or not hasattr(_compiled(), "habits_as_set"), reason="the compiled search is not built")


def _positions() -> list:
    found, position = [], NOBODYS_GAME.the_start()
    for _ in range(12):
        legal = moves(NOBODYS_GAME, position)
        if not legal:
            break
        position = after(NOBODYS_GAME, position, legal[len(legal) // 2])
        found.append(position)
    return found


@needs_the_compiled_search
def test_only_habits_a_look_of_fixed_length_can_feel_are_moved() -> None:
    felt = trying.felt_habits(NOBODYS_GAME, _positions(), first_weights(NOBODYS_GAME), 3000)
    assert felt
    # How a second thread's look is spread, and how a clock is spent, change nothing a single fixed look does.
    assert "helpers_spread" not in felt and "steady_share" not in felt
    assert all(trying.habits_as_set()[name] > 0 for name in felt)


def _plays(score):
    """Pairs played where ``score`` says what the first of two ways of looking scores against the second: ten at a time."""
    def play(run: trying.Trying, first: int, _seconds: float) -> dict[int, float]:
        return {pair: score(*run.asked(pair)[:2], pair) for pair in range(first, first + 10)}

    return play


def test_each_habit_moves_toward_the_side_that_won() -> None:
    run = trying.Trying.begun(["a", "b", "c"], {"a": 1.0, "b": 2.0, "c": 4.0}, pairs_given=10, seed=5)
    before = dict(run.at)
    up, down, _opening = run.asked(0)
    run.came(0, 1.0)
    for name in run.names:
        assert math.copysign(1.0, run.at[name] - before[name]) == math.copysign(1.0, up[name] - down[name])
        assert abs(run.at[name] - before[name]) == pytest.approx(trying.STEP * trying.SHARE)


def test_a_run_finds_what_is_better_where_one_pair_says_almost_nothing() -> None:
    """Sixteen habits, some mattering much more than others, each best some way off from where it stands, 60 Elo in
    all to be had, and pairs of games that spread as hers do. As until 12 December 2026, a pair moving a habit by the
    whole share, the same run ends worse than it began."""
    import random

    import numpy as np

    def found(step: float, monkeypatch: pytest.MonkeyPatch) -> float:
        monkeypatch.setattr(trying, "STEP", step)
        worth = []
        for seed in range(5):
            draw = np.random.default_rng(seed)
            names = [f"h{i}" for i in range(16)]
            best = dict(zip(names, draw.normal(0.0, 0.35, 16), strict=True))
            matters = dict(zip(names, draw.exponential(1.0, 16), strict=True))
            weight = 60.0 / sum(matters[n] * best[n] ** 2 for n in names)

            def elo(habits, best=best, matters=matters, weight=weight) -> float:
                return -weight * sum(matters[n] * (math.log(v) - best[n]) ** 2 for n, v in habits.items())

            run = trying.Trying.begun(names, dict.fromkeys(names, 1.0), pairs_given=3000, seed=seed)
            noise = random.Random(seed)
            for pair in range(3000):
                up, down, _ = run.asked(pair)
                chance = 1 / (1 + 10 ** ((elo(down) - elo(up)) / 400))
                run.came(pair, min(1.0, max(0.0, noise.gauss(chance, 0.21))))
            worth.append(elo(run.habits()) + 60.0)
        return sum(worth) / len(worth)

    with pytest.MonkeyPatch.context() as patched:
        assert found(trying.STEP, patched) > 15.0
        assert found(1.0, patched) < 0.0


def test_a_run_that_found_what_she_has_is_no_better() -> None:
    run = trying.Trying.begun(["a"], {"a": 1.0}, pairs_given=300, seed=2)
    said = None
    for _ in range(100):
        said = said or run.a_round({"a": 1.0}, _plays(lambda *_: 0.5), seconds=0.02)
    assert said == "no better" and run.played >= 300


def test_the_pairs_of_a_run_are_played_once_each_and_its_test_begins_from_the_first() -> None:
    asked: list[tuple[bool, int]] = []

    def play(run: trying.Trying, first: int, _seconds: float) -> dict[int, float]:
        asked.append((run.found is not None, first))
        # A pair begun and not finished when the time was up is passed over.
        return {first: 0.5, first + 2: 0.5}

    run = trying.Trying.begun(["a"], {"a": 1.0}, pairs_given=4, seed=2)
    calls = iter([False] * 4 + [True] * 10)
    # Level after as many pairs as the run had is no better.
    assert run.a_round({"a": 1.0}, play, 30.0, called_away=lambda: next(calls)) == "no better"
    assert asked == [(False, 0), (False, 3), (True, 0), (True, 3)]
    assert run.played == 4 and len(run.tested) == 4


def _a_rehearsal(monkeypatch, pairs: int):
    import core.agency.what_a_kind_is_worth as worth

    monkeypatch.setattr(trying, "felt_habits", lambda *args, **kwargs: ["shorten_by"])
    monkeypatch.setattr(trying, "habits_as_set", lambda: {"shorten_by": 2.25})
    monkeypatch.setattr(trying, "PAIRS_GIVEN", pairs)
    rehearsal = worth.a_first_rehearsal(NOBODYS_GAME)
    rehearsal.rounds = 1
    return rehearsal


def test_habits_a_run_finds_better_are_the_ones_she_plays_by(monkeypatch) -> None:
    rehearsal = _a_rehearsal(monkeypatch, 60)
    # Whatever looks less far at late moves wins.
    play = _plays(lambda these, those, _pair: 1.0 if these["shorten_by"] < those["shorten_by"] else 0.0)
    last: dict = {}
    for _ in range(40):
        last = trying.a_round_of_trying(rehearsal, NOBODYS_GAME, seconds=0.01, play=play)
        if "kept" in last:
            break
        assert rehearsal.trying_looks
    assert last["kept"] is True
    assert rehearsal.weights.habits["shorten_by"] == pytest.approx(last["habits"]["shorten_by"], abs=1e-3)
    assert rehearsal.weights.habits["shorten_by"] < 2.25
    assert rehearsal.trying_looks is None


def test_a_run_of_the_old_rule_is_begun_again(monkeypatch) -> None:
    """A run under way on 12 December 2026 had its habits where its steps had thrown them."""
    rehearsal = _a_rehearsal(monkeypatch, 1_000_000)
    rehearsal.trying_looks = {"names": ["shorten_by"], "at": {"shorten_by": 2.4}, "pairs_given": 400, "played": 399,
                              "seed": 550, "scores": [0.5], "found": None, "tested": [], "tested_by": "a program",
                              "against": {}, "seed_turns": 32}
    trying.a_round_of_trying(rehearsal, NOBODYS_GAME, seconds=0.01, play=_plays(lambda *_: 0.5))
    back = trying.Trying.from_dict(rehearsal.trying_looks)
    assert back is not None and back.seed == 1 and back.at["shorten_by"] == pytest.approx(math.log(2.25), abs=0.01)


def test_a_run_under_way_is_kept_with_her_record_and_comes_back() -> None:
    import core.agency.what_a_kind_is_worth as worth
    import core.skills.screen_pursuit_board_of_pieces as pursuit
    from core.perception.pieces_by_their_look import Looks

    from tests.fixtures.a_game_of_pieces_to_learn import CHESS

    rehearsal = worth.a_first_rehearsal(CHESS)
    rehearsal.earned = ["worth"]
    run = trying.Trying.begun(["shorten_by"], {"shorten_by": 2.25}, pairs_given=8000, seed=3)
    run.played, run.scores, run.next_pair = 2, [0.5, 0.75], 4
    rehearsal.trying_looks = run.as_dict()
    pursuit._keep_what_she_learned("A Board App", Looks(), None, rehearsal)
    back = pursuit._what_she_kept("A Board App")["rehearsal"]
    assert trying.Trying.from_dict(back.trying_looks) == run


def test_no_pair_is_played_once_she_is_called_away() -> None:
    run = trying.Trying.begun(["shorten_by"], {"shorten_by": 2.25}, pairs_given=400, seed=3)
    played: list[int] = []

    def play(_run: trying.Trying, first: int, _seconds: float) -> dict[int, float]:
        played.append(first)
        return {first: 0.5}

    assert run.a_round({"shorten_by": 2.25}, play, 30.0, called_away=lambda: True) is None
    assert played == [] and run.played == 0


@needs_the_compiled_search
def test_the_pairs_are_played_in_processes_of_their_own() -> None:
    weights = first_weights(NOBODYS_GAME)
    run = trying.Trying.begun(["shorten_by"], {"shorten_by": 2.25}, pairs_given=6, seed=3)
    scored = trying.pairs_played(NOBODYS_GAME, weights, 200, processes=2)(run, 0, 60.0)
    assert sorted(scored) == [0, 1, 2, 3, 4, 5]
    assert all(0.0 <= score <= 1.0 for score in scored.values())
    # Each is the pair the run asked for, as it would be played here.
    from core.agency.searching_by_kind import described, placed

    these, those, opening = run.asked(4)
    assert scored[4] == trying.paired(_compiled(), described(NOBODYS_GAME), placed(NOBODYS_GAME.the_start()),
                                      NOBODYS_GAME, weights, these, those, 200, seed=opening)


def test_setting_how_she_looks_is_a_kind_of_practice_paid_by_what_its_test_comes_to() -> None:
    import core.agency.practising_between_games as practice

    kind = "tries how she looks"
    assert kind in practice._ROUNDS and kind in practice._A_ROUND_OF
    under_way = {"tried how she looks": {"felt": 12, "moving": 150, "tested": 0}}
    assert practice._tests_decided(kind, under_way) == []
    for kept in (True, False):
        assert practice._tests_decided(kind, {"tried how she looks": {"kept": kept}}) == [(kind, kept)]
