"""What a position teaches from the side to move it teaches from the other side too: the same rows of weights read it
twice, and her compiled search reads a layer so learned as the layer itself does, at any game its rules describe."""
from __future__ import annotations

import json
import random
from dataclasses import replace

import numpy as np
import pytest

from core.agency import searching_by_kind as searching
from core.agency.pieces_by_their_kind import after, moves, outcome
from core.agency.searching_by_kind import described, first_weights, placed, search
from core.agency.what_a_kind_is_worth import Together, _from_the_other_side, side_by_side
from core.cognition import a_quick_judgement_from_slow_ones as quick
from tests.fixtures.a_game_of_pieces_to_learn import CHESS, DRAUGHTS, NOBODYS_GAME

engine = pytest.importorskip("aura_board_search")
pytestmark = [pytest.mark.unit, pytest.mark.skipif(not hasattr(engine, "hold_layer"),
                                                   reason="a build of the compiled search from before it held layers")]


def _met(family, seed: int, plies: int) -> list:
    """Positions of one game of moves chosen at random."""
    rng, position, met = random.Random(seed), family.the_start(), []
    for _ in range(plies):
        allowed = moves(family, position)
        if not allowed or outcome(family, position):
            break
        position = after(family, position, rng.choice(allowed))
        met.append(position)
    return met


def _a_layer(family, hidden: int, seed: int, *, around: int | None = None, both: bool = True) -> Together:
    rng = np.random.default_rng(seed)
    kinds, squares = list(family.kinds), family.rows * family.columns
    across = _from_the_other_side(len(kinds), squares, family.columns, around)
    layer = quick.LearnedJudgement(first=np.round(rng.normal(0, 20, (len(across), hidden)), 3),
                                   first_bias=np.round(rng.normal(0, 10, hidden), 3),
                                   out=np.round(rng.normal(0, 0.5, hidden), 5), out_bias=3.0, held_out_before=1.0,
                                   held_out_after=0.5,
                                   out_across=np.round(rng.normal(0, 0.5, hidden), 5) if both else None)
    return Together(layer, kinds, squares, family.columns, around, across)


@pytest.mark.parametrize("family", [CHESS, NOBODYS_GAME, DRAUGHTS], ids=["chess", "nobody's game", "draughts"])
@pytest.mark.parametrize("both", [True, False], ids=["both sides", "one side"])
def test_her_compiled_search_reads_a_layer_as_the_layer_judges(family, both) -> None:
    together, plain = _a_layer(family, 8, 5, both=both), first_weights(family)
    with_it = replace(plain, learned=together.as_weights())
    met = [position for seed in range(4) for position in _met(family, seed, 30)]
    order, rows = engine.seen_as_practice_sees(described(family), [placed(p) for p in met], plain.as_json())
    assert list(order) == together.kinds
    expected = together.added(side_by_side([np.array(row[0], dtype=np.int16) for row in rows]))
    assert len(met) > 60 and np.ptp(expected) > 10
    for position, added in zip(met, expected, strict=True):
        judged = [engine.evaluate(described(family), placed(position), w.as_json()) for w in (with_it, plain)]
        assert abs(judged[0] - judged[1] - added) <= 0.5 + 1e-3


def test_a_piece_seen_twice_from_the_other_side_is_where_it_was() -> None:
    for family, around in ((CHESS, 8), (NOBODYS_GAME, None)):
        across = _from_the_other_side(len(family.kinds), family.rows * family.columns, family.columns, around)
        assert np.array_equal(across[across], np.arange(len(across)))
        assert (across[:2 * family.rows * family.columns] != np.arange(2 * family.rows * family.columns)).all()


def test_a_search_judges_every_position_of_its_look_as_afresh_by_a_layer_seen_from_both_sides() -> None:
    """Her search brings each side's layer forward move by move: what it finds is what it finds where a layer that also
    weighs standing to the royal pieces, by nothing at all, makes it work every position out afresh."""
    together = _a_layer(CHESS, 16, 9)
    kept = together.as_weights()
    span = max(CHESS.rows, CHESS.columns)
    afresh = {**kept, "around": {kind: [[0.0] * 16 for _ in range(4 * span)] for kind in CHESS.kinds}}
    for position in _met(CHESS, 3, 24)[::6]:
        found = [engine.search(described(CHESS), placed(position), replace(first_weights(CHESS), learned=layer).as_json(),
                               30.0, nodes=6000) for layer in (kept, afresh)]
        assert [f["move"] for f in found] == [found[0]["move"]] * 2
        assert (found[0]["score"], found[0]["nodes"], found[0]["depth"]) == (found[1]["score"], found[1]["nodes"],
                                                                             found[1]["depth"])


def test_a_layer_is_handed_over_once_and_asked_for_by_its_key(monkeypatch) -> None:
    searching._HELD_LAYERS.clear()
    weights = replace(first_weights(CHESS), learned=_a_layer(CHESS, 16, 2).as_weights())
    handed: list[str] = []
    holding = engine.hold_layer

    class _Counting:
        def __getattr__(self, name):
            return getattr(engine, name)

        def hold_layer(self, key, layer):
            handed.append(key)
            return holding(key, layer)

    counting = _Counting()
    monkeypatch.setattr(searching, "_compiled", lambda: counting)
    position = _met(CHESS, 8, 12)[-1]
    found = [search(CHESS, position, seconds=30.0, nodes=4000, weights=weights) for _ in range(3)]
    whole = engine.search(described(CHESS), placed(position), weights.as_json(), 30.0, nodes=4000)
    assert len(handed) == 1 and len({(f.move, f.score, f.nodes) for f in found}) == 1
    assert found[0].score == whole["score"]
    # What is learned next is another layer, under a key of its own, and changes what she finds.
    other = replace(weights, learned=_a_layer(CHESS, 16, 3).as_weights())
    search(CHESS, position, seconds=30.0, nodes=4000, weights=other)
    assert len(set(handed)) == 2
    # Those handed over first are let go past what is held at once, and handed over again when asked for.
    for seed in range(20, 37):
        search(CHESS, position, seconds=30.0, nodes=200, weights=replace(weights, learned=_a_layer(CHESS, 2, seed).as_weights()))
    assert len(searching._HELD_LAYERS) <= 16
    assert search(CHESS, position, seconds=30.0, nodes=4000, weights=weights).score == whole["score"]
    assert handed.count(handed[0]) == 2
    with pytest.raises(ValueError, match="no layer is held"):
        engine.search(described(CHESS), placed(position), json.dumps({"learned": {"held": "nothing"}}), 1.0, nodes=10)


def _worth_both_ways(n: int, seed: int = 3):
    """Things of eight parts of forty, half of them one side's and half the other's, worth what the first side's parts
    come to together less what the other side's do, as the first sees it."""
    rng = np.random.default_rng(seed)
    parts = np.sort(rng.permuted(np.tile(np.arange(40), (n, 1)), axis=1)[:, :8], axis=1)
    across = np.concatenate([np.arange(20, 40), np.arange(20)])
    mine = [(np.isin(parts, (a, a + 1, a + 2)).sum(axis=1) >= 2) * 200.0 for a in range(0, 18, 3)]
    theirs = [(np.isin(parts, (20 + a, 21 + a, 22 + a)).sum(axis=1) >= 2) * 200.0 for a in range(0, 18, 3)]
    slow = sum(mine) - sum(theirs) + rng.normal(0, 10, n)
    return parts, across, slow, np.arange(n) // 20


def test_the_compiled_fit_and_the_one_here_both_learn_more_from_both_sides(monkeypatch) -> None:
    """What only three of one side's parts together tell is found from fewer things where what the other side's tell
    is learned in the same rows. Over three sets of things, as a fit on one of them may stop before it finds it."""
    monkeypatch.setattr(quick, "BATCH", 128)
    missed: dict[tuple[str, str], float] = {}
    for fit in ("compiled", "here"):
        if fit == "here":
            monkeypatch.setattr(quick, "_compiled_fit", lambda: None)
        for seed in (3, 4, 5):
            parts, across, slow, games = _worth_both_ways(4000, seed)
            for seen in ("both sides", "one side"):
                learned = quick._learned_here(parts, np.zeros(len(parts)), slow, games, inputs=40, scale=200.0,
                                              widths=(32,), across=across if seen == "both sides" else None)
                missed[fit, seen] = (missed.get((fit, seen), 0.0)
                                     + learned.held_out_after / learned.held_out_before / 3)
                back = quick.held_back(games)
                said = quick.chance_of(learned.of(parts[back], across), 200.0)
                # What it says it misses on what was held back is what the layer it hands over misses there.
                assert np.mean((said - quick.chance_of(slow[back], 200.0)) ** 2) == pytest.approx(
                    learned.held_out_after, rel=1e-2)
    for fit in ("compiled", "here"):
        assert missed[fit, "both sides"] < 0.15 and missed[fit, "both sides"] < 0.5 * missed[fit, "one side"], missed


def test_the_compiled_fit_comes_out_the_same_twice_and_as_well_shared_among_threads() -> None:
    parts, across, slow, games = _worth_both_ways(4000)
    fits = [quick._learned_here(parts, np.zeros(4000), slow, games, inputs=40, scale=200.0, widths=(8,), across=across,
                                threads=threads) for threads in (1, 1, 3)]
    assert np.array_equal(fits[0].first, fits[1].first) and np.array_equal(fits[0].out_across, fits[1].out_across)
    assert fits[2].held_out_after == pytest.approx(fits[0].held_out_after, rel=0.15)


def test_one_width_that_does_no_better_does_not_end_the_trying_where_a_fit_is_quick(monkeypatch) -> None:
    parts, across, slow, games = _worth_both_ways(400)
    missed, tried = {8: 0.02, 16: 0.03, 32: 0.04, 64: 0.01}, []

    def fitted(*_args, **how):
        hidden, sides = how["hidden"], 2 if "across" in how else 1
        tried.append(hidden)
        return 1.0, missed[hidden], np.zeros((41 + sides) * hidden + 1, dtype=np.float32).tobytes(), []

    asked = {"inputs": 40, "scale": 200.0, "widths": (8, 16, 32, 64), "across": across}
    monkeypatch.setattr(quick, "_compiled_fit", lambda: fitted)
    learned = quick._learned_here(parts, np.zeros(400), slow, games, **asked)
    assert tried == [8, 16, 32, 64] and learned.first.shape[1] == 64
    tried.clear()
    monkeypatch.setattr(quick, "_compiled_fit", lambda: None)
    monkeypatch.setattr(quick, "_fit", lambda *a: (tried.append(a[7]), (missed[a[7]], [
        np.zeros((40, a[7])), np.zeros(a[7]), np.zeros(2 * a[7]), np.zeros(1)]))[1])
    assert quick._learned_here(parts, np.zeros(400), slow, games, **asked).first.shape[1] == 8 and tried == [8, 16]


def test_a_part_with_no_number_of_its_own_from_the_other_side_is_refused() -> None:
    parts, across, slow, games = _worth_both_ways(200)
    across[3] = across[4]
    with pytest.raises(ValueError, match="no number of its own"):
        quick.learned_from_slow_ones(parts, np.zeros(200), slow, games, inputs=40, scale=200.0, across=across)


def test_the_same_occasions_are_held_back_whatever_others_there_are() -> None:
    games = np.repeat(np.arange(1000, 3000), 3)
    back = quick.held_back(games, 7)
    fewer = games[games % 2 == 0]
    assert np.array_equal(quick.held_back(fewer, 7), back[games % 2 == 0])
    assert 0.07 < back.mean() < 0.13 and not np.array_equal(back, quick.held_back(games, 8))
    assert quick.held_back(np.array([5, 5, 9]), 1).sum() in (1, 2) and not quick.held_back(np.array([4, 4]), 1).any()
