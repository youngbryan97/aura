"""A second hidden layer between her learned judgement's first layer and its output: her compiled search reads it as the
layer itself does, move by move as afresh, and her fit keeps one only where it foretells positions held back better.

With one layer, what each unit says counts for the same whatever the others say. A second lets it count for more or
less as the rest stand. MEASURED 15 December 2026 on 4.65 million of her positions, 128 wide, the error on positions
held back over three starts of the fit: one layer 0.009181, a second of 16 units 0.008818, of 32 units 0.008920. It
won no more of her games at equal time (core/agency/learning_from_a_better_one_at_a_board.SECONDS_TAUGHT), so her
lessons try none; what is held here is that it is read and fitted rightly where one is asked for."""
from __future__ import annotations

import random
from dataclasses import replace

import numpy as np
import pytest

from core.agency.pieces_by_their_kind import after, moves, outcome
from core.agency.searching_by_kind import described, first_weights, placed
from core.agency.what_a_kind_is_worth import Together, _from_the_other_side, side_by_side
from core.cognition import a_quick_judgement_from_slow_ones as quick
from tests.fixtures.a_game_of_pieces_to_learn import CHESS, DRAUGHTS, NOBODYS_GAME

engine = pytest.importorskip("aura_board_search")


def _takes_a_second_layer() -> bool:
    try:
        engine.a_layer_fitted(np.zeros((1, 1), np.int16), 1, np.zeros(1, np.float32), np.zeros(1, np.float32),
                              np.zeros(1, np.int32), np.zeros(1, np.int32), inputs=1, hidden=1, scale=1.0, unit=1.0,
                              batch=1, rate=0.0, pull=0.0, passes=0, patience=1, seed=0, second=1)
    except TypeError:
        return False
    return True


pytestmark = [pytest.mark.unit, pytest.mark.skipif(not hasattr(engine, "a_layer_fitted") or not _takes_a_second_layer(),
                                                   reason="a build of the compiled search from before a second layer")]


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


def _a_layer(family, hidden: int, second: int, seed: int, *, both: bool = True) -> Together:
    rng = np.random.default_rng(seed)
    kinds, squares = list(family.kinds), family.rows * family.columns
    across = _from_the_other_side(len(kinds), squares, family.columns, None)
    sides = 2 if both else 1
    layer = quick.LearnedJudgement(first=np.round(rng.normal(0, 20, (len(across), hidden)), 3),
                                   first_bias=np.round(rng.normal(0, 10, hidden), 3),
                                   out=np.round(rng.normal(0, 0.5, second), 5), out_bias=3.0, held_out_before=1.0,
                                   held_out_after=0.5, upper=np.round(rng.normal(0, 0.3, (sides * hidden, second)), 5),
                                   upper_bias=np.round(rng.normal(0, 10, second), 3))
    return Together(layer, kinds, squares, family.columns, None, across)


@pytest.mark.parametrize("family", [CHESS, NOBODYS_GAME, DRAUGHTS], ids=["chess", "nobody's game", "draughts"])
@pytest.mark.parametrize("both", [True, False], ids=["both sides", "one side"])
def test_her_compiled_search_reads_a_second_layer_as_the_layer_judges(family, both) -> None:
    together, plain = _a_layer(family, 8, 5, 5, both=both), first_weights(family)
    with_it = replace(plain, learned=together.as_weights())
    met = [position for seed in range(4) for position in _met(family, seed, 30)]
    order, rows = engine.seen_as_practice_sees(described(family), [placed(p) for p in met], plain.as_json())
    assert list(order) == together.kinds
    expected = together.added(side_by_side([np.array(row[0], dtype=np.int16) for row in rows]))
    assert len(met) > 60 and np.ptp(expected) > 10
    for position, added in zip(met, expected, strict=True):
        judged = [engine.evaluate(described(family), placed(position), w.as_json()) for w in (with_it, plain)]
        assert abs(judged[0] - judged[1] - added) <= 0.5 + 1e-3


def test_a_search_judges_every_position_by_a_second_layer_as_afresh() -> None:
    """Her search brings each side's first layer forward move by move and reads the second from it: what it finds is
    what it finds where a layer that also weighs standing to the royal pieces, by nothing at all, makes it work every
    position out afresh."""
    kept = _a_layer(CHESS, 16, 6, 9).as_weights()
    span = max(CHESS.rows, CHESS.columns)
    afresh = {**kept, "around": {kind: [[0.0] * 16 for _ in range(4 * span)] for kind in CHESS.kinds}}
    for position in _met(CHESS, 3, 24)[::6]:
        found = [engine.search(described(CHESS), placed(position), replace(first_weights(CHESS), learned=layer).as_json(),
                               30.0, nodes=6000) for layer in (kept, afresh)]
        assert [f["move"] for f in found] == [found[0]["move"]] * 2
        assert (found[0]["score"], found[0]["nodes"], found[0]["depth"]) == (found[1]["score"], found[1]["nodes"],
                                                                             found[1]["depth"])


def test_a_second_layer_whose_sizes_disagree_is_refused() -> None:
    weights = _a_layer(CHESS, 8, 4, 1).as_weights()
    position = CHESS.the_start()
    for broken in ({**weights, "out": weights["out"][:3]}, {**weights, "upper": weights["upper"][:5]},
                   {**weights, "upper": [row[:3] for row in weights["upper"]]},
                   {**weights, "across": [0.1] * 8}):
        with pytest.raises(ValueError):
            engine.evaluate(described(CHESS), placed(position), replace(first_weights(CHESS), learned=broken).as_json())


def _a_problem_of_pairs(seed: int, things: int = 6000, inputs: int = 24):
    """Things of three parts whose slower judgement rests on which pairs of parts stand together."""
    rng = np.random.default_rng(seed)
    parts = np.stack([rng.choice(inputs, 3, replace=False) for _ in range(things)]).astype(np.int16)
    pair = rng.normal(0, 150, (inputs, inputs))
    slow = np.array([pair[a, b] + pair[b, c] - pair[a, c] for a, b, c in parts], dtype=np.float64)
    occasions = np.arange(things, dtype=np.int64) // 6
    return parts, np.zeros(things), slow, occasions, inputs


def test_her_fit_reads_back_a_second_layer_as_it_held_it_against_what_was_held_back() -> None:
    parts, glance, slow, occasions, inputs = _a_problem_of_pairs(3)
    learned = quick._learned_here(parts, glance, slow, occasions, inputs=inputs, scale=100.0, seed=2, widths=(16,),
                                  threads=2, seconds=(6,))
    assert learned is not None and learned.upper is not None and learned.upper.shape == (16, 6)
    held = quick.held_back(occasions, 2)
    said = quick.chance_of(glance[held] + learned.of(parts[held]), 100.0)
    error = float(np.mean((said - quick.chance_of(slow[held], 100.0)) ** 2))
    assert error == pytest.approx(learned.held_out_after, rel=1e-4)


def test_her_fit_keeps_a_second_layer_only_where_it_foretells_better() -> None:
    parts, glance, slow, occasions, inputs = _a_problem_of_pairs(4)
    alone = quick._learned_here(parts, glance, slow, occasions, inputs=inputs, scale=100.0, seed=2, widths=(16,),
                                threads=2)
    either = quick._learned_here(parts, glance, slow, occasions, inputs=inputs, scale=100.0, seed=2, widths=(16,),
                                 threads=2, seconds=(0, 6))
    assert alone is not None and either is not None and alone.upper is None
    assert either.held_out_after <= alone.held_out_after
    assert (either.upper is not None) == (either.held_out_after < alone.held_out_after)
