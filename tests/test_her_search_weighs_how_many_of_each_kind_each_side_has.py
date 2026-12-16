"""Her learned judgement may weigh how many of each kind each side has, beside each piece where it stands: two of a kind
may be worth more or less together than each alone, which a part for each piece cannot say. Her compiled search reads
such a layer as the layer itself judges (``Together.added``), keeps the counts move by move through every capture and
change of kind, and finds what it finds working each position out afresh. The fit numbers each kind's rows up to the
most of it any side has in what it learns from. Nothing here knows a game: the rows are drawn at random."""
from __future__ import annotations

import random
from dataclasses import replace

import numpy as np
import pytest

from core.agency.pieces_by_their_kind import after, moves, outcome
from core.agency.searching_by_kind import described, first_weights, placed
from core.agency.what_a_kind_is_worth import (
    Together,
    each_kind_counted,
    from_the_other_side_counted,
    learned_together,
    side_by_side,
)
from core.cognition import a_quick_judgement_from_slow_ones as quick
from tests.fixtures.a_game_of_pieces_to_learn import CHESS, DRAUGHTS, NOBODYS_GAME

engine = pytest.importorskip("aura_board_search")

pytestmark = pytest.mark.unit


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


def _a_layer(family, hidden: int, up_to: int, seed: int, *, both: bool = True) -> Together:
    rng = np.random.default_rng(seed)
    kinds, squares = list(family.kinds), family.rows * family.columns
    counted_at = len(kinds) * 2 * squares + squares + 1
    across = from_the_other_side_counted(len(kinds), squares, family.columns, up_to)
    first = np.round(rng.normal(0, 20, (counted_at + 2 * len(kinds) * up_to, hidden)), 3)
    layer = quick.LearnedJudgement(first=first, first_bias=np.round(rng.normal(0, 10, hidden), 3),
                                   out=np.round(rng.normal(0, 0.5, hidden), 5), out_bias=3.0,
                                   held_out_before=1.0, held_out_after=0.5,
                                   out_across=np.round(rng.normal(0, 0.5, hidden), 5) if both else None)
    return Together(layer, kinds, squares, family.columns, None, across, kinds_counted_at=counted_at,
                    counted_up_to=up_to)


@pytest.mark.parametrize("family", [CHESS, NOBODYS_GAME, DRAUGHTS], ids=["chess", "nobody's game", "draughts"])
@pytest.mark.parametrize("both", [True, False], ids=["both sides", "one side"])
@pytest.mark.parametrize("up_to", [3, 12], ids=["fewer numbers than pieces", "more"])
def test_her_compiled_search_reads_the_counts_as_the_layer_judges(family, both, up_to) -> None:
    together, plain = _a_layer(family, 8, up_to, 5, both=both), first_weights(family)
    with_it = replace(plain, learned=together.as_weights())
    met = [position for seed in range(4) for position in _met(family, seed, 60)]
    _order, rows = engine.seen_as_practice_sees(described(family), [placed(p) for p in met], plain.as_json())
    pieces = side_by_side([np.array(row[0], dtype=np.int16) for row in rows])
    expected = together.added(pieces)
    counts = each_kind_counted(pieces, len(together.kinds), together.squares)
    assert len(met) > 60 and np.ptp(expected) > 10
    # Pieces were taken in the games played, so the counts read differ from position to position.
    assert len(set(map(tuple, counts))) > 1
    for position, added in zip(met, expected, strict=True):
        judged = [engine.evaluate(described(family), placed(position), w.as_json()) for w in (with_it, plain)]
        assert abs(judged[0] - judged[1] - added) <= 0.5 + 1e-3


@pytest.mark.parametrize("family", [CHESS, DRAUGHTS], ids=["chess", "draughts"])
def test_a_search_keeps_the_counts_move_by_move_as_afresh(family) -> None:
    """Her search brings each side's layer forward move by move; a layer that also weighs standing to the royal pieces,
    by nothing at all, makes it work every position out afresh. Both find the same, through every capture."""
    kept = _a_layer(family, 16, 6, 9).as_weights()
    span = max(family.rows, family.columns)
    afresh = {**kept, "around": {kind: [[0.0] * 16 for _ in range(4 * span)] for kind in family.kinds}}
    for position in _met(family, 3, 60)[::6]:
        found = [engine.search(described(family), placed(position),
                               replace(first_weights(family), learned=layer).as_json(), 30.0, nodes=6000)
                 for layer in (kept, afresh)]
        assert [f["move"] for f in found] == [found[0]["move"]] * 2
        assert (found[0]["score"], found[0]["nodes"], found[0]["depth"]) == (found[1]["score"], found[1]["nodes"],
                                                                             found[1]["depth"])


def test_weights_for_a_board_that_names_its_kinds_otherwise_keep_the_counts() -> None:
    kept = _a_layer(CHESS, 8, 4, 2).as_weights()
    names = {kind: f"{kind}'" for kind in CHESS.kinds}
    for turned_round in (False, True):
        other = replace(first_weights(CHESS), learned=kept).under_other_names(names, turned_round=turned_round).learned
        for counted in ("counted_own", "counted_theirs"):
            assert other[counted] == {names[kind]: rows for kind, rows in kept[counted].items()}


def test_counts_of_the_wrong_size_are_refused() -> None:
    weights = _a_layer(CHESS, 8, 4, 1).as_weights()
    letter = next(iter(weights["counted_own"]))
    broken = {**weights, "counted_own": {**weights["counted_own"], letter: [[1.0] * 7] * 4}}
    with pytest.raises(ValueError):
        engine.evaluate(described(CHESS), placed(CHESS.the_start()), replace(first_weights(CHESS), learned=broken).as_json())


def test_the_other_side_reads_its_own_counts_through_the_same_rows() -> None:
    squares, kinds, up_to = 16, 3, 5
    across = from_the_other_side_counted(kinds, squares, 4, up_to)
    at = kinds * 2 * squares + squares + 1
    assert len(across) == at + 2 * kinds * up_to
    for kind in range(kinds):
        for n in range(up_to):
            mine, theirs = at + (kind * 2) * up_to + n, at + (kind * 2 + 1) * up_to + n
            assert (across[mine], across[theirs]) == (theirs, mine)
    assert sorted(across) == list(range(len(across)))


def test_a_fit_reads_each_kind_up_to_the_most_any_side_has() -> None:
    """Positions where what a longer look finds is how many pairs of one kind a side has: a fit that weighs counts
    numbers them up to the most of a kind seen, and foretells positions it was not fitted on."""
    rng = np.random.default_rng(3)
    kinds, squares, columns = ["a", "b"], 16, 4
    parts, slow = [], []
    for _ in range(3000):
        n = rng.integers(0, 5, 4)
        own_a = rng.choice(squares, n[0], replace=False)
        rest = [rng.choice(squares, k, replace=False) for k in n[1:]]
        position = np.concatenate([own_a, squares + rest[0], 2 * squares + rest[1], 3 * squares + rest[2]])
        parts.append(position.astype(np.int16))
        slow.append(40.0 * (n[0] // 2) - 40.0 * (n[1] // 2) + 5.0 * (n[2] - n[3]))
    pieces = side_by_side(parts)
    found = learned_together(pieces, np.zeros(len(parts)), np.array(slow), np.arange(len(parts)) // 3, kinds=kinds,
                             squares=squares, columns=columns, scale=100.0)
    assert found is not None
    assert found.counted_up_to == 1 + int(each_kind_counted(pieces, len(kinds), squares).max())
    kept = found.as_weights()
    assert set(kept["counted_own"]) == set(kept["counted_theirs"]) == set(kinds)
    assert all(len(rows) == found.counted_up_to for rows in kept["counted_own"].values())
    assert found.layer.held_out_after < found.layer.held_out_before / 4
