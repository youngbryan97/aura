"""How far each piece stands from what each side must keep safe, as parts her learned judgement weighs
(core/agency/standing_to_what_is_kept_safe.py, core/agency/what_a_kind_is_worth.py, the compiled search's learned layer).

Bryan, 29 November 2026: "learn and generalize its strategy ... Not in the sense of coding its literal chess strategy.
But the logic and reasoning and math and principles behind it". The strongest player she has met keys its judgement of
every piece to where its own royal piece stands. Here that is general: the royal kinds are those her rules hold royal.
"""
from __future__ import annotations

import json
import logging

import numpy as np
import pytest

import core.agency.what_a_kind_is_worth as worth
from core.agency.searching_by_kind import Weights, described, first_weights, placed
from core.agency.standing_to_what_is_kept_safe import parts_around, span, with_standing_parts
from tests.fixtures.a_game_of_pieces_to_learn import CHESS

pytestmark = pytest.mark.unit


def test_each_piece_is_counted_by_how_many_steps_it_stands_from_each_sides_royal_piece() -> None:
    # A board of three by three: kind 0 royal, kind 1 not. The mover's royal at (0, 0), a piece of the mover's at
    # (1, 1), the other side's royal at (2, 2).
    squares, columns, at = 9, 3, 100
    parts = np.array([0 * 9 + 0, (1 * 2 + 0) * 9 + 4, (0 * 2 + 1) * 9 + 8])
    found = sorted(parts_around(parts, squares=squares, columns=columns, royal={0}, at=at).tolist())
    assert span(3, 3) == 3

    def part(kind: int, theirs: int, whose: int, steps: int) -> int:
        return at + ((kind * 2 + theirs) * 2 + whose) * 3 + steps

    assert found == sorted([part(0, 0, 0, 0), part(1, 0, 0, 1), part(0, 1, 0, 2),
                            part(0, 0, 1, 2), part(1, 0, 1, 1), part(0, 1, 1, 0)])
    # A world with no royal kind gives no such parts.
    assert parts_around(parts, squares=squares, columns=columns, royal=(), at=at).tolist() == []


def test_batched_features_keep_every_observation_separate() -> None:
    rng = np.random.default_rng(27)
    squares, columns, width, at = 48, 8, 19, 500
    counts = rng.integers(0, width, size=600)
    packed = np.full((len(counts), width), -1, dtype=np.int64)
    for row, count in zip(packed, counts, strict=True):
        row[:count] = rng.integers(0, 8 * squares, size=count)
        row[count] = 8 * squares + count
    royal = {0, 3}
    expanded = with_standing_parts(packed, counts, squares=squares, columns=columns, royal=royal, at=at)
    np.testing.assert_array_equal(expanded[:, :width], packed)
    for row, count, extra in zip(packed, counts, expanded[:, width:], strict=True):
        expected = parts_around(row[:count], squares=squares, columns=columns, royal=royal, at=at)
        np.testing.assert_array_equal(np.sort(extra[extra >= 0]), np.sort(expected))


def _standing_matters(n: int = 3000, seed: int = 1) -> worth.LookedAtLonger:
    """Positions on a board of four by four whose worth turns on whether the mover's piece stands next to its own
    royal piece, wherever the two are: what no square of either says alone."""
    rng = np.random.default_rng(seed)
    kept = worth.LookedAtLonger(kinds=["K", "P"], squares=16, columns=4)
    for i in range(n):
        own_k, their_k, own_p = rng.choice(16, size=3, replace=False)
        (kr, kc), (pr, pc) = divmod(int(own_k), 4), divmod(int(own_p), 4)
        beside = max(abs(kr - pr), abs(kc - pc)) == 1
        kept.parts.append(np.array([0 * 16 + own_k, (0 * 2 + 1) * 16 + their_k, (1 * 2 + 0) * 16 + own_p], dtype=np.int16))
        kept.glance.append(0.0)
        kept.slow.append(250.0 if beside else -250.0)
        kept.game.append(i // 10)
    kept.scales = [200.0]
    return kept


def test_where_standing_to_the_royal_piece_foretells_her_longer_look_better_it_is_kept(caplog) -> None:
    kept = _standing_matters()
    with caplog.at_level(logging.INFO, logger="Aura.WhatAKindIsWorth"):
        learned = kept.judgement(seed=3, royal=["K"])
    assert learned is not None and "around" in learned
    assert set(learned["around"]) == {"K", "P"} and len(learned["around"]["P"]) == 4 * span(4, 4) == 16
    plain = kept.judgement(seed=3)
    assert plain is None or "around" not in plain
    assert plain is None or learned["held_out"][1] < plain["held_out"][1]


def test_where_it_foretells_no_better_the_layer_without_it_is_kept() -> None:
    kept = _standing_matters()
    # Worth that turns on one square alone, which the layer without these parts holds as well.
    kept.slow = [250.0 if int(p[2]) % 16 == 5 else -250.0 for p in kept.parts]
    learned = kept.judgement(seed=3, royal=["K"])
    plain = kept.judgement(seed=3)
    if learned is not None and "around" in learned:
        assert plain is None or learned["held_out"][1] < plain["held_out"][1]


engine = pytest.importorskip("aura_board_search")


def _with_around(rows_for_n: dict[int, float]) -> Weights:
    """Weights whose learned layer is one unit passing on only what its rows around the royal pieces add: for the
    mover's knights, by the row index given."""
    whole = span(CHESS.rows, CHESS.columns)
    zeros = [[0.0] for _ in range(CHESS.rows * CHESS.columns)]
    around = {letter: [[rows_for_n.get(n, 0.0)] if letter == "N" else [0.0] for n in range(4 * whole)]
              for letter in CHESS.kinds}
    learned = {"hidden": 1, "columns": CHESS.columns, "own": {k: zeros for k in CHESS.kinds},
               "theirs": {k: zeros for k in CHESS.kinds}, "count": [], "first_bias": [0.0], "out": [1.0],
               "out_bias": 0.0, "around": around}
    weights = first_weights(CHESS)
    weights.learned = learned
    return weights


def test_the_compiled_judgement_weighs_how_far_a_piece_stands_from_its_own_royal_piece() -> None:
    from core.agency.pieces_by_their_kind import FIRST, Position

    # The mover's knight one step from the mover's royal piece: its row is (theirs 0, whose royal 0, one step).
    weights = _with_around({1: 80.0})
    near = Position(cells={(0, 4): (FIRST, "K"), (1, 4): (FIRST, "N"), (7, 4): (1, "K")}, turn=FIRST, unmoved=frozenset())
    far = Position(cells={(0, 4): (FIRST, "K"), (4, 1): (FIRST, "N"), (7, 4): (1, "K")}, turn=FIRST, unmoved=frozenset())
    without = first_weights(CHESS)

    def judged(position: Position, w: Weights) -> int:
        return engine.evaluate(described(CHESS), placed(position), w.as_json())

    assert judged(near, weights) - judged(near, without) == 80
    assert judged(far, weights) - judged(far, without) == 0
    # Weights with no rows around the royal pieces are judged as before.
    assert json.loads(without.as_json()).get("learned") is None


def test_rows_around_the_royal_pieces_carry_over_to_other_names_from_either_side() -> None:
    weights = _with_around({5: 1.0})
    names = {letter: letter.lower() for letter in CHESS.kinds}
    renamed = weights.under_other_names(names, turned_round=True)
    assert set(renamed.learned["around"]) == set(names.values())
    # Steps apart are the same seen from the other side of a board.
    assert renamed.learned["around"]["n"] == weights.learned["around"]["N"]
