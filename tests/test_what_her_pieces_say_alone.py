"""What her pieces say one by one is what her search reads where a layer was learned over them alone, and a position
teaches as it stands in a mirror where her rules are the same in one."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from core.agency.pieces_by_their_kind import Family, Kind, Step
from core.agency.searching_by_kind import described, first_weights, placed
from core.agency.what_a_kind_is_worth import learned_together_from, side_by_side
from core.agency.what_pieces_say_alone import (
    PiecesAlone,
    each_part_in_a_mirror,
    the_same_in_a_mirror,
)
from core.cognition.a_quick_judgement_from_slow_ones import learned_a_block_at_a_time
from tests.fixtures.a_game_of_pieces_to_learn import CHESS, from_fen

PLACES = ("r2q1rk1/pp2bppp/2n1pn2/3p4/3P4/2NBPN2/PP3PPP/R2Q1RK1 w - -", "8/5k2/3p4/1p1Pp2p/pP2Pp1P/P4P1K/8/8 b - -",
          "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq -", "6k1/5ppp/8/8/8/8/r4PPP/1R4K1 b - -")
KINDS = list(CHESS.kinds)


def _pieces(position) -> np.ndarray:
    """A position's parts as her practice keeps them: each piece as the side to move sees it."""
    parts = []
    for (row, column), (side, letter) in position.cells.items():
        seen = row if position.turn == 0 else CHESS.rows - 1 - row
        parts.append((KINDS.index(letter) * 2 + (side != position.turn)) * 64 + seen * 8 + column)
    return np.array(sorted(parts), dtype=np.int16)


def _weights():
    """Judging by tables of no pattern, so that a piece read on the wrong square, or for the wrong side, shows."""
    drawn = np.random.default_rng(3)
    by_kind = {name: {k: drawn.normal(0, 40, (8, 8)).round(1).tolist() for k in KINDS} for name in ("squares", "emptying")}
    return replace(first_weights(CHESS), tempo=7.4, learned=None, habits={}, mobility=dict.fromkeys(KINDS, 5.0), **by_kind)


def _a_layer_that_adds_nothing() -> dict:
    rows = [[0.0] * 8 for _ in range(64)]
    return {"hidden": 8, "columns": 8, "own": dict.fromkeys(KINDS, rows), "theirs": dict.fromkeys(KINDS, rows),
            "first_bias": [0.0] * 8, "out": [0.0] * 8, "out_bias": 0.0, "by_pieces_alone": True}


def test_her_search_reads_the_pieces_alone_exactly_as_they_are_read_here() -> None:
    engine = pytest.importorskip("aura_board_search")
    weights = _weights()
    alone = PiecesAlone.of(weights, KINDS, CHESS)
    walked = 0
    for fen in PLACES:
        position = from_fen(fen)
        by_engine = engine.evaluate(described(CHESS), placed(position),
                                    replace(weights, learned=_a_layer_that_adds_nothing()).as_json())
        assert alone.look(_pieces(position)[None])[0] == by_engine, fen
        whole = engine.evaluate(described(CHESS), placed(position), weights.as_json())
        walked += whole != by_engine
    assert walked, "her whole first look walks out along every line too"


def test_a_mirror_is_read_from_the_rules() -> None:
    assert the_same_in_a_mirror(CHESS)
    leans = Family("leans", 5, 5, {"a": Kind("a", (Step(((1, 0), (0, 1))),))})
    assert not the_same_in_a_mirror(leans), "a kind that goes to the right and not to the left"
    assert not the_same_in_a_mirror(Family("no kinds known", 5, 5, {}))


def test_a_part_and_its_image_are_each_others() -> None:
    image = each_part_in_a_mirror(len(KINDS), 64, 8)
    assert np.array_equal(image[image], np.arange(len(image)))
    position = from_fen(PLACES[0])
    turned = replace(position, cells={(row, 7 - column): held for (row, column), held in position.cells.items()})
    assert sorted(image[_pieces(position)]) == list(_pieces(turned))


def test_a_layer_taught_with_images_knows_what_it_was_shown_only_one_way_round() -> None:
    """What decides is where a piece stands in its row. Shown on one half only, its worth on the other is known where
    each thing teaches as it stands in a mirror, and not where it does not."""
    drawn = np.random.default_rng(5)
    kinds, squares, columns = 1, 16, 4
    image = np.array([*each_part_in_a_mirror(kinds, squares, columns)], dtype=np.int32)
    mine = drawn.integers(0, 4, 3000) * 4 + drawn.integers(0, 2, 3000)
    theirs = 16 + drawn.integers(0, 16, 3000)
    parts = np.stack([mine, theirs], axis=1)
    edge = (mine % 4 == 0)
    slow = np.where(edge, 150.0, -150.0)
    nothing = np.zeros(3000)

    def fitted(with_images: bool):
        block = (parts, nothing, slow, np.arange(3000) // 10, *((nothing,) if with_images else ()))
        return learned_a_block_at_a_time(lambda: iter([block]), inputs=len(image), scale=100.0, widths=(16,),
                                         image=image if with_images else None)

    other_half = np.stack([image[mine], theirs], axis=1)[:400]
    known, unknown = fitted(True).of(other_half), fitted(False).of(other_half)
    told = slow[:400]
    assert np.mean((known - told) ** 2) < 0.1 * np.mean((unknown - told) ** 2)


def test_what_she_learns_over_the_pieces_alone_says_so_and_foretells() -> None:
    drawn = np.random.default_rng(7)
    weights = _weights()
    alone = PiecesAlone.of(weights, KINDS, CHESS)
    rows = []
    for fen in PLACES:
        held = list(from_fen(fen).cells.values())
        for _ in range(400):
            squares = drawn.permutation(64)[:len(held)]
            rows.append(np.array(sorted((KINDS.index(letter) * 2 + side) * 64 + sq
                                        for (side, letter), sq in zip(held, squares, strict=True)), dtype=np.int16))
    pieces = side_by_side(rows)
    # What a better judge sees that no piece says by itself: whether the two queens stand on one column.
    mine, theirs = ((pieces // 64 == KINDS.index("Q") * 2 + side) for side in (0, 1))
    column = [np.where(q.any(axis=1), (np.where(q, pieces, 0).sum(axis=1)) % 8, -1 - i) for i, q in enumerate((mine, theirs))]
    slow = alone.look(pieces) + np.where(column[0] == column[1], 250.0, 0.0)
    wrong_glance = np.full(len(pieces), 1e4)
    found = learned_together_from(lambda: iter([(pieces, wrong_glance, slow, np.arange(len(pieces)) // 8)]), kinds=KINDS,
                                  squares=64, columns=8, scale=200.0, widths=(16,), alone=alone, mirrored=True)
    assert found is not None and found.as_weights()["by_pieces_alone"] is True
    assert found.layer.held_out_after < found.layer.held_out_before
