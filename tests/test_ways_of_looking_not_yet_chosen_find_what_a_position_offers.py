"""Ways of looking she has not chosen yet still find what a position offers, alone and all together.

Each is a habit of her search, off until her games against a better player say it helps (14 December 2026): no side
found to win sooner than the next ply allows; her judgement drawn toward a draw as the count toward one runs up;
corrections kept by how each side's other pieces stand; takes ordered by what they have done before; quiet moves'
histories kept by how the commonest kind stands; answers to the moves three and four plies back; a position once on a
look's best line shortened less; a score past the bound drawn toward it; the single-best-move scheme in full; and a side
that can go back to a position met on the line holding the draw it would be. None of them knows a game.
"""
from __future__ import annotations

from dataclasses import replace

import pytest

from core.agency.searching_by_kind import first_weights, search
from tests.fixtures.a_game_of_pieces_to_learn import CHESS, from_fen

#: Each way, by the habits that set it.
WAYS = {
    "outcome bounds": {"outcome_bounds": 1},
    "count nears a draw": {"count_nears_draw": 1},
    "corrected by the other pieces": {"corrected_by_others": 1},
    "takes ordered by what they did": {"takes_learned": 1},
    "history by arrangement": {"history_by_arrangement": 1},
    "answers further back": {"follow_further": 0.5},
    "once on the best line": {"once_on_best_line": 1},
    "a score past the bound drawn toward it": {"cut_blends": 1},
    "alone or not": {"singular_from": 4, "singular_margins": 0.75, "others_pass_too": 1, "not_alone_shortens": 1,
                     "far_alone_margins": 0.1},
    "going back holds a draw": {"goes_back_draws": 1},
}
ALL = {name: habit for way in WAYS.values() for name, habit in way.items()}


def _with(habits: dict) -> object:
    weights = first_weights(CHESS)
    return replace(weights, habits={**(weights.habits or {}), **habits})


@pytest.mark.parametrize("habits", [*WAYS.values(), ALL], ids=[*WAYS, "all together"])
def test_a_mate_two_moves_away_is_found(habits: dict) -> None:
    # The front rook checks on the back row; taking it lets the second through.
    found = search(CHESS, from_fen("r5k1/5ppp/8/8/8/8/3R1PPP/3R2K1 w - -"), seconds=60.0, weights=_with(habits),
                   nodes=200_000)
    assert (found.move.start, found.move.end) == ((1, 3), (7, 3)), found
    assert found.mate


@pytest.mark.parametrize("habits", [*WAYS.values(), ALL], ids=[*WAYS, "all together"])
def test_a_piece_left_where_it_can_be_taken_is_taken(habits: dict) -> None:
    found = search(CHESS, from_fen("4k3/8/8/3q4/8/4N3/8/4K3 w - -"), seconds=60.0, weights=_with(habits),
                   nodes=100_000)
    assert (found.move.start, found.move.end) == ((2, 4), (4, 3)), found


def test_bounding_by_the_nearest_end_leaves_how_near_a_mate_is() -> None:
    position = from_fen("r5k1/5ppp/8/8/8/8/3R1PPP/3R2K1 w - -")
    plain = search(CHESS, position, seconds=60.0, weights=_with({}), nodes=200_000)
    bounded = search(CHESS, position, seconds=60.0, weights=_with({"outcome_bounds": 1}), nodes=200_000)
    assert plain.mate and bounded.mate
    assert bounded.score == plain.score
