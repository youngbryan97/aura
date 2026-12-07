"""A drawn game is worth to her what her games against the opponent in front of her say: the judgement at which her
chance there is even (core/cognition/how_far_her_judgement_holds.py ``even_at``), carried into the weights she plays by
(core/agency/playing_pieces_by_kind.py ``_Rehearsing.weights_to_play``) and scored by her search for every drawn line
from her side (rust_extensions/aura_board_search ``drawn``).

LIVE 26 November 2026 her ten games against Stockfish and the 350 judgements in them all came to a loss. Against such an
opponent a draw is worth more than anything she judged, and her search held every draw worth nothing.
"""
from __future__ import annotations

import math
from dataclasses import replace

import pytest

from core.agency.pieces_by_their_kind import FIRST, after, moves
from core.agency.playing_pieces_by_kind import _Rehearsing
from core.agency.searching_by_kind import first_weights, search
from core.agency.what_a_kind_is_worth import Rehearsal
from core.cognition.how_far_her_judgement_holds import HowFarItHolds
from tests.fixtures.a_game_of_pieces_to_learn import CHESS

pytestmark = pytest.mark.unit

SCALE = 228.0


def test_with_no_games_against_an_opponent_a_draw_is_worth_nought() -> None:
    assert HowFarItHolds().even_at(SCALE) == 0.0


def test_after_games_that_all_came_to_a_loss_a_draw_is_worth_more_than_she_judged() -> None:
    held = HowFarItHolds()
    for _game in range(10):
        held.came_to([15.0, -5.0, 30.0], 0.0)
    middle = (15.0 - 5.0 + 30.0) / 3
    assert held.even_at(SCALE) == pytest.approx(middle + SCALE * math.log(11.0))


def test_where_her_games_came_to_different_ends_the_curve_says_where_her_chance_is_even() -> None:
    held = HowFarItHolds()
    for n in range(12):
        held.came_to([float(100 * (n % 4) - 150)], 1.0 if n % 4 >= 2 else 0.0)
    assert held.slope > 0
    assert held.even_at(SCALE) == pytest.approx(-held.level / held.slope)


def test_the_weights_she_plays_by_carry_it_and_her_rehearsal_does_not() -> None:
    rehearsing = _Rehearsing(rehearsal=Rehearsal(weights=first_weights(CHESS), earned=["worth"], royal=["K"]))
    rehearsing.draw_worth = 400.0
    assert rehearsing.weights_to_play(CHESS).habits["draw_worth"] == 400.0
    assert "draw_worth" not in (rehearsing.weights_for(CHESS).habits or {})


def _knights_back_and_forth(times: int = 3, column: int = 6):
    """The knights of ``column`` out and back ``times`` times: the move that brings her knight out again meets a position
    for the ``times``-th time. The first round is not counted, for a piece that has moved and come back is not the piece
    that never moved."""
    position, earlier = CHESS.the_start(), []
    out = column - 1 if column > 3 else column + 1
    shuffle = (((0, column), (2, out)), ((7, column), (5, out)), ((2, out), (0, column)), ((5, out), (7, column)))
    for start, end in shuffle * times:
        earlier.append(position)
        position = after(CHESS, position, next(m for m in moves(CHESS, position) if (m.start, m.end) == (start, end)))
    return position, earlier


OUT_AGAIN = ((0, 6), (2, 5))


def test_her_search_takes_a_draw_where_one_is_worth_much_to_her_and_not_where_it_is_worth_nought() -> None:
    position, earlier = _knights_back_and_forth()
    out_again = OUT_AGAIN
    plain = search(CHESS, position, seconds=10, weights=first_weights(CHESS), earlier=earlier, nodes=30_000,
                   threads=1, wary=FIRST)
    assert (plain.move.start, plain.move.end) != out_again
    worth = replace(first_weights(CHESS), habits={"draw_worth": 900.0})
    drawn = search(CHESS, position, seconds=10, weights=worth, earlier=earlier, nodes=30_000, threads=1, wary=FIRST)
    assert (drawn.move.start, drawn.move.end) == out_again


def test_a_position_met_once_before_in_the_game_is_no_draw_she_can_take() -> None:
    """LIVE 7 December 2026, lost against Stockfish: her king went back to positions met once before in the game, and
    each look held the return a draw, worth 2.5 of her commonest piece against that opponent; a rook down, she said four
    times she was ahead by about 2.5. The rules draw a position met three times, and the other side, which a draw costs,
    goes another way before then: met once before the look began, it is no draw."""
    position, earlier = _knights_back_and_forth(times=2)
    worth = replace(first_weights(CHESS), habits={"draw_worth": 900.0})
    found = search(CHESS, position, seconds=10, weights=worth, earlier=earlier, nodes=30_000, threads=1, wary=FIRST)
    assert found.score < 900.0 / 2, (found.move, found.score)


def test_a_position_the_other_side_could_repeat_is_a_draw_where_a_draw_is_worse_for_her() -> None:
    """The other side can go round to a position met once before as well as go another way, and her look takes the worse
    of the two for her: where a draw costs her, it is taken that the other side draws. Held as no draw at all, her
    rehearsals against herself went round freely until the rule drew them: 16 games ended in 2 wins where they had ended
    in 5, and gave 488 positions to learn from where they had given 1,537."""
    # Her knight from the second column comes out first where nothing has been met before.
    position, earlier = _knights_back_and_forth(times=1, column=1)
    out_again = ((0, 1), (2, 2))
    plain = search(CHESS, position, seconds=10, weights=first_weights(CHESS), earlier=earlier, nodes=30_000, threads=1,
                   wary=FIRST)
    assert (plain.move.start, plain.move.end) == out_again, (plain.move, plain.score)
    costly = replace(first_weights(CHESS), habits={"draw_worth": -900.0})
    found = search(CHESS, position, seconds=10, weights=costly, earlier=earlier, nodes=30_000, threads=1, wary=FIRST)
    assert (found.move.start, found.move.end) != out_again, (found.move, found.score)
