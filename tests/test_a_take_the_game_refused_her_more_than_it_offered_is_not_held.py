"""A way of taking that the game refused her more often than it was seen to offer one is not held
(core/agency/how_the_pieces_move.py).

LIVE 5 December 2026, game 4 against Stockfish: her forward-stepping kind had been seen to take straight ahead three
times, misreadings all, and the game had refused her that take eight times. Three sightings are as many as a way is
believed on, so her rules held that it moves or takes straight ahead. On most turns a piece of theirs landed in front of
one of hers, she tried to take it, was refused, and looked again from the start: half of each turn went so.
"""
from __future__ import annotations

import pytest

from core.agency.how_the_pieces_move import SEEN_TO_BELIEVE, HowThePiecesMove
from core.agency.pieces_by_their_kind import Move
from tests.fixtures.a_game_of_pieces_to_learn import CHESS, from_fen

pytestmark = pytest.mark.unit

AHEAD = (1, 0)


def _rules(took: int, would_not_take: int = 0, refused: int = 0) -> HowThePiecesMove:
    rules = HowThePiecesMove.from_the_start(CHESS.rows, CHESS.columns, CHESS.start)
    board = from_fen("4k3/8/8/8/8/8/4P3/4K3 w - -")
    for _ in range(6):
        rules.offered(board, (1, 4), {(2, 4), (3, 4)}, family=CHESS)
    way = rules.seen["P"][AHEAD]
    way.took, way.would_not_take = took, would_not_take
    if refused:
        way.refused_taking_at = {1: refused}
    return rules


def _ways_ahead(rules: HowThePiecesMove) -> set[str]:
    return {step.may for step in rules.family().kinds["P"].steps if step.offsets == (AHEAD,)}


def test_as_her_record_stood_the_way_ahead_only_moves() -> None:
    assert _ways_ahead(_rules(took=3, would_not_take=12, refused=8)) == {"moves"}


def test_a_take_seen_often_is_held_against_a_refusal_or_two() -> None:
    assert _ways_ahead(_rules(took=60, refused=2)) != {"moves"}


def test_a_take_seen_as_often_as_a_way_is_believed_on_still_stands_against_takes_only_not_offered() -> None:
    """Takes the game did not offer are her reading of what it showed, as its offers are: against those, three
    sightings still hold (test_a_taking_seen_once_and_refused_more_is_not_held)."""
    assert _ways_ahead(_rules(took=SEEN_TO_BELIEVE, would_not_take=SEEN_TO_BELIEVE + 1)) == {"either"}


def test_refusals_of_her_takes_as_they_come_let_the_way_go() -> None:
    rules = _rules(took=SEEN_TO_BELIEVE)
    # Theirs stands in front of hers, nothing of hers is left open by taking it: the refusal is of the way.
    board = from_fen("4k3/8/8/8/8/4p3/4P3/4K3 w - -")
    take = Move((1, 4), (2, 4), taken_at=(2, 4))
    rules.refused(board, take, CHESS)
    assert _ways_ahead(rules) == {"either"}, "one refusal against three sightings is not yet enough"
    for _ in range(SEEN_TO_BELIEVE):
        rules.refused(board, take, CHESS)
    assert _ways_ahead(rules) == {"moves"}
