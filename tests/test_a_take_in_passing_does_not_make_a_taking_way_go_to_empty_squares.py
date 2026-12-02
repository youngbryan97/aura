"""A way of a kind seen only taking stays one that only takes when the game offers a take in passing along it.

A take in passing lands on an empty square, so the offer reads as the way going to an empty square. Her rules held a
way to only take while it went to empty squares no more than a tenth as often as it took. Measured 2 December 2026, a
kind seen taking eight times along a way was offered one take in passing, and its way became one that goes to every
empty square along it: her rules then disagreed with the game at 138 answers where they had at three. Going to an empty
square is now also weighed against the empty squares the way was kept off, square for square.
"""
from __future__ import annotations

import random

from core.agency.how_the_pieces_move import AGAINST_AT_MOST, HowThePiecesMove
from core.agency.pieces_by_their_kind import after, moves
from tests.fixtures.a_game_of_pieces_to_learn import CHESS, from_fen

#: Her forward-stepping piece on its fifth row, beside one that has just stepped past it two squares.
PASSED = "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6"
STANDS, PASSED_OVER, AHEAD_RIGHT = (4, 4), (5, 5), (1, 1)


def _learned_from_the_game(games: int, seed: int) -> HowThePiecesMove:
    rules = HowThePiecesMove.from_the_start(8, 8, CHESS.start)
    rng = random.Random(seed)
    for _ in range(games):
        position = CHESS.the_start()
        for _ply in range(rng.randint(10, 40)):
            legal = moves(CHESS, position)
            if not legal:
                break
            family = rules.family(unseen_go_every_way=True)
            offers: dict = {}
            for move in legal:
                offers.setdefault(move.start, set()).add(move.end)
            for square, (side, _kind) in list(position.cells.items()):
                if side == position.turn:
                    rules.offered(position, square, offers.get(square, set()), family=family)
            move = rng.choice(legal)
            rules.watched(position, move, allowed=True)
            position = after(CHESS, position, move)
    return rules


def _ways(rules: HowThePiecesMove) -> set[str]:
    return {step.may for step in rules.family().kinds["P"].steps if step.offsets == (AHEAD_RIGHT,)}


def test_a_take_in_passing_offered_leaves_a_taking_way_taking() -> None:
    # One game: seven takes along the way, and hundreds of its empty squares kept off.
    rules = _learned_from_the_game(1, seed=2)
    assert _ways(rules) == {"takes"}
    position = from_fen(PASSED)
    offered = {move.end for move in moves(CHESS, position) if move.start == STANDS}
    assert PASSED_OVER in offered
    rules.offered(position, STANDS, offered, family=rules.family(unseen_go_every_way=True))
    way = rules.seen["P"][AHEAD_RIGHT]
    # Against its takes alone, the one empty square offered is not seldom.
    assert way.moved_to_empty > AGAINST_AT_MOST * way.took
    assert way.kept_off > way.moved_to_empty / AGAINST_AT_MOST
    assert _ways(rules) == {"takes"}


def test_a_way_offered_its_empty_squares_as_often_as_it_is_kept_off_them_goes_to_them() -> None:
    rules = HowThePiecesMove.from_the_start(8, 8, CHESS.start)
    way = rules._of("Q", (1, 1))
    way.offered, way.withheld = {1, 2, 3}, {4}
    way.took, way.moved_to_empty, way.kept_off = 10, 6, 6
    way.went_at, way.took_at = {1: 3, 2: 2, 3: 1}, {1: 10}
    assert {step.may for step in rules.family().kinds["Q"].steps if step.offsets == ((1, 1),)} == {"either"}


def test_the_empty_squares_a_way_was_kept_off_are_kept() -> None:
    rules = _learned_from_the_game(2, seed=2)
    again = HowThePiecesMove.from_memory(rules.as_memory())
    assert again is not None
    assert {kind: {d: w.kept_off for d, w in ways.items()} for kind, ways in again.seen.items()} == \
        {kind: {d: w.kept_off for d, w in ways.items()} for kind, ways in rules.seen.items()}
    assert any(w.kept_off for ways in rules.seen.values() for w in ways.values())
