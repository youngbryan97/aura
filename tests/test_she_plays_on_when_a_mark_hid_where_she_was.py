"""A mark the game draws on a piece is not the piece becoming another kind, and a move of hers the board does not
seem to show is worked out from the board before a game is given up (core/agency/playing_pieces_by_kind.py).

LIVE 6 December 2026, 40 moves into a game, her king landed while attacked and the game drew it with a glow. The attack
went on over the next move, so the glow lasted, and her rules took it for her king becoming a kind of its own. Her king
then stepped out of the attack, drawn as before; no position she held fitted the board, and the game was given up as
not to be resumed. Her rules make a piece another kind only on its far row.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import core.agency.playing_pieces_by_kind as playing
from core.agency.how_the_pieces_move import HowThePiecesMove
from core.agency.pieces_by_their_kind import FIRST, SECOND, Move, Position
from tests.fixtures.a_game_of_pieces_to_learn import DRAUGHTS


def _board(cells: dict, turn: int = FIRST) -> Position:
    return Position(cells=cells, turn=turn, unmoved=frozenset())


def _learned() -> HowThePiecesMove:
    learned = HowThePiecesMove.from_the_start(8, 8, DRAUGHTS.start)
    learned.offered(_board({(2, 2): (FIRST, "M")}), (2, 2), {(3, 1), (3, 3)})
    learned.offered(_board({(5, 5): (SECOND, "M")}, turn=SECOND), (5, 5), {(4, 4), (4, 6)})
    return learned


def test_a_look_her_piece_lands_with_off_its_far_row_is_a_mark_though_it_lasts() -> None:
    learned = _learned()
    game = playing._Game(learned=learned, believed=_board({(1, 4): (FIRST, "M"), (5, 5): (SECOND, "M")}))
    game.follow(Move((1, 4), (2, 3)))
    game.became_on_landing({(2, 3): (FIRST, "G"), (5, 5): (SECOND, "M")})
    # They answer and the mark is still there, as the glow round a piece still attacked is.
    game.follow(Move((5, 5), (4, 4)))
    game.became_on_landing({(2, 3): (FIRST, "G"), (4, 4): (SECOND, "M")})
    assert "M" not in learned.becomes and game.becoming is None
    assert game.believed.cells[(2, 3)] == (FIRST, "M")


def test_a_piece_held_as_a_kind_its_side_never_surely_held_is_held_as_shown_again() -> None:
    learned = _learned()
    # As a record taught before this was so would hold it.
    learned.watched_becoming("M", "G", 2)
    game = playing._Game(learned=learned, believed=_board({(2, 3): (FIRST, "G"), (4, 4): (SECOND, "M")}))
    game.became_on_landing({(2, 3): (FIRST, "M"), (4, 4): (SECOND, "M")})
    assert game.believed.cells[(2, 3)] == (FIRST, "M")


def test_a_kind_she_surely_holds_is_not_taken_back_for_a_look() -> None:
    learned = _learned()
    learned.watched_becoming("M", "G", 2)
    game = playing._Game(learned=learned, believed=_board({(2, 3): (FIRST, "M"), (4, 4): (SECOND, "M")}))
    game.became_on_landing({(2, 3): (FIRST, "G"), (4, 4): (SECOND, "M")})
    assert game.believed.cells[(2, 3)] == (FIRST, "M")


def test_her_move_and_their_answer_match_a_board_that_draws_her_piece_as_it_was() -> None:
    learned = _learned()
    learned.watched_becoming("M", "G", 1)
    game = playing._Game(learned=learned, believed=_board({(1, 4): (FIRST, "G"), (5, 5): (SECOND, "M")}))
    act = game.did.proposed("b2-c3")
    game.did.attempted(act)
    game.did.dispatched(act)
    saved = []

    async def save():
        saved.append(True)

    session = SimpleNamespace(game=game, pending=(Move((1, 4), (2, 3)), act), before_input=None, save=save)
    seat = SimpleNamespace(as_rules=lambda seen: seen)
    shown = {(2, 3): (FIRST, "M"), (4, 4): (SECOND, "M")}
    assert asyncio.run(playing._reconcile_interrupted_move(seat, shown, session))
    assert session.pending is None and saved
    assert game.played and game.believed.turn == SECOND
    # The game goes on from there: her piece is held as it is shown, and their answer is the next move to follow.
    game.became_on_landing(shown)
    assert game.believed.cells[(2, 3)] == (FIRST, "M")


def test_a_board_no_move_of_hers_explains_is_still_not_taken_for_her_move() -> None:
    learned = _learned()
    game = playing._Game(learned=learned, believed=_board({(1, 4): (FIRST, "M"), (5, 5): (SECOND, "M")}))
    act = game.did.proposed("b2-c3")

    async def save():
        return None

    session = SimpleNamespace(game=game, pending=(Move((1, 4), (2, 3)), act), before_input=None, save=save)
    seat = SimpleNamespace(as_rules=lambda seen: seen)
    # Her piece gone from the board altogether: neither her move unmade, nor made and answered.
    assert not asyncio.run(playing._reconcile_interrupted_move(seat, {(4, 4): (SECOND, "M")}, session))
    assert session.pending is not None
