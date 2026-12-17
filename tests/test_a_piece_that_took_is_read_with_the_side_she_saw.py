"""A piece that took another is read with the side she saw, where her board cannot explain the board otherwise, and a
board is never explained with a move of hers other than the one she sent (core/agency/playing_pieces_by_kind.py).

LIVE 17 December 2026, move 74 against Stockfish at full strength in En Croissant. Their queen on e1 checked her king
on g1. She played Kg2, and Stockfish took her pawn on f2 with the queen 0.4 s later, before her next look. The queen
stood on the square the move came to, beside her king under the check glow, and its look was unread there. Its side was
read dark, and against her board the square was hers, so the board read as her king gone to g2 with the queen gone from
e1. "Her king went to g2 and took on e1" was the only move that fitted. It went into her record, and the board as read
agreed with that record from then on: she waited six minutes for an answer that was already on the board. The squares
below are the game's: row 0 is her back row, column 0 its left.
"""
from __future__ import annotations

from types import SimpleNamespace

import core.agency.playing_pieces_by_kind as playing
from core.agency.how_the_pieces_move import HowThePiecesMove, moves_seen
from core.agency.pieces_by_their_kind import FIRST, SECOND, Move, Position
from tests.fixtures.a_game_of_pieces_to_learn import CHESS

HER_KING, THEIR_QUEEN, HER_PAWN = (0, 6), (0, 4), (1, 5)
STEPS_OUT = Move(HER_KING, (1, 6))
TAKES_THE_PAWN = Move(THEIR_QUEEN, HER_PAWN, taken_at=HER_PAWN)
CELLS = {HER_KING: (FIRST, "K"), HER_PAWN: (FIRST, "P"), (2, 6): (FIRST, "P"), (3, 7): (FIRST, "P"),
         (4, 3): (FIRST, "Q"), (3, 4): (FIRST, "N"), THEIR_QUEEN: (SECOND, "Q"), (7, 6): (SECOND, "K"),
         (6, 5): (SECOND, "P"), (5, 6): (SECOND, "P"), (4, 7): (SECOND, "P"), (3, 6): (SECOND, "N")}


def _learned() -> HowThePiecesMove:
    """Her rules as they stood 74 moves into the game: every kind's moves learned, here the fixture's own."""
    learned = HowThePiecesMove.from_the_start(8, 8, CHESS.start)
    learned.family = lambda *_args, **_kwargs: CHESS
    return learned


def _game() -> playing._Game:
    return playing._Game(learned=_learned(), believed=Position(cells=dict(CELLS), turn=FIRST, unmoved=frozenset()))


def _as_she_read_it() -> dict:
    """The picture after her move and the answer, read before anything is held against it: the queen's look unread on
    the square it came to, its side the darker one."""
    read = {square: held for square, held in CELLS.items() if square not in (HER_KING, THEIR_QUEEN)}
    read[(1, 6)] = (FIRST, "K")
    read[HER_PAWN] = (SECOND, None)
    return read


def _against_her_board(game: playing._Game, read: dict) -> dict:
    return playing._read_against(read, game.believed.cells, playing._only_the_others(game.learned),
                                 playing._held_by_each(game.learned))


def test_against_her_board_the_queen_that_took_reads_as_her_pawn_and_only_a_move_outside_her_rules_fits() -> None:
    game = _game()
    shown = _against_her_board(game, _as_she_read_it())
    assert shown[HER_PAWN] == (FIRST, None)
    seen = moves_seen(game.believed, shown, FIRST, CHESS)
    assert seen is not None and seen[0] != STEPS_OUT
    assert not playing._allowed_in_turn(game.learned.family(), game.believed, seen)


def test_with_the_sides_she_read_it_is_her_move_and_the_queen_taking_the_pawn() -> None:
    game = _game()
    read = _as_she_read_it()
    shown = _against_her_board(game, read)
    for sent in (STEPS_OUT, None):
        found, board = playing._what_she_did_and_the_sides_read(
            game, read, shown, moves_seen(game.believed, shown, FIRST, CHESS), sent)
        assert found == [STEPS_OUT, TAKES_THE_PAWN], sent
        assert board[HER_PAWN] == (SECOND, None)
        followed = _game()
        for move in found:
            followed.follow(move)
        assert followed.believed.cells[HER_PAWN] == (SECOND, "Q") and THEIR_QUEEN not in followed.believed.cells
        assert followed.believed.turn == FIRST


def test_a_board_explained_with_a_move_of_hers_she_did_not_send_is_not_explained() -> None:
    game = _game()
    read = _as_she_read_it()
    # Nothing she read says a side other than her board's: no reading of the board can show the queen's move.
    read[HER_PAWN] = (FIRST, None)
    shown = _against_her_board(game, read)
    seen = moves_seen(game.believed, shown, FIRST, CHESS)
    assert seen is not None and seen[0] != STEPS_OUT
    found, _board = playing._what_she_did_and_the_sides_read(game, read, shown, seen, STEPS_OUT)
    assert found is None


def test_where_her_board_explains_what_is_seen_a_piece_under_a_glow_keeps_her_side() -> None:
    """The case the side taken from her board is for (tests/test_her_move_seen_shown_is_read_as_it_left_the_board.py):
    her king took a bishop and was checked there, drawn under a red glow that read as the darker side. Her move and
    the answer explain the board as read against hers, so the side she read is not used."""
    king, bishop, queen, lands = (0, 5), (1, 4), (0, 0), (4, 4)
    cells = {king: (FIRST, "K"), (0, 4): (FIRST, "N"), (1, 5): (FIRST, "P"), (1, 7): (FIRST, "P"),
             (2, 6): (FIRST, "P"), (6, 6): (SECOND, "K"), queen: (SECOND, "Q"), bishop: (SECOND, "B")}
    game = playing._Game(learned=_learned(), believed=Position(cells=dict(cells), turn=FIRST, unmoved=frozenset()))
    took = Move(king, bishop, taken_at=bishop)
    made = playing.after(game.learned.family(), game.believed, took)
    read = {square: held for square, held in cells.items() if square not in (king, queen)}
    read[bishop] = (SECOND, None)
    read[lands] = (SECOND, "Q")
    seat = SimpleNamespace(as_rules=lambda seen: seen)
    found = playing._from_her_move_shown(seat, read, game, SimpleNamespace(confirmed_move=took),
                                         playing._only_the_others(game.learned))
    assert found is not None
    moves, shown = found
    kept, board = playing._what_she_did_and_the_sides_read(game, read, shown, moves, took)
    assert kept == moves and board[bishop] == (FIRST, None)
    assert made.cells[bishop] == (FIRST, "K")


def test_a_game_she_comes_back_to_matches_the_board_where_their_answer_took() -> None:
    """Coming back to a game kept at their turn, the board matches it where exactly one answer of theirs explains it:
    each answer is matched with the board read against the position that answer makes, so the queen that took on f2
    is theirs there."""
    game = _game()
    game.follow(STEPS_OUT)
    seat = SimpleNamespace(as_rules=lambda seen: seen)
    read = _as_she_read_it()
    assert game.believed.turn == SECOND
    assert playing._matches_position(seat, read, game, game.believed)
    assert not playing._matches_position(seat, read, game, game.believed, reply=False)
