"""A board read after her move is read as her move left it, and no reading of a board has a piece that must be kept safe
taken while the game goes on (core/agency/playing_pieces_by_kind.py, core/agency/how_the_pieces_move.py).

LIVE 9 December 2026, move 42 of a practice game against Stockfish in En Croissant: her king took a bishop on e2, she
saw the move shown, and the answer checked her king there. The game draws a checked king under a red glow. Read
against the board before her move, the glowing king's look was unread and took the side of the bishop that had stood
there, so her king seemed gone. "Her king went to g1, and their queen went to e5 taking it" fitted that board, and it
went into her record. From then on she held no king, and the game refused every move she sent; the game was given up
as unconfirmed three times. The squares below are the game's: row 0 is her back row, column 0 its left.
"""
from __future__ import annotations

from types import SimpleNamespace

import core.agency.playing_pieces_by_kind as playing
from core.agency.how_the_pieces_move import HowThePiecesMove, moves_seen
from core.agency.pieces_by_their_kind import FIRST, SECOND, Move, Position
from tests.fixtures.a_game_of_pieces_to_learn import CHESS

KING, KNIGHT, BISHOP, QUEEN = (0, 5), (0, 4), (1, 4), (0, 0)
CELLS = {KING: (FIRST, "K"), KNIGHT: (FIRST, "N"), (1, 5): (FIRST, "P"), (1, 7): (FIRST, "P"), (2, 6): (FIRST, "P"),
         (6, 6): (SECOND, "K"), QUEEN: (SECOND, "Q"), BISHOP: (SECOND, "B")}
TAKES_BISHOP = Move(KING, BISHOP, taken_at=BISHOP)
ANSWER_LANDS = (4, 4)


def _before() -> Position:
    return Position(cells=dict(CELLS), turn=FIRST, unmoved=frozenset())


def _as_the_glow_was_read() -> dict:
    """The board after her move and its answer, as she read it against the board before her move: her king, unread
    under the glow, holding the side of the bishop it took."""
    shown = {square: held for square, held in CELLS.items() if square not in (KING, QUEEN)}
    shown[BISHOP] = (SECOND, None)
    shown[ANSWER_LANDS] = (SECOND, "Q")
    return shown


def test_a_board_that_seems_to_show_a_piece_kept_safe_taken_is_not_explained_by_its_taking() -> None:
    seen = moves_seen(_before(), _as_the_glow_was_read(), FIRST, CHESS)
    assert seen is None or not any(CELLS.get(square, (None, ""))[1] == "K" for move in seen for square in move.taken())


def test_the_same_board_read_as_it_is_is_her_move_and_the_answer() -> None:
    shown = _as_the_glow_was_read()
    shown[BISHOP] = (FIRST, "K")
    seen = moves_seen(_before(), shown, FIRST, CHESS)
    assert seen is not None and seen[0] == TAKES_BISHOP and (seen[1].start, seen[1].end) == (QUEEN, ANSWER_LANDS)


def _game_with_her_move_shown() -> tuple[playing._Game, SimpleNamespace]:
    learned = HowThePiecesMove.from_the_start(8, 8, CHESS.start)
    game = playing._Game(learned=learned, believed=_before())
    session = SimpleNamespace(confirmed_move=TAKES_BISHOP)
    return game, session


def test_her_move_seen_shown_and_the_answer_are_followed_from_the_board_as_her_move_left_it() -> None:
    seat = SimpleNamespace(as_rules=lambda seen: seen)
    # The picture as read before anything is held against it: the glowing king's look like none she knows, and its
    # colour, the red round it, nearer the darker side's. Or read as a look her side has never held.
    for read_there in ((SECOND, None), (FIRST, "7")):
        game, session = _game_with_her_move_shown()
        picture_read = {square: held for square, held in CELLS.items() if square not in (KING, QUEEN)}
        picture_read[BISHOP] = read_there
        picture_read[ANSWER_LANDS] = (SECOND, "Q")
        found = playing._from_her_move_shown(seat, picture_read, game, session,
                                             playing._only_the_others(game.learned))
        assert found is not None, read_there
        moves, _shown = found
        assert moves[0] == TAKES_BISHOP and (moves[1].start, moves[1].end) == (QUEEN, ANSWER_LANDS)
        for move in moves:
            game.follow(move)
        assert game.believed.cells[BISHOP] == (FIRST, "K")
        assert game.played[-2:] == ["f1xe2", "a1-e5"]


def test_a_move_she_sent_that_the_board_does_not_show_is_not_followed_on_her_word() -> None:
    game, session = _game_with_her_move_shown()
    seat = SimpleNamespace(as_rules=lambda seen: seen)
    # Her king still where it stood: whatever she saw, the board says her move was not made.
    picture_read = dict(CELLS)
    picture_read.pop(QUEEN)
    picture_read[ANSWER_LANDS] = (SECOND, "Q")
    assert playing._from_her_move_shown(seat, picture_read, game, session,
                                        playing._only_the_others(game.learned)) is None


def test_with_no_move_of_hers_shown_the_board_is_read_as_before() -> None:
    game, _session = _game_with_her_move_shown()
    seat = SimpleNamespace(as_rules=lambda seen: seen)
    assert playing._from_her_move_shown(seat, _as_the_glow_was_read(), game, SimpleNamespace(confirmed_move=None),
                                        {}) is None
    assert playing._from_her_move_shown(seat, _as_the_glow_was_read(), game, None, {}) is None
