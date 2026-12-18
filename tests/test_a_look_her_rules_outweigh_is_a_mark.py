"""A piece that came to a square and reads there as another kind is held as the piece that came, where her rules allow
that move and make nothing another kind there; and a small drawing does not win a square that holds a larger piece
(core/agency/playing_pieces_by_kind.py, core/perception/pieces_by_their_look.py).

LIVE 17 December 2026, a level game 43 moves in against Stockfish at full strength in En Croissant. Their rook went from
h4 to h2 and checked her king on f2. On the square the move came to, the rook fell a part of a pixel off from where it
stood at the game's start, and read as a pawn. "Their rook went to h2, which becomes a pawn" was believed, so she did
not know her king was attacked, and the game refused the four moves she sent. Row 0 is her back row, column 0 its left.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

import core.agency.playing_pieces_by_kind as playing
from core.agency.how_the_pieces_move import moves_seen
from core.agency.pieces_by_their_kind import FIRST, SECOND, Move, Position, in_check
from core.perception.pieces_by_their_look import DRAWING_SIDE, Looks
from tests.test_a_piece_that_took_is_read_with_the_side_she_saw import _learned

HER_KING, STOOD, CAME = (1, 5), (3, 7), (1, 7)
CELLS = {HER_KING: (FIRST, "K"), (2, 5): (FIRST, "P"), (2, 6): (FIRST, "P"), (4, 0): (FIRST, "R"),
         STOOD: (SECOND, "R"), (5, 5): (SECOND, "K"), (6, 5): (SECOND, "P"), (4, 7): (SECOND, "P")}
THE_ROOK_CAME = Move(STOOD, CAME)


def _game(cells: dict = CELLS, turn: int = SECOND) -> playing._Game:
    return playing._Game(learned=_learned(), believed=Position(cells=dict(cells), turn=turn, unmoved=frozenset()))


def _shown(cells: dict, start: tuple[int, int], end: tuple[int, int], as_kind: str) -> dict:
    return {**{square: held for square, held in cells.items() if square != start}, end: (cells[start][0], as_kind)}


def _explained(game: playing._Game, shown: dict):
    family = game.learned.family()
    return playing._what_her_rules_outweigh(game, shown, moves_seen(game.believed, shown, game.believed.turn, family))


def test_a_rook_that_came_and_reads_as_a_pawn_is_the_rook_that_came() -> None:
    game = _game()
    shown = _shown(CELLS, STOOD, CAME, "P")
    # Alone, the board is explained by a rook that became a pawn, which no rule of hers allows.
    alone = moves_seen(game.believed, shown, SECOND, game.learned.family())
    assert alone is not None and alone[0].becomes == "P"
    found, board = _explained(game, shown)
    assert found == [THE_ROOK_CAME] and board[CAME] == (SECOND, None)
    for move in found:
        game.follow(move)
    assert game.believed.cells[CAME] == (SECOND, "R")
    assert in_check(game.learned.family(), game.believed, FIRST)
    assert "P" not in game.learned.becomes.get("R", [])


def test_her_own_piece_misread_where_it_came_is_held_when_their_answer_came_too() -> None:
    cells = {**CELLS, (6, 1): (SECOND, "P")}
    game = _game(cells, turn=FIRST)
    answered = _shown(_shown(cells, (4, 0), (4, 3), "P"), (6, 1), (5, 1), "P")
    found, board = _explained(game, answered)
    assert found == [Move((4, 0), (4, 3)), Move((6, 1), (5, 1))] and board[(4, 3)] == (FIRST, None)


def test_a_piece_on_its_far_row_still_becomes_another() -> None:
    cells = {**CELLS, (1, 0): (SECOND, "P")}
    game = _game(cells)
    shown = _shown(cells, (1, 0), (0, 0), "Q")
    found, board = _explained(game, shown)
    assert found is not None and found[0].becomes == "Q" and board == shown and not game.outweighed


def test_a_board_no_move_of_hers_to_allow_explains_is_left_as_it_was_read() -> None:
    game = _game()
    shown = _shown(CELLS, STOOD, (1, 3), "P")
    before = moves_seen(game.believed, shown, SECOND, game.learned.family())
    assert _explained(game, shown) == (before, shown) and not game.outweighed


def test_the_look_set_aside_is_unread_while_that_piece_stands_there_and_no_longer() -> None:
    game = _game()
    shown = _shown(CELLS, STOOD, CAME, "P")
    found, _board = _explained(game, shown)
    game.follow(found[0])
    again = playing._without_what_was_outweighed(game, shown)
    assert again[CAME] == (SECOND, None) and playing._agrees(again, game.believed.cells)
    # Another look of it is another reading, and is not set aside.
    other = {**shown, CAME: (SECOND, "N")}
    assert playing._without_what_was_outweighed(game, other) == other
    game.believed = Position(cells={sq: v for sq, v in game.believed.cells.items() if sq != CAME}, turn=FIRST,
                             unmoved=frozenset())
    assert playing._without_what_was_outweighed(game, shown) == shown and not game.outweighed


def _resumed(game: playing._Game, read: dict):
    seat = SimpleNamespace(as_rules=lambda seen: seen)
    session = SimpleNamespace(game=game, pending=None)
    return playing._resume_from_the_visible_board(seat, None, (None, read), session, lambda _line: None)


@pytest.mark.asyncio
async def test_a_kept_game_whose_last_move_was_misread_goes_on_from_before_it(monkeypatch) -> None:
    async def no_other_grid(*_args, **_kwargs):
        return None

    monkeypatch.setattr(playing, "_read_at_a_fresh_grid", no_other_grid)
    board = _shown(CELLS, STOOD, CAME, "R")
    game = _game()
    game.theirs = 1
    game.follow(Move(STOOD, CAME, becomes="P"))
    assert game.believed.cells[CAME] == (SECOND, "P")
    assert await _resumed(game, board) == (None, board)
    assert game.believed.cells == CELLS and game.believed.turn == SECOND
    assert not game.played and not game.earlier and game.theirs == 0
    # A last move her rules allow is not taken back for a board that does not match it.
    kept = _game()
    kept.follow(THE_ROOK_CAME)
    assert await _resumed(kept, _shown(CELLS, STOOD, (3, 4), "R")) is None
    assert kept.believed.cells[CAME] == (SECOND, "R") and len(kept.played) == 1


GROUND, DARK, LINE = (200, 200, 200), (60, 60, 60), (250, 250, 250)


def _drawn(*blocks: tuple[int, int, int, int], lines: tuple[int, ...] = ()) -> tuple[np.ndarray, np.ndarray]:
    """A piece on the drawing's grid, from blocks of rows and columns, with light lines across it at ``lines``."""
    colours = np.broadcast_to(np.array(GROUND, np.float32), (DRAWING_SIDE, DRAWING_SIDE, 3)).copy()
    whole = np.zeros((DRAWING_SIDE, DRAWING_SIDE), bool)
    for top, bottom, left, right in blocks:
        whole[top:bottom, left:right] = True
    colours[whole] = DARK
    for row in lines:
        colours[row][whole[row]] = LINE
    return colours, whole


LARGE, LIKE_IT, SMALL = (1, 0), (1, 1), (1, 2)
DRAWINGS = {LARGE: _drawn((16, 42, 8, 40), lines=(22, 36)), LIKE_IT: _drawn((16, 42, 8, 40), lines=(22, 30)),
            SMALL: _drawn((10, 40, 20, 28))}


@pytest.mark.parametrize("down", [-1, 0, 1])
@pytest.mark.parametrize("across", [-1, 0, 1])
@pytest.mark.parametrize("key", list(DRAWINGS))
def test_a_piece_a_cell_off_its_drawing_is_read_as_itself(key, down, across) -> None:
    looks = Looks(drawings=dict(DRAWINGS))
    square = np.roll(DRAWINGS[key][0], (down, across), axis=(0, 1))
    assert looks._drawn_in([square]) == [key]


def test_a_larger_piece_a_cell_off_shows_the_smaller_past_its_bar() -> None:
    # What misread the rook: the share of the small drawing it shows is past the small one's bar, and its own is not.
    alike = Looks(drawings=dict(DRAWINGS))._alike_where_not()
    square = np.roll(DRAWINGS[LARGE][0], -1, axis=0)
    past = {}
    for n, key in enumerate(alike.keys):
        colours, whole = DRAWINGS[key]
        off = np.abs(square - colours).max(axis=2)
        past[key] = ((off <= alike.within[n]) & whole).sum() / whole.sum() - alike.at[n]
    assert past[SMALL] > 0 > past[LARGE]


def test_bare_ground_and_a_mark_on_it_show_no_drawing() -> None:
    looks = Looks(drawings=dict(DRAWINGS))
    bare = np.broadcast_to(np.array(GROUND, np.float32), (DRAWING_SIDE, DRAWING_SIDE, 3))
    marked = np.broadcast_to(np.array((120, 146, 183), np.float32), (DRAWING_SIDE, DRAWING_SIDE, 3))
    assert looks._drawn_in([bare, marked]) == [None, None]
