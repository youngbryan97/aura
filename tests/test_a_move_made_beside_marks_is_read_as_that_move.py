"""A move the side to move makes while a piece of the other side still shows its squares is read as that move, the
marks set aside, though they read as a kind she knows (core/agency/playing_pieces_by_kind._a_move_beside_marks)."""
from __future__ import annotations

from core.agency.pieces_by_their_kind import FIRST, SECOND, Position, after, moves
from core.agency.playing_pieces_by_kind import _a_move_beside_marks
from tests.fixtures.a_game_of_pieces_to_learn import NOBODYS_GAME

FAMILY = NOBODYS_GAME


def _a_game_under_way() -> Position:
    position = Position(cells=dict(FAMILY.start), turn=FIRST)
    for _ in range(3):
        position = after(FAMILY, position, moves(FAMILY, position)[0])
    assert position.turn == SECOND
    return position


def _marks_on(cells: dict, squares: list) -> dict:
    """Looks on empty squares, read as a kind of the side that marks them."""
    return {**cells, **{square: (FIRST, "A") for square in squares}}


def _empty(*held: dict) -> list:
    return [(r, c) for r in range(FAMILY.rows) for c in range(FAMILY.columns) if all((r, c) not in h for h in held)]


def test_their_move_beside_her_marks_is_their_move():
    held = _a_game_under_way()
    theirs = moves(FAMILY, held)[-1]
    made = after(FAMILY, held, theirs).cells
    marks = _empty(held.cells, made)[:3]
    found = _a_move_beside_marks(held, _marks_on(made, marks), FAMILY)
    assert found is not None
    seen, kept = found
    assert seen == [theirs] and kept == made


def test_marks_alone_are_no_move():
    held = _a_game_under_way()
    marks = _empty(held.cells)[:2]
    assert _a_move_beside_marks(held, _marks_on(held.cells, marks), FAMILY) == ([], held.cells)


def test_a_piece_seen_where_a_mover_should_have_left_explains_nothing():
    held = _a_game_under_way()
    theirs = moves(FAMILY, held)[-1]
    made = dict(after(FAMILY, held, theirs).cells)
    # The mover also still read where it stood: no move left that square empty, and the look there is no mark.
    made[theirs.start] = held.cells[theirs.start]
    marks = _empty(held.cells, made)[:2]
    assert _a_move_beside_marks(held, _marks_on(made, marks), FAMILY) is None


def test_a_board_read_with_nothing_set_aside_is_left_to_the_reading_of_moves():
    held = _a_game_under_way()
    assert _a_move_beside_marks(held, dict(held.cells), FAMILY) is None


def test_a_look_of_the_side_to_move_where_nothing_stood_is_never_a_mark():
    held = _a_game_under_way()
    square = _empty(held.cells)[0]
    assert _a_move_beside_marks(held, {**held.cells, square: (SECOND, "A")}, FAMILY) is None
