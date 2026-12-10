"""A piece under a mark the game draws below it is read as the piece (core/perception/pieces_by_their_look.py).

A board is drawn in layers: squares, the game's marks, then the pieces. LIVE 9 December 2026 En Croissant drew its red
glow below her king in check on e2. What differed from the square's ground was the glow and the king together, so the
look she read was the glow's, and its colour the red's, nearer the darker side: her king read as an unknown piece of
theirs. Each piece's own drawing, kept from the board at its start, is found where it stands whatever is drawn below it.
"""
from __future__ import annotations

from core.agency import playing_pieces_by_kind as playing
from core.agency.pieces_by_their_kind import FIRST, SECOND, Position
from core.perception.pieces_by_their_look import Looks
from tests.fixtures.a_board_application import BoardApplication
from tests.fixtures.a_game_of_pieces_to_learn import CHESS

HERS, THEIRS_ATTACKING = (1, 4), (6, 4)


def _seated(seed: int = 3) -> tuple[BoardApplication, playing.Seat]:
    app = BoardApplication(CHESS, seed=seed, glows=True)
    seat = playing.a_board_of_two_sides_at_its_start(app.draw())
    assert seat is not None
    return app, seat


def _in_check(app: BoardApplication) -> dict:
    """Her king on the second row, attacked along its column by their rook; nothing else moved."""
    cells = {sq: held for sq, held in app.position.cells.items() if sq[1] != 4 and held[1] != "K"}
    cells[HERS] = (FIRST, "K")
    cells[THEIRS_ATTACKING] = (SECOND, "R")
    cells[(7, 7)] = (SECOND, "K")
    app.position = Position(cells=cells, turn=FIRST, unmoved=frozenset())
    return cells


def _king_as_read(seat: playing.Seat, picture) -> tuple:
    return seat.as_rules(seat.looks.read(picture, seat.lattice, settled=True)).get(HERS)


def test_her_king_under_the_glow_is_read_as_her_king() -> None:
    app, seat = _seated()
    king = seat.start[(0, 4)]
    assert seat.looks.drawings
    _in_check(app)
    assert _king_as_read(seat, app.draw()) == king


def test_without_its_drawing_the_glow_is_read_for_the_king() -> None:
    # What she read before drawings were kept: the glow's look, and not her king.
    app, seat = _seated()
    king = seat.start[(0, 4)]
    seat.looks.drawings = {}
    _in_check(app)
    assert _king_as_read(seat, app.draw()) != king


def test_every_other_piece_reads_as_it_did_without_drawings() -> None:
    app, seat = _seated()
    cells = _in_check(app)
    picture = app.draw()
    with_drawings = seat.as_rules(seat.looks.read(picture, seat.lattice, settled=True))
    kept, seat.looks.drawings = seat.looks.drawings, {}
    seat.looks._alike_at = None
    without = seat.as_rules(seat.looks.read(picture, seat.lattice, settled=True))
    seat.looks.drawings = kept
    assert {sq: v for sq, v in with_drawings.items() if sq != HERS} == {sq: v for sq, v in without.items() if sq != HERS}
    assert set(with_drawings) == set(cells)


def test_drawings_are_kept_with_the_looks_and_named_with_them() -> None:
    _app, seat = _seated()
    kept = Looks.from_memory(seat.looks.as_memory())
    assert set(kept.drawings) == set(seat.looks.drawings)
    for key, (colours, whole) in seat.looks.drawings.items():
        assert (kept.drawings[key][1] == whole).all()
        assert abs(kept.drawings[key][0] - colours.round()).max() <= 1
    side, kind = next(iter(seat.looks.drawings))
    other = next(k for s, k in seat.looks.drawings if k != kind)
    drawing = seat.looks.drawings[(side, kind)]
    seat.looks.is_the_kind(kind, other)
    assert seat.looks.drawings[(side, other)] is drawing


def test_a_record_kept_before_drawings_learns_them_where_the_board_agrees() -> None:
    app, seat = _seated()
    seat.looks.drawings = {}
    picture = app.draw()
    # What she holds is in her own names for the kinds, as the board began.
    seat.learn_drawings_where_held(picture, seat.looks.read(picture, seat.lattice, settled=True), seat.start)
    # The board's pieces stand as she holds them: every kind each side began with is drawn again.
    learned_now = {(side, kind) for side, kind in seat.looks.drawings}
    began = {(seat.her_seen_side if side == FIRST else 1 - seat.her_seen_side, int(kind))
             for side, kind in seat.start.values()}
    assert learned_now == began
    _in_check(app)
    assert _king_as_read(seat, app.draw()) == seat.start[(0, 4)]


def test_her_kept_looks_read_again_say_where_a_drawing_no_longer_reads_back() -> None:
    from core.skills.screen_pursuit_board_of_pieces import _what_no_longer_holds_of_her_looks

    _app, seat = _seated()
    kept = seat.looks.as_memory()
    assert _what_no_longer_holds_of_her_looks("a board", {"looks": kept}) == []
    # A drawing of a kind her looks no longer hold.
    kept["drawings"] = [*kept["drawings"], {**kept["drawings"][0], "kind": len(kept["kinds"])}]
    assert _what_no_longer_holds_of_her_looks("a board", {"looks": kept})
