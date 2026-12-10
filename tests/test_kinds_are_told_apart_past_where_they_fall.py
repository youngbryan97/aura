"""Kinds a cut cannot part are told apart by how far where each piece falls on the pixels moves its look
(core/perception/pieces_by_their_look.py, ``_kinds_past_where_they_fall``).

A window shown at a scale that is not whole puts every square at its own place among the pixels, so no two pieces are
drawn alike to the pixel and no jump between alike and unlike stands alone. The cut then took every look for one kind,
and with each start look kept as the first of a kind, a start of one kind was read as two or three.
"""
from __future__ import annotations

import numpy as np
import pytest

import core.perception.pieces_by_their_look as pbl
from core.agency import playing_pieces_by_kind as playing
from core.agency.pieces_by_their_kind import Position
from tests.fixtures.a_board_application import BoardApplication
from tests.fixtures.a_game_of_pieces_to_learn import DRAUGHTS

SHOWN_AT = 0.8317


def _spied(monkeypatch) -> list[int]:
    calls: list[int] = []
    told = pbl._kinds_past_where_they_fall

    def spy(looks, moves):
        calls.append(len(looks))
        return told(looks, moves)

    monkeypatch.setattr(pbl, "_kinds_past_where_they_fall", spy)
    return calls


@pytest.mark.parametrize("seed", (0, 2, 5))
@pytest.mark.parametrize("square,smooth", ((64, False), (64, True), (90, True)))
def test_a_start_of_one_kind_shown_at_a_scale_not_whole_is_one_kind(monkeypatch, seed, square, smooth) -> None:
    calls = _spied(monkeypatch)
    app = BoardApplication(DRAUGHTS, seed=seed, smooth=smooth, square=square, shown_at=SHOWN_AT)
    seat = playing.a_board_of_two_sides_at_its_start(app.draw())
    assert seat is not None and calls
    assert len({kind for _side, kind in seat.start.values()}) == 1, seat.start


def test_where_the_cut_found_nothing_to_cut_by_one_kind_was_read_as_two(monkeypatch) -> None:
    """The defect itself, kept as it was: the cut alone, every look of one kind, and two kinds read."""
    cut = pbl._cut_between_kinds
    monkeypatch.setattr(pbl, "_cut_between_kinds", lambda looks: (*cut(looks)[:2], False))
    app = BoardApplication(DRAUGHTS, seed=0, square=64, shown_at=SHOWN_AT)
    seat = playing.a_board_of_two_sides_at_its_start(app.draw())
    assert seat is not None and len({kind for _side, kind in seat.start.values()}) > 1


def test_a_man_moved_to_a_square_that_falls_otherwise_is_still_a_man() -> None:
    app = BoardApplication(DRAUGHTS, seed=0, square=64, shown_at=SHOWN_AT)
    seat = playing.a_board_of_two_sides_at_its_start(app.draw())
    cells = dict(app.position.cells)
    for start, end in (((2, 0), (3, 1)), ((5, 3), (4, 2))):
        cells[end] = cells.pop(start)
    app.position = Position(cells=cells, turn=app.position.turn)
    seen = seat.looks.read(app.draw(), seat.lattice, settled=True)
    kinds = {seen.cells[row][column][1] for row, column in seen.occupied()}
    assert len(kinds) == 1 and None not in kinds, seen.says()


def test_looks_closer_than_where_they_fall_explains_are_one_kind_and_others_are_not() -> None:
    near, far = np.zeros((2 * pbl.LOOK_SIDE, pbl.LOOK_SIDE), np.float32), np.ones((2 * pbl.LOOK_SIDE, pbl.LOOK_SIDE),
                                                                                  np.float32)
    nudged = near.copy()
    nudged[0, :4] = 1.0
    looks = [nudged, far, near, far * 0.997]
    moves = [pbl._apart(near, nudged)] * 4
    kinds, cut = pbl._kinds_past_where_they_fall(looks, moves)
    # Kept in the order a reading met them, the look nearest all its kind's standing for it.
    assert len(kinds) == 2 and kinds[0].sum() < kinds[1].sum()
    # As far as where they fall explains, at the least: a look of a kind met later is still that kind.
    assert cut >= 2 * moves[0]
    assert cut < pbl._apart(near, far * 0.997)


def test_a_cut_that_parts_kinds_is_not_told_again(monkeypatch) -> None:
    """Where copies or a jump that stands alone part the kinds, how far placement moves each look is never asked."""
    calls = _spied(monkeypatch)
    app = BoardApplication(DRAUGHTS, seed=0, square=64)
    assert playing.a_board_of_two_sides_at_its_start(app.draw()) is not None
    assert not calls
