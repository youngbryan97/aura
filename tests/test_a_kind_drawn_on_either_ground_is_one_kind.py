"""A kind of piece drawn on a light square and on a dark one is one kind (core/perception/pieces_by_their_look.py,
``Looks.alike_but_for_where_they_stand``).

A board drawn at whole pixels draws two pieces of a kind on squares of one ground alike to the pixel, and the same piece
on the other ground otherwise at its rim, where its edge is smoothed into the ground below it. Cut by those copies, each
look unlike another was a kind of its own: on 42 piece sets drawn as a browser draws them, a game's start read each kind
under one name and no two kinds under one on 16 boards of 84. A knight read as another kind on every square of the
other colour would become another kind each time it moved.
"""
from __future__ import annotations

import pytest

from core.agency import playing_pieces_by_kind as playing
from core.agency.how_the_pieces_move import HowThePiecesMove
from core.perception.pieces_by_their_look import Looks
from tests.fixtures.a_board_application import BoardApplication
from tests.fixtures.a_game_of_pieces_to_learn import CHESS


def _names_of_each_kind(app: BoardApplication, seat: playing.Seat) -> dict[str, set]:
    names: dict[str, set] = {}
    for square, (_side, kind) in app.position.cells.items():
        names.setdefault(kind, set()).add(seat.start.get(square, (None, None))[1])
    return names


@pytest.mark.parametrize("seed", range(4))
def test_each_kind_drawn_smoothly_on_either_ground_reads_under_one_name(seed) -> None:
    app = BoardApplication(CHESS, seed=seed, smooth=True)
    seat = playing.a_board_of_two_sides_at_its_start(app.draw())
    assert seat is not None
    names = _names_of_each_kind(app, seat)
    assert all(len(each) == 1 and None not in each for each in names.values()), names
    assert len({next(iter(each)) for each in names.values()}) == len(names), names


def test_cut_by_copies_alone_each_ground_makes_a_kind_of_its_own(monkeypatch) -> None:
    monkeypatch.setattr(Looks, "alike_but_for_where_they_stand", lambda self, *args, **kwargs: False)
    app = BoardApplication(CHESS, seed=0, smooth=True)
    seat = playing.a_board_of_two_sides_at_its_start(app.draw())
    assert seat is not None and seat.looks.cut_by_copies
    assert any(len(each) > 1 for each in _names_of_each_kind(app, seat).values())


def test_looks_not_cut_by_copies_are_not_joined() -> None:
    """Looks kept from an earlier sitting, or cut by a jump, were not told apart by copies: two kinds that never stand
    alike at a start, a king and a queen, are not joined for being near."""
    app = BoardApplication(CHESS, seed=0, smooth=True)
    seat = playing.a_board_of_two_sides_at_its_start(app.draw())
    kept = Looks.from_memory(seat.looks.as_memory())
    assert not kept.cut_by_copies
    seen = kept.read(app.draw(), seat.lattice)
    assert not kept.alike_but_for_where_they_stand(app.draw(), seat.lattice, seen, lambda row, _column: row < 4)


def test_a_start_drawn_smoothly_is_known_again_under_the_names_kept() -> None:
    app = BoardApplication(CHESS, seed=1, smooth=True)
    seat = playing.a_board_of_two_sides_at_its_start(app.draw())
    learned = HowThePiecesMove.from_the_start(seat.rows, seat.columns, dict(seat.start))
    kept = Looks.from_memory(seat.looks.as_memory())
    again = playing.a_start_known_again(app.draw(), kept, learned)
    assert again is not None and again.start == seat.start
