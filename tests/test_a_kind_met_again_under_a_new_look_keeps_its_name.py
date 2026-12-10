"""A piece whose look was learned again as a new kind, standing where one kind of her record's start began, is read under
that kind's name (core/skills/screen_pursuit_board_of_pieces._kinds_met_again_under_new_looks).

LIVE 5 December 2026 the knight's look was learned again as a new kind in the record-trim incident, the start was
written over under the new name, and how the knight moves and what it is worth stayed under the old one. Learned again
from too little, the knight was worth less than a pawn to her search, and in game 6 against Stockfish she gave it for
one: her own judgement was +1.2, Stockfish's -6.9.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from core.agency import playing_pieces_by_kind as playing
from core.perception.pieces_by_their_look import Looks
from core.skills.screen_pursuit_board_of_pieces import _kinds_met_again_under_new_looks
from tests.fixtures.a_board_application import BoardApplication
from tests.fixtures.a_game_of_pieces_to_learn import NOBODYS_GAME


def _record_of(start: dict) -> SimpleNamespace:
    """A record whose rules have seen every kind of its start move."""
    return SimpleNamespace(start=dict(start), seen={kind: {"1,0": object()} for _side, kind in start.values()})


def _one_look_learned_again(looks: Looks, kind: int, *, drawing_too: bool = True) -> int:
    """The kind's look kept under a new name, and its old name holding a look no piece has: what a look learned again
    that matched none kept leaves. With ``drawing_too``, the piece's drawing went the same way, as where its drawing,
    too, matched none kept."""
    looks.kinds.append(looks.kinds[kind].copy())
    looks.kinds[kind] = np.ones_like(looks.kinds[kind])
    new = len(looks.kinds) - 1
    if drawing_too:
        looks.drawings = {(side, new if k == kind else k): drawn for (side, k), drawn in looks.drawings.items()}
        looks._alike_at = None
    return new


def test_a_piece_learned_again_under_a_new_look_is_read_under_its_name_again() -> None:
    app = BoardApplication(NOBODYS_GAME, seed=5)
    seat = playing.a_board_of_two_sides_at_its_start(app.draw())
    record = _record_of(seat.start)
    kind = sorted({k for _side, k in seat.start.values()})[1]
    new = _one_look_learned_again(seat.looks, int(kind))

    again = playing.a_board_of_two_sides_at_its_start(app.draw(), seat.looks)
    assert str(new) in {k for _side, k in again.start.values()} and kind not in {k for _side, k in again.start.values()}

    assert _kinds_met_again_under_new_looks(again.start, record) == {str(new): kind}
    seat.looks.is_the_kind(new, int(kind))
    read = playing.a_board_of_two_sides_at_its_start(app.draw(), seat.looks)
    assert read.start == record.start, "read again, the board is the start her record keeps"


def test_a_piece_whose_drawing_still_matches_keeps_its_name_when_its_look_is_learned_again() -> None:
    """Where only the look was learned again, the piece's own drawing still finds it, and it is read under its name:
    the renaming of 5 December does not begin."""
    app = BoardApplication(NOBODYS_GAME, seed=5)
    seat = playing.a_board_of_two_sides_at_its_start(app.draw())
    kind = sorted({k for _side, k in seat.start.values()})[1]
    assert any(k == int(kind) for _side, k in seat.looks.drawings)
    new = _one_look_learned_again(seat.looks, int(kind), drawing_too=False)

    again = playing.a_board_of_two_sides_at_its_start(app.draw(), seat.looks)
    assert again.start == seat.start and str(new) not in {k for _side, k in again.start.values()}


def test_a_new_kind_her_rules_have_seen_move_is_a_kind_of_its_own() -> None:
    start = {(0, 0): (0, "0"), (0, 1): (0, "1"), (1, 0): (0, "2"), (1, 1): (0, "2")}
    record = _record_of(start)
    read = {**start, (0, 1): (0, "7")}
    record.seen["7"] = {"1,0": object()}
    assert _kinds_met_again_under_new_looks(read, record) == {}


def test_a_new_kind_on_other_squares_than_any_kind_began_on_is_not_renamed() -> None:
    start = {(0, 0): (0, "0"), (0, 1): (0, "1"), (0, 2): (0, "1"), (1, 0): (0, "2")}
    read = {(0, 0): (0, "0"), (0, 1): (0, "7"), (0, 2): (0, "1"), (1, 0): (0, "2")}
    assert _kinds_met_again_under_new_looks(read, _record_of(start)) == {}


def test_seated_on_the_other_side_the_squares_are_turned() -> None:
    start = {(0, 0): (0, "0"), (0, 1): (0, "1"), (0, 2): (0, "2"), (0, 3): (0, "3")}
    read = {(0, 3): (0, "0"), (0, 2): (0, "9"), (0, 1): (0, "2"), (0, 0): (0, "3")}
    assert _kinds_met_again_under_new_looks(read, _record_of(start)) == {"9": "1"}


def test_two_looks_trade_names_and_nothing_else_moves() -> None:
    a, b, c = (np.full((4, 2), v, np.float32) for v in (0.1, 0.5, 0.9))
    looks = Looks(kinds=[a, b, c], side_of_kind={2: 1})
    looks.is_the_kind(2, 0)
    assert [float(k[0, 0]) for k in looks.kinds] == pytest.approx([0.9, 0.5, 0.1])
    assert looks.side_of_kind == {0: 1}
