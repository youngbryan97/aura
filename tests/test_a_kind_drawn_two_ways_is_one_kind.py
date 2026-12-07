"""A kind of piece drawn two ways on one board is one kind: a look that stands at a game's start on some of the squares
one kind of her record's start began on, while that kind stands on the rest, and whose look and that kind's are likest
each other, is read under that kind's name (core/skills/screen_pursuit_board_of_pieces._kinds_drawn_another_way,
core/perception/pieces_by_their_look.Looks.also_drawn_as).

LIVE 5 December 2026, after her knight's name was put back, the other side's knights read under a second look of the
knight. The start was written over with her knights as one kind and theirs as another, worth 131 to her search where
hers were worth 280, and none of the 409 answers she had prepared stood at the start of a game any more.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from core.agency import playing_pieces_by_kind as playing
from core.perception.pieces_by_their_look import LOOK_SIDE, Looks
from core.skills.screen_pursuit_board_of_pieces import _kinds_drawn_another_way, _kinds_met_again_under_new_looks
from tests.fixtures.a_board_application import BoardApplication
from tests.fixtures.a_game_of_pieces_to_learn import NOBODYS_GAME


def _looks(*values: float) -> Looks:
    """Looks each of one grey: how alike two are is how near their greys are."""
    return Looks(kinds=[np.full((2 * LOOK_SIDE, LOOK_SIDE), v, np.float32) for v in values], cut=0.01)


# Kinds 0 and 1 stand on both sides; kind 1 began on four squares, two on each side.
_START = {(0, 0): (0, "0"), (0, 1): (0, "1"), (0, 2): (0, "1"), (3, 0): (1, "0"), (3, 1): (1, "1"), (3, 2): (1, "1")}
# Looks: 0 and 1 far apart, 2 a second drawing of 1 (nearer 1 than anything), 3 a look like none.
_GREYS = (0.1, 0.5, 0.54, 0.9)


def _record_of(start: dict) -> SimpleNamespace:
    return SimpleNamespace(start=dict(start), seen={kind: {"1,0": object()} for _side, kind in start.values()})


def test_the_other_sides_pieces_read_under_a_second_drawing_are_that_kind() -> None:
    read = {**_START, (3, 1): (1, "2"), (3, 2): (1, "2")}
    record = _record_of(_START)
    record.seen["2"] = {"1,0": object()}  # a second drawing she has seen move is still the kind it draws
    assert _kinds_drawn_another_way(read, record, _looks(*_GREYS)) == {"2": "1"}
    assert _kinds_met_again_under_new_looks(read, record) == {}, "the kind it draws stands on the board"


def test_a_look_likest_some_other_kind_is_not_taken_for_this_one() -> None:
    read = {**_START, (3, 1): (1, "3"), (3, 2): (1, "3")}
    assert _kinds_drawn_another_way(read, _record_of(_START), _looks(*_GREYS)) == {}


def test_a_look_standing_beyond_the_squares_the_kind_began_on_is_not_that_kind() -> None:
    start = {**_START, (0, 3): (0, "0")}
    read = {**start, (3, 1): (1, "2"), (3, 2): (1, "2"), (0, 3): (0, "2")}
    assert _kinds_drawn_another_way(read, _record_of(start), _looks(*_GREYS)) == {}


def test_where_the_kind_it_draws_stands_nowhere_this_is_not_the_case() -> None:
    read = {**_START, (0, 1): (0, "2"), (0, 2): (0, "2"), (3, 1): (1, "2"), (3, 2): (1, "2")}
    assert _kinds_drawn_another_way(read, _record_of(_START), _looks(*_GREYS)) == {}


def test_seated_on_the_other_side_the_squares_are_turned() -> None:
    start = {(0, 0): (0, "0"), (0, 1): (0, "1"), (0, 3): (0, "1"), (3, 0): (1, "0"), (3, 1): (1, "1"), (3, 3): (1, "1")}
    turned = {(row, 3 - column): kind for (row, column), kind in start.items()}
    read = {**turned, (3, 0): (1, "2"), (3, 2): (1, "2")}
    assert _kinds_drawn_another_way(read, _record_of(start), _looks(*_GREYS)) == {"2": "1"}


def test_a_second_drawing_is_read_as_its_kind_and_kept_so() -> None:
    looks = _looks(*_GREYS)
    near_two = np.full((2 * LOOK_SIDE, LOOK_SIDE), 0.541, np.float32)
    assert looks._kind_of(near_two) == 2
    looks.also_drawn_as(2, 1)
    assert looks._kind_of(near_two) == 1
    assert looks._kind_of(near_two, among={1}) == 1, "a kind it may be is any drawing of that kind"
    again = Looks.from_memory(looks.as_memory())
    assert again.drawn_also == {2: 1} and again._kind_of(near_two) == 1
    assert len(again.kinds) == len(_GREYS), "each drawing keeps its own look"


def test_a_drawing_of_a_drawing_is_of_the_kind_itself() -> None:
    looks = _looks(*_GREYS)
    looks.also_drawn_as(3, 2)
    looks.also_drawn_as(2, 1)
    assert looks.drawn_also == {3: 1, 2: 1}
    looks.also_drawn_as(1, 1)
    assert looks.drawn_also == {3: 1, 2: 1}


def test_two_looks_trading_names_carry_what_each_is_a_drawing_of() -> None:
    looks = _looks(*_GREYS)
    looks.also_drawn_as(2, 1)
    looks.is_the_kind(3, 1)
    assert looks.drawn_also == {2: 3}
    assert float(looks.kinds[3][0, 0]) == pytest.approx(0.5)


def test_a_board_read_with_one_look_a_drawing_of_another_reads_that_kind_there() -> None:
    app = BoardApplication(NOBODYS_GAME, seed=5)
    seat = playing.a_board_of_two_sides_at_its_start(app.draw())
    kinds = sorted({int(kind) for _side, kind in seat.start.values()})
    drawn, kind = kinds[0], kinds[1]
    seat.looks.also_drawn_as(drawn, kind)
    seen = seat.looks.read(app.draw(), seat.lattice, settled=True)
    read = seat.as_rules(seen)
    assert {k for _side, k in read.values()} == {str(k) for k in kinds} - {str(drawn)}
    assert {square for square, (_side, k) in read.items() if k == str(kind)} == {
        square for square, (_side, k) in seat.start.items() if k in (str(kind), str(drawn))}
