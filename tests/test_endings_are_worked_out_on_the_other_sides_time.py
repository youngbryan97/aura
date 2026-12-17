"""While the other side thinks, she works out the endings the game in play can still come down to.

The endings are every smaller set of the pieces on the board that keeps the royal pieces, the smallest first and, among
those of one size, the one whose pieces reach furthest. One finished is in the endings her search is given from then
on, and is handed back when the game ends, for her record. The rules of chess on a board of four squares by four stand
in for hers.
"""
from __future__ import annotations

import time
from dataclasses import replace

import pytest

from core.agency.endings_on_their_time import EndingsOnTheirTime
from core.agency.pieces_by_their_kind import FIRST, SECOND, Position
from core.agency.what_a_small_ending_comes_to import an_ending_worked_out
from tests.fixtures.a_game_of_pieces_to_learn import CHESS

SMALL = replace(CHESS, rows=4, columns=4, start={})
BOARD = Position(cells={(0, 0): (FIRST, "K"), (0, 2): (FIRST, "Q"), (1, 3): (FIRST, "R"), (3, 3): (SECOND, "K")},
                 turn=SECOND)


def _finished(on_their_time: EndingsOnTheirTime, endings: dict | None) -> dict | None:
    thread = on_their_time._thread
    assert thread is not None
    thread.join(timeout=60)
    return on_their_time.into(endings)


def test_the_smallest_ending_whose_pieces_reach_furthest_comes_first() -> None:
    on_their_time = EndingsOnTheirTime({})
    assert on_their_time.next_for(SMALL, BOARD) == ((FIRST, "K"), (FIRST, "Q"), (SECOND, "K"))


def test_an_ending_that_stands_already_is_passed_over() -> None:
    pytest.importorskip("aura_board_search")
    queen = ((FIRST, "K"), (FIRST, "Q"), (SECOND, "K"))
    on_their_time = EndingsOnTheirTime({queen: an_ending_worked_out(SMALL, queen)})
    assert on_their_time.next_for(SMALL, BOARD) == ((FIRST, "K"), (FIRST, "R"), (SECOND, "K"))


def test_none_is_worked_out_where_every_one_in_reach_stands() -> None:
    pytest.importorskip("aura_board_search")
    lone = Position(cells={(0, 0): (FIRST, "K"), (0, 2): (FIRST, "Q"), (3, 3): (SECOND, "K")}, turn=SECOND)
    queen = ((FIRST, "K"), (FIRST, "Q"), (SECOND, "K"))
    assert EndingsOnTheirTime({queen: an_ending_worked_out(SMALL, queen)}).next_for(SMALL, lone) is None


def test_an_ending_finished_on_their_time_joins_her_endings_and_is_handed_back() -> None:
    pytest.importorskip("aura_board_search")
    given: dict = {}
    on_their_time = EndingsOnTheirTime(given)
    on_their_time.start(lambda: SMALL, BOARD, 60.0)
    endings = _finished(on_their_time, None)
    queen = ((FIRST, "K"), (FIRST, "Q"), (SECOND, "K"))
    assert endings is not None and endings[queen].complete
    # What the game began with is not changed: her search reads the endings it was given in threads of its own.
    assert given == {}
    # The board is looked at again only once it changes or an ending is finished; the next is the rook's.
    on_their_time.start(lambda: SMALL, BOARD, 60.0)
    endings = _finished(on_their_time, endings)
    assert ((FIRST, "K"), (FIRST, "R"), (SECOND, "K")) in endings
    assert set(on_their_time.close()) >= {queen, ((FIRST, "K"), (FIRST, "R"), (SECOND, "K"))}


def test_one_ending_at_a_time() -> None:
    pytest.importorskip("aura_board_search")
    on_their_time = EndingsOnTheirTime({})
    on_their_time.start(lambda: SMALL, BOARD, 60.0)
    first = on_their_time._thread
    moved = Position(cells=dict(BOARD.cells), turn=FIRST)
    on_their_time.start(lambda: SMALL, moved, 60.0)
    assert on_their_time._thread is first
    _finished(on_their_time, None)


def test_her_turn_stops_it_and_an_ending_left_open_goes_after_the_rest() -> None:
    pytest.importorskip("aura_board_search")
    on_their_time = EndingsOnTheirTime({})
    queen = ((FIRST, "K"), (FIRST, "Q"), (SECOND, "K"))
    on_their_time._stopped[queen] = 1
    assert on_their_time.next_for(SMALL, BOARD) == ((FIRST, "K"), (FIRST, "R"), (SECOND, "K"))
    on_their_time.start(lambda: SMALL, BOARD, 60.0)
    on_their_time.stop()
    deadline = time.monotonic() + 60
    while on_their_time._thread is not None and on_their_time._thread.is_alive() and time.monotonic() < deadline:
        time.sleep(0.01)
    on_their_time.into(None)
    assert on_their_time._thread is None
