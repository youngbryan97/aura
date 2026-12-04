"""A world whose situations can be numbered is worked out back from its ends with no name, no copy and no act kept,
and a situation that cannot happen is never listed (core/cognition/what_a_small_world_comes_to.py
``worked_out_by_number``, and for a world of pieces the compiled ``work_out_ending``).

Bryan, 3 December 2026: "Can you then calculate the next set of boards faster because you already know some of their
potential positions"; "immediately delete instances that cant exist"; "make it all as general as possible ... beyond
chess". So the same working-out is tried here on a game of marks in a grid, on a sliding puzzle played alone, and on a
board ending.
"""
from __future__ import annotations

import itertools
from collections import deque
from dataclasses import replace

import numpy as np
import pytest

from core.cognition.what_a_small_world_comes_to import (
    AGAINST,
    HERS,
    worked_out,
    worked_out_by_number,
)

pytestmark = pytest.mark.unit

LINES = [(0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6)]


def _marks(number: int) -> tuple[int, ...]:
    return tuple((number // 3 ** i) % 3 for i in range(9))


def _number(cells: tuple[int, ...]) -> int:
    return sum(c * 3 ** i for i, c in enumerate(cells))


def _won(cells: tuple[int, ...], mark: int) -> bool:
    return any(all(cells[i] == mark for i in line) for line in LINES)


def _a_game_of_marks(number: int) -> tuple[int, ...] | None:
    """The grid numbered so, where a game can come to it: as many of her marks as theirs or one more, and not both in
    a line."""
    cells = _marks(number)
    hers, theirs = cells.count(1), cells.count(2)
    if hers not in (theirs, theirs + 1) or (_won(cells, 1) and _won(cells, 2)):
        return None
    return cells


def _end(cells: tuple[int, ...]) -> float | None:
    if _won(cells, 1):
        return 1.0
    if _won(cells, 2):
        return -1.0
    return 0.0 if 0 not in cells else None


def _whose(cells: tuple[int, ...]) -> str:
    return HERS if cells.count(1) == cells.count(2) else AGAINST


def _next(cells: tuple[int, ...]) -> list[tuple[int, ...]]:
    mark = 1 if _whose(cells) == HERS else 2
    return [cells[:i] + (mark,) + cells[i + 1:] for i in range(9) if cells[i] == 0]


def test_a_game_of_marks_numbered_comes_to_what_listing_every_situation_does() -> None:
    by_number = worked_out_by_number(3 ** 9, _a_game_of_marks, lambda c: [_number(n) for n in _next(c)], _end, _whose)
    listed = worked_out([(0,) * 9], lambda c: [(i, n) for i, n in enumerate(_next(c))], _end, _whose)
    # Every situation a game reaches comes to the same, in as many acts; the empty grid comes to neither.
    for name, index in listed.names.items():
        assert by_number.what_it_comes_to(_number(name)) == (int(listed.forced[index]), int(listed.turns[index]))
    assert by_number.what_it_comes_to(0) == (0, -1)
    # A grid no game comes to is never listed: nine of her marks, or a line of each.
    assert by_number.what_it_comes_to(_number((1,) * 9)) is None
    assert len(by_number) < 3 ** 9


def _slid(order: tuple[int, ...], columns: int) -> list[tuple[int, ...]]:
    gap = order.index(0)
    out = []
    for step in (-columns, columns, -1, 1):
        to = gap + step
        if 0 <= to < len(order) and (step in (-columns, columns) or to // columns == gap // columns):
            moved = list(order)
            moved[gap], moved[to] = moved[to], moved[gap]
            out.append(tuple(moved))
    return out


def test_a_puzzle_played_alone_comes_to_its_fewest_moves_and_half_of_it_to_nothing() -> None:
    columns, goal = 3, (1, 2, 3, 4, 5, 0)
    orders = list(itertools.permutations(range(6)))
    number_of = {order: n for n, order in enumerate(orders)}
    worked = worked_out_by_number(len(orders), lambda n: orders[n],
                                  lambda o: [number_of[n] for n in _slid(o, columns)],
                                  lambda o: 1.0 if o == goal else None, lambda _o: HERS)
    # The fewest moves to the goal, found the other way: outward from the goal.
    fewest = {goal: 0}
    frontier = deque([goal])
    while frontier:
        here = frontier.popleft()
        for there in _slid(here, columns):
            if there not in fewest:
                fewest[there] = fewest[here] + 1
                frontier.append(there)
    for order, n in number_of.items():
        if order in fewest:
            assert worked.what_it_comes_to(n) == (1, fewest[order])
        else:
            assert worked.what_it_comes_to(n) == (0, -1)
    assert len(fewest) == len(orders) // 2


engine = pytest.importorskip("aura_board_search")


def test_a_board_ending_worked_out_by_number_comes_to_what_listing_every_situation_by_name_does() -> None:
    if not hasattr(engine, "work_out_ending"):
        pytest.skip("the compiled search is built without its working-out")
    from core.agency.pieces_by_their_kind import FIRST, SECOND
    from core.agency.what_a_small_ending_comes_to import (
        _an_ending_worked_out_by_listing,
        an_ending_worked_out,
        what_it_leads_into,
    )
    from tests.fixtures.a_game_of_pieces_to_learn import CHESS

    small = replace(CHESS, rows=4, columns=4, start={})
    pieces = tuple(sorted(((FIRST, "K"), (FIRST, "R"), (SECOND, "K"))))
    assert what_it_leads_into(small, pieces) == [((FIRST, "K"), (SECOND, "K"))]
    compiled = an_ending_worked_out(small, pieces)
    listing = _an_ending_worked_out_by_listing(small, pieces)
    assert compiled.complete and listing.complete
    assert np.array_equal(compiled.values, listing.values)
    assert (compiled.values > 0).any()


def test_what_a_move_from_an_ending_leads_into_is_one_piece_fewer_or_one_become_another() -> None:
    from core.agency.pieces_by_their_kind import FIRST, SECOND
    from core.agency.what_a_small_ending_comes_to import what_it_leads_into
    from tests.fixtures.a_game_of_pieces_to_learn import CHESS

    pieces = tuple(sorted(((FIRST, "K"), (FIRST, "P"), (SECOND, "K"), (SECOND, "R"))))
    into = what_it_leads_into(CHESS, pieces)
    # Her man or their rook taken; her man become any kind it may become. A royal piece is never taken.
    assert tuple(sorted(((FIRST, "K"), (SECOND, "K"), (SECOND, "R")))) in into
    assert tuple(sorted(((FIRST, "K"), (FIRST, "P"), (SECOND, "K")))) in into
    assert all(len(e) == 4 for e in into if (FIRST, "P") not in e and len(e) != 3)
    assert not any((SECOND, "K") not in e or (FIRST, "K") not in e for e in into)


def test_an_ending_is_kept_packed_and_one_kept_before_it_was_packed_still_reads() -> None:
    import json as _json

    from core.agency.pieces_by_their_kind import FIRST, SECOND
    from core.agency.what_a_small_ending_comes_to import Ending

    values = np.zeros(2 * 16 ** 3, dtype=np.int16)
    values[::7] = 5
    ending = Ending(pieces=((FIRST, "K"), (FIRST, "Q"), (SECOND, "K")), rows=4, columns=4, rules="r", values=values,
                    complete=True)
    packed = ending.as_bytes()
    assert len(packed) < values.nbytes / 4
    back = Ending.from_bytes(packed)
    assert back is not None and np.array_equal(back.values, values) and back.complete
    head = _json.dumps({"pieces": ending.pieces, "rows": 4, "columns": 4, "rules": "r", "complete": True}).encode()
    before = len(head).to_bytes(4, "big") + head + values.astype("<i2").tobytes()
    assert np.array_equal(Ending.from_bytes(before).values, values)
    assert Ending.from_bytes(packed[:-10]) is None
