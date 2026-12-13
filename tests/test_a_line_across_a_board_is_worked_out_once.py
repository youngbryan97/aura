"""A line across a board is the same whatever stands on it: worked out once, it is kept, and what it holds is what
walking it square by square finds."""
from __future__ import annotations

import itertools

import pytest

from core.agency.pieces_by_their_kind import moves
from core.cognition import lattice_motion as lines
from tests.fixtures.a_game_of_pieces_to_learn import CHESS

pytestmark = pytest.mark.unit


def _walked(origin, direction, shape, limit):
    (r, c), (dr, dc), found = origin, direction, []
    while (dr or dc) and 0 <= origin[0] < shape[0] and 0 <= origin[1] < shape[1]:
        r, c = r + dr, c + dc
        if not (0 <= r < shape[0] and 0 <= c < shape[1]) or (limit and len(found) == limit):
            break
        found.append((r, c))
    return found


@pytest.mark.parametrize("shape", [(8, 8), (7, 5), (1, 9)], ids=str)
def test_a_line_holds_what_walking_it_finds(shape) -> None:
    directions = tuple((r, c) for r, c in itertools.product(range(-2, 3), repeat=2) if r or c)
    for origin in [*itertools.product(range(shape[0]), range(shape[1])), (-1, 0), (0, shape[1])]:
        for limit in (0, 1, 2):
            for facing in (1, -1):
                together = lines.lattice_rays(origin, directions, facing, shape, limit=limit)
                for (r, c), ray in zip(directions, together, strict=True):
                    turned = (r * facing, c * facing)
                    assert list(ray) == _walked(origin, turned, shape, limit)
                    assert list(ray) == list(lines.lattice_ray(origin, turned, shape, limit=limit))
    assert not list(lines.lattice_ray((0, 0), (0, 0), shape))


def test_a_line_too_long_to_keep_is_gone_along_as_it_is_asked_for() -> None:
    shape = (10 ** 12, 10 ** 12)
    for ray in (lines.lattice_ray((5, 5), (1, 2), shape), *lines.lattice_rays((5, 5), ((1, 2), (0, 1)), 1, shape)):
        assert list(itertools.islice(ray, 2))[0] in ((6, 7), (5, 6))
    assert list(lines.lattice_ray((5, 5), (1, 2), shape, limit=2)) == [(6, 7), (7, 9)]


def test_reading_a_board_again_works_out_no_line_again() -> None:
    """MEASURED 12 December 2026, where each line's bounds were worked out at every reading: every move
    of a position took 2.4 times as long to list as by walking."""
    position = CHESS.the_start()
    first = list(moves(CHESS, position))
    kept = [held.cache_info().misses for held in (lines._kept_ray, lines._kept_rays)]
    assert list(moves(CHESS, position)) == first
    assert [held.cache_info().misses for held in (lines._kept_ray, lines._kept_rays)] == kept
