"""How the pieces stand together may be learned reading each side's pieces in the zone its royal piece stands in as
well (core/agency/what_a_kind_is_worth.py, ``learned_together_from``). A layer is then fitted with the zones and one
without them, on the same positions with the same held back, and the zones are kept only where they foretell better.
What is kept is read by her search as the layer judges it. A game with no royal kind has no zones, and zones that a
mirror does not take whole onto one another are not read where positions also teach as they stand in a mirror. Her
lessons cut the zones from where each side's royal piece stood in what she was taught: whole rows of its own frame,
each zone holding as near as rows allow an equal share.

Nothing here knows a game: what a longer look adds is made up here, once hanging on each side's zone and once not."""
from __future__ import annotations

import random
from dataclasses import replace

import numpy as np
import pytest

from core.agency.pieces_by_their_kind import after, moves, outcome
from core.agency.searching_by_kind import described, first_weights, placed
from core.agency.what_a_kind_is_worth import (
    _zones_read,
    learned_together_from,
    side_by_side,
    zones_seen,
    zones_where_royal_pieces_stand,
)
from tests.fixtures.a_game_of_pieces_to_learn import CHESS, DRAUGHTS, NOBODYS_GAME

engine = pytest.importorskip("aura_board_search")

pytestmark = pytest.mark.unit


def _seen(family, games: int, plies: int) -> tuple[list, np.ndarray]:
    """Positions of games of moves chosen at random, and their pieces as the side to move sees them."""
    met = []
    for seed in range(games):
        rng, position = random.Random(seed), family.the_start()
        for _ in range(plies):
            allowed = moves(family, position)
            if not allowed or outcome(family, position):
                break
            position = after(family, position, rng.choice(allowed))
            met.append(position)
    _order, rows = engine.seen_as_practice_sees(described(family), [placed(p) for p in met],
                                               first_weights(family).as_json())
    return met, side_by_side([np.array(row[0], dtype=np.int16) for row in rows])


def _by_rows(family) -> np.ndarray:
    """Two zones, the rows of a side's own frame taken in turn, and the first for a side with no one royal piece."""
    squares = family.rows * family.columns
    return np.append((np.arange(squares) // family.columns) % 2, 0).astype(np.uint8)


def _royal(family) -> list[int]:
    return [k for k, letter in enumerate(family.kinds) if family.kind(letter).royal]


def _sides(family, pieces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """How many pieces each side has: the side to move's, then the other's."""
    squares, have = family.rows * family.columns, pieces >= 0
    return ((have & ((pieces // squares) % 2 == side)).sum(axis=1) for side in (0, 1))


def _learned(family, pieces: np.ndarray, added: np.ndarray, zone_of: np.ndarray | None):
    kinds = list(family.kinds)
    glance = np.zeros(len(pieces), dtype=np.float32)
    games = np.arange(len(pieces), dtype=np.int64) // 7
    return learned_together_from(lambda: iter([(pieces, glance, glance + added, games)]), kinds=kinds,
                                 squares=family.rows * family.columns, columns=family.columns, scale=100.0, seed=1,
                                 royal=[letter for letter in kinds if family.kind(letter).royal], widths=(8,),
                                 zone_of=zone_of, around=False)


@pytest.fixture(scope="module")
def chess_seen():
    return _seen(CHESS, 60, 50)


def test_zones_are_kept_where_what_a_side_has_weighs_differently_in_each(chess_seen) -> None:
    met, pieces = chess_seen
    zone_of = _by_rows(CHESS)
    zones = zones_seen(pieces, squares=CHESS.rows * CHESS.columns, columns=CHESS.columns, royal=_royal(CHESS),
                       zone_of=zone_of)
    mine, theirs = _sides(CHESS, pieces)
    # Each piece a side has weighs for it only while its royal piece stands in the second zone.
    added = (40.0 * (mine * (zones[:, 0] == 1) - theirs * (zones[:, 1] == 1))).astype(np.float32)
    assert len(met) > 1000 and 0.1 < (zones == 1).mean() < 0.9
    with_zones, without = _learned(CHESS, pieces, added, zone_of), _learned(CHESS, pieces, added, None)
    assert with_zones is not None and without is not None
    assert with_zones.zones is not None and with_zones.royal == tuple(_royal(CHESS))
    assert with_zones.layer.held_out_after < without.layer.held_out_after
    # Her search reads what was kept as the layer judges it.
    plain = first_weights(CHESS)
    zoned = replace(plain, learned=with_zones.as_weights())
    for position, expected in list(zip(met, with_zones.added(pieces), strict=True))[::97]:
        judged = [engine.evaluate(described(CHESS), placed(position), w.as_json()) for w in (zoned, plain)]
        assert abs(judged[0] - judged[1] - expected) <= 0.5 + 1e-3


def test_zones_are_not_kept_where_they_add_nothing(chess_seen) -> None:
    _met, pieces = chess_seen
    mine, theirs = _sides(CHESS, pieces)
    added = (20.0 * (mine - theirs)).astype(np.float32)
    learned = _learned(CHESS, pieces, added, _by_rows(CHESS))
    assert learned is not None
    if learned.zones is not None:
        # Kept only for foretelling better than the same fit without them.
        assert learned.layer.held_out_after < _learned(CHESS, pieces, added, None).layer.held_out_after


def test_a_game_with_no_royal_kind_has_no_zones() -> None:
    _met, pieces = _seen(DRAUGHTS, 20, 40)
    added = (10.0 * ((pieces >= 0).sum(axis=1) % 3)).astype(np.float32)
    learned = _learned(DRAUGHTS, pieces, added, _by_rows(DRAUGHTS))
    assert learned is None or learned.zones is None


@pytest.mark.parametrize("family", [CHESS, NOBODYS_GAME], ids=["chess", "nobody's game"])
def test_zones_a_mirror_does_not_take_whole_onto_one_another_are_not_read_with_it(family) -> None:
    squares, columns = family.rows * family.columns, family.columns
    by_rows = _by_rows(family)
    # The left of each row, its middle where it has one, and its right; and one more for a side with no one royal piece.
    thirds = np.append(np.sign(np.arange(squares) % columns - (columns - 1) / 2) + 1, 3).astype(np.uint8)
    leaning = thirds.copy()
    leaning[0] = 1
    # Rows are their own image; the left and right of each row are one another's, the middle its own, and a side with
    # no one royal piece has none in the mirror either; a zone that holds one end of a row and not the other is no
    # zone's image.
    assert np.array_equal(_zones_read(by_rows, [0], squares=squares, columns=columns, mirrored=True)[2], [0, 1])
    assert np.array_equal(_zones_read(thirds, [0], squares=squares, columns=columns, mirrored=True)[2], [2, 1, 0, 3])
    assert _zones_read(leaning, [0], squares=squares, columns=columns, mirrored=True) is None
    assert _zones_read(leaning, [0], squares=squares, columns=columns, mirrored=False)[1] == 4
    assert _zones_read(by_rows, [], squares=squares, columns=columns, mirrored=False) is None
    with pytest.raises(ValueError):
        _zones_read(by_rows[:-1], [0], squares=squares, columns=columns, mirrored=False)


def _standing(rows_stood: list[int], *, columns: int, rows: int, royal: int, without: int = 0) -> np.ndarray:
    """Positions in which the mover's royal piece and the other side's each stand, in their own frames, ``rows_stood``
    times on each row in turn, on a board of ``rows`` rows; then ``without`` in which the other side has none."""
    squares, made = rows * columns, []
    for row, times in enumerate(rows_stood):
        for n in range(times):
            mine = row * columns + n % columns
            theirs = (rows - 1 - row) * columns + (n + 1) % columns
            made.append([royal * 2 * squares + mine, (royal * 2 + 1) * squares + theirs, 0])
    made += [[royal * 2 * squares + n % columns, 0, -1] for n in range(without)]
    return np.array(made, dtype=np.int16)


@pytest.mark.parametrize("mirrored", [False, True], ids=["as it stands", "the same in a mirror"])
def test_each_square_a_royal_piece_stood_on_is_a_zone_and_every_other_one_more(mirrored) -> None:
    rows, columns, royal = 4, 5, 1
    squares = rows * columns
    # The mover's royal piece stands on the first square of each row's count, in turn, and the other side's one
    # further along, both in their own frames: 0, 1, 2, ... of each.
    pieces = _standing([3, 2, 1, 0], columns=columns, rows=rows, royal=royal)
    zone_of = zones_where_royal_pieces_stand(lambda: iter([(pieces,)]), squares=squares, columns=columns,
                                             royal=[royal], mirrored=mirrored)
    stood = {0, 1, 2, 5, 6, 10} | {1, 2, 3, 6, 7, 11}
    if mirrored:
        stood |= {(q // columns) * columns + columns - 1 - q % columns for q in stood}
    beyond = len(stood)
    assert zone_of[:-1].tolist() == [sorted(stood).index(q) if q in stood else beyond for q in range(squares)]
    assert zone_of[-1] == beyond
    with_none = _standing([3, 2, 1, 0], columns=columns, rows=rows, royal=royal, without=3)
    assert zones_where_royal_pieces_stand(lambda: iter([(with_none,)]), squares=squares, columns=columns,
                                          royal=[royal], mirrored=mirrored).tolist() == zone_of.tolist()
    assert zones_where_royal_pieces_stand(lambda: iter([(pieces,)]), squares=squares, columns=columns,
                                          royal=[], mirrored=mirrored) is None
    nowhere = pieces[:0]
    assert zones_where_royal_pieces_stand(lambda: iter([(nowhere,)]), squares=squares, columns=columns,
                                          royal=[royal], mirrored=mirrored) is None


def test_zones_a_mirror_takes_whole_onto_one_another_are_read_in_a_mirror() -> None:
    rows, columns, royal = 3, 4, 1
    pieces = _standing([2, 1, 0], columns=columns, rows=rows, royal=royal)
    zone_of = zones_where_royal_pieces_stand(lambda: iter([(pieces,)]), squares=rows * columns, columns=columns,
                                             royal=[royal], mirrored=True)
    read = _zones_read(zone_of, [royal], squares=rows * columns, columns=columns, mirrored=True)
    assert read is not None and read[1] == int(zone_of.max()) + 1
