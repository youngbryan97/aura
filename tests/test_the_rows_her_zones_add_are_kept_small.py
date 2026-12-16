"""The rows a learned layer adds in each zone are kept small: only those that add anything, each with its number, in
whole thousandths, two bytes each where every weight fits in two and four where one does not. Read back, they are the
rows as the compiled search reads them, and a board that calls the kinds by other names, or is seen from its other
side, reads them as the board they were learned on did. Nothing here knows a game: the rows are drawn at random."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from core.agency.rows_read_in_zones import rows_kept, rows_read, rows_renamed
from core.agency.searching_by_kind import Weights

pytestmark = pytest.mark.unit


def _rows(seed: int, *, zones: int, kinds: int, squares: int, hidden: int, scale: float, empty: float) -> np.ndarray:
    rng = np.random.default_rng(seed)
    added = np.round(rng.normal(0, scale, (zones, kinds * 2 * squares, hidden)), 3)
    added[rng.random((zones, kinds * 2 * squares)) < empty] = 0.0
    return added


@pytest.mark.parametrize(("scale", "width"), [(5.0, 2), (40.0, 4)], ids=["two bytes", "four bytes"])
def test_rows_are_kept_and_read_back_exactly(scale, width) -> None:
    added = _rows(1, zones=5, kinds=3, squares=6, hidden=7, scale=scale, empty=0.6)
    kept = rows_kept(added, ["a", "b", "c"], squares=6)
    assert kept["width"] == width and kept["count"] == 5 and kept["kinds"] == ["a", "b", "c"]
    numbers, values = rows_read(kept)
    flat = added.reshape(-1, 7)
    assert numbers.tolist() == np.flatnonzero(np.abs(flat).max(axis=1) > 0).tolist()
    assert np.array_equal(np.round(values, 3), flat[numbers])
    assert len(numbers) < 0.5 * len(flat)


def test_rows_that_add_nothing_are_not_kept() -> None:
    kept = rows_kept(np.zeros((2, 2 * 2 * 4, 3)), ["a", "b"], squares=4)
    numbers, values = rows_read(kept)
    assert len(numbers) == 0 and kept["width"] == 2 and kept["count"] == 2


def test_rows_not_one_for_each_kind_side_and_square_are_refused() -> None:
    with pytest.raises(ValueError):
        rows_kept(np.zeros((2, 7, 3)), ["a", "b"], squares=4)


def test_rows_on_a_board_of_other_names_seen_from_its_other_side() -> None:
    zones, kinds, squares, columns, hidden = 3, ["a", "b", "c"], 6, 3, 4
    added = _rows(2, zones=zones, kinds=3, squares=squares, hidden=hidden, scale=5.0, empty=0.3)
    kept = rows_kept(added, kinds, squares=squares)
    names = {"c": "x", "a": "y"}
    renamed = rows_renamed(kept, names, squares=squares, columns=columns, turned_round=True)
    assert renamed["kinds"] == ["y", "x"] and renamed["count"] == zones and renamed["width"] == kept["width"]
    expected = np.zeros((zones, 2 * 2 * squares, hidden))
    for z in range(zones):
        for new, old in enumerate((0, 2)):
            for side in (0, 1):
                for q in range(squares):
                    turned = (q // columns) * columns + columns - 1 - q % columns
                    expected[z, (new * 2 + side) * squares + turned] = added[z, (old * 2 + side) * squares + q]
    numbers, values = rows_read(renamed)
    got = np.zeros_like(expected).reshape(-1, hidden)
    got[numbers] = values
    assert np.array_equal(np.round(got, 3), expected.reshape(-1, hidden))
    assert numbers.tolist() == sorted(numbers.tolist())


def test_her_weights_carry_their_zones_to_a_board_of_other_names() -> None:
    columns, squares, hidden = 2, 4, 3
    added = _rows(3, zones=2, kinds=2, squares=squares, hidden=hidden, scale=5.0, empty=0.0)
    learned = {"hidden": hidden, "columns": columns, "own": {"a": [[0.0] * hidden] * squares},
               "theirs": {"a": [[0.0] * hidden] * squares}, "zones": [0, 1, 1, 0, 1],
               "zoned": rows_kept(added, ["a", "b"], squares=squares)}
    weights = replace(Weights(worth={"a": 1.0, "b": 2.0}), learned=learned)
    turned = weights.under_other_names({"a": "p"}, turned_round=True)
    assert turned.learned["zones"] == [1, 0, 0, 1, 1]
    assert turned.learned["zoned"]["kinds"] == ["p"]
    numbers, _values = rows_read(turned.learned["zoned"])
    assert int(numbers.max()) < 2 * 1 * 2 * squares
    same = weights.under_other_names({"a": "a", "b": "b"})
    assert same.learned["zoned"] == learned["zoned"] and same.learned["zones"] == learned["zones"]
