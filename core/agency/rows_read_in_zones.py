"""The rows a learned layer adds to each kind's pieces in each zone of where a side's royal piece stands, kept small.

Only the rows that add anything are kept, each with its number, in whole thousandths, and written in base64 so that
they go wherever the rest of her weights go: into her record, between processes, and to the compiled search, which
reads them as its ``ZonedD``. A row is numbered ``z * per_zone + (k * 2 + side) * squares + q`` for zone ``z``, kind
``k`` (in the order ``kinds`` gives), the side's own pieces (0) or the other side's (1), and square ``q``.
``per_zone`` is ``len(kinds) * 2 * squares``; this is the order the layer's own rows are in. The search
reads the rows in thousandths as well (its WEIGHT_UNIT), so keeping them so loses nothing it reads.

MEASURED 15 December 2026, a layer 128 wide read in 64 zones on 4.65 million of her positions has 12.6 million
weights in its zones' rows. As lists of numbers they took 74 megabytes to write, and in Python many times that to
hold. 58% of the rows added nothing, and the largest weight was 31.497, inside the 32.767 two bytes hold.
"""

from __future__ import annotations

import base64
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

__all__ = ["rows_kept", "rows_read", "rows_renamed"]

#: The rows' weights are kept in thousandths, as the compiled search reads them.
THOUSANDTHS = 1000.0


def rows_kept(added: np.ndarray, kinds: Sequence[str], *, squares: int) -> dict[str, Any]:
    """``added`` is the rows each zone adds, shaped (zones, ``len(kinds)`` * 2 * ``squares``, hidden) and given in the
    judgement's own units. Returns them as the compiled search reads them."""
    added = np.asarray(added, dtype=np.float64)
    count, per_zone, hidden = added.shape
    if per_zone != len(kinds) * 2 * squares:
        raise ValueError("a zone's rows are one for each kind, side and square")
    whole = np.rint(added.reshape(-1, hidden) * THOUSANDTHS)
    numbers = np.flatnonzero(np.abs(whole).max(axis=1) > 0) if hidden else np.zeros(0, dtype=np.int64)
    if len(numbers) and int(numbers[-1]) > np.iinfo(np.uint32).max:
        raise ValueError("more rows than four bytes can number")
    biggest = float(np.abs(whole[numbers]).max()) if len(numbers) else 0.0
    width = 2 if biggest <= np.iinfo(np.int16).max else 4
    if biggest > np.iinfo(np.int32).max:
        raise ValueError("a weight too large to keep in thousandths")
    return {"kinds": list(kinds), "count": int(count),
            "rows": _written(numbers.astype("<u4")),
            "thousandths": _written(whole[numbers].astype("<i2" if width == 2 else "<i4")), "width": width}


def rows_read(kept: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """The numbers of the rows ``kept`` holds, and their weights in the judgement's own units, a row each."""
    numbers = np.frombuffer(base64.b64decode(kept["rows"]), dtype="<u4").astype(np.int64)
    width = int(kept["width"])
    if width not in (2, 4):
        raise ValueError("weights are kept in two bytes or four")
    values = np.frombuffer(base64.b64decode(kept["thousandths"]), dtype="<i2" if width == 2 else "<i4")
    if len(numbers) == 0:
        return numbers, np.zeros((0, 0))
    if len(values) % len(numbers):
        raise ValueError("the rows and their weights disagree")
    return numbers, values.reshape(len(numbers), -1).astype(np.float64) / THOUSANDTHS


def rows_renamed(kept: Mapping[str, Any], names: Mapping[str, str], *, squares: int, columns: int,
                 turned_round: bool) -> dict[str, Any]:
    """``kept`` for a board that calls each kind what ``names`` maps it to and leaves out a kind with no name there.
    Where ``turned_round``, the board is seen from its other side, so each square keeps its row and swaps its column,
    as the rest of her learned rows do (core/agency/searching_by_kind.py ``Weights.under_other_names``)."""
    kinds = list(kept["kinds"])
    width = int(kept["width"])
    numbers = np.frombuffer(base64.b64decode(kept["rows"]), dtype="<u4").astype(np.int64)
    values = np.frombuffer(base64.b64decode(kept["thousandths"]), dtype="<i2" if width == 2 else "<i4")
    hidden = len(values) // len(numbers) if len(numbers) else 0
    named = [letter for letter in kinds if letter in names]
    now = np.array([named.index(letter) if letter in names else -1 for letter in kinds], dtype=np.int64)
    zone, rest = np.divmod(numbers, len(kinds) * 2 * squares)
    kind, at = np.divmod(rest, 2 * squares)
    side, square = np.divmod(at, squares)
    if turned_round and columns:
        row, column = np.divmod(square, columns)
        square = row * columns + (columns - 1 - column)
    left = now[kind] >= 0
    renumbered = ((zone * len(named) + now[kind]) * 2 + side) * squares + square
    order = np.argsort(renumbered[left], kind="stable")
    rows = values.reshape(len(numbers), hidden)[left][order] if hidden else values[:0]
    return {"kinds": [names[letter] for letter in named], "count": int(kept["count"]),
            "rows": _written(renumbered[left][order].astype("<u4")), "thousandths": _written(rows), "width": width}


def _written(numbers: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(numbers).tobytes()).decode("ascii")
