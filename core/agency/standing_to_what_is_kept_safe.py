"""How far each piece stands from what each side must keep safe: as parts her learned judgement can weigh.

What a piece is worth depends on where it stands, and where it stands counts most as it stands to the pieces whose loss
ends the game: a piece beside its own royal piece guards it, and one near the other side's presses it. The strongest
player she has met judges every piece by its square together with where its own side's royal piece is (the input of
its evaluation network is keyed to that square). The general form of that is here: for each piece, its kind, whose it
is, and how many steps it stands from each side's royal piece, a step being one square in any direction. Which kinds
are royal is what her own rules hold of the world (core/agency/how_the_pieces_move.py); a world with none gives no such
parts, and a side with two gives a part for each.

Measured 29 November 2026 on her 100,000 kept positions, three splits of the games held back: her layer's error on what
it was not fitted on was 0.004363, 0.004516 and 0.004747 without these parts, and 0.004232, 0.004302 and 0.004624 with
them by steps. By the exact row and column difference, which has some 5,000 parts to learn, it was no better on any
split (0.004484, 0.004605, 0.004805), nor by rows and columns apart (0.004331, 0.004566, 0.004815).

A position's other parts (core/agency/what_a_kind_is_worth.py LookedAtLonger) are the index (kind * 2 + theirs) *
squares + square, the square counted in the mover's frame. These follow them, from ``at``, as
((kind * 2 + theirs) * 2 + whose royal) * span + steps, where whose royal is 0 for the mover's and 1 for the other
side's.
"""
from __future__ import annotations

from collections.abc import Collection

import numpy as np

__all__ = ["parts_around", "span", "with_standing_parts"]


def span(rows: int, columns: int) -> int:
    """How many steps apart two squares of a board this size can be, counting the same square: the most of either."""
    return max(rows, columns)


def parts_around(parts: np.ndarray, *, squares: int, columns: int, royal: Collection[int], at: int) -> np.ndarray:
    """The parts of a position for how far each of its pieces stands from each side's royal pieces, from ``parts``
    (its pieces as (kind * 2 + theirs) * squares + square in the mover's frame) and the kind slots that are royal."""
    parts = np.asarray(parts, dtype=np.int64)
    parts = parts[parts >= 0]
    if not len(parts) or not royal or not squares or not columns:
        return np.zeros(0, dtype=np.int64)
    rows = squares // columns
    kind, rest = np.divmod(parts, 2 * squares)
    theirs, square = np.divmod(rest, squares)
    row, column = np.divmod(square, columns)
    is_royal = np.isin(kind, np.fromiter(royal, dtype=np.int64))
    out = []
    for whose in (0, 1):
        for r_row, r_column in zip(row[is_royal & (theirs == whose)], column[is_royal & (theirs == whose)], strict=True):
            steps = np.maximum(np.abs(row - r_row), np.abs(column - r_column))
            out.append(at + ((kind * 2 + theirs) * 2 + whose) * span(rows, columns) + steps)
    return np.concatenate(out) if out else np.zeros(0, dtype=np.int64)


def with_standing_parts(
    packed: np.ndarray,
    piece_counts: np.ndarray,
    *,
    squares: int,
    columns: int,
    royal: Collection[int],
    at: int,
) -> np.ndarray:
    """Append relative-position features to packed observations in bounded batches.

    Each row begins with its encoded pieces. Later columns can carry other
    inputs, such as the piece-count feature.
    """
    if not packed.size or not royal or not squares or not columns:
        return packed
    width = packed.shape[1]
    slots = np.arange(width)
    kinds = np.fromiter(royal, dtype=np.int64)
    batch_size = max(1, 65_536 // (width * width))
    anchors = np.empty(packed.shape, dtype=bool)
    for start in range(0, len(packed), batch_size):
        stop = start + batch_size
        batch = packed[start:stop]
        anchors[start:stop] = (
            (slots < piece_counts[start:stop, None])
            & np.isin(batch // (2 * squares), kinds)
        )

    features_per_row = anchors.sum(axis=1) * piece_counts
    extra_width = int(features_per_row.max())
    if not extra_width:
        return packed
    result = np.full((len(packed), width + extra_width), -1, dtype=np.int64)
    result[:, :width] = packed
    step_span = span(squares // columns, columns)
    for start in range(0, len(packed), batch_size):
        stop = start + batch_size
        row, center = np.nonzero(anchors[start:stop])
        row += start
        piece_row, piece_slot = np.nonzero(slots < piece_counts[row, None])
        observation = row[piece_row]
        owner_kind, square = np.divmod(packed[observation, piece_slot], squares)
        anchor_owner_kind, anchor_square = np.divmod(packed[row, center], squares)
        anchor_row, anchor_column = np.divmod(anchor_square[piece_row], columns)
        piece_rank, piece_column = np.divmod(square, columns)
        steps = np.maximum(np.abs(piece_rank - anchor_row), np.abs(piece_column - anchor_column))
        encoded = at + (owner_kind * 2 + anchor_owner_kind[piece_row] % 2) * step_span + steps
        counts = features_per_row[start:stop]
        offsets = np.arange(len(encoded)) - np.repeat(np.cumsum(counts) - counts, counts)
        result[observation, width + offsets] = encoded
    return result
