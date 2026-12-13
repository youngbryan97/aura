"""What a position's pieces say of it one by one: her first look with everything left out that asks where they reach.

Her first look adds up what each piece is worth, what its square adds, and what that square adds as the board empties;
and then what asks for a walk out along every line of every piece: how many squares each reaches, what presses on a
royal piece, what stands attacked and undefended, what lies beyond the horizon. The walk is most of what a position
costs her search. A layer that reads which piece stands on which square can foretell what the walk says, and the fit
shows that it does: MEASURED 12 December 2026 on 4.6 million positions a better judge judged, a layer 128 wide over the
whole first look missed 0.00864 on games held back, and one over the pieces alone 0.00862, at 0.653 million positions
searched a second against 0.505 million. So what a better one teaches her is learned over the pieces alone, and her
search leaves the walk out wherever such a layer is played by (``by_pieces_alone``).

Where the rules of a game are the same in a mirror, what a judge says of a position holds of its image too, and the
layer is taught by both (core/cognition/a_quick_judgement_from_slow_ones.py). Whether they are is read from the rules:
every way each kind goes to one hand, it goes to the other.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

__all__ = ["PiecesAlone", "each_part_in_a_mirror", "the_same_in_a_mirror"]


def the_same_in_a_mirror(family: Any) -> bool:
    """Whether every kind goes to the right exactly as it goes to the left, by the rules she holds."""
    def ways(kind: Any, hand: int) -> set[tuple]:
        return {(forward, right * hand, step.rides, step.may, step.only_unmoved, step.leaves_passable,
                 step.takes_in_passing, step.sure) for step in kind.steps for forward, right in step.offsets}

    return bool(family.kinds) and all(ways(kind, 1) == ways(kind, -1) for kind in family.kinds.values())


def each_part_in_a_mirror(kinds: int, squares: int, columns: int) -> np.ndarray:
    """For each part a position can have (core/agency/what_a_kind_is_worth.py, ``learned_together_from``), the number it
    has in the mirror: each piece as far from the other edge of its row, and how many stand the same."""
    place = np.arange(kinds * 2 * squares)
    which, square = np.divmod(place, squares)
    row, column = np.divmod(square, columns)
    return np.concatenate([which * squares + row * columns + columns - 1 - column,
                           kinds * 2 * squares + np.arange(squares + 1)]).astype(np.int32)


def _rounded(values: Any) -> np.ndarray:
    """Rounded as the compiled search rounds: halves away from nought."""
    values = np.asarray(values, dtype=np.float64)
    return np.trunc(values + np.copysign(0.5, values))


@dataclass(frozen=True)
class PiecesAlone:
    """Per part a position can have, what it adds to the side to move by itself and as the board empties."""

    adds: np.ndarray
    adds_emptied: np.ndarray
    tempo: float
    start_count: int
    squares: int

    @classmethod
    def of(cls, weights: Any, kinds: list[str], family: Any) -> PiecesAlone:
        """As ``weights`` judge, for positions whose parts count ``kinds`` in this order."""
        shape = (family.rows, family.columns)

        def table(by_kind: dict[str, Any], letter: str) -> np.ndarray:
            held = np.zeros(shape)
            for r, row in enumerate((by_kind.get(letter) or [])[:shape[0]]):
                held[r, :len(row[:shape[1]])] = row[:shape[1]]
            return _rounded(held)

        def by_part(each: list[np.ndarray]) -> np.ndarray:
            # A piece of the other side stands where its own side sees it: the rows counted from the other edge.
            return np.concatenate([np.concatenate([own.ravel(), -own[::-1].ravel()]) for own in each] or [np.zeros(0)])

        squares = by_part([float(_rounded(weights.worth.get(k, 0.0))) + table(weights.squares, k) for k in kinds])
        emptied = by_part([table(weights.emptying, k) for k in kinds])
        return cls(squares, emptied, float(_rounded(weights.tempo)), len(family.start), family.rows * family.columns)

    def look(self, pieces: np.ndarray) -> np.ndarray:
        """What they say of each position given by its pieces, a row each padded with -1, for the side to move."""
        standing = pieces >= 0
        parts = np.where(standing, pieces, 0)
        said = np.where(standing, self.adds[parts], 0.0).sum(axis=1) + self.tempo
        if self.start_count > 0 and self.adds_emptied.any():
            gone = np.clip(1.0 - standing.sum(axis=1) / self.start_count, 0.0, 1.0)
            theirs = (parts // self.squares) % 2 == 1
            adds = np.where(standing, self.adds_emptied[parts], 0.0)
            for side in (~theirs, theirs):
                said += _rounded(np.where(side, adds, 0.0).sum(axis=1) * gone)
        return said
