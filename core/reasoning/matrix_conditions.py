"""Lower equalities and reciprocal transformations to scalar equations."""
from __future__ import annotations

from typing import Any


def matrix_condition(kind: str, left: Any, right: Any) -> tuple[Any, ...] | None:
    """Use the complete entry equations in the same solver as scalar premises."""
    import sympy as sp

    if not all(isinstance(value, sp.MatrixBase) and 1 <= value.rows <= 4 and 1 <= value.cols <= 4
               for value in (left, right)):
        return None
    if kind == "equal":
        if left.shape != right.shape:
            return None
        gaps = left - right
    elif kind == "inverse":
        if left.rows != left.cols or left.shape != right.shape:
            return None
        identity = sp.eye(left.rows)
        # A right inverse of a square matrix over a field is also a
        # left inverse. Keep both observed products in the replay.
        gaps = (*tuple(left * right - identity), *tuple(right * left - identity))
    else:
        return None
    return tuple(sp.Eq(value, 0, evaluate=False) for value in dict.fromkeys(gaps))
