"""Lower equalities and reciprocal transformations to scalar equations."""
from __future__ import annotations

from typing import Any


def matrix_power(value: Any, exponent: Any) -> Any:
    """Bound the work before multiplying, including nested powers."""
    import sympy as sp

    from core.reasoning.tex_and_its_words import NotReadError

    if (not isinstance(value, sp.MatrixBase) or not value.is_square or not 1 <= value.rows <= 4
            or not isinstance(exponent, sp.Integer) or abs(exponent) > 64):
        raise NotReadError("unsupported matrix power")
    for cell in value:
        if isinstance(cell, sp.Rational):
            if max(int(cell.p).bit_length(), int(cell.q).bit_length()) * abs(exponent) > 4096:
                raise NotReadError("matrix entries too large")
        elif exponent < 0 or exponent > 4 or sp.count_ops(cell) > 12:
            raise NotReadError("unsupported symbolic matrix power")
    try:
        return value ** exponent
    except sp.matrices.exceptions.NonInvertibleMatrixError as exc:
        raise NotReadError("singular matrix") from exc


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
