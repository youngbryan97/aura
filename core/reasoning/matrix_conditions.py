"""Lower equalities and reciprocal transformations to scalar equations."""
from __future__ import annotations

from typing import Any

#: The longest entry a power may come to on the way: a rational's bits, and the operations another entry is written with. Two entries
#: of that many operations multiply out to some four thousand terms.
_MOST_BITS, _MOST_OPERATIONS = 4096, 64


def _fits(value: Any) -> bool:
    import sympy as sp

    return all(cell.is_finite is not False
               and max((max(int(n.p).bit_length(), int(n.q).bit_length()) for n in cell.atoms(sp.Rational)), default=0) <= _MOST_BITS
               and (cell.is_Rational or sp.count_ops(cell) <= _MOST_OPERATIONS) for cell in value)


def _power_of_any_order(value: Any, order: Any) -> Any:
    """``value`` to a power nobody has said in figures, where every entry has a closed form in it.

    A diagonal matrix has each of its entries to that power. One that is a number times (I + N), with some power of N zero, has the
    binomial series of N, which ends there. Any other matrix is left."""
    import sympy as sp

    size, scale = value.rows, value[0, 0]
    if value.is_diagonal() and all(cell.is_positive for cell in value.diagonal()):
        return sp.diag(*(cell ** order for cell in value.diagonal()))
    if not scale.is_positive:
        return None
    rest = (value / scale - sp.eye(size)).applyfunc(sp.expand)
    term = whole = sp.eye(size)
    for k in range(1, size + 1):
        term = (term * rest * (order - k + 1) / k).applyfunc(sp.expand)
        if term.is_zero_matrix:
            return whole * scale ** order
        whole = whole + term
    return None


def matrix_power(value: Any, exponent: Any) -> Any:
    """Square and multiply, and look at what each step comes to.

    How large a power gets hangs on the matrix and hardly on the exponent: a turn by 60 degrees comes back to itself, and one with
    entries that double at each step does not. So the entries are measured as they are made, and no exponent is too large by itself."""
    import sympy as sp

    from core.reasoning.tex_and_its_words import NotReadError

    if not isinstance(value, sp.MatrixBase) or not value.is_square or not 1 <= value.rows <= 4 or not isinstance(exponent, sp.Expr):
        raise NotReadError("unsupported matrix power")
    if not _fits(value):
        raise NotReadError("matrix entries too large")
    if exponent.free_symbols:
        if (powered := _power_of_any_order(value, exponent)) is None:
            raise NotReadError("no closed form for this matrix to an unknown power")
        return powered
    if not exponent.is_Integer:
        raise NotReadError("unsupported matrix power")
    if exponent < 0:
        try:
            value = value.inv().applyfunc(sp.expand)
        except sp.matrices.exceptions.NonInvertibleMatrixError as exc:
            raise NotReadError("singular matrix") from exc
    powered, left = sp.eye(value.rows), abs(int(exponent))
    while left:
        if left & 1:
            powered = (powered * value).applyfunc(sp.expand)
        left >>= 1
        if left:
            value = (value * value).applyfunc(sp.expand)
        if not _fits(powered) or not _fits(value):
            raise NotReadError("matrix entries too large")
    return powered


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
