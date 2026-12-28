"""Exact constraints for two ordered proportional tuples."""
from collections.abc import Sequence
from typing import Any


def proportional_rows(left: Sequence[Any], right: Sequence[Any]) -> tuple[Any, ...]:
    """Compare coordinates with one common, nonzero scale.

    An all-zero tuple has no ratio. A known nonzero coordinate supplies
    the anchor when available. With no known anchor, preserve all the
    cross-products and require each tuple to have a nonzero coordinate.
    """
    import sympy as sp

    if not 2 <= len(left) == len(right) <= 16 or not all(isinstance(item, sp.Expr) for item in (*left, *right)):
        raise ValueError("a proportion needs equal numbers of scalar terms")
    if any(item.is_finite is False or item.is_real is False for item in (*left, *right)):
        raise ValueError("ratio terms must be finite real quantities")
    known = next((i for i, item in enumerate(right) if item.is_zero is False), None)
    if known is None:
        known = next((i for i, item in enumerate(left) if item.is_zero is False), None)
    if all(item.is_zero is True for item in left) or all(item.is_zero is True for item in right):
        raise ValueError("an all-zero tuple has no ratio")
    if known is None:
        return (sp.Or(*(sp.Ne(value, 0) for value in left)),
                sp.Or(*(sp.Ne(value, 0) for value in right)),
                *(sp.Eq(left[i]*right[j], right[i]*left[j], evaluate=False)
                  for i in range(len(left)) for j in range(i + 1, len(left))))
    pivot = known
    a, b = left[pivot], right[pivot]
    if a.is_zero is True or b.is_zero is True:
        raise ValueError("a zero term cannot serve as the ratio anchor")
    return (*tuple(sp.Ne(p, 0, evaluate=False) for p in (a, b) if p.is_zero is not False),
            *(sp.Eq(l*b, r*a, evaluate=False) for i, (l, r) in enumerate(zip(left, right, strict=True)) if i != pivot))
