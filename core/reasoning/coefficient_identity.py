"""Verify a rational polynomial expansion without expanding the source.

Use Kronecker substitution with enough space for signed coefficients. A
structural bound on each degree gives every monomial its own digit. The
base exceeds the 1-norm of the difference after clearing denominators.
Thus even the lowest nonzero digit cannot carry away. No sampling.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from math import prod
from typing import Any


@dataclass(frozen=True)
class _Shape:
    degree: tuple[int, ...]
    mass: int
    divisor: int

    def __post_init__(self) -> None:
        if max(self.mass.bit_length(), self.divisor.bit_length()) > 512 or prod(d + 1 for d in self.degree) > 4096:
            raise ValueError("identity outside verification budget")


def verifies_coefficients(
    expression: Any, axes: tuple[Any, ...], terms: Mapping[tuple[int, ...], int], divisor: int,
) -> bool:
    """Check all coefficients, including the ones missing from the candidate."""
    import sympy as sp

    if (type(divisor) is not int or divisor < 1 or divisor.bit_length() > 256 or len(terms) > 1024
            or len(axes) > 10 or not all(isinstance(x, sp.Symbol) for x in axes) or len(set(axes)) != len(axes)):
        return False
    width = len(axes)
    budget = 256

    def bound(node: Any) -> _Shape:
        nonlocal budget
        budget -= 1
        if budget < 0:
            raise ValueError("too many nodes")
        if isinstance(node, sp.Rational):
            return _Shape((0,) * width, abs(int(node.p)), int(node.q))
        if isinstance(node, sp.Symbol) and node in axes:
            return _Shape(tuple(int(x == node) for x in axes), 1, 1)
        if isinstance(node, sp.Pow) and isinstance(node.exp, sp.Integer) and 1 <= node.exp <= 64:
            a, n = bound(node.base), int(node.exp)
            return _Shape(tuple(d * n for d in a.degree), a.mass ** n, a.divisor ** n)
        if not isinstance(node, (sp.Add, sp.Mul)):
            raise ValueError("outside the ring")
        a = bound(node.args[0])
        for arg in node.args[1:]:
            b = bound(arg)
            pairs = zip(a.degree, b.degree, strict=True)
            if isinstance(node, sp.Add):
                a = _Shape(tuple(max(i, j) for i, j in pairs),
                           a.mass * b.divisor + b.mass * a.divisor, a.divisor * b.divisor)
            else:
                a = _Shape(tuple(i + j for i, j in pairs), a.mass * b.mass, a.divisor * b.divisor)
        return a

    def evaluate(node: Any) -> tuple[int, int]:
        if isinstance(node, sp.Rational):
            return int(node.p), int(node.q)
        if isinstance(node, sp.Symbol):
            return 1 << shifts[node], 1
        if isinstance(node, sp.Pow):
            a, b = evaluate(node.base)
            return a ** int(node.exp), b ** int(node.exp)
        a, b = evaluate(node.args[0])
        for arg in node.args[1:]:
            c, d = evaluate(arg)
            a, b = (a * d + c * b if isinstance(node, sp.Add) else a * c), b * d
        return a, b

    try:
        shape = bound(expression)
        for key, value in terms.items():
            if (type(value) is not int or not value or value.bit_length() > 256 or type(key) is not tuple
                    or len(key) != width or any(type(i) is not int or not 0 <= i <= d
                                              for i, d in zip(key, shape.degree, strict=True))):
                return False
        size = (shape.mass * divisor + shape.divisor * sum(map(abs, terms.values()))).bit_length() or 1
        shifts = {}
        for symbol, degree in zip(axes, shape.degree, strict=True):
            shifts[symbol] = size
            size *= degree + 1
        if size > 131072:
            return False
        source, denominator = evaluate(expression)
        packed = sum(v << sum(i * shifts[x] for i, x in zip(key, axes, strict=True)) for key, v in terms.items())
        return source * divisor == packed * denominator
    except (ArithmeticError, ValueError, RecursionError):
        return False
