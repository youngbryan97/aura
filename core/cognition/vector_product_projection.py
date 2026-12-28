"""Project quantities that are fixed by an observed vector product."""
from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

from core.cognition.words_of_numbers import Word
from core.reasoning.mathematics_in_tex import read_tex
from core.reasoning.tex_and_its_words import NotReadError, _split


def _expression(source: str, arrays: Mapping[str, Any]) -> Any:
    expression = read_tex(source, arrays=arrays)
    if (len(expression.statements) != 1 or expression.units or expression.denominators or expression.listed
            or expression.function_calls or expression.in_degrees or expression.base):
        raise NotReadError("expected one expression in the vector equation")
    return expression.statements[0]


def _polynomial(expression: Any, generators: tuple[Any, ...]) -> Any:
    import sympy as sp

    if (not isinstance(expression, sp.Expr) or expression.count_ops() > 64
            or any(power.exp not in (1, 2) for power in expression.atoms(sp.Pow))):
        raise NotReadError("unsupported vector component")
    polynomial = sp.Poly(expression, *generators, domain=sp.QQ)
    if polynomial.total_degree() > 2:
        raise NotReadError("unsupported vector component degree")
    return polynomial


def _constant_in(expression: Any, generators: tuple[Any, ...], cross: Any, observed: Any) -> Any:
    """Use the observations to eliminate every nonconstant coefficient."""
    import sympy as sp

    polynomial = _polynomial(expression, generators)
    remainder = polynomial.as_expr()
    value = sp.S.Zero
    for component, measured in zip(cross, observed, strict=True):
        basis = sp.Poly(component, *generators)
        coefficient = polynomial.coeff_monomial(basis.LM())
        sign = basis.LC()
        multiplier = coefficient / sign
        remainder -= multiplier * component
        value += multiplier * measured
    value += sp.expand(remainder)
    if not isinstance(value, sp.Rational) or max(int(value.p).bit_length(), int(value.q).bit_length()) > 256:
        raise NotReadError("not invariant under the vector equation")
    return value


def _projection(left: str, right: str, target: str, names: tuple[str, str]) -> tuple[Any, tuple[Any, ...]]:
    import sympy as sp

    coordinates = tuple(sp.Dummy() for _ in range(6))
    u, v = sp.ImmutableMatrix(coordinates[:3]), sp.ImmutableMatrix(coordinates[3:])
    arrays = dict(zip(names, (u, v), strict=True))
    observed = _expression(right, arrays)
    written = _expression(left, arrays)
    if (not isinstance(observed, sp.MatrixBase) or observed.shape != (3, 1)
            or not all(isinstance(cell, sp.Rational) for cell in observed)
            or not isinstance(written, sp.MatrixBase) or written.shape != observed.shape):
        raise NotReadError("the observed product must be a concrete three-vector")
    cross = u.cross(v)
    first = sp.Poly(cross[0], *coordinates, domain=sp.QQ)
    map_ = [_polynomial(cell, coordinates) for cell in written]
    scale = map_[0].coeff_monomial(first.LM()) / first.LC()
    if not scale or any(cell.as_expr() != sp.expand(scale*basis) for cell, basis in zip(map_, cross, strict=True)):
        raise NotReadError("not one scaled vector product")

    # Supply a rational witness for the observed product and replay the
    # original formulas under that assignment.
    normal = observed / scale
    if normal == sp.zeros(3, 1):
        a = b = sp.zeros(3, 1)
    else:
        a = next(trial for axis in sp.eye(3).columnspace() if (trial := axis.cross(normal)) != sp.zeros(3, 1))
        b = normal.cross(a) / a.dot(a)
    witness = dict(zip(names, (a, b), strict=True))
    checked_left, checked_right = (_expression(term, witness) for term in (left, right))
    if checked_left != checked_right:
        raise NotReadError("the source equation failed replay")
    expression = _expression(target, arrays)
    if isinstance(expression, sp.MatrixBase):
        if expression.shape != (3, 1):
            raise NotReadError("unsupported output shape")
        result = expression.applyfunc(lambda term: _constant_in(term, coordinates, cross, normal))
    else:
        result = _constant_in(expression, coordinates, cross, normal)
    if _expression(target, witness) != result:
        raise NotReadError("the projected value failed replay")
    return result, tuple(sp.Eq(a, b, evaluate=False) for a, b in zip(checked_left, checked_right, strict=True))


def bind_vector_product(sentences: Sequence[Sequence[Word]]) -> Sequence[Sequence[Word]]:
    """Read both sides of a single premise before projecting a query."""
    import sympy as sp

    words = [word for row in sentences for word in row if word.tex]
    if len(words) != 2:
        return sentences
    condition, question = words
    source, asked = (word.tex.strip().rstrip(" .,;?") for word in words)
    if source.count("=") != 1 or r"\times" not in source or r"\begin" not in source:
        return sentences
    left, right = source.split("=")
    if r"\begin" in left and r"\begin" not in right:
        left, right = right, left
    if any(len(_split(s)) > 100 for s in (left, right, asked)):
        return sentences
    names = tuple(sorted({"".join(token.split()) for token in _split(left)
                          if re.fullmatch(r"\\(?:mathbf|bold|boldsymbol)\s*\{\s*[A-Za-z]\s*\}", token)}))
    if len(names) != 2:
        return sentences
    try:
        value, witnessed = _projection(left, right, asked, names)
    except (NotReadError, ValueError, TypeError, ArithmeticError, sp.PolynomialError, sp.CoercionFailed, sp.ShapeError):
        return sentences
    known = {condition: witnessed, question: value}
    return [[replace(word, stands=known[word]) if word in known else word for word in row] for row in sentences]
