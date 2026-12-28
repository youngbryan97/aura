"""Infer a named column's shape from complete equations and replay the maps."""
from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

from core.cognition.words_of_numbers import Word
from core.reasoning.mathematics_in_tex import read_tex
from core.reasoning.matrix_conditions import matrix_condition
from core.reasoning.tex_and_its_words import ArraySumError, NotReadError, _split

_NAME = re.compile(r"(?:\\(?:mathbf|bold|boldsymbol)\{[a-zA-Z]\}|[a-zA-Z])")
_GRID = re.compile(r"\\(?:begin|end)\{[pb]?matrix\}")
_IDENTITY = r"\mathbf{I}"


def _column(source: str, arrays: Mapping[str, Any]) -> Any:
    import sympy as sp

    read = read_tex(source, arrays=arrays)
    if (len(read.statements) != 1 or read.units or read.denominators or read.listed
            or read.function_calls or read.in_degrees or read.base
            or not isinstance(value := read.statements[0], sp.MatrixBase)
            or value.cols != 1 or not 1 <= value.rows <= 4):
        raise NotReadError("the expression must yield a column")
    return value


@dataclass(frozen=True)
class ColumnEquation:
    """The original sides survive elimination of the coordinate equations."""

    name: str
    coordinates: tuple[Any, ...]
    sides: tuple[str, str]
    order: int = 0

    def evaluate(self, values: tuple[Any, ...]) -> tuple[Any, Any]:
        import sympy as sp

        arrays = {self.name: sp.ImmutableMatrix(values)}
        if self.order:
            arrays[_IDENTITY] = sp.eye(self.order)
        left, right = self.sides
        return _column(left, arrays), _column(right, arrays)

    def __call__(self, point: Mapping[Any, Any]) -> bool:
        import sympy as sp

        values = tuple(point[x] for x in self.coordinates)
        if not all(isinstance(v, sp.Rational) for v in values):
            return False
        left, right = self.evaluate(values)
        return left == right


def _lower(equation: ColumnEquation) -> tuple[Any, ...] | None:
    """Keep all coordinates, including those that disappear by cancellation."""
    import sympy as sp

    rows = matrix_condition("equal", *equation.evaluate(equation.coordinates))
    if not rows:
        return None
    try:
        coefficients, rhs = sp.linear_eq_to_matrix(rows, equation.coordinates)
    except ValueError:
        return None
    if (not all(isinstance(v, sp.Rational) for v in (*coefficients, *rhs))
            or coefficients.rank() != len(equation.coordinates)):
        return None
    return rows


def _bindings(name: str, sides: tuple[str, str], identity: bool) -> list[tuple[ColumnEquation, tuple[Any, ...]]]:
    """A marked identity must be forced to have a unique order by a sum."""
    import sympy as sp

    found = []
    for n in range(1, 5):
        basis = tuple(sp.Dummy() for _ in range(n))
        candidate = ColumnEquation(name, basis, sides)
        try:
            rows = _lower(candidate)
        except ArraySumError:
            if identity:
                for order in range(2, 5):
                    trial = replace(candidate, order=order)
                    try:
                        if rows := _lower(trial):
                            found.append((trial, rows))
                    except NotReadError:
                        continue
        except NotReadError:
            continue
        else:
            if rows and not identity:
                found.append((candidate, rows))
    return found


def bind_column(sentences: Sequence[Sequence[Word]]) -> tuple[Sequence[Sequence[Word]], ColumnEquation | None]:
    """Bind a requested atom used in one equation, in either sentence order."""
    import sympy as sp

    formulas = {word: word.tex.strip().rstrip(" .,;?") for sentence in sentences for word in sentence if word.tex}
    names = {word: "".join(raw.split()) for word, raw in formulas.items() if _NAME.fullmatch("".join(raw.split()))}
    if not names:
        return sentences, None
    tokens = {word: ["".join(t.split()) for t in _split(_GRID.sub(" ", raw))] for word, raw in formulas.items()}
    options = []
    for target, name in names.items():
        uses = [word for word, row in tokens.items() if word != target and name in row]
        if len(uses) != 1 or name == _IDENTITY:
            continue
        statement, = uses
        source = formulas[statement]
        if source.count("=") != 1 or not _GRID.search(source) or len(tokens[statement]) > 384:
            continue
        identity = _IDENTITY in tokens[statement]
        if identity and any(_IDENTITY in row for word, row in tokens.items() if word != statement):
            continue
        left, right = source.split("=")
        for equation, rows in _bindings(name, (left, right), identity):
            options.append((target, statement, equation, rows))
    if len(options) != 1:
        return sentences, None
    target, statement, equation, rows = options[0]
    if len(equation.coordinates) == 1:
        return sentences, None
    bound = {target: sp.ImmutableMatrix(equation.coordinates), statement: rows}
    return [[replace(w, stands=bound[w]) if w in bound else w for w in sentence]
            for sentence in sentences], equation
