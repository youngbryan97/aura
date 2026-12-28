"""Source-bound scalar notation shared by mathematical prose and argument readers.

A formula may enter an ordinary clause as one exact quantity. Its original
span stays attached so neither a token inside it nor a coordinate in the
projected text can be mistaken for independent evidence.
"""
from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from fractions import Fraction
from typing import TYPE_CHECKING

from core.cognition.words_of_numbers import _MATH, tex_of
from core.reasoning.mathematics_in_tex import NotReadError, read_with_occurrences

if TYPE_CHECKING:
    import sympy as sp

Span = tuple[int, int]


@dataclass(frozen=True, slots=True)
class FormalQuantity:
    source: Span
    value: Fraction | None
    expression: sp.Expr | None = None
    punctuation: str = ""
    relation: sp.Equality | None = None


def _operand(literal: str) -> tuple[Fraction | None, sp.Expr | sp.Equality | None]:
    """Use the same arithmetic grammar for a literal and a relation operand.

    Read occurrences before reduction too. A cancelled variable cannot turn
    into a literal for a tool and a denominator cannot lose its obligation.
    """
    import sympy as sp
    from sympy.solvers.solveset import NonlinearError

    try:
        if len(literal) > 192 or (parsed := tex_of(literal, frozenset())) is None:
            return None, None
        if (len(parsed.statements) != 1 or parsed.listed or parsed.in_degrees or parsed.units
                or parsed.denominators or parsed.function_calls):
            return None, None
        term, = parsed.statements
        if not isinstance(term, sp.Equality) and not (isinstance(term, sp.Expr) and term.is_commutative):
            return None, None
        distinct, symbols = read_with_occurrences(literal.rstrip(" .,;?"))
        if (set(symbols.values()) != term.free_symbols or len(distinct.statements) != 1
                or distinct.denominators or distinct.function_calls or distinct.units):
            return None, None
        if isinstance(term, sp.Rational):
            if max(int(term.p).bit_length(), int(term.q).bit_length()) <= 128:
                return Fraction(int(term.p), int(term.q)), None
        elif term.free_symbols:
            # Check the unreduced relation as well. Nonlinear terms that
            # happen to cancel cannot establish an affine interpretation.
            raw, _ = sp.linear_eq_to_matrix(distinct.statements, tuple(symbols))
            names = sorted(term.free_symbols, key=sp.default_sort_key)
            matrix, rhs = sp.linear_eq_to_matrix([term], names)
            if (all(raw) and all(matrix)
                    and all(isinstance(v, sp.Rational) and max(int(v.p).bit_length(), int(v.q).bit_length()) <= 128
                            for v in (*matrix, *rhs))):
                return None, term
    except (NotReadError, NonlinearError, ArithmeticError, ValueError, TypeError, RecursionError, IndexError):
        return None, None
    return None, None


def quantities(text: str) -> Iterator[FormalQuantity]:
    """Keep every marked formula, even if it supplies no exact scalar."""
    for match in _MATH.finditer(text):
        literal = next(group for group in match.groups() if group is not None).strip()
        if match[0].startswith("$") and literal[:1].isdigit() and text[match.end():match.end() + 1].isdigit() and match[0][-2].isspace():
            # A dollar sign opening the next price is not a closing delimiter.
            continue
        end_mark = literal[-1:] if literal[-1:] in (".", ",", ";", "?") else ""
        value, expression = _operand(literal)
        if getattr(expression, "is_Equality", False):
            yield FormalQuantity(match.span(), None, None, end_mark, expression)
        else:
            yield FormalQuantity(match.span(), value, expression, end_mark)


@dataclass(frozen=True, slots=True)
class QuantityProjection:
    text: str
    replacements: tuple[tuple[Span, Span], ...]
    expressions: tuple[tuple[int, sp.Expr], ...] = ()
    relations: tuple[tuple[int, sp.Equality], ...] = ()

    def source_span(self, start: int, end: int) -> Span | None:
        """A span owns either the whole formal operand or none of it."""
        if not 0 <= start <= end <= len(self.text):
            return None
        first, last = self._source_position(start), self._source_position(end)
        return (first, last) if first is not None and last is not None and first <= last else None

    def _source_position(self, at: int) -> int | None:
        shift = 0
        for (start, stop), (low, high) in self.replacements:
            if at < low:
                return at + shift
            if at == low:
                return start
            if at < high:
                return None
            shift = stop - high
        return at + shift


def in_numeric_prose(text: str) -> QuantityProjection | None:
    """Project scalars and names into a clause grammar without losing source identity."""
    output = []
    replacements = []
    expressions = []
    relations = []
    offset = previous = 0
    for item in quantities(text):
        start, stop = item.source
        if (start > 0 and text[start - 1].isalnum()) or text[stop:stop + 1].isalnum():
            return None
        if (item.value is None and item.expression is None and item.relation is None) or (item.value is not None and item.value < 0):
            return None
        prefix = text[previous:start]
        low = offset + len(prefix)
        if item.relation is not None:
            numeral = f"relationtoken{len(relations)}"
            relations.append((low, item.relation))
        elif item.expression is not None:
            numeral = f"quantitytoken{len(expressions)}"
            expressions.append((low, item.expression))
        else:
            numeral = str(item.value)
        rendered = numeral + item.punctuation
        offset = low + len(rendered)
        output.extend((prefix, rendered))
        replacements.append((item.source, (low, offset)))
        previous = stop
    output.append(text[previous:])
    return QuantityProjection("".join(output), tuple(replacements), tuple(expressions), tuple(relations))
