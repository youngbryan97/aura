"""Translate stated sums, differences and multiples into checked rational relations."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from functools import cache
from itertools import product

from core.language.quantity_relations import RELATIONS
from core.learning.prose_observations import valid_label
from core.utils.english_cardinals import read_spoken_integer

_ENDS = re.compile(r"\.(?!\d)|[\n;]|(?<=\?)\s+")
_EQUAL = re.compile(r"(?P<left>.+?)\s+(?:is|equal(?:s)?|was|comes? to)\s+(?P<right>.+)", re.I)
_QUESTION = re.compile(r"(?:what is|how much is|find)\s+(?P<target>.+?)\?", re.I)
_QUANTITY = re.compile(r"[+-]?(?:[0-9]{1,10}(?:\.[0-9]{1,6})?|[0-9]{1,10}/[1-9][0-9]{0,6})")
_FRACTIONS = {"half": 2, "halves": 2, "third": 3, "quarter": 4, "fourth": 4, "fifth": 5, "sixth": 6,
              "seventh": 7, "eighth": 8, "ninth": 9, "tenth": 10}
_RESERVED = frozenset(
    "sum total difference product ratio times minus plus twice more less than exactly about equal equals is was are were together approximately roughly".split()
)
_RESERVED |= _FRACTIONS.keys() | {word + "s" for word in _FRACTIONS if word != "halves"}
_INFIX = re.compile(r",\s*(?:and\s+)?|\s+(?:plus|and|minus|times|more than|less than|of)\s+")
_BOUND_PREFIXES = tuple(f"{phrase} " for phrase in RELATIONS)

type _Affine = tuple[tuple[tuple[str, Fraction], ...], Fraction]


@dataclass(frozen=True, slots=True)
class QuantityAnswer:
    answers: tuple[tuple[tuple[int, int], str], ...]
    how: str
    resolved: bool = True


def _number(text: str) -> Fraction | None:
    if _QUANTITY.fullmatch(text):
        return Fraction(text)
    spoken = read_spoken_integer(text)
    if spoken is not None:
        return Fraction(spoken)
    numerator, space, denominator = text.rpartition(" ")
    if space and (divisor := _FRACTIONS.get(denominator) or _FRACTIONS.get(denominator.removesuffix("s"))):
        count = 1 if numerator in {"a", "an"} else read_spoken_integer(numerator)
        if count is not None and ((count == 1) == (denominator in _FRACTIONS and denominator != "halves")):
            return Fraction(count, divisor)
    return None


def _combine(left: _Affine, right: _Affine, coefficient: Fraction = Fraction(1)) -> _Affine:
    coeffs = Counter(dict(left[0]))
    for label, value in right[0]:
        coeffs[label] += coefficient * value
    return tuple(sorted((label, value) for label, value in coeffs.items() if value)), left[1] + coefficient * right[1]


def _at_surface(phrase: str) -> set[int]:
    places, depth = set(), 0
    for index, char in enumerate(phrase):
        if not depth:
            places.add(index)
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth < 0:
                break
    if depth:
        raise ValueError("The grouping is incomplete.")
    return places


def _infix_reading(operator: str, left: _Affine, right: _Affine) -> _Affine | None:
    if operator in {"times", "of"}:
        if not left[0]:
            return _combine(((), Fraction(0)), right, left[1])
        if operator == "times" and not right[0]:
            return _combine(((), Fraction(0)), left, right[1])
        return None
    if operator in {"more than", "less than"}:
        if left[0] or left[1] < 0:
            return None
        return _combine(right, left, Fraction(-1 if operator == "less than" else 1))
    return _combine(left, right, Fraction(-1 if operator == "minus" else 1))


def _expression(text: str) -> tuple[Counter[str], Fraction]:
    """Compile a complete expression and require agreement on its affine meaning."""
    normalized = " ".join(text.casefold().split())
    if not 0 < len(normalized) <= 384 or len(normalized.split()) > 32:
        raise ValueError("The expression is outside the reading limit.")
    budget = 2048

    @cache
    def read(phrase: str) -> frozenset[_Affine]:
        nonlocal budget
        budget -= 1
        if budget < 0:
            raise ValueError("The expression exhausted the reading limit.")
        phrase = phrase.strip()
        if (constant := _number(phrase)) is not None:
            return frozenset({((), constant)})
        bare = phrase.removeprefix("the ")
        if not bare or bare.startswith(_BOUND_PREFIXES):
            return frozenset()
        surface = _at_surface(bare)
        readings = set()
        if bare.startswith("(") and bare.endswith(")") and surface == {0}:
            readings.update(read(bare[1:-1]))
        if valid_label(bare) and not _RESERVED.intersection(bare.split()) and " of " not in bare:
            readings.add((((bare, Fraction(1)),), Fraction(0)))
        for prefix in ("sum of ", "total of "):
            if bare.startswith(prefix):
                readings.update(read(bare[len(prefix):]))
        if bare.endswith(" together"):
            readings.update(read(bare.removesuffix(" together")))
        for prefix, scale in (("twice ", Fraction(2)), ("half of ", Fraction(1, 2))):
            if bare.startswith(prefix):
                readings.update(_combine(((), Fraction(0)), operand, scale) for operand in read(bare[len(prefix):]))
        for match in _INFIX.finditer(bare):
            if match.start() not in surface:
                continue
            for left, right in product(read(bare[:match.start()]), read(bare[match.end():])):
                budget -= 1
                if budget < 0:
                    raise ValueError("The expression exhausted the reading limit.")
                if (result := _infix_reading(match[0].strip(), left, right)) is not None:
                    readings.add(result)
        return frozenset(readings)

    readings = read(normalized)
    if len(readings) != 1:
        raise ValueError("The expression does not have one exact reading.")
    (coefficients, constant), = readings
    return Counter(dict(coefficients)), constant


def _dot(left: Sequence[Fraction], right: Sequence[Fraction]) -> Fraction:
    return sum((a * b for a, b in zip(left, right, strict=True)), Fraction(0))


def deduce_linear_value(matrix: list[list[Fraction]], given: list[Fraction],
                        target: list[Fraction], constant: Fraction) -> tuple[str, str, bool]:
    """Check a rational projection by a row witness and an independently replayed point."""
    from core.reasoning.artifact_synthesis import _solve_linear_system

    columns = [list(column) for column in zip(*matrix, strict=True)]
    model = _solve_linear_system(matrix, given, len(target))
    if model is None:
        witness = _solve_linear_system([*columns, given], [Fraction(0)] * len(target) + [Fraction(1)], len(given))
        if witness is not None and all(_dot(column, witness) == 0 for column in columns) and _dot(given, witness) == 1:
            return (
                "The stated quantities are inconsistent.",
                "Combining the equations cancels every quantity and leaves 0 equal to 1.",
                False,
            )
        raise ValueError("The contradiction did not replay.")
    if any(_dot(row, model) != value for row, value in zip(matrix, given, strict=True)):
        raise ValueError("The assignment did not replay.")
    weights = _solve_linear_system(columns, target, len(given))
    if weights is None:
        direction = _solve_linear_system([*matrix, target], [Fraction(0)] * len(given) + [Fraction(1)], len(target))
        if direction is None or any(_dot(row, direction) != 0 for row in matrix) or _dot(target, direction) != 1:
            raise ValueError("The ambiguity did not replay.")
        first = _dot(target, model) + constant
        return (
            "The stated quantities do not determine one value.",
            f"The equations allow both {first} and {first + 1} for the requested quantity.",
            False,
        )
    answer = _dot(target, model) + constant
    if [_dot(column, weights) for column in columns] != target or _dot(given, weights) + constant != answer:
        raise ValueError("The deduction did not replay.")
    return str(answer), "A linear combination of the stated equations gives the requested quantity exactly.", True


def asked_about_quantities(text: str) -> QuantityAnswer | None:
    """Settle an equality problem only when every statement and the question are accounted for."""
    if not 0 < len(text) <= 4096 or text.count("?") != 1:
        return None
    clauses = [piece.strip() for piece in _ENDS.split(text) if piece.strip()]
    if not 2 <= len(clauses) <= 17:
        return None
    questions = [piece for piece in clauses if piece.endswith("?")]
    if len(questions) != 1:
        return None
    question, = questions
    clauses.remove(question)
    ask = _QUESTION.fullmatch(question)
    if not ask:
        return None
    rows, given = [], []
    try:
        target, constant = _expression(ask["target"])
        if not target:
            return None
        for clause in clauses:
            equality = _EQUAL.fullmatch(clause)
            if not equality:
                return None
            coefficients, offset = _expression(equality["left"])
            right, result = _expression(equality["right"])
            if not coefficients and not right:
                return None
            coefficients.subtract(right)
            rows.append(coefficients)
            given.append(result - offset)
        labels = set().union(*(row.keys() for row in rows))
        if not target.keys() <= labels or not 2 <= len(labels) <= 16:
            return None
        ordered = sorted(labels)
        matrix = [[Fraction(row[name]) for name in ordered] for row in rows]
        answer, how, resolved = deduce_linear_value(matrix, given, [Fraction(target[name]) for name in ordered], constant)
    except ValueError:
        return None
    start = text.rindex(question)
    return QuantityAnswer((((start, start + len(question)), answer),), how, resolved)
