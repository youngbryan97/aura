"""Translate stated sums, differences and multiples into checked rational relations."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

from core.learning.prose_observations import valid_label
from core.utils.english_cardinals import read_spoken_integer

_ENDS = re.compile(r"\.(?!\d)|[\n;]|(?<=\?)\s+")
_EQUAL = re.compile(r"(?P<left>.+?)\s+(?:is|equal(?:s)?|was|comes? to)\s+(?P<right>.+)", re.I)
_QUESTION = re.compile(r"(?:what is|how much is|find)\s+(?P<target>.+?)\?", re.I)
_COMPARE = re.compile(r"(?P<amount>.+?)\s+(?P<direction>more|less)\s+than\s+(?P<name>.+)", re.I)
_MULTIPLE = re.compile(r"(?P<scale>.+?)\s+times\s+(?P<name>.+)", re.I)
_QUANTITY = re.compile(r"[+-]?(?:[0-9]{1,10}(?:\.[0-9]{1,6})?|[0-9]{1,10}/[1-9][0-9]{0,6})")
_FRACTIONS = {"half": 2, "halves": 2, "third": 3, "quarter": 4, "fourth": 4, "fifth": 5, "sixth": 6,
              "seventh": 7, "eighth": 8, "ninth": 9, "tenth": 10}
_RESERVED = frozenset("sum total difference product ratio times minus plus twice more less than exactly about equal equals is was are were".split())
_RESERVED |= _FRACTIONS.keys() | {word + "s" for word in _FRACTIONS if word != "halves"}
_SUM = re.compile(r"(?:(?:sum|total) of )?(?P<terms>.+?)(?: together)?")
_SEPARATED = re.compile(r",\s*(?:and\s+)?|\s+(?:plus|and)\s+")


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


def _role(text: str) -> str:
    label = text.strip().removeprefix("the ")
    if not valid_label(label) or _RESERVED.intersection(label.split()) or _number(label) is not None:
        raise ValueError("The relation needs an unambiguous quantity name.")
    return label


def _expression(text: str) -> tuple[Counter[str], Fraction]:
    phrase = " ".join(text.casefold().split())
    if (constant := _number(phrase)) is not None:
        return Counter(), constant
    bare = phrase.removeprefix("the ")
    for prefix, coefficient in (("twice ", Fraction(2)), ("half of ", Fraction(1, 2))):
        if bare.startswith(prefix):
            return Counter({_role(bare[len(prefix):]): coefficient}), Fraction(0)
    if multiple := _MULTIPLE.fullmatch(bare):
        scale = _number(multiple["scale"])
        if scale is None:
            raise ValueError("The multiple needs an exact scalar.")
        return Counter({_role(multiple["name"]): scale}), Fraction(0)
    part, separator, whole = bare.partition(" of ")
    if separator and (scale := _number(part)) is not None:
        return Counter({_role(whole): scale}), Fraction(0)
    if comparison := _COMPARE.fullmatch(bare):
        amount = _number(comparison["amount"])
        if amount is None or amount < 0:
            raise ValueError("The comparison needs an exact nonnegative difference.")
        return Counter({_role(comparison["name"]): 1}), amount if comparison["direction"] == "more" else -amount
    if " minus " in bare:
        first, second = bare.split(" minus ")
        difference = Counter({_role(first): 1})
        difference[_role(second)] -= 1
        return difference, Fraction(0)
    terms = _SUM.fullmatch(bare)
    if terms is None:
        raise ValueError("The quantity expression is incomplete.")
    return Counter(_role(term) for term in _SEPARATED.split(terms["terms"])), Fraction(0)


def _dot(left: Sequence[Fraction], right: Sequence[Fraction]) -> Fraction:
    return sum((a * b for a, b in zip(left, right, strict=True)), Fraction(0))


def _deduce(matrix: list[list[Fraction]], given: list[Fraction],
            target: list[Fraction], constant: Fraction) -> tuple[str, str, bool]:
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
        answer, how, resolved = _deduce(matrix, given, [Fraction(target[name]) for name in ordered], constant)
    except ValueError:
        return None
    start = text.rindex(question)
    return QuantityAnswer((((start, start + len(question)), answer),), how, resolved)
