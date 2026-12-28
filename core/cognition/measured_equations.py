"""Read physical quantities as typed leaves of the existing mathematical grammar.

Each measured occurrence owns its own coordinate, even if two magnitudes
are equal. All equations operate in coherent SI. The requested output unit
is used only after a value and dimension have been established.
"""
from __future__ import annotations

import re
from dataclasses import replace
from typing import TYPE_CHECKING

import sympy as sp

from core.cognition.numerical_units import checked_quantity
from core.cognition.sentences_about_amounts import _NotReadError
from core.cognition.what_a_phrase_comes_to import InNumbers, asked_in_numbers
from core.cognition.words_of_numbers import _MATH, LeftError, Word, words_of
from core.engineering.units import Dimension, DimensionError, rational_unit_scale
from core.language.complete_readings import changes_in, complete_reading

if TYPE_CHECKING:
    from core.cognition.amounts_in_a_story import Told

# A literal is consumed as a whole. No substitution into the middle of
# an arithmetic expression or across a sign, grouping or exponent.
_LITERAL = re.compile(r"(?P<binding>[A-Za-z]\s*=\s*)?(?P<number>[+-]?\d{1,14}(?:\.\d{1,10})?)")
_UNIT = re.compile(r"[A-Za-zµμ]+(?:\^-?\d{1,2})?(?:[*/·][A-Za-zµμ]+(?:\^-?\d{1,2})?)*")


def _unit(words: list[Word], at: int) -> tuple[str, int]:
    word = words[at]
    label = word.tex or word.text
    end = at + 1
    if end + 1 < len(words) and words[end].lemma == "per":
        numerator = word.lemma if word.tag == "NNS" else label
        denominator = words[end + 1]
        label = numerator + "/" + (denominator.lemma if denominator.tag == "NNS" else denominator.tex or denominator.text)
        end += 2
    while end + 1 < len(words) and words[end].text in ("/", "*", "·", "^"):
        label += words[end].text + (words[end + 1].tex or words[end + 1].text)
        end += 2
    if not _UNIT.fullmatch(label):
        raise _NotReadError("unread unit")
    try:
        rational_unit_scale(label)
    except DimensionError:
        if end != at + 1 or word.tag != "NNS" or not word.low.isalpha():
            raise
        label = word.lemma
        rational_unit_scale(label)
    return label, end


def _quantities(sentences: list[list[Word]], source: str) -> tuple[dict[sp.Symbol, tuple[sp.Rational, Dimension]], str]:
    """Bind each adjacent literal and unit before parsing equations in the ordinary grammar."""
    measured: dict[sp.Symbol, tuple[sp.Rational, Dimension]] = {}
    question = sentences[-1]
    end = len(question) - int(question[-1].text in ("?", "."))
    # Only a prepositional complement of the final question can request a scale.
    at = next((i for i in range(end - 1, 0, -1) if question[i].low == "in" and not question[i].tex), None)
    if at is None or at + 1 >= end or question[at].tag != "IN":
        raise _NotReadError("no unit projection")
    target, stop = _unit(question, at + 1)
    if stop != end:
        raise _NotReadError("unread words after the requested unit")
    del question[at:end]
    for row in sentences:
        i = 0
        # A single-letter abbreviation may own the sentence stop. Keep the
        # boundary, including when a new request follows the measured value.
        for j in reversed(range(1, len(row))):
            mark = row[j]
            if (not mark.tex and mark.text.endswith(".") and _UNIT.fullmatch(mark.text[:-1])
                    and _LITERAL.fullmatch(row[j - 1].tex or row[j - 1].text)):
                row[j:j + 1] = [replace(mark, text=mark.text[:-1]), Word(".", ".", ".")]
        while i + 1 < len(row):
            token = row[i]
            literal = _LITERAL.fullmatch((token.tex or token.text).strip())
            if not literal:
                i += 1
                continue
            try:
                unit, end = _unit(row, i + 1)
            except (DimensionError, _NotReadError):
                i += 1
                continue
            if len(measured) >= 10 or "_" in source:
                raise _NotReadError("too many quantities or a reserved coordinate")
            name = f"u_{len(measured)}"
            scale, dimension = rational_unit_scale(unit)
            measured[sp.Symbol(name)] = sp.Rational(literal["number"]) * scale, dimension
            row[i:end] = [replace(token, tex=(literal["binding"] or "") + name, tag="MATH")]
            i += 1
    return measured, target


def _clauses(sentences: list[list[Word]]) -> list[list[Word]]:
    # Restore sentence boundaries split off from unit abbreviations.
    clauses: list[list[Word]] = []
    for row in sentences:
        start = 0
        for i, token in enumerate(row):
            if token.text == "." and i + 1 < len(row):
                clauses.append(row[start:i + 1])
                start = i + 1
        clauses.append(row[start:])
    return clauses


def has_measurement_projection(sentences: list[list[Word]], source: str) -> bool:
    """A target unit and measured operands require dimensional verification."""
    try:
        measured, _ = _quantities([row.copy() for row in sentences], source)
        return bool(measured)
    except (_NotReadError, DimensionError):
        return False


def _answer(text: str) -> tuple[sp.Rational, str, str] | None:
    original = words_of(text)
    if not original or not original[-1]:
        return None
    # The original measurements and requested unit must already be legible.
    # A spelling proposal cannot introduce a scale or change a dimension.
    measured, target = _quantities(original, text)
    if not measured:
        return None

    def parse(candidate: str) -> tuple[InNumbers, tuple[str, ...]] | None:
        sentences = original
        if candidate != text:
            sentences = words_of(candidate)
            if not sentences or not sentences[-1] or _quantities(sentences, candidate) != (measured, target):
                return None
        reading = asked_in_numbers(_clauses(sentences), candidate, check_dimensions=True)
        if reading is None:
            return None
        return reading, tuple(word.tex for sentence in sentences for word in sentence if word.tex)

    result = complete_reading(text, parse, protected=tuple(match.span() for match in _MATH.finditer(text)))
    if not result:
        return None
    (reading, formulas), edits = result
    answers = {checked_quantity(way, measured, target, formulas) for way in reading.ways}
    if len(answers) != 1:
        return None
    return answers.pop(), target, changes_in(text, edits)


def asked_in_units(text: str) -> Told | None:
    """Keep the full premise and question together through ordinary delivery."""
    from core.cognition.amounts_in_a_story import Told

    if len(text) > 1200 or not any(c.isdigit() for c in text):
        return None
    from core.cognition.quantities_by_scale import projection

    if direct := projection(text):
        return Told((((0, len(text)), f"{direct.value} {direct.unit}."),),
                    "I checked that both quantities have the same dimension and the same value in SI units.")
    if "in" not in text.lower().split():
        return None
    try:
        result = _answer(text)
    except (_NotReadError, LeftError, ValueError, KeyError, ArithmeticError, TypeError, RecursionError):
        return None
    if result is None:
        return None
    number, unit, changes = result
    method = "I converted the measurements to SI, checked the dimensions and substituted the result into every equation."
    return Told((((0, len(text)), f"{number} {unit}."),), f"{changes}. {method}" if changes else method)
