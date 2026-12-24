"""Read named inputs and outputs from complete conditional observations.

The same grammar works for different phenomena and field names. It reads the
values actually stated in each sentence. Procedure induction and verification
decide what can be inferred from those values.
"""

from __future__ import annotations

import re
from fractions import Fraction

type Scalar = int | bool | Fraction
type NamedValues = dict[str, Scalar]

_CONDITION = re.compile(r"\b(?:when|if)\s+", re.IGNORECASE)
_CONJUNCTION = re.compile(r"\s+and\s+", re.IGNORECASE)
_WORD = r"[^\W\d_]+(?:-[^\W\d_]+)*"
_LABEL = re.compile(rf"{_WORD}(?: {_WORD}){{0,5}}")
_COPULA = re.compile(
    rf"(?:the\s+)?(?P<label>{_WORD}(?:\s+{_WORD}){{0,5}})"
    r"\s+(?:is|are|was|were)\s+(?P<value>[+-]?[0-9]{1,10}(?:\.[0-9]{1,10}|/[0-9]{1,10})?|true|false)",
    re.IGNORECASE,
)
_SENTENCE_PERIOD = re.compile(r"(?<![0-9])\.|\.(?![0-9])")
_LOGICAL_WORDS = frozenset(("and", "or", "either", "neither", "not", "only", "when", "if", "unless"))


def valid_label(label: object) -> bool:
    return (isinstance(label, str) and len(label) <= 96 and label == label.casefold()
            and _LABEL.fullmatch(label) is not None
            and _LOGICAL_WORDS.isdisjoint(label.split()))


def _valued_clause(clause: str, *, exact_rational: bool = False) -> tuple[str, Scalar]:
    read = _COPULA.fullmatch(clause.strip())
    if read is None:
        number = "an exact number" if exact_rational else "a whole number"
        raise ValueError(f"Each observation needs a named value stated as {number} or a Boolean.")
    label = " ".join(read["label"].casefold().split())
    if not valid_label(label):
        raise ValueError("Each observed value needs a single unambiguous name.")
    value = read["value"].casefold()
    if value in {"true", "false"}:
        return label, value == "true"
    if "." in value or "/" in value:
        if not exact_rational:
            raise ValueError("This reader requires whole numbers.")
        try:
            rational = Fraction(value)
            return label, rational.numerator if rational.denominator == 1 else rational
        except ZeroDivisionError as exc:
            raise ValueError("A rational reading needs a nonzero denominator.") from exc
    return label, int(value)


def observation_periods(text: str) -> tuple[int, ...]:
    """Sentence periods, excluding the decimal points of measured values."""
    return tuple(match.start() for match in _SENTENCE_PERIOD.finditer(text))


def read_named_values(text: str, *, exact_rational: bool = False) -> NamedValues:
    """Read an exact conjunction of named values, allowing a final period."""
    values: NamedValues = {}
    for clause in _CONJUNCTION.split(text.strip().removesuffix(".")):
        label, value = _valued_clause(clause, exact_rational=exact_rational)
        if label in values:
            raise ValueError(f"The value for {label!r} was given twice.")
        values[label] = value
    return values


def named_value_spans(text: str) -> dict[str, tuple[int, int]]:
    """Return the exact value spans of a complete named condition."""
    spans = {}
    start = 0
    for boundary in (*_CONJUNCTION.finditer(text), None):
        stop = len(text) if boundary is None else boundary.start()
        clause = text[start:stop]
        label, _ = _valued_clause(clause, exact_rational=True)
        if label in spans:
            raise ValueError(f"The value for {label!r} was given twice.")
        match = _COPULA.fullmatch(clause.strip())
        offset = start + len(clause) - len(clause.lstrip())
        left, right = match.span("value")
        spans[label] = (offset + left, offset + right)
        if boundary is not None:
            start = boundary.end()
    return spans


def split_conditional(sentence: str) -> tuple[str, str]:
    """Separate a complete condition from the statement or question it qualifies."""
    condition = tuple(_CONDITION.finditer(sentence))
    if len(condition) != 1:
        raise ValueError("Each observation needs one explicit condition and one outcome.")
    marker, = condition
    if marker.start() == 0:
        inputs, separator, output = sentence[marker.end():].partition(",")
        if not separator:
            raise ValueError("A condition before its outcome needs a comma between them.")
    else:
        inputs = sentence[marker.end():]
        output = sentence[:marker.start()].strip().removesuffix(",")
    return inputs, output


def _read_observation(sentence: str, *, exact_rational: bool = False) -> tuple[NamedValues, str, Scalar]:
    inputs, output = split_conditional(sentence)
    values = read_named_values(inputs, exact_rational=exact_rational)
    label, value = _valued_clause(output, exact_rational=exact_rational)
    if label in values:
        raise ValueError("The outcome cannot also name one of its own inputs.")
    return values, label, value


def read_observations(
    text: str, *, max_inputs: int, max_rows: int, exact_rational: bool = False, min_rows: int = 4,
) -> tuple[
    tuple[str, ...], str, list[dict[str, list[Scalar] | Scalar]],
]:
    """Align every observation by field name, or decline the whole source."""
    body = text.strip().removesuffix(".")
    sentences = _SENTENCE_PERIOD.split(body) if exact_rational else body.split(".")
    if not min_rows <= len(sentences) <= max_rows:
        raise ValueError(f"Supply {min_rows} to {max_rows} observations in separate sentences.")
    examples = [_read_observation(sentence.strip(), exact_rational=exact_rational) for sentence in sentences]
    first, outcome, _ = examples[0]
    fields = tuple(sorted(first))
    if not 1 <= len(fields) <= max_inputs:
        raise ValueError("The observations have too many input fields.")
    rows = []
    for inputs, label, value in examples:
        if label != outcome or inputs.keys() != first.keys():
            raise ValueError("The observation names do not align across sentences.")
        rows.append({"inputs": [inputs[field] for field in fields], "output": value})
    return fields, outcome, rows
