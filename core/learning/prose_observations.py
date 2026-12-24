"""Read named inputs and outputs from complete conditional observations.

The same grammar works for different phenomena and field names. It reads the
values actually stated in each sentence. Procedure induction and verification
decide what can be inferred from those values.
"""

from __future__ import annotations

import re
from fractions import Fraction

from core.language.measured_speech import AccountedSpeech, measured_speech
from core.language.quantity_relations import require_point_observations
from core.learning.measurement_words import measurement_text
from core.learning.semantic_program_ir import MAX_SEMANTIC_SEQUENCE_ITEMS

type Scalar = int | bool | Fraction
type ObservationValue = Scalar | tuple[int, ...]
type NamedValues = dict[str, ObservationValue]

_CONDITION = re.compile(r"\b(?:when|if)\s+", re.IGNORECASE)
_CONJUNCTION = re.compile(r"(?:\s+and\s+|\s*[,;]\s*(?:and\s+)?)", re.IGNORECASE)
_ARROW = re.compile(r"(?:->|=>|→)")
_LINE_CONTINUATION = re.compile(r"\s*(?:(?:and|or)\b|[,;])", re.IGNORECASE)
_WORD = r"[^\W\d_]+(?:-[^\W\d_]+)*"
_LABEL = re.compile(rf"{_WORD}(?: {_WORD}){{0,5}}")
_INTEGER = r"[+-]?[0-9]{1,10}"
_SEQUENCE = re.compile(rf"\[\s*(?:{_INTEGER}\s*(?:,\s*{_INTEGER}\s*){{0,{MAX_SEMANTIC_SEQUENCE_ITEMS - 1}}})?\]")
_COPULA = re.compile(
    rf"(?:the\s+)?(?P<label>{_WORD}(?:\s+{_WORD}){{0,5}})"
    r"(?:\s+(?:is|are|was|were)\s+|\s*[:=]\s*)"
    rf"(?P<value>{_SEQUENCE.pattern}|{_INTEGER}(?:\.[0-9]{{1,10}}|/[0-9]{{1,10}})?|true|false)",
    re.IGNORECASE,
)
_SENTENCE_PERIOD = re.compile(r"(?<![0-9])\.|\.(?![0-9])")
_LOGICAL_WORDS = frozenset(("and", "or", "either", "neither", "not", "only", "when", "if", "unless"))


def valid_label(label: object) -> bool:
    return (isinstance(label, str) and len(label) <= 96 and label == label.casefold()
            and _LABEL.fullmatch(label) is not None
            and _LOGICAL_WORDS.isdisjoint(label.split()))


def _valued_clause(
    clause: str, *, exact_rational: bool = False, allow_sequences: bool = False,
) -> tuple[str, ObservationValue]:
    read = _COPULA.fullmatch(clause.strip())
    if read is None:
        number = "an exact number" if exact_rational else "a whole number"
        kinds = f"{number}, a Boolean or a bracketed integer sequence" if allow_sequences else f"{number} or a Boolean"
        raise ValueError(f"Each observation needs a named value stated as {kinds}.")
    label = " ".join(read["label"].casefold().split())
    if not valid_label(label):
        raise ValueError("Each observed value needs a single unambiguous name.")
    value = read["value"].casefold()
    if value.startswith("["):
        if not allow_sequences:
            raise ValueError("This observation needs a scalar value.")
        items = value[1:-1].strip()
        return label, tuple(map(int, items.split(","))) if items else ()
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


_REPORTED_VALUE = re.compile(
    rf"(?:(?:I\s+(?:got|measured)|it\s+(?:was|is))\s+)?(?P<reading>{_SEQUENCE.pattern}|{_INTEGER})[.!]?",
    re.IGNORECASE,
)


def reported_value(text: str) -> int | tuple[int, ...] | None:
    """A fragment may fill one measured outcome, never choose the question or input."""
    if len(text) > 1024:
        return None
    try:
        match = _REPORTED_VALUE.fullmatch(measurement_text(text.strip()).text)
    except ValueError:
        return None
    if match is None:
        return None
    _, value = _valued_clause("reading=" + match["reading"], allow_sequences=True)
    return value if type(value) in (int, tuple) else None


def sequence_speech(text: str) -> AccountedSpeech | None:
    """Account for explicit spoken replacements in a bounded list source."""
    if 0 < len(text) <= 4096 and ("[" in text or "]" in text):
        return measured_speech(text, punctuated_opening=True, lists=True)
    return None


def _hide_sequence_punctuation(text: str, allow_sequences: bool) -> str:
    if allow_sequences:
        return _SEQUENCE.sub(lambda match: "0" * len(match[0]), text)
    return text


def observation_periods(text: str, *, allow_sequences: bool = False) -> tuple[int, ...]:
    """Find explicit periods, or line breaks after a complete named observation."""
    periods = tuple(match.start() for match in _SENTENCE_PERIOD.finditer(text))
    boundaries = set(periods)
    last = 0
    period_index = 0
    for newline in re.finditer(r"\r?\n", text):
        while period_index < len(periods) and periods[period_index] < newline.start():
            last = max(last, periods[period_index] + 1)
            period_index += 1
        # A line break in the middle of a condition supplies no boundary.
        # Test the entire fragment before deciding that it is a row.
        if (_LINE_CONTINUATION.match(text, newline.end())
                or not text[last:newline.start()].strip()):
            continue
        try:
            _read_observation(text[last:newline.start()].strip(), exact_rational=True, allow_sequences=allow_sequences)
        except ValueError:
            continue
        boundaries.add(newline.end() - 1)
        last = newline.end()
    return tuple(sorted(boundaries))


def read_named_values(text: str, *, exact_rational: bool = False, allow_sequences: bool = False) -> NamedValues:
    """Read an exact conjunction of named values, allowing a final period."""
    values: NamedValues = {}
    source = measurement_text(text.strip().removesuffix("."), named=True).text
    layout = _hide_sequence_punctuation(source, allow_sequences)
    start = 0
    for boundary in (*_CONJUNCTION.finditer(layout), None):
        stop = boundary.start() if boundary else len(source)
        label, value = _valued_clause(source[start:stop], exact_rational=exact_rational, allow_sequences=allow_sequences)
        if boundary:
            start = boundary.end()
        if label in values:
            raise ValueError(f"The value for {label!r} was given twice.")
        values[label] = value
    return values


def named_value_spans(text: str, *, allow_sequences: bool = False) -> dict[str, tuple[int, int]]:
    """Return the exact value spans of a complete named condition."""
    view = measurement_text(text, named=True)
    text = view.text
    spans = {}
    start = 0
    layout = _hide_sequence_punctuation(text, allow_sequences)
    for boundary in (*_CONJUNCTION.finditer(layout), None):
        stop = len(text) if boundary is None else boundary.start()
        clause = text[start:stop]
        label, _ = _valued_clause(clause, exact_rational=True, allow_sequences=allow_sequences)
        if label in spans:
            raise ValueError(f"The value for {label!r} was given twice.")
        match = _COPULA.fullmatch(clause.strip())
        offset = start + len(clause) - len(clause.lstrip())
        left, right = match.span("value")
        spans[label] = view.span((offset + left, offset + right))
        if boundary is not None:
            start = boundary.end()
    return spans


_OUTCOME = re.compile(r"what\s+(?:is|are|was|were|will be|would be)\s+(?:the\s+)?(?P<label>.+)", re.I)
_QUANTITY = re.compile(r"(?:the\s+)?(?P<label>.+?)\s+(?:is|are|was|were)\s+how\s+(?:many|much)", re.I)
_PREDICTION = re.compile(r"what\s+(?:will|would)\s+(?:the\s+)?(?P<label>.+?)\s+be", re.I)


def named_question(question: str, *, forecast: bool = False) -> tuple[str, str]:
    """Separate a named result from the whole condition that supplies its inputs."""
    condition, requested = _question_parts(question, forecast=forecast)
    label = " ".join(requested.casefold().split())
    if not valid_label(label):
        raise ValueError("The question must name a single outcome.")
    return condition, label


def named_joint_question(question: str) -> tuple[str, tuple[str, ...]]:
    """Read the whole list of requested outcomes under a shared condition."""
    condition, requested = _question_parts(question, forecast=True)
    if ";" in requested:
        raise ValueError("The question must ask for a list of named outcomes.")
    labels = tuple(
        " ".join(item.casefold().split()).removeprefix("the ") for item in _CONJUNCTION.split(requested)
    )
    if len(labels) < 2 or not all(map(valid_label, labels)) or len(set(labels)) != len(labels):
        raise ValueError("The question must ask for distinct named outcomes.")
    return condition, labels


def _question_parts(question: str, *, forecast: bool) -> tuple[str, str]:
    condition, outcome = split_conditional(
        question.strip().removesuffix("?"), allow_sequences=True, allow_objects=forecast,
    )
    requested = outcome.strip()
    form = _OUTCOME.fullmatch(requested) or _QUANTITY.fullmatch(requested) or _PREDICTION.fullmatch(requested)
    if forecast and (_ARROW.search(question) or re.search(r"\b(?:was|were)\b", requested, re.I)):
        raise ValueError("An earlier observation cannot be supplied by prediction.")
    if form is not None:
        return condition, form["label"]
    if _ARROW.search(question):
        return condition, requested.rstrip("=:").strip().casefold().removeprefix("the ")
    raise ValueError("The question must name the outcome it asks for.")


def split_conditional(
    sentence: str, *, allow_sequences: bool = False, allow_objects: bool = False,
) -> tuple[str, str]:
    """Separate a complete condition from the statement or question it qualifies."""
    layout = sentence
    if allow_objects and "[" in sentence:
        from core.learning.labelled_sequences import read_object_lists

        layout = read_object_lists(sentence, lambda body: " " * (len(body) + 2))
    condition = tuple(_CONDITION.finditer(layout))
    arrows = tuple(_ARROW.finditer(layout))
    if arrows:
        if condition or len(arrows) != 1:
            raise ValueError("Use one explicit condition-to-outcome relation.")
        marker, = arrows
        return sentence[:marker.start()], sentence[marker.end():]
    if len(condition) != 1:
        raise ValueError("Each observation needs one explicit condition and one outcome.")
    marker, = condition
    if marker.start() == 0:
        trailing = sentence[marker.end():]
        trailing_layout = layout[marker.end():]
        boundary = _hide_sequence_punctuation(trailing_layout, allow_sequences).rfind(",")
        if boundary < 0:
            raise ValueError("A condition before its outcome needs one identifiable comma boundary.")
        inputs, output = trailing[:boundary], trailing[boundary + 1:]
        try:
            read_named_values(inputs, exact_rational=True, allow_sequences=allow_sequences)
        except ValueError as exc:
            if not allow_objects:
                raise ValueError("A condition before its outcome needs one identifiable comma boundary.") from exc
            from core.learning.labelled_sequences import read_labelled_inputs

            read_labelled_inputs(inputs)
    else:
        inputs = sentence[marker.end():]
        output = sentence[:marker.start()].strip().removesuffix(",")
    return inputs, output


def _read_observation(
    sentence: str, *, exact_rational: bool = False, allow_sequences: bool = False,
) -> tuple[NamedValues, str, ObservationValue]:
    inputs, output = split_conditional(sentence, allow_sequences=allow_sequences)
    values = read_named_values(inputs, exact_rational=exact_rational, allow_sequences=allow_sequences)
    label, value = _valued_clause(output, exact_rational=exact_rational, allow_sequences=allow_sequences)
    if label in values:
        raise ValueError("The outcome cannot also name one of its own inputs.")
    return values, label, value


def read_observations(
    text: str, *, max_inputs: int, max_rows: int, exact_rational: bool = False, min_rows: int = 4,
    allow_sequences: bool = False,
) -> tuple[
    tuple[str, ...], str, list[dict[str, list[ObservationValue] | ObservationValue]],
]:
    """Align every observation by field name, or decline the whole source."""
    text = measurement_text(text, named=True).text
    require_point_observations(text)
    body = text.strip().removesuffix(".")
    boundaries = observation_periods(body, allow_sequences=allow_sequences)
    sentences = [body[start:stop] for start, stop in zip(
        (0, *(point + 1 for point in boundaries)), (*boundaries, len(body)), strict=True,
    )]
    if not min_rows <= len(sentences) <= max_rows:
        raise ValueError(f"Supply {min_rows} to {max_rows} observations in separate sentences.")
    examples = [
        _read_observation(sentence.strip(), exact_rational=exact_rational, allow_sequences=allow_sequences)
        for sentence in sentences
    ]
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
