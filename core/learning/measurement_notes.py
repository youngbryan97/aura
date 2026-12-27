"""Align independent named measurements across notes with a single missing field."""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass

from core.language.action_authority import action_source
from core.language.measured_speech import AccountedSpeech, measured_speech
from core.language.quantity_relations import require_point_observations, unasserted_observation
from core.learning.measurement_words import MeasurementText, measurement_text
from core.learning.prose_observations import (
    _CONJUNCTION,
    _COPULA,
    _INTEGER,
    _OUTCOME,
    _PREDICTION,
    _QUANTITY,
    read_named_values,
    valid_label,
)
from core.learning.repeated_observations import PassageReading

_END = re.compile(r"[.?](?=\s|$)|\r\n?|\n")
_VALUE_FIRST = re.compile(rf"(?P<value>{_INTEGER})\s+(?P<label>.+)")
_VALUE_LAST = re.compile(rf"(?P<label>.+?)\s+(?P<value>{_INTEGER})")


def _requested(fragment: str) -> str:
    for pattern in (_OUTCOME, _QUANTITY, _PREDICTION):
        if match := pattern.fullmatch(fragment):
            return " ".join(match["label"].casefold().split())
    # A bare noun phrase is a candidate only at the end of the question.
    # It must name the one role missing from an otherwise complete row.
    return " ".join(fragment.casefold().split()).removeprefix("the ")


def _surface(text: str) -> tuple[MeasurementText, AccountedSpeech]:
    if not 0 < len(text) <= 4096 or not action_source(text).allows(0, len(text)):
        raise ValueError("Supply direct measurement notes.")
    source = measurement_text(text)
    if any(text.count(br) != source.text.count(br) for br in "\r\n"):
        raise ValueError("A spoken number cannot span separate notes.")
    speech = measured_speech(source.text, punctuated_opening=True, assignments=True)
    require_point_observations(speech.text)
    if unasserted_observation(speech.text):
        raise ValueError("Each note needs observed values.")
    return source, speech


@dataclass(frozen=True, slots=True)
class _Fields:
    values: dict[str, int]
    spans: dict[str, tuple[int, int]]
    abbreviated: bool


def _fields(note: str, max_inputs: int) -> _Fields:
    """Read a single whole number per clause and keep its exact source location.

    In a fragment the number can precede or follow its role. Only a match
    across all examples or one saved input signature establishes the roles.
    This syntax does not apply to tool arguments.
    """
    values, spans = {}, {}
    abbreviated = False
    start = 0
    for split in (*_CONJUNCTION.finditer(note), None):
        part = note[start:split.start() if split else None]
        words = part.strip()
        match = _COPULA.fullmatch(words)
        fragment = match is None
        if not match:
            abbreviated = True
            match = _VALUE_FIRST.fullmatch(words) or _VALUE_LAST.fullmatch(words)
        if not match or not re.fullmatch(_INTEGER, match["value"]):
            raise ValueError("Each field needs one whole number.")
        label = " ".join(match["label"].casefold().split())
        if fragment:
            label = label.removeprefix("the ")
        if not valid_label(label) or label in values or len(values) >= max_inputs + 1:
            raise ValueError("Each measurement needs a distinct field.")
        offset = start + len(part) - len(part.lstrip())
        values[label] = int(match["value"])
        spans[label] = offset + match.start("value"), offset + match.end("value")
        if split:
            start = split.end()
    return _Fields(values, spans, abbreviated)


def complete_note(text: str, max_inputs: int) -> bool:
    """Admit a single complete exchange. Never infer its outcome in isolation."""
    try:
        _, speech = _surface(text)
        (start, end, asking), = _lines(speech.text)
        return not asking and len(_fields(speech.text[start:end], max_inputs).values) >= 2
    except ValueError:
        return False


def _lines(text: str) -> Iterator[tuple[int, int, bool]]:
    start = 0
    for mark in _END.finditer(text):
        if text[start:mark.start()].strip():
            yield start, mark.start(), mark[0] == "?"
        elif mark[0] in {".", "?"}:
            raise ValueError("An empty record cannot supply a measurement.")
        start = mark.end()
    if text[start:].strip():
        yield start, len(text), False


@dataclass(frozen=True, slots=True)
class _Query:
    index: int
    note: str
    target: str
    target_span: tuple[int, int]
    whole: tuple[int, int]


def _question(text: str, records: list[tuple[int, int, bool]], max_inputs: int) -> _Query:
    """Bind a separate question fragment to exactly one adjacent input record."""
    index, = (i for i, (_, _, asking) in enumerate(records) if asking)
    start, stop, _ = records[index]
    separators = list(_CONJUNCTION.finditer(text, start, stop))
    fragment = text[separators[-1].end() if separators else start:stop].strip()
    target = _requested(fragment)
    if not valid_label(target):
        raise ValueError("The final fragment must identify one measurement.")
    end = len(text[:stop].rstrip())
    target_span = end - len(fragment), end
    opening = start + len(text[start:stop]) - len(text[start:stop].lstrip())
    if separators:
        return _Query(index, text[start:separators[-1].start()], target, target_span, (opening, stop + 1))
    options = []
    for neighbor in (index - 1, index + 1):
        if not 0 <= neighbor < len(records):
            continue
        a, b, _ = records[neighbor]
        note = text[a:b]
        fields = _fields(note, max_inputs)
        if target in fields.values:
            continue
        left = min(opening, a + len(note) - len(note.lstrip()))
        right = max(stop + 1, b + int(text[b:b + 1] == "."))
        options.append(_Query(neighbor, note, target, target_span, (left, right)))
    unique, = options
    return unique


def read_note_question(text: str, max_inputs: int, *, forecast: bool = False) -> tuple[str, str] | None:
    """Read one complete note and return the corrected assignments and requested field."""
    try:
        _, speech = _surface(text)
        records = list(_lines(speech.text))
        question = _question(speech.text, records, max_inputs)
        if any(not asking and i != question.index for i, (_, _, asking) in enumerate(records)):
            return None
        note, target = question.note, question.target
        fragment = speech.text[slice(*question.target_span)]
        if forecast and re.search(r"\b(?:was|were)\b", fragment, re.I):
            return None
        fields = _fields(note, max_inputs)
        if target in fields.values or len(fields.values) > max_inputs:
            return None
        if fields.abbreviated:
            assignments = ", ".join(f"{key}={value}" for key, value in fields.values.items())
            if read_named_values(assignments) != fields.values:
                return None
            return assignments, target
        return note.strip(), target
    except ValueError:
        return None


def note_question(text: str, max_inputs: int) -> bool:
    """Check that a follow-up contains exactly one row before reading prior notes."""
    return read_note_question(text, max_inputs) is not None


def align_notes(text: str, *, max_inputs: int, max_rows: int) -> PassageReading:
    """Use only the explicit field names to permute the rows. Keep the question out of fitting."""
    if text.count("?") != 1:
        raise ValueError("One note must ask for one missing field.")
    source, speech = _surface(text)
    records = list(_lines(speech.text))
    request = _question(speech.text, records, max_inputs)
    if not 4 <= sum(not ask and i != request.index for i, (_, _, ask) in enumerate(records)) <= max_rows:
        raise ValueError("Supply separate training and check records.")
    observations, spans, notes = [], [], []
    # A correction at the very start of a record looks like whitespace
    # in the working copy. Its original words still belong to that record.
    openings = {replacement: old for old, replacement, _ in speech.repairs}
    query = None
    for i, (start, stop, asking) in enumerate(records):
        if asking and i != request.index:
            continue
        note = request.note if i == request.index else speech.text[start:stop]
        fields = _fields(note, max_inputs)
        row = fields.values
        positions = {key: source.span((start + a, start + b)) for key, (a, b) in fields.spans.items()}
        if i == request.index:
            target = request.target
            if target in row:
                raise ValueError("The question must leave its requested value open.")
            positions[target] = source.span(request.target_span)
            left, right = request.whole
            query = target, row, positions, source.span((openings.get(left, left), right))
        else:
            observations.append(row)
            spans.append(positions)
            left = start + len(note) - len(note.lstrip())
            notes.append(source.span((openings.get(left, left), start + len(note.rstrip()))))
    if query is None:
        raise ValueError("The question must end a record.")
    target, inputs, positions, question_span = query
    roles = tuple(observations[0])
    fields = tuple(name for name in roles if name != target)
    if (not 1 <= len(fields) <= max_inputs or target not in roles or inputs.keys() != set(fields)
            or any(row.keys() != set(roles) for row in observations)):
        raise ValueError("Every note must report the same fields, apart from the requested value.")
    operands = tuple(tuple(row[name] for name in fields) for row in (*observations, inputs))
    if len(set(operands[:-1])) != len(observations):
        raise ValueError("Repeated inputs cannot provide separate checks.")
    return PassageReading(
        inputs=operands, outputs=tuple(row[target] for row in observations),
        spans=tuple(tuple(locations[key] for key in roles) for locations in (*spans, positions)),
        input_columns=tuple(roles.index(name) for name in fields), target_column=roles.index(target),
        sentences_per_case=1, roles=roles, units=roles, question_span=question_span,
        repairs=tuple(tuple(source.original(i) for i in edit) for edit in speech.repairs),
        opening_end=source.original(speech.opening_end), note_spans=tuple(notes),
    )
