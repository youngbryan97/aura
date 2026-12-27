"""Align independent named measurements across notes with a single missing field."""

from __future__ import annotations

import re
from collections.abc import Iterator
from typing import cast

from core.language.action_authority import action_source
from core.language.measured_speech import AccountedSpeech, measured_speech
from core.language.quantity_relations import require_point_observations, unasserted_observation
from core.learning.measurement_words import MeasurementText, measurement_text
from core.learning.prose_observations import (
    _CONJUNCTION,
    _OUTCOME,
    _PREDICTION,
    _QUANTITY,
    named_value_spans,
    read_named_values,
    valid_label,
)
from core.learning.repeated_observations import PassageReading

_END = re.compile(r"[.?](?=\s|$)|\r\n?|\n")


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


def _values(note: str, max_inputs: int) -> dict[str, int]:
    values = read_named_values(note)
    if (not 1 <= len(values) <= max_inputs + 1 or any(type(value) is not int for value in values.values())
            or note.rstrip().endswith(".")):
        raise ValueError("A measurement note needs distinct fields with whole numbers.")
    return cast(dict[str, int], values)


def complete_note(text: str, max_inputs: int) -> bool:
    """Admit a single complete exchange. Never infer its outcome in isolation."""
    try:
        _, speech = _surface(text)
        (start, end, asking), = _lines(speech.text)
        return not asking and len(_values(speech.text[start:end], max_inputs)) >= 2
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


def _question(note: str) -> tuple[str, str, str]:
    separators = list(_CONJUNCTION.finditer(note))
    if not separators:
        raise ValueError("Keep the question and its inputs in the same note.")
    last = separators[-1]
    fragment = note[last.end():].strip()
    target = _requested(fragment)
    if not valid_label(target):
        raise ValueError("The final fragment must identify one measurement.")
    return note[:last.start()], target, fragment


def read_note_question(text: str, max_inputs: int, *, forecast: bool = False) -> tuple[str, str] | None:
    """Read one complete note and return the corrected assignments and requested field."""
    try:
        _, speech = _surface(text)
        (start, end, asking), = _lines(speech.text)
        if not asking:
            return None
        note, target, fragment = _question(speech.text[start:end])
        if forecast and re.search(r"\b(?:was|were)\b", fragment, re.I):
            return None
        values = _values(note, max_inputs)
        if target in values or len(values) > max_inputs:
            return None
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
    if not 4 <= len(records) - 1 <= max_rows:
        raise ValueError("Supply separate training and check records.")
    observations, spans, notes = [], [], []
    query = None
    for start, stop, asking in records:
        note = speech.text[start:stop]
        if asking:
            note, target, fragment = _question(note)
        row = _values(note, max_inputs)
        positions = {key: source.span((start + a, start + b)) for key, (a, b) in named_value_spans(note).items()}
        if asking:
            if target in row:
                raise ValueError("The question must leave its requested value open.")
            end = len(speech.text[:stop].rstrip())
            positions[target] = source.span((end - len(fragment), end))
            opening = start + len(note) - len(note.lstrip())
            query = target, row, positions, source.span((opening, stop + 1))
        else:
            observations.append(row)
            spans.append(positions)
            notes.append(source.span((start + len(note) - len(note.lstrip()), start + len(note.rstrip()))))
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
