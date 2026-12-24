"""Bind ordinary measurement tables to an explicitly named outcome."""

from __future__ import annotations

import csv
import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from core.language.quantity_relations import require_point_observations
from core.learning.prose_observations import _INTEGER, named_question, read_named_values, valid_label

_DECLARATION = re.compile(r"(?:outcome|result)\s*:", re.IGNORECASE)
_WHOLE_NUMBER = re.compile(_INTEGER)
_ALIGNMENT = re.compile(r":?-{3,}:?")


def declared_measurement_table(text: str) -> bool:
    """A bare header gives no column authority to choose what to predict."""
    return _DECLARATION.match(text.lstrip("\ufeff \t\r\n")) is not None


def _pipe_rows(lines: list[str]) -> Iterable[list[str]]:
    for line in lines:
        line = line.strip()
        if not line.startswith("|") or not line.endswith("|"):
            raise ValueError("A pipe table row needs both boundaries.")
        yield [cell.strip() for cell in line[1:-1].split("|")]


def _parse_rows(lines: list[str]) -> tuple[list[list[str]], str]:
    if lines[0].lstrip().startswith("|"):
        header, alignment, *values = _pipe_rows(lines)
        if len(alignment) != len(header) or not all(_ALIGNMENT.fullmatch(cell) for cell in alignment):
            raise ValueError("The table needs one alignment cell per column.")
        return [header, *values], "markdown"
    delimiters = [delimiter for delimiter in (",", "\t") if delimiter in lines[0]]
    if len(delimiters) != 1:
        raise ValueError("The table needs a consistent comma or tab delimiter.")
    delimiter, = delimiters
    try:
        rows = list(csv.reader(lines, delimiter=delimiter, strict=True, skipinitialspace=True))
    except csv.Error as exc:
        raise ValueError("The delimited table could not be read.") from exc
    if len(rows) != len(lines):
        raise ValueError("Each measured row needs its own line.")
    return rows, "csv" if delimiter == "," else "tsv"


def read_measurement_table(
    text: str, *, max_inputs: int, max_rows: int, requested_outcome: str | None = None,
) -> tuple[tuple[str, ...], str, list[dict[str, Any]], dict[str, Any]]:
    """Account for every header, row and exact integer cell in the table."""
    declaration, *lines = text.lstrip("\ufeff \t\r\n").rstrip().splitlines()
    if marker := _DECLARATION.match(declaration):
        outcome = " ".join(declaration[marker.end():].casefold().split())
        if requested_outcome is not None and outcome != requested_outcome:
            raise ValueError("The question and the table name different results.")
    else:
        outcome = requested_outcome
        lines.insert(0, declaration)
    if not valid_label(outcome):
        raise ValueError("The table needs a single named outcome.")
    lines = "\n".join(lines).strip("\r\n").splitlines()
    if not 5 <= len(lines) <= max_rows + 2:
        raise ValueError("The table needs enough complete measurement rows within the row limit.")
    (header, *values), layout = _parse_rows(lines)
    labels = tuple(" ".join(cell.casefold().split()) for cell in header)
    if (not 2 <= len(labels) <= max_inputs + 1 or not all(map(valid_label, labels))
            or len(set(labels)) != len(labels) or outcome not in labels):
        raise ValueError("Each table column needs a unique name, including the measured outcome.")
    if not 4 <= len(values) <= max_rows:
        raise ValueError("The table needs enough complete measurement rows within the row limit.")
    result_column = labels.index(outcome)
    fields = tuple(sorted(set(labels) - {outcome}))
    input_columns = tuple(labels.index(field) for field in fields)
    rows = []
    for row in values:
        cells = tuple(cell.strip() for cell in row)
        if len(cells) != len(labels) or not all(_WHOLE_NUMBER.fullmatch(cell) for cell in cells):
            raise ValueError("Every table row needs one exact whole number in every column.")
        numbers = list(map(int, cells))
        rows.append({"inputs": [numbers[column] for column in input_columns], "output": numbers[result_column]})
    evidence = {"table_layout": layout, "column_order": list(labels), "outcome_column": result_column}
    return fields, outcome, rows, evidence


@dataclass(frozen=True, slots=True)
class TableQuestionSource:
    question_start: int
    layout: str
    columns: tuple[str, ...]

    def append_measurement(self, previous: str, values: dict[str, int]) -> str:
        """Add one separately measured row without changing any earlier cell."""
        cells = [str(values[column]) for column in self.columns]
        if self.layout == "markdown":
            row = "| " + " | ".join(cells) + " |"
        else:
            row = ("\t" if self.layout == "tsv" else ",").join(cells)
        return previous[:self.question_start] + row + "\n" + previous[self.question_start:]


def _table_header(text: str) -> bool:
    if declared_measurement_table(text):
        return True
    header, separator, data = text.lstrip("\ufeff \t\r\n").partition("\n")
    if not separator:
        return False
    if header.strip().startswith("|"):
        return True
    if re.match(r'\s*"?[+-]?[0-9]', data) is None:
        return False
    try:
        rows, _ = _parse_rows([header])
    except ValueError:
        return False
    return len(rows[0]) >= 2 and all(valid_label(" ".join(cell.casefold().split())) for cell in rows[0])


def read_table_question(
    text: str, *, max_inputs: int, max_rows: int,
) -> tuple[TableQuestionSource, str, tuple[str, ...], list[dict[str, Any]], tuple[int, ...]] | None:
    """A question can establish the role of a column in a plain copied table."""
    table, boundary, question = text.rstrip().rpartition("\n")
    if not boundary or not _table_header(table) or not question.endswith("?"):
        return None
    require_point_observations(question)
    condition, outcome = named_question(question, forecast=True)
    fields, _, rows, evidence = read_measurement_table(
        table, max_inputs=max_inputs, max_rows=max_rows, requested_outcome=outcome,
    )
    inputs = read_named_values(condition)
    if inputs.keys() != set(fields) or any(type(value) is not int for value in inputs.values()):
        raise ValueError("The question must name each input column with a whole number.")
    origin = TableQuestionSource(len(table) + 1, evidence["table_layout"], tuple(evidence["column_order"]))
    return origin, outcome, fields, rows, tuple(inputs[field] for field in fields)
