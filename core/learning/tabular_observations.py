"""Bind ordinary measurement tables to an explicitly named outcome."""

from __future__ import annotations

import csv
import re
from collections.abc import Iterable
from typing import Any

from core.learning.prose_observations import _INTEGER, valid_label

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
    text: str, *, max_inputs: int, max_rows: int,
) -> tuple[tuple[str, ...], str, list[dict[str, Any]], dict[str, Any]]:
    """Account for every header, row and exact integer cell in the table."""
    declaration, *lines = text.lstrip("\ufeff \t\r\n").rstrip().splitlines()
    marker = _DECLARATION.match(declaration)
    if marker is None:
        raise ValueError("Name the measured outcome before listing the table.")
    outcome = " ".join(declaration[marker.end():].casefold().split())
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
