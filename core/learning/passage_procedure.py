"""Keep an unnamed calculation with the question form that gives its inputs meaning."""

from __future__ import annotations

import re
from typing import Any

from core.language.action_authority import action_source
from core.language.quantity_relations import unasserted_observation
from core.learning.active_procedure import _MAX_ROWS
from core.learning.measurement_words import measurement_text
from core.learning.repeated_observations import PassageReading, infer_passages
from core.learning.semantic_program_ir import MAX_SEMANTIC_PROGRAM_INPUTS

PASSAGE_SCHEMA = "aura.passage_procedure_examples.v1"
_HOLE = re.compile(r"\bhow\s+(many|much)\b", re.I)
_NUMBER = re.compile(r"(?<![\w+.-])[+-]?[0-9]{1,10}(?!\w|[.,][0-9])")


def passage_key(question: str) -> str | None:
    """A coarse retrieval index only. Every match still needs full reconstruction."""
    if len(question) > 4096 or not question.rstrip().endswith("?") or not _HOLE.search(question):
        return None
    try:
        text = measurement_text(question).text
    except ValueError:
        return None
    return " ".join(_NUMBER.sub("#", text).casefold().split()) if _NUMBER.search(text) else None


def _read(text: str, *, minimum: int = 4) -> PassageReading:
    if (len(text) > 4096 or unasserted_observation(text)
            or not action_source(text).allows(0, len(text))):
        raise ValueError("The procedure needs a direct account of observations and a question.")
    return infer_passages(text, max_inputs=MAX_SEMANTIC_PROGRAM_INPUTS, max_rows=_MAX_ROWS - 1,
                          min_observations=minimum)


def passage_examples(text: str, reading: PassageReading) -> dict[str, Any]:
    """Store the observations and a question generated from the first training case.

    The actual query identifies the missing position. Its operands and any
    forecast for it never enter the kept examples. Even the choice of varying
    columns must be reproducible without seeing a single check row.
    """
    from core.learning.observed_procedure import support_size

    if reading.roles or reading != _read(text):
        raise ValueError("Only a complete, independently aligned passage can supply this procedure.")
    count = len(reading.outputs)
    boundary = support_size(count)
    width = reading.sentences_per_case
    stops = [i + 1 for i, character in enumerate(text) if character == "."]
    first = text[:stops[width - 1]]
    observed = text[:stops[width * count - 1]]
    start, end = reading.spans[0][reading.target_column]
    a, b = reading.spans[-1][reading.target_column]
    example = (first[:start] + text[a:b] + first[end:-1] + "?").strip()
    train = text[:stops[width * boundary - 1]]
    fitted = _read(train + " " + example, minimum=2)
    if (fitted.input_columns != reading.input_columns or fitted.target_column != reading.target_column
            or fitted.sentences_per_case != width or fitted.outputs != reading.outputs[:boundary]
            or fitted.inputs != (*reading.inputs[:boundary], reading.inputs[0])
            or passage_key(example) is None):
        raise ValueError("The training rows alone must establish all the variable and fixed positions.")
    rows = [{"inputs": list(values), "output": result}
            for values, result in zip(reading.inputs[:-1], reading.outputs, strict=True)]
    return {"schema": PASSAGE_SCHEMA, "measurements": observed, "example": example,
            "support": rows[:boundary], "checks": rows[boundary:]}


def verify_passage(examples: dict[str, Any]) -> None:
    from core.runtime.chat_delivery_journal import canonical_request_hash

    source, example = examples.get("measurements"), examples.get("example")
    if not isinstance(source, str) or not isinstance(example, str) or len(source) + len(example) > 4095:
        raise ValueError("The retained passage needs its observations and a complete example.")
    text = source + " " + example
    reconstructed = passage_examples(text, _read(text))
    if canonical_request_hash(reconstructed) != canonical_request_hash(examples):
        raise ValueError("The original passage no longer reproduces these fields and examples.")


def passage_inputs(question: str, examples: dict[str, Any]) -> tuple[int, ...]:
    """Align the entire new case, including constants and the position of the hole."""
    verify_passage(examples)
    if passage_key(question) != passage_key(examples["example"]):
        raise ValueError("The question has a different form from the kept passage.")
    source = examples["measurements"]
    original = _read(source + " " + examples["example"])
    for candidate in dict.fromkeys((question.strip(), measurement_text(question).text.strip())):
        try:
            reading = _read(source + " " + candidate)
        except ValueError:
            continue
        if (reading.input_columns == original.input_columns and reading.target_column == original.target_column
                and reading.outputs == original.outputs and reading.inputs[:-1] == original.inputs[:-1]
                and reading.sentences_per_case == original.sentences_per_case):
            return reading.inputs[-1]
    raise ValueError("The new case must preserve the setting, wording and requested position.")
