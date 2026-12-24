"""Account for literal objects before fitting or replaying a sequence rule."""

from __future__ import annotations

from core.learning.labelled_sequences import (
    read_object_list,
    read_object_lists,
    result_kind,
    valid_object_name,
)
from core.learning.procedure_induction import Program, TaskInstance
from core.learning.prose_observations import read_observations
from core.learning.semantic_program_ir import SemanticValue


def read_object_observations(
    text: str, *, max_inputs: int, max_rows: int, min_rows: int = 4,
) -> tuple[tuple[str, ...], str, list[dict], list[str]]:
    names: dict[str, int] = {}

    def reference(body: str) -> str:
        sequence = read_object_list(body)
        return "[" + ", ".join(str(names.setdefault(name, len(names))) for name in sequence) + "]"

    numbered = read_object_lists(text, reference)
    if not names:
        raise ValueError("The observations contain no named objects.")
    fields, outcome, rows = read_observations(numbered, max_inputs=max_inputs, max_rows=max_rows, min_rows=min_rows,
                                             allow_sequences=True)
    return fields, outcome, rows, list(names)


def object_rows(rows: tuple[TaskInstance, ...], names: list[str] | None) -> tuple[TaskInstance, ...]:
    """Let induction see the actual objects rather than their integer references."""
    if names is None:
        return rows

    def decode_sequence(value: tuple[int, ...]) -> tuple[str, ...]:
        if any(type(index) is not int or not 0 <= index < len(names) for index in value):
            raise ValueError("An example refers to an object outside its recorded names.")
        return tuple(names[index] for index in value)

    def decode(value: int | tuple[int, ...]) -> int | tuple[str, ...]:
        if type(value) is int:
            return value
        if isinstance(value, tuple):
            return decode_sequence(value)
        raise ValueError("Object examples support named lists and integer readings.")

    return tuple(TaskInstance(tuple(map(decode, row.inputs)), decode(row.output)) for row in rows)


def validate_object_examples(
    rows: tuple[TaskInstance, ...], names: object,
) -> None:
    if (not isinstance(names, list) or not names
            or not all(map(valid_object_name, names))
            or len(set(names)) != len(names)):
        raise ValueError("The examples need distinct literal object names.")
    decoded = object_rows(rows, names)
    seen = set()
    for row in decoded:
        objects = {name for value in row.inputs if isinstance(value, tuple) for name in value}
        if isinstance(row.output, tuple) and not objects.issuperset(row.output):
            raise ValueError("A sequence result contains an object absent from the inputs.")
        seen.update(objects)
    if set(names) != seen:
        raise ValueError("Every declared object must occur in an input.")


def check_object_program(
    program: Program, rows: tuple[TaskInstance, ...], names: list[str] | None,
) -> None:
    if names is None:
        return
    first = rows[0]
    kind = "sequence" if isinstance(first.output, tuple) else "integer"
    if result_kind(program, first.inputs) != kind:
        raise ValueError("The procedure changed the type of the observed result.")
    for row in object_rows(rows, names):
        if program.run(row.inputs) != row.output:
            raise ValueError("The recorded objects refute the frozen procedure.")


def reindex_objects(
    inputs: tuple[SemanticValue, ...], names: list[str], common: dict[str, int],
) -> tuple[SemanticValue, ...]:
    return tuple(tuple(common[names[index]] for index in value) if isinstance(value, tuple) else value
                 for value in inputs)
