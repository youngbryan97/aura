"""Read an addressed number phrase without supplying or authorizing an action."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import islice

from core.cognition.number_program import lower_number_program
from core.cognition.the_floor_she_stands_on import FloorResourceLimit, OutOfFuel, Stuck
from core.cognition.what_a_phrase_comes_to import _Reader, words_of
from core.cognition.what_numbers_come_to import _bind_number_operation, resolve_number_operation
from core.cognition.words_of_numbers import PendingNumberOperation, State, is_value, tex_of
from core.reasoning.numbers_that_fit import NoOneValueError


@dataclass(frozen=True)
class NumberArgumentResult:
    value: int
    execution_receipt: str


def checked_number_phrase(source: str) -> tuple[NumberArgumentResult, ...]:
    """Check all complete integer interpretations of an already addressed span."""
    if not source.strip() or len(source) > 2048:
        raise ValueError("the observed number phrase is outside the reader budget")
    rows = words_of(source)
    if len(rows) != 1 or len(rows[0]) > 96:
        raise ValueError("an addressed number phrase needs one complete constituent")
    words = rows[0]
    for word in words:
        if word.tag == "MATH":
            written = tex_of(word.tex, frozenset())
            if written is None or written.denominators:
                raise ValueError("symbolic domain restrictions need a whole mathematical question")
    results = []
    try:
        reader = _Reader(words, frozenset())
        for index, (value, end, state) in enumerate(islice(reader.value(0, State()), 65)):
            if index >= 64:
                raise ValueError("the numeric interpretations exceed the reading budget")
            if end != len(words):
                continue
            if isinstance(value, PendingNumberOperation):
                reference = resolve_number_operation(value, state)
                materialized = _bind_number_operation(value, state, closed=False)
            elif is_value(value) and value.is_Integer:
                reference = value
                materialized = PendingNumberOperation("sum", (reference,))
            else:
                raise ValueError("a full reading does not denote a supported integer")
            program = lower_number_program(materialized)
            if program is None:
                raise ValueError("the bound number is outside the shared integer program")
            outcome = program.execute(source)
            if type(outcome.result) is not int or outcome.result != reference:
                raise ValueError("the semantic program disagrees with the mathematical reading")
            results.append(NumberArgumentResult(outcome.result, outcome.receipt["receipt_sha256"]))
    except (NoOneValueError, FloorResourceLimit, OutOfFuel, Stuck, RecursionError, TypeError, AttributeError) as exc:
        raise ValueError("an interpretation of the source could not be verified") from exc
    if len({row.value for row in results}) != 1:
        raise ValueError("the source does not establish one integer")
    return tuple(dict.fromkeys(results))
