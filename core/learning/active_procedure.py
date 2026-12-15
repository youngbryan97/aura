"""Choose discriminating observations for exact procedures over a declared finite pool."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any

from core.learning.procedure_induction import (
    PRIMITIVES,
    Program,
    TaskInstance,
    _compose,
    _new_arguments,
    _UNDEFINED,
)
from core.learning.semantic_program_ir import SemanticValue, normalize_semantic_value

_MAX_FIT_VALUES = 120_000
_MAX_VECTOR_COUNT = 1_500
_MAX_ROWS = 24


@dataclass(frozen=True, slots=True)
class ObservationChoice:
    """A query, or consensus within the declared grammar and observed pool."""

    probe: tuple[SemanticValue, ...] | None
    viable_behaviors: int
    worst_remaining: int | None
    consensus: Program | None
    evaluated: int
    complete_search: bool


@dataclass(frozen=True, slots=True)
class ProcedureObservationPool:
    """Predictions for the same closed pool can be reused across observations."""

    rows: tuple[tuple[SemanticValue, ...], ...]
    hypotheses: tuple[tuple[tuple[SemanticValue, ...], Program], ...]
    evaluated: int
    complete: bool

    def choose(self, support: tuple[TaskInstance, ...]) -> ObservationChoice:
        normalized = {
            _inputs(item.inputs): normalize_semantic_value(item.output) for item in support
        }
        if len(normalized) != len(support) or not normalized.keys() <= set(self.rows):
            raise ValueError("support must identify distinct observations in the compiled pool")
        kinds = {type(output) for output in normalized.values()}
        if len(kinds) > 1:
            raise ValueError("observed output types must agree")
        observations = [(index, normalized[row]) for index, row in enumerate(self.rows)
                        if row in normalized]
        open_indices = [index for index, row in enumerate(self.rows) if row not in normalized]
        viable = [(values, program) for values, program in self.hypotheses
                  if (not kinds or type(values[0]) in kinds)
                  and all(values[index] == expected for index, expected in observations)]
        if len(viable) < 2 or not open_indices:
            consensus = viable[0][1] if self.complete and len(viable) == 1 else None
            return ObservationChoice(None, len(viable), None, consensus, self.evaluated, self.complete)

        groups = [(Counter(values[index] for values, _ in viable), index)
                  for index in open_indices]
        worst, index = min((max(counts.values()), index) for counts, index in groups)
        return ObservationChoice(self.rows[index], len(viable), worst, None, self.evaluated, self.complete)


def _inputs(values: tuple[Any, ...]) -> tuple[SemanticValue, ...]:
    normalized = tuple(normalize_semantic_value(value) for value in values)
    if any(number.bit_length() > 256 for value in normalized
           for number in (value if isinstance(value, tuple) else (value,))):
        raise ValueError("observation input exceeds the integer size bound")
    return normalized


def compile_observation_pool(
    inputs: tuple[tuple[SemanticValue, ...], ...], *,
    depth: int = 2, fuel: int = _MAX_FIT_VALUES,
) -> ProcedureObservationPool:
    """Enumerate predictions once for the currently admitted pool and grammar."""
    if type(depth) is not int or not 1 <= depth <= 3 or type(fuel) is not int or not 1 <= fuel <= _MAX_FIT_VALUES:
        raise ValueError("observation selection exceeds its declared computation budget")
    if not 1 <= len(inputs) <= _MAX_ROWS:
        raise ValueError("observation selection needs a bounded nonempty probe pool")
    rows = tuple(_inputs(row) for row in inputs)
    arity = len(rows[0])
    if not 1 <= arity <= 8 or any(len(row) != arity for row in rows):
        raise ValueError("example and probe arities must agree")
    if len(set(rows)) != len(rows):
        raise ValueError("observed examples and legal probes must be distinct")
    signature = tuple(map(type, rows[0]))
    if any(tuple(map(type, row)) != signature for row in rows):
        raise ValueError("example and probe types must agree")

    bank: list[tuple[list[Any], Program]] = []
    # Primitive outputs are exact integers, immutable sequences or the
    # undefined sentinel. Their tuple identity needs no text serialization.
    seen: set[tuple[Any, ...]] = set()

    def retain(vector: list[Any], program: Program) -> None:
        key = tuple(vector)
        if key not in seen:
            seen.add(key)
            bank.append((vector, program))

    for slot in range(arity):
        retain([row[slot] for row in rows], Program(arity, (), projection=slot))
    start = evaluated = 0
    complete = True
    # Preserve undefined values in intermediate vectors. A compositional
    # candidate must be defined on the whole declared pool to enter the result.
    for _ in range(depth):
        end = len(bank)
        for primitive in PRIMITIVES:
            for positions in _new_arguments(
                primitive.arity, start, end, commutative=primitive.commutative_on_exact_values,
            ):
                if evaluated + len(rows) > fuel or len(bank) >= _MAX_VECTOR_COUNT:
                    complete = False
                    break
                evaluated += len(rows)
                values = []
                for index in range(len(rows)):
                    args = tuple(bank[position][0][index] for position in positions)
                    value = _UNDEFINED if any(arg is _UNDEFINED for arg in args) else primitive.fn(*args)
                    values.append(value)
                if all(value is _UNDEFINED for value in values):
                    continue
                key = tuple(values)
                if key not in seen:
                    seen.add(key)
                    bank.append((values, _compose(bank, positions, primitive, arity)))
            if not complete:
                break
        if not complete or len(bank) == end:
            break
        start = end

    hypotheses = tuple(
        (tuple(values), program) for values, program in bank
        if all(value is not _UNDEFINED and type(value) is type(values[0]) for value in values)
    )
    return ProcedureObservationPool(rows, hypotheses, evaluated, complete)


def what_to_observe(
    support: tuple[TaskInstance, ...], probes: tuple[tuple[SemanticValue, ...], ...], *,
    depth: int = 2, fuel: int = _MAX_FIT_VALUES,
) -> ObservationChoice:
    """Minimise the worst remaining behavior count after a measured observation.

    The budget counts scalar evaluations. Exhaustion may leave an informative
    query, while consensus requires a complete search.
    """
    if not probes:
        raise ValueError("observation selection needs a nonempty probe pool")
    pool = compile_observation_pool((*tuple(item.inputs for item in support), *probes), depth=depth, fuel=fuel)
    return pool.choose(support)
