"""Choose discriminating observations for exact procedures over a declared finite pool."""

from __future__ import annotations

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
_MAX_POLICY_INTERSECTIONS = 2_000_000


def _two_observation_bound(
    first: int, partitions: dict[int, tuple[int, ...]],
) -> int:
    """Evaluate the second choice separately for each possible first outcome."""
    future = [parts for index, parts in partitions.items() if index != first]
    worst = 1
    for branch in partitions[first]:
        if branch.bit_count() <= worst:
            continue
        best_continuation = min(
            max((branch & part).bit_count() for part in parts) for parts in future
        )
        worst = max(worst, best_continuation)
    return worst


@dataclass(frozen=True, slots=True)
class ObservationChoice:
    """A query, or consensus within the declared grammar and observed pool."""

    probe: tuple[SemanticValue, ...] | None
    viable_behaviors: int
    worst_remaining: int | None
    consensus: Program | None
    evaluated: int
    complete_search: bool
    observations_planned: int = 0
    worst_after_plan: int | None = None
    complete_plan: bool = True


@dataclass(frozen=True, slots=True)
class ProcedureObservationPool:
    """Predictions for the same closed pool can be reused across observations."""

    rows: tuple[tuple[SemanticValue, ...], ...]
    hypotheses: tuple[tuple[tuple[SemanticValue, ...], Program], ...]
    evaluated: int
    complete: bool

    def choose(self, support: tuple[TaskInstance, ...], *, observations_left: int = 1) -> ObservationChoice:
        if type(observations_left) is not int or not 1 <= observations_left <= 2:
            raise ValueError("observation planning accepts one or two successive observations")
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

        # A bit represents one viable behavior. Intersecting outcome classes
        # computes the exact residual set for every pair of observations.
        partitions = {}
        for index in open_indices:
            outcomes: dict[SemanticValue, int] = {}
            for number, (values, _) in enumerate(viable):
                outcome = values[index]
                outcomes[outcome] = outcomes.get(outcome, 0) | (1 << number)
            partitions[index] = tuple(outcomes.values())
        immediate = {index: max(part.bit_count() for part in parts) for index, parts in partitions.items()}
        planned = min(observations_left, len(open_indices))
        after = immediate
        complete_plan = True
        if planned == 2:
            all_parts = sum(map(len, partitions.values()))
            work_bound = sum(
                sum(part.bit_count() > 1 for part in parts) * (all_parts - len(parts))
                for parts in partitions.values()
            )
            if work_bound > _MAX_POLICY_INTERSECTIONS:
                planned, complete_plan = 1, False
            else:
                after = {first: _two_observation_bound(first, partitions) for first in partitions}
        index = min(open_indices, key=lambda position: (after[position], immediate[position], position))
        return ObservationChoice(
            self.rows[index], len(viable), immediate[index], None, self.evaluated, self.complete,
            planned, after[index], complete_plan,
        )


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
    depth: int = 2, fuel: int = _MAX_FIT_VALUES, observations_left: int = 1,
) -> ObservationChoice:
    """Minimise the worst remaining behavior count after a measured observation.

    The budget counts scalar evaluations. Exhaustion may leave an informative
    query, while consensus requires a complete search.
    """
    if not probes:
        raise ValueError("observation selection needs a nonempty probe pool")
    pool = compile_observation_pool((*tuple(item.inputs for item in support), *probes), depth=depth, fuel=fuel)
    return pool.choose(support, observations_left=observations_left)
