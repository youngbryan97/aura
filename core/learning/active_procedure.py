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
    first_parts: tuple[int, ...], future: list[tuple[int, ...]],
) -> int:
    """Evaluate an affordable second choice separately for each first outcome."""
    worst = 1
    for branch in first_parts:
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
    probe_cost: int | None = None
    observation_budget: int | None = None
    budget_exhausted: bool = False


@dataclass(frozen=True, slots=True)
class ProcedureObservationPool:
    """Predictions for the same closed pool can be reused across observations."""

    rows: tuple[tuple[SemanticValue, ...], ...]
    hypotheses: tuple[tuple[tuple[SemanticValue, ...], Program], ...]
    evaluated: int
    complete: bool

    def choose(
        self, support: tuple[TaskInstance, ...], *, observations_left: int = 1,
        probe_costs: tuple[int, ...] | None = None, observation_budget: int | None = None,
    ) -> ObservationChoice:
        if type(observations_left) is not int or not 1 <= observations_left <= 2:
            raise ValueError("observation planning accepts one or two successive observations")
        if observation_budget is not None and (type(observation_budget) is not int or observation_budget < 0):
            raise ValueError("the remaining observation budget needs a nonnegative integer")
        costs = (1,) * len(self.rows) if probe_costs is None else probe_costs
        if len(costs) != len(self.rows) or any(type(cost) is not int or cost < 1 for cost in costs):
            raise ValueError("each probe needs one positive integer cost")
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
            return ObservationChoice(
                None, len(viable), None, consensus, self.evaluated, self.complete,
                observation_budget=observation_budget,
            )
        affordable = [
            index for index in open_indices
            if observation_budget is None or costs[index] <= observation_budget
        ]
        if not affordable:
            return ObservationChoice(
                None, len(viable), None, None, self.evaluated, self.complete,
                observation_budget=observation_budget, budget_exhausted=True,
            )

        # A bit represents one viable behavior. Intersecting outcome classes
        # computes the exact residual set for every pair of observations.
        partitions = {}
        for index in affordable:
            outcomes: dict[SemanticValue, int] = {}
            for number, (values, _) in enumerate(viable):
                outcome = values[index]
                outcomes[outcome] = outcomes.get(outcome, 0) | (1 << number)
            partitions[index] = tuple(outcomes.values())
        immediate = {index: max(part.bit_count() for part in parts) for index, parts in partitions.items()}
        future = {
            first: [
                parts for second, parts in partitions.items()
                if first != second and (observation_budget is None or costs[first] + costs[second] <= observation_budget)
            ]
            for first in affordable
        } if observations_left == 2 else {}
        work_bound = sum(
            sum(part.bit_count() > 1 for part in partitions[first]) * sum(map(len, following))
            for first, following in future.items() if following
        )
        complete_plan = work_bound <= _MAX_POLICY_INTERSECTIONS
        after = immediate.copy()
        if complete_plan:
            for first, following in future.items():
                if following:
                    after[first] = _two_observation_bound(partitions[first], following)
        index = min(affordable, key=lambda position: (after[position], immediate[position], costs[position], position))
        planned = 2 if complete_plan and future.get(index) else 1
        return ObservationChoice(
            self.rows[index], len(viable), immediate[index], None, self.evaluated, self.complete,
            planned, after[index], complete_plan,
            probe_cost=costs[index] if probe_costs is not None or observation_budget is not None else None,
            observation_budget=observation_budget,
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
    probe_costs: tuple[int, ...] | None = None, observation_budget: int | None = None,
) -> ObservationChoice:
    """Minimise the worst remaining behavior count after a measured observation.

    The budget counts scalar evaluations. Exhaustion may leave an informative
    query, while consensus requires a complete search.
    """
    if not probes:
        raise ValueError("observation selection needs a nonempty probe pool")
    pool = compile_observation_pool((*tuple(item.inputs for item in support), *probes), depth=depth, fuel=fuel)
    if probe_costs is not None and len(probe_costs) != len(probes):
        raise ValueError("each supplied probe needs a cost")
    costs = None if probe_costs is None else (1,) * len(support) + probe_costs
    return pool.choose(support, observations_left=observations_left, probe_costs=costs,
                       observation_budget=observation_budget)
