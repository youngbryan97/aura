"""Choose discriminating observations for exact procedures over a declared finite pool."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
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


class _PolicyBudgetExhausted(Exception):
    pass


def _observation_policy(
    partitions: dict[int, tuple[int, ...]], costs: tuple[int, ...], *,
    budget: int | None, depth: int, immediate: dict[int, int], minimize_cost: bool,
) -> tuple[dict[int, tuple[int, int]], dict[int, int]]:
    """Find the smallest worst-case remainder and optionally its least cost."""
    work = 0
    available = tuple(partitions)

    def split(pool: int, probe: int) -> tuple[int, ...]:
        nonlocal work
        outcomes = partitions[probe]
        work += len(outcomes)
        if work > _MAX_POLICY_INTERSECTIONS:
            raise _PolicyBudgetExhausted
        return tuple(branch for mask in outcomes if (branch := pool & mask))

    @lru_cache(maxsize=65_536)
    def solve(pool: int, choices: tuple[int, ...], remaining: int | None, steps: int) -> tuple[int, int]:
        count = pool.bit_count()
        best = count, 0
        if count < 2 or steps == 0:
            return best
        for probe in choices:
            if remaining is not None and costs[probe] > remaining:
                continue
            branches = split(pool, probe)
            if len(branches) <= 1:
                continue
            if steps == 1:
                candidate = max(branch.bit_count() for branch in branches), 1
            else:
                then = tuple(index for index in choices if index != probe)
                left = None if remaining is None else remaining - costs[probe]
                continuations = [solve(branch, then, left, steps - 1) for branch in branches]
                candidate = max(count for count, _ in continuations), 1 + max(used for _, used in continuations)
            best = min(best, candidate)
            if best == (1, 1):
                break
        return best

    @lru_cache(maxsize=65_536)
    def least_cost(pool: int, choices: tuple[int, ...], steps: int, limit: int) -> tuple[int, int] | None:
        if pool.bit_count() <= limit:
            return 0, 0
        if steps <= 0:
            return None
        best = None
        for probe in choices:
            branches = split(pool, probe)
            if len(branches) <= 1:
                continue
            then = tuple(index for index in choices if index != probe)
            continuations = [least_cost(branch, then, steps - 1, limit) for branch in branches]
            if any(result is None for result in continuations):
                continue
            costs_and_steps = [result for result in continuations if result is not None]
            candidate = (costs[probe] + max(cost for cost, _ in costs_and_steps),
                         1 + max(used for _, used in costs_and_steps))
            best = candidate if best is None else min(best, candidate)
        return best

    scores = {}
    try:
        for first, branches in partitions.items():
            then = tuple(index for index in available if index != first)
            left = None if budget is None else budget - costs[first]
            if depth == 1 or immediate[first] == 1 or not then:
                scores[first] = immediate[first], 1
                continue
            continuations = [solve(branch, then, left, depth - 1) for branch in branches]
            scores[first] = max(count for count, _ in continuations), 1 + max(used for _, used in continuations)
    finally:
        solve.cache_clear()
    if not minimize_cost:
        return scores, {}

    # Use the global remainder bound on every branch. Solving a small branch
    # further than that bound could spend resources without improving the plan.
    limit = min(remainder for remainder, _ in scores.values())
    priced = {}
    counts = {}
    try:
        for first, branches in partitions.items():
            if scores[first][0] != limit:
                continue
            then = tuple(index for index in available if index != first)
            continuations = [least_cost(branch, then, depth - 1, limit) for branch in branches]
            if any(result is None for result in continuations):
                continue
            costs_and_steps = [result for result in continuations if result is not None]
            priced[first] = costs[first] + max(cost for cost, _ in costs_and_steps)
            counts[first] = 1 + max(used for _, used in costs_and_steps)
    except _PolicyBudgetExhausted:
        return scores, {}
    finally:
        least_cost.cache_clear()
    return {index: (remainder, counts.get(index, steps)) for index, (remainder, steps) in scores.items()}, priced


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
    minimum_plan_cost: int | None = None


@dataclass(frozen=True, slots=True)
class ProcedureObservationPool:
    """Predictions for the same closed pool can be reused across observations."""

    rows: tuple[tuple[SemanticValue, ...], ...]
    hypotheses: tuple[tuple[tuple[SemanticValue, ...], Program], ...]
    evaluated: int
    complete: bool
    required: tuple[tuple[int, SemanticValue], ...] = ()

    def choose(
        self, support: tuple[TaskInstance, ...], *, observations_left: int = 1,
        probe_costs: tuple[int, ...] | None = None, observation_budget: int | None = None,
    ) -> ObservationChoice:
        if type(observations_left) is not int or not 1 <= observations_left <= _MAX_ROWS:
            raise ValueError("the observation horizon must fit the bounded probe pool")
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
        if any(normalized.get(self.rows[i]) != value for i, value in self.required):
            raise ValueError("support must preserve every observation used to restrict the pool")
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
        informative = {index: parts for index, parts in partitions.items() if len(parts) > 1}
        if not informative and self.complete:
            return ObservationChoice(
                None, len(viable), None, None, self.evaluated, True,
                observation_budget=observation_budget,
            )
        options = informative or partitions
        complete_plan = True
        try:
            scores, priced = _observation_policy(
                options, costs, budget=observation_budget, depth=observations_left, immediate=immediate,
                minimize_cost=probe_costs is not None or observation_budget is not None,
            )
        except _PolicyBudgetExhausted:
            complete_plan = False
            scores = {index: (immediate[index], 1) for index in options}
            priced = {}
        index = min(priced or options, key=lambda position: (
            scores[position][0], priced.get(position, 0), immediate[position], costs[position], position,
        ))
        worst_after_plan, planned = scores[index]
        return ObservationChoice(
            self.rows[index], len(viable), immediate[index], None, self.evaluated, self.complete,
            planned, worst_after_plan, complete_plan,
            probe_cost=costs[index] if probe_costs is not None or observation_budget is not None else None,
            observation_budget=observation_budget,
            minimum_plan_cost=priced.get(index) if self.complete else None,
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
    required: tuple[TaskInstance, ...] = (),
) -> ProcedureObservationPool:
    """Enumerate the grammar on the pool, optionally conditional on fixed observations.

    Only the last frontier can be rejected after a single contradiction.
    A failing intermediate may still be part of a consistent calculation.
    """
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
    if len(required) > len(rows):
        raise ValueError("too many required observations")
    fixed = {rows.index(_inputs(item.inputs)): normalize_semantic_value(item.output) for item in required}
    if len(fixed) != len(required) or len({type(value) for value in fixed.values()}) > 1:
        raise ValueError("required observations need distinct rows and one output type")
    check_first = (*fixed, *(i for i in range(len(rows)) if i not in fixed))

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
    for level in range(depth):
        end = len(bank)
        last = bool(fixed) and level == depth - 1
        for primitive in PRIMITIVES:
            for positions in _new_arguments(
                primitive.arity, start, end, commutative=primitive.commutative_on_exact_values,
            ):
                if len(bank) >= _MAX_VECTOR_COUNT or (not last and evaluated + len(rows) > fuel):
                    complete = False
                    break
                values = [_UNDEFINED] * len(rows)
                for index in check_first:
                    if evaluated == fuel:
                        complete = False
                        break
                    evaluated += 1
                    args = tuple(bank[position][0][index] for position in positions)
                    value = _UNDEFINED if any(arg is _UNDEFINED for arg in args) else primitive.fn(*args)
                    if last and index in fixed and value != fixed[index]:
                        break
                    values[index] = value
                if not complete:
                    break
                if last and any(values[i] != expected for i, expected in fixed.items()):
                    continue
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
        and all(values[i] == expected for i, expected in fixed.items())
    )
    return ProcedureObservationPool(rows, hypotheses, evaluated, complete, tuple(fixed.items()))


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
