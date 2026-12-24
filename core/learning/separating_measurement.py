"""Propose an informative new measurement for one unresolved input.

A new value is a question only. No instrument is operated and the new
measurement enters the sample only after it is independently supplied.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

from core.learning.active_procedure import _MAX_ROWS, compile_observation_pool
from core.learning.procedure_induction import Program, TaskInstance
from core.learning.semantic_program_ir import MAX_SEMANTIC_SEQUENCE_ITEMS, SemanticValue

_MAX_TRIALS = 12


@dataclass(frozen=True, slots=True)
class SeparatingMeasurement:
    inputs: tuple[SemanticValue, ...]
    witnesses: tuple[tuple[SemanticValue, Program], tuple[SemanticValue, Program]]
    worst_remaining: int
    selected_trial: int


def _variations(value: SemanticValue) -> Iterator[SemanticValue]:
    if type(value) is int:
        # Probe the sign and adjacent points of the integer domain.
        for candidate in (-value, value - 1, value + 1):
            if abs(candidate) < 10**10:
                yield candidate
        return
    if value:
        # Preserve the observed alphabet. Order and multiplicity can vary
        # independently of the values that the observer supplied.
        yield value[::-1]
        yield value[1:] + value[:1]
        yield value[-1:] + value[:-1]
        for i in range(len(value) - 1):
            if value[i] != value[i + 1]:
                yield (*value[:i], value[i + 1], value[i], *value[i + 2:])
        if len(value) < MAX_SEMANTIC_SEQUENCE_ITEMS:
            yield value + value[:1]
        if len(value) > 1:
            yield value[:-1]


def separating_measurement(
    rows: tuple[TaskInstance, ...], inputs: tuple[SemanticValue, ...], *,
    predictions: frozenset[SemanticValue], depth: int,
) -> SeparatingMeasurement | None:
    """Minimize the largest number of surviving target answers over a bounded neighborhood.

    Recompile with one extra input at a time. Two programs collapsed together
    on the original data may behave differently here. A rule undefined on a
    different proposed input must not disappear from this trial.
    """
    if len(inputs) != 1 or len(predictions) < 2 or not rows or len(rows) + 2 > _MAX_ROWS:
        return None
    observed = tuple(row.inputs for row in rows)
    seen = {*observed, inputs}
    if len(seen) != len(rows) + 1:
        return None
    best = None
    trials = 0
    for (value,) in (inputs, *observed):
        for changed in _variations(value):
            probe = (changed,)
            if probe in seen:
                continue
            if trials >= _MAX_TRIALS:
                return best
            trials += 1
            seen.add(probe)
            pool = compile_observation_pool((*observed, inputs, probe), depth=depth)
            if not pool.complete:
                continue
            branches: dict[SemanticValue, dict[SemanticValue, Program]] = {}
            for values, program in pool.hypotheses:
                if (type(values[0]) is type(rows[0].output)
                        and all(values[i] == row.output for i, row in enumerate(rows))):
                    branches.setdefault(values[-1], {})[values[-2]] = program
            if len(branches) < 2 or frozenset(y for branch in branches.values() for y in branch) != predictions:
                continue
            worst = max(map(len, branches.values()))
            if worst >= len(predictions) or (best and best.worst_remaining <= worst):
                continue
            first_branch = next(iter(branches))
            first = next(iter(branches[first_branch].items()))
            second = next((pair for result, branch in branches.items() if result != first_branch
                           for pair in branch.items() if pair[0] != first[0]), None)
            if second is None:
                continue
            best = SeparatingMeasurement(probe, (first, second), worst, trials)
            if worst == 1:
                return best
    return best
