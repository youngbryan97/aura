"""Propose an informative new measurement for an unresolved prediction.

A new value is a question only. No instrument is operated and the new
measurement enters the sample only after it is independently supplied.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from itertools import islice, zip_longest
from typing import Any

from core.learning.active_procedure import _MAX_ROWS, compile_observation_pool
from core.learning.procedure_induction import Program, TaskInstance
from core.learning.semantic_program_ir import MAX_SEMANTIC_PROGRAM_INPUTS, MAX_SEMANTIC_SEQUENCE_ITEMS, SemanticValue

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


def _neighborhood(
    inputs: tuple[SemanticValue, ...], observed: tuple[tuple[SemanticValue, ...], ...],
) -> Iterator[tuple[SemanticValue, ...]]:
    """Prefer recombinations of known settings, then change one field at a time."""
    seen = {*observed, inputs}
    if len(inputs) > 1:
        for row in observed:
            for index, value in enumerate(inputs):
                probe = (*row[:index], value, *row[index + 1:])
                if probe not in seen:
                    seen.add(probe)
                    yield probe
    # Interleave variations so a long list cannot consume the entire
    # budget before another field gets a turn. None is never an input.
    for row in (inputs, *observed):
        for changes in zip_longest(*map(_variations, row)):
            for index, changed in enumerate(changes):
                if changed is None:
                    continue
                probe = (*row[:index], changed, *row[index + 1:])
                if probe not in seen:
                    seen.add(probe)
                    yield probe


def separating_measurement(
    rows: tuple[TaskInstance, ...], inputs: tuple[SemanticValue, ...], *,
    predictions: frozenset[SemanticValue], depth: int,
) -> SeparatingMeasurement | None:
    """Minimize the largest number of surviving target answers over a bounded neighborhood.

    Recompile with one extra input at a time. Two programs collapsed together
    on the original data may behave differently here. A rule undefined on a
    different proposed input must not disappear from this trial.
    """
    if not 1 <= len(inputs) <= MAX_SEMANTIC_PROGRAM_INPUTS or len(predictions) < 2 or not rows or len(rows) + 2 > _MAX_ROWS:
        return None
    observed = tuple(row.inputs for row in rows)
    signature = tuple(map(type, inputs))
    if (len({*observed, inputs}) != len(rows) + 1 or any(kind not in (int, tuple) for kind in signature)
            or any(tuple(map(type, row)) != signature for row in observed)):
        return None
    best = None
    for trial, probe in enumerate(islice(_neighborhood(inputs, observed), _MAX_TRIALS), 1):
        pool = compile_observation_pool((*observed, inputs, probe), depth=depth, required=rows)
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
        best = SeparatingMeasurement(probe, (first, second), worst, trial)
        if worst == 1:
            return best
    return best


def pairwise_suggestion(
    observations: tuple[TaskInstance, ...], fields: tuple[str, ...], inputs: tuple[SemanticValue, ...],
    pair: tuple[tuple[SemanticValue, Program], tuple[SemanticValue, Program]], source: str, evidence: dict[str, Any],
) -> str:
    """Compare just the two witnesses when the pool does not justify a global question."""
    from core.learning.observed_procedure import _check
    from core.learning.semantic_program_ir import semantic_value_to_json

    first, second = pair
    seen = {row.inputs for row in observations} | {inputs}
    for row in observations:
        for index, value in enumerate(inputs):
            probe = (*row.inputs[:index], value, *row.inputs[index + 1:])
            if probe in seen:
                continue
            seen.add(probe)
            values = [program.run(probe) for _, program in (first, second)]
            if any(type(output) is not type(first[0]) for output in values) or values[0] == values[1]:
                continue
            checked = [_check(program, probe, source) for _, program in (first, second)]
            evidence["proposed_observation"] = {
                "fields": list(fields), "inputs": [semantic_value_to_json(item) for item in probe],
                "predictions": [semantic_value_to_json(result) for result, _ in checked],
                "execution_receipts": [receipt for _, receipt in checked],
            }
            settings = ", ".join(
                f"{label} = {semantic_value_to_json(v)}" for label, v in zip(fields, probe, strict=True)
            )
            return f" A new observation with {settings} would distinguish these two rules."
    return ""
