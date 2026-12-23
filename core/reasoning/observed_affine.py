"""Exact affine predictions from finite numeric observations."""

from __future__ import annotations

from collections.abc import Sequence
from fractions import Fraction
from typing import Any

from core.reasoning.artifact_synthesis import _solve_linear_system


def _dot(left: Sequence[Fraction], right: Sequence[Fraction]) -> Fraction:
    return sum((a * b for a, b in zip(left, right, strict=True)), Fraction(0))


def predict_observed_affine(
    *, fields: Sequence[str], rows: Sequence[tuple[Sequence[int | Fraction], int | Fraction]],
    inputs: Sequence[int | Fraction],
) -> dict[str, Any]:
    """Derive a consensus value, a counterexample, or an inconsistency certificate."""
    if (not 1 <= len(inputs) <= 8 or not 1 <= len(rows) <= 24
            or len(fields) != len(inputs) or len(set(fields)) != len(fields)
            or any(type(value) not in (int, Fraction) for value in inputs)
            or any(len(values) != len(inputs) or type(outcome) not in (int, Fraction)
                   or any(type(value) not in (int, Fraction) for value in values) for values, outcome in rows)):
        raise ValueError("Affine observations need exact numeric inputs and outcomes.")

    matrix = [[Fraction(1), *map(Fraction, values)] for values, _ in rows]
    outcomes = [Fraction(outcome) for _, outcome in rows]
    target = [Fraction(1), *map(Fraction, inputs)]
    columns = [list(column) for column in zip(*matrix, strict=True)]
    width = len(target)

    proof: dict[str, Any] = {"status": "unresolved", "family": "exact_affine", "fields": list(fields),
                             "observations": len(rows)}
    coefficients = _solve_linear_system(matrix, outcomes, width)
    if coefficients is None:
        # A linear combination with zero input and unit output proves no
        # affine rule fits these observations.
        witness = _solve_linear_system([*columns, outcomes], [Fraction(0)] * width + [Fraction(1)], len(rows))
        if witness is None or any(_dot(column, witness) for column in columns) or _dot(outcomes, witness) != 1:
            raise ValueError("The inconsistency certificate failed replay.")
        return {**proof, "reason": "no_fit", "contradiction_weights": list(map(str, witness))}
    if any(_dot(row, coefficients) != outcome for row, outcome in zip(matrix, outcomes, strict=True)):
        raise ValueError("The affine rule failed replay.")

    weights = _solve_linear_system(columns, target, len(rows))
    predicted = _dot(target, coefficients)
    if weights is not None:
        if [_dot(column, weights) for column in columns] != target or _dot(outcomes, weights) != predicted:
            raise ValueError("The affine prediction certificate failed replay.")
        return {**proof, "status": "proved", "reason": "consensus", "result": str(predicted),
                "coefficients": list(map(str, coefficients)), "observation_weights": list(map(str, weights))}

    # Change the rule along a direction that vanishes on every observation
    # but changes the requested value by one.
    delta = _solve_linear_system([*matrix, target], [Fraction(0)] * len(rows) + [Fraction(1)], width)
    if delta is None:
        raise ValueError("The affine ambiguity certificate could not be established.")
    alternative = [left + right for left, right in zip(coefficients, delta, strict=True)]
    second = _dot(target, alternative)
    if second == predicted or any(_dot(row, alternative) != outcome
                                  for row, outcome in zip(matrix, outcomes, strict=True)):
        raise ValueError("The alternative affine rule failed replay.")
    # Every observed point has zero change along delta. The midpoint
    # between one observation and the query therefore has a nonzero
    # change of one half. It cannot coincide with any observed point.
    probe = [(left + right) / 2 for left, right in zip(matrix[0], target, strict=True)]
    probe_values = [_dot(probe, rule) for rule in (coefficients, alternative)]
    if probe in matrix or probe == target or probe_values[0] == probe_values[1]:
        raise ValueError("The discriminating measurement failed replay.")
    return {**proof, "reason": "ambiguous", "witnesses": [
        {"coefficients": list(map(str, coefficients)), "prediction": str(predicted)},
        {"coefficients": list(map(str, alternative)), "prediction": str(second)},
    ], "proposed_observation": {
        "fields": list(fields), "inputs": list(map(str, probe[1:])), "predictions": list(map(str, probe_values)),
    }}
