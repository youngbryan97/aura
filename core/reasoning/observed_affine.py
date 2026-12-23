"""Exact polynomial predictions from finite numeric observations."""

from __future__ import annotations

from collections.abc import Sequence
from fractions import Fraction
from itertools import combinations_with_replacement
from math import comb, prod
from typing import Any

from core.reasoning.artifact_synthesis import _solve_linear_system

_MAX_TERMS = 64


def _dot(left: Sequence[Fraction], right: Sequence[Fraction]) -> Fraction:
    return sum((a * b for a, b in zip(left, right, strict=True)), Fraction(0))


def _features(point: Sequence[Fraction], terms: Sequence[tuple[int, ...]]) -> list[Fraction]:
    return [prod((point[index] for index in term), start=Fraction(1)) for term in terms]


def predict_observed_affine(
    *, fields: Sequence[str], rows: Sequence[tuple[Sequence[int | Fraction], int | Fraction]],
    inputs: Sequence[int | Fraction],
) -> dict[str, Any]:
    """Check every affine rule, retaining the exact coefficients and witnesses."""
    return predict_observed_polynomial(fields=fields, rows=rows, inputs=inputs, max_degree=1)


def predict_observed_polynomial(
    *, fields: Sequence[str], rows: Sequence[tuple[Sequence[int | Fraction], int | Fraction]],
    inputs: Sequence[int | Fraction], max_degree: int = 3,
) -> dict[str, Any]:
    """Find the lowest checked degree that fits, then certify its prediction."""
    if (not 1 <= len(inputs) <= 8 or not 1 <= len(rows) <= 24
            or len(fields) != len(inputs) or len(set(fields)) != len(fields)
            or type(max_degree) is not int or not 1 <= max_degree <= 3
            or any(type(value) not in (int, Fraction) for value in inputs)
            or any(len(values) != len(inputs) or type(outcome) not in (int, Fraction)
                   or any(type(value) not in (int, Fraction) for value in values) for values, outcome in rows)):
        raise ValueError("Polynomial observations need exact numeric inputs and outcomes within the checked degree bounds.")

    points = [tuple(map(Fraction, values)) for values, _ in rows]
    outputs = [Fraction(outcome) for _, outcome in rows]
    query = tuple(map(Fraction, inputs))
    refuted = []
    for degree in range(1, max_degree + 1):
        if comb(len(query) + degree, degree) > _MAX_TERMS:
            break
        terms = [term for order in range(degree + 1)
                 for term in combinations_with_replacement(range(len(query)), order)]
        matrix = [_features(point, terms) for point in points]
        target = _features(query, terms)
        columns = [list(column) for column in zip(*matrix, strict=True)]
        width = len(target)
        proof: dict[str, Any] = {
            "status": "unresolved",
            "family": "exact_affine" if degree == 1 else "exact_polynomial",
            "degree": degree, "fields": list(fields),
            "terms": [list(term) for term in terms], "observations": len(rows),
        }
        if refuted:
            proof["lower_degree_contradictions"] = list(refuted)
        coefficients = _solve_linear_system(matrix, outputs, width)
        if coefficients is not None:
            return _checked_prediction(proof, matrix, columns, outputs, target, coefficients,
                                       points, query, terms, degree)

        # A combination with zero feature vector and unit output proves
        # inconsistency for every set of coefficients of this degree.
        witness = _solve_linear_system([*columns, outputs], [Fraction(0)] * width + [Fraction(1)], len(rows))
        if witness is None or any(_dot(column, witness) for column in columns) or _dot(outputs, witness) != 1:
            raise ValueError("The inconsistency certificate failed replay.")
        proof.update(reason="no_fit", contradiction_weights=list(map(str, witness)))
        refuted.append({"degree": degree, "terms": proof["terms"], "weights": proof["contradiction_weights"]})

    # Degree one fits the term budget for every admitted input arity.
    return proof


def _checked_prediction(
    proof: dict[str, Any], matrix: list[list[Fraction]], columns: list[list[Fraction]],
    outputs: list[Fraction], target: list[Fraction], coefficients: list[Fraction],
    points: list[tuple[Fraction, ...]], query: tuple[Fraction, ...],
    terms: list[tuple[int, ...]], degree: int,
) -> dict[str, Any]:
    if any(_dot(row, coefficients) != outcome for row, outcome in zip(matrix, outputs, strict=True)):
        raise ValueError("The polynomial rule failed replay.")

    weights = _solve_linear_system(columns, target, len(outputs))
    predicted = _dot(target, coefficients)
    if weights is not None:
        if [_dot(column, weights) for column in columns] != target or _dot(outputs, weights) != predicted:
            raise ValueError("The polynomial prediction certificate failed replay.")
        return {**proof, "status": "proved", "reason": "consensus", "result": str(predicted),
                "coefficients": list(map(str, coefficients)), "observation_weights": list(map(str, weights))}

    # Change the rule along a direction that vanishes on every observation
    # but changes the requested value by one.
    delta = _solve_linear_system([*matrix, target], [Fraction(0)] * len(outputs) + [Fraction(1)], len(target))
    if delta is None:
        raise ValueError("The polynomial ambiguity certificate could not be established.")
    alternative = [left + right for left, right in zip(coefficients, delta, strict=True)]
    second = _dot(target, alternative)
    if second == predicted or any(_dot(row, alternative) != outcome
                                  for row, outcome in zip(matrix, outputs, strict=True)):
        raise ValueError("The alternative polynomial rule failed replay.")

    # Along the line to the query the difference is a nonzero polynomial
    # of degree at most d. It has at most d roots, so d+1 interior rational
    # points contain a distinguishing measurement.
    for at in (Fraction(1, 2), *(Fraction(i, degree + 2) for i in range(1, degree + 2))):
        probe = tuple(left + at * (right - left) for left, right in zip(points[0], query, strict=True))
        features = _features(probe, terms)
        probe_values = [_dot(features, rule) for rule in (coefficients, alternative)]
        if probe in points or probe == query or probe_values[0] == probe_values[1]:
            continue
        return {**proof, "reason": "ambiguous", "witnesses": [
            {"coefficients": list(map(str, coefficients)), "prediction": str(predicted)},
            {"coefficients": list(map(str, alternative)), "prediction": str(second)},
        ], "proposed_observation": {
            "fields": proof["fields"], "inputs": list(map(str, probe)), "predictions": list(map(str, probe_values)),
        }}
    raise ValueError("The discriminating measurement failed replay.")
