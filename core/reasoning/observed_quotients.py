"""Exact prediction for ratios of affine functions from measured examples.

A fitting quotient defined at the query can be scaled so its denominator
there is one. The observations become linear equalities and finitely many
nonzero obligations. All certificates use the original numeric coordinates.
"""
from __future__ import annotations

from collections.abc import Sequence
from fractions import Fraction
from typing import Any

from core.reasoning.artifact_synthesis import _solve_linear_system
from core.reasoning.observed_affine import _dot


def _perturb(rule: list[Fraction], direction: list[Fraction],
             nonzero: Sequence[Sequence[Fraction]]) -> list[Fraction]:
    """Avoid finitely many forbidden scalars while preserving the equalities."""
    for multiplier in range(1, len(nonzero) + 2):
        candidate = [left + multiplier * right for left, right in zip(rule, direction, strict=True)]
        if all(_dot(row, candidate) != 0 for row in nonzero):
            return candidate
    raise ValueError("The nonzero obligations could not be preserved.")


def predict_observed_affine_quotient(
    *, fields: Sequence[str], rows: Sequence[tuple[Sequence[int | Fraction], int | Fraction]],
    inputs: Sequence[int | Fraction],
) -> dict[str, Any]:
    """Check the affine quotient family, including singularities and rival rules."""
    if (not 1 <= len(inputs) <= 8 or not 1 <= len(rows) <= 24
            or len(fields) != len(inputs) or len(set(fields)) != len(fields)
            or any(type(value) not in (int, Fraction) for value in inputs)
            or any(len(values) != len(inputs) or type(outcome) not in (int, Fraction)
                   or any(type(value) not in (int, Fraction) for value in values) for values, outcome in rows)):
        raise ValueError("Affine quotient observations require exact numeric coordinates and outcomes.")

    points = [tuple(map(Fraction, values)) for values, _ in rows]
    outputs = [Fraction(outcome) for _, outcome in rows]
    query = tuple(map(Fraction, inputs))
    width = len(query) + 1
    zero = [Fraction(0)] * width

    def features(point: Sequence[Fraction]) -> list[Fraction]:
        return [Fraction(1), *point]

    def denominator(point: Sequence[Fraction]) -> list[Fraction]:
        return [*zero, *features(point)]

    query_numerator = [*features(query), *zero]
    matrix = [[*features(point), *(-output * value for value in features(point))]
              for point, output in zip(points, outputs, strict=True)]
    # Normalize the denominator at the requested point, not at an arbitrary
    # coordinate where a valid function might vanish.
    matrix.append(denominator(query))
    targets = [Fraction(0)] * len(rows) + [Fraction(1)]
    columns = [list(column) for column in zip(*matrix, strict=True)]
    homogeneous = [Fraction(0)] * len(targets)
    obligations = [denominator(point) for point in points]
    proof: dict[str, Any] = {
        "status": "unresolved", "family": "exact_affine_quotient", "fields": list(fields),
        "observations": len(rows), "normalization": "denominator_at_query_is_one",
    }
    rule = _solve_linear_system(matrix, targets, 2 * width)
    if rule is None:
        weights = _solve_linear_system([*columns, targets], [*zero, *zero, Fraction(1)], len(targets))
        if weights is None or any(_dot(column, weights) for column in columns) or _dot(targets, weights) != 1:
            raise ValueError("The quotient inconsistency certificate failed replay.")
        return {**proof, "reason": "no_defined_fit", "contradiction_weights": list(map(str, weights))}

    # A particular solution may vanish at an observed point even when a
    # different solution is valid. Repair each nonzero obligation using
    # an exact direction in the homogeneous space.
    for index, obligation in enumerate(obligations):
        if _dot(obligation, rule):
            continue
        direction = _solve_linear_system([*matrix, obligation], [*homogeneous, Fraction(1)], 2 * width)
        if direction is None:
            weights = _solve_linear_system(columns, obligation, len(targets))
            if (weights is None or [_dot(column, weights) for column in columns] != obligation
                    or _dot(targets, weights) != 0):
                raise ValueError("The forced singularity certificate failed replay.")
            return {**proof, "reason": "no_defined_fit", "singular_observation": index,
                    "singularity_weights": list(map(str, weights))}
        rule = _perturb(rule, direction, obligations[:index + 1])

    def value(point: Sequence[Fraction], coefficients: Sequence[Fraction]) -> Fraction | None:
        bottom = _dot(features(point), coefficients[width:])
        return _dot(features(point), coefficients[:width]) / bottom if bottom else None

    def checked(coefficients: Sequence[Fraction]) -> bool:
        return (all(_dot(row, coefficients) == target for row, target in zip(matrix, targets, strict=True))
                and all(value(point, coefficients) == output for point, output in zip(points, outputs, strict=True)))

    if not checked(rule):
        raise ValueError("The affine quotient rule failed replay.")
    prediction = _dot(query_numerator, rule)

    def encoded(coefficients: Sequence[Fraction]) -> dict[str, Any]:
        return {
            "numerator": list(map(str, coefficients[:width])),
            "denominator": list(map(str, coefficients[width:])),
            "prediction": str(_dot(query_numerator, coefficients)),
        }

    weights = _solve_linear_system(columns, query_numerator, len(targets))
    if weights is not None:
        if [_dot(column, weights) for column in columns] != query_numerator or _dot(targets, weights) != prediction:
            raise ValueError("The affine quotient prediction certificate failed replay.")
        # The last row fixes the scale of the rule and is no observation, so it stays whichever one is left out.
        if not all(_solve_linear_system([list(column) for column in zip(*matrix[:i], *matrix[i + 1:], strict=True)],
                                        query_numerator, len(rows)) is not None
                   for i, weight in enumerate(weights[:-1]) if weight):
            return {**proof, "reason": "untested", "untested_prediction": str(prediction), "witness": encoded(rule)}
        return {**proof, "status": "proved", "reason": "consensus", "result": str(prediction),
                "witness": encoded(rule), "observation_weights": list(map(str, weights))}

    direction = _solve_linear_system([*matrix, query_numerator], [*homogeneous, Fraction(1)], 2 * width)
    if direction is None:
        raise ValueError("The quotient ambiguity certificate could not be established.")
    alternative = _perturb(rule, direction, obligations)
    if not checked(alternative) or _dot(query_numerator, alternative) == prediction:
        raise ValueError("The alternative quotient rule failed replay.")

    # Along a line from an observed point to the query, disagreement has
    # a nonzero quadratic cross-product. Each denominator is linear.
    # At most four interior points are forbidden by these three polynomials.
    for step in range(1, 6):
        at = Fraction(step, 6)
        probe = tuple(left + at * (right - left) for left, right in zip(points[0], query, strict=True))
        readings = [value(probe, coefficients) for coefficients in (rule, alternative)]
        if probe in points or None in readings or readings[0] == readings[1]:
            continue
        return {**proof, "reason": "ambiguous", "witnesses": [encoded(rule), encoded(alternative)],
                "proposed_observation": {"fields": list(fields), "inputs": list(map(str, probe)),
                                         "predictions": list(map(str, readings))}}
    raise ValueError("The quotient distinguishing measurement failed replay.")
