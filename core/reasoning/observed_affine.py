"""Exact polynomial predictions from finite numeric observations."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from fractions import Fraction
from itertools import combinations_with_replacement
from math import comb, lcm, prod
from typing import Any

from core.reasoning.artifact_synthesis import _solve_linear_system

_MAX_TERMS = 64


def _dot(left: Sequence[Fraction], right: Sequence[Fraction]) -> Fraction:
    return sum((a * b for a, b in zip(left, right, strict=True)), Fraction(0))


def _features(point: Sequence[Fraction], terms: Sequence[tuple[int, ...]]) -> list[Fraction]:
    return [prod((point[index] for index in term), start=Fraction(1)) for term in terms]


def stands_without_any_one(rows: list[list[Fraction]], target: list[Fraction], weights: Sequence[Fraction]) -> bool:
    """Whether the observations still decide the requested value with any one of them left out.

    A rule with as many free numbers as there are observations fits whatever was
    observed. MEASURED 23 December 2026 on outcomes drawn at random, which follow no
    rule: four cases of one quantity were given a cubic, and an answer called proved,
    200 times out of 200. One spare observation somewhere is not enough either. Where
    most cases hold one quantity still, it tests the others and leaves that one
    untested: ten answers in 2,400 were wrong that way.
    """
    return all(_solve_linear_system([list(column) for column in zip(*rows[:index], *rows[index + 1:], strict=True)],
                                    target, len(rows) - 1) is not None
               for index, weight in enumerate(weights) if weight) if len(rows) > 1 else False


def _rival_with_fewer_numbers(
    points: Sequence[tuple[Fraction, ...]], outputs: list[Fraction], query: tuple[Fraction, ...], predicted: Fraction,
) -> tuple[tuple[int, ...], list[Fraction]] | None:
    """One product of two quantities, scaled and shifted, that fits every observation and gives another value.

    It has two numbers of its own, and a weighted sum of two or more quantities has at
    least three. Four or five cases can lie on both.
    """
    if len(query) < 2:
        return None
    for term in combinations_with_replacement(range(len(query)), 2):
        shape = [(), term]
        rule = _solve_linear_system([_features(point, shape) for point in points], outputs, 2)
        if rule is not None and _dot(_features(query, shape), rule) != predicted:
            return term, rule
    return None


def cases_beside(points: Sequence[tuple[Fraction, ...]], query: tuple[Fraction, ...]) -> Iterator[tuple[Fraction, ...]]:
    """Cases to measure next: one quantity changed at a time, on both sides of the requested case, the nearest first.

    They used to lie between a case already seen and the requested one, so all of them fell short of it, and a rule that bent
    in the part left over was missed. MEASURED 23 December 2026 on made-up rules of other shapes, with every case she asked for
    given: 43 of the 289 values she called settled were wrong. The step is an eighth of what that quantity has ranged over.
    It is taken in the finest parts that quantity has been seen in: whole numbers stay whole, halves stay halves. One seen with one
    sign keeps it.

    An eighth of a range is a finer part than any seen, so each case asked for was finer than the last. The same day, on 4,000 rules, one
    reached 1317/256, and the outcome there had more digits than she reads.
    """
    seen = [*points, query]

    def on_the_line(index: int) -> int:
        return sum(all(a == b for i, (a, b) in enumerate(zip(point, query, strict=True)) if i != index) for point in points)

    # Cases that differ in the same one quantity build on each other, so the quantity that has the most of them goes on.
    for index in sorted(range(len(query)), key=lambda index: -on_the_line(index)):
        values = [point[index] for point in seen]
        step = (max(values) - min(values)) / 8
        parts = 1 if step >= 1 else lcm(*(value.denominator for value in values))
        step = Fraction(max(1, round(step * parts)), parts)
        for away in range(1, 13):
            for side in (-1, 1):
                value = query[index] + side * away * step
                if (min(values) > 0 and value <= 0) or (min(values) >= 0 and value < 0) or (max(values) < 0 and value >= 0):
                    continue
                probe = (*query[:index], value, *query[index + 1:])
                if probe not in points:
                    yield probe


def _case_that_would_test(
    matrix: list[list[Fraction]], target: list[Fraction], weights: Sequence[Fraction], coefficients: Sequence[Fraction],
    points: Sequence[tuple[Fraction, ...]], query: tuple[Fraction, ...], terms: Sequence[tuple[int, ...]],
) -> dict[str, Any] | None:
    """A new case after which no single observation decides the answer, and what the rule expects of it. Where one more is not enough, the
    nearest that tells her something the observations do not, as the first of several.

    Written as a sum of the observations, a case that nears the requested one
    comes to weigh each of them as the requested one does. Each weight that must
    not vanish is a nonzero polynomial along the way, so only a few cases fail.
    """
    first = None
    for probe in cases_beside(points, query):
        features = _features(probe, terms)
        if stands_without_any_one([*matrix, features], target, [*weights, Fraction(0)]):
            return {"inputs": list(map(str, probe)), "predictions": [str(_dot(features, coefficients))]}
        if first is None and _solve_linear_system([list(column) for column in zip(*matrix, strict=True)], features, len(matrix)) is None:
            first = {"inputs": list(map(str, probe)), "predictions": [], "first_of_several": True}
    return first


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
        if not stands_without_any_one(matrix, target, weights):
            probe = _case_that_would_test(matrix, target, weights, coefficients, points, query, terms)
            return {**proof, "reason": "untested", "untested_prediction": str(predicted),
                    "coefficients": list(map(str, coefficients)),
                    **({"proposed_observation": {"fields": proof["fields"], **probe}} if probe else {})}
        rival = _rival_with_fewer_numbers(points, outputs, query, predicted) if degree == 1 else None
        if rival is not None:
            term, (shift, scale) = rival
            return _two_rules({**proof, "terms": [*proof["terms"], list(term)], "rival_product": list(term)},
                              [*coefficients, Fraction(0)], [shift, *([Fraction(0)] * len(query)), scale],
                              points, query, [*terms, term], 2)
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

    return _two_rules(proof, coefficients, alternative, points, query, terms, degree)


def _two_rules(
    proof: dict[str, Any], coefficients: list[Fraction], alternative: list[Fraction],
    points: list[tuple[Fraction, ...]], query: tuple[Fraction, ...], terms: list[tuple[int, ...]], degree: int,
) -> dict[str, Any]:
    """Both rules, what each gives here, and a case they disagree on."""
    target = _features(query, terms)
    predicted, second = _dot(target, coefficients), _dot(target, alternative)
    # Along any line through the query the difference is a nonzero polynomial
    # of degree at most d. It has at most d roots, and more than d+1 new cases
    # lie on each line, so one of them tells the two rules apart.
    for probe in cases_beside(points, query):
        features = _features(probe, terms)
        probe_values = [_dot(features, rule) for rule in (coefficients, alternative)]
        if probe_values[0] == probe_values[1]:
            continue
        return {**proof, "reason": "ambiguous", "witnesses": [
            {"coefficients": list(map(str, coefficients)), "prediction": str(predicted)},
            {"coefficients": list(map(str, alternative)), "prediction": str(second)},
        ], "proposed_observation": {
            "fields": proof["fields"], "inputs": list(map(str, probe)), "predictions": list(map(str, probe_values)),
        }}
    raise ValueError("The discriminating measurement failed replay.")
