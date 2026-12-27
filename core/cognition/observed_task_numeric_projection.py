"""Fit a one-split evaluator to measured scalars, validating on whole traces."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
from math import isfinite
from typing import Any


def measured_number(value: Any) -> Fraction | None:
    if type(value) is int:
        return Fraction(value)
    if type(value) is float and isfinite(value):
        return Fraction(str(value))
    return None


@dataclass(frozen=True, slots=True)
class NumericProjection:
    path: tuple[str, ...]
    split: Fraction
    lower: Fraction
    upper: Fraction


@dataclass(frozen=True, slots=True)
class _Fit:
    split: Fraction
    lower: Fraction
    upper: Fraction
    left: Fraction
    right: Fraction

    def predict(self, value: Fraction) -> Fraction:
        return self.right if value > self.split else self.left


def _fit(observations: list[tuple[Fraction, tuple[int, ...]]]) -> _Fit | None:
    """Find the least-squares split by scanning distinct measurements once."""
    totals: dict[Fraction, int] = defaultdict(int)
    counts: dict[Fraction, int] = defaultdict(int)
    for value, outcomes in observations:
        totals[value] += sum(outcomes)
        counts[value] += len(outcomes)
    points = sorted(totals)
    if len(points) < 2:
        return None
    total, count = sum(totals.values()), sum(counts.values())
    left_sum = left_count = 0
    best = None
    result = None
    for left, right in zip(points, points[1:]):
        left_sum += totals[left]
        left_count += counts[left]
        right_sum, right_count = total - left_sum, count - left_count
        explained = Fraction(left_sum**2, left_count) + Fraction(right_sum**2, right_count)
        if best is None or explained > best:
            best = explained
            result = _Fit((left + right) / 2, points[0], points[-1],
                          Fraction(left_sum, left_count), Fraction(right_sum, right_count))
    return result


def fit_checked_numeric_projection(
    path: tuple[str, ...], values: dict[str, Fraction], traces: list[dict[str, tuple[int, ...]]],
) -> tuple[NumericProjection, list[Fraction], list[int]] | None:
    """Refit each fold and credit only predictions inside that fold's measured range."""
    measured = [[(values[reading], outcomes) for reading, outcomes in trace.items()] for trace in traces]
    errors: list[Fraction] = []
    covered: list[int] = []
    for index, held in enumerate(measured):
        training = [row for i, trace in enumerate(measured) if i != index for row in trace]
        fit = _fit(training)
        if fit is None or not held:
            return None
        supported = sum(len(outcomes) for value, outcomes in held if fit.lower <= value <= fit.upper)
        if not supported:
            return None
        # An abstention contributes the control error. It earns no improvement
        # and cannot reduce the denominator by dropping a hard case.
        baseline = Fraction(sum(sum(outcomes) for _, outcomes in training),
                            sum(len(outcomes) for _, outcomes in training))
        error = sum(
            abs(outcome - (fit.predict(value) if fit.lower <= value <= fit.upper else baseline))
            for value, outcomes in held for outcome in outcomes
        )
        errors.append(error / sum(len(outcomes) for _, outcomes in held))
        covered.append(supported)
    fitted = _fit([row for trace in measured for row in trace])
    if fitted is None:
        return None
    return NumericProjection(path, fitted.split, fitted.lower, fitted.upper), errors, covered
