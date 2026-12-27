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
) -> tuple[NumericProjection, list[Fraction]] | None:
    """Refit the split with each entire trace held out, then fit on all training traces."""
    measured = [[(values[reading], outcomes) for reading, outcomes in trace.items()] for trace in traces]
    errors: list[Fraction] = []
    for index, held in enumerate(measured):
        fit = _fit([row for i, trace in enumerate(measured) if i != index for row in trace])
        if fit is None or not held:
            return None
        error = sum(abs(outcome - fit.predict(value)) for value, outcomes in held for outcome in outcomes)
        errors.append(error / sum(len(outcomes) for _, outcomes in held))
    fitted = _fit([row for trace in measured for row in trace])
    if fitted is None:
        return None
    return NumericProjection(path, fitted.split, fitted.lower, fitted.upper), errors
