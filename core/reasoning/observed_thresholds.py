"""Bound threshold predictions from observations with explicit outcome labels."""

from __future__ import annotations

from collections.abc import Sequence
from fractions import Fraction
from typing import Any


def _distinguishing_reading(
    fields: Sequence[str], rows: Sequence[tuple[Sequence[int | Fraction], bool]],
    inputs: Sequence[int | Fraction], rules: Sequence[dict[str, Any]],
) -> dict[str, Any] | None:
    seen = {tuple(values) for values, _ in rows} | {tuple(inputs)}
    positions = [fields.index(rule["field"]) for rule in rules]
    for observed, _ in rows:
        for index, value in enumerate(inputs):
            point = (*observed[:index], value, *observed[index + 1:])
            if point in seen:
                continue
            seen.add(point)
            predictions = [
                rule["sign"] * point[position] >= rule["cutoff"]
                for position, rule in zip(positions, rules, strict=True)
            ]
            if predictions[0] != predictions[1]:
                return {"fields": list(fields), "inputs": list(point), "predictions": predictions}
    return None


def predict_observed_threshold(
    *, fields: Sequence[str], rows: Sequence[tuple[Sequence[int | Fraction], bool]], inputs: Sequence[int | Fraction],
) -> dict[str, Any]:
    """Check all integer cutoffs on a single input, with either orientation."""
    numeric = (int, Fraction)
    if (not fields or len(fields) != len(inputs) or len(set(fields)) != len(fields)
            or len(rows) > 24 or len(inputs) > 8
            or any(type(value) not in numeric for value in inputs)
            or any(len(values) != len(inputs) or type(outcome) is not bool
                   or any(type(value) not in numeric for value in values) for values, outcome in rows)):
        raise ValueError("Threshold observations require fixed exact numeric inputs and Boolean outcomes.")
    rational = any(type(value) is Fraction for value in inputs) or any(
        type(value) is Fraction for values, _ in rows for value in values
    )
    evidence: dict[str, Any] = {
        "status": "unresolved", "family": "single_rational_cutoff" if rational else "single_integer_cutoff",
        "observations": len(rows), "thresholds": [], "witnesses": [],
    }
    supported = [values for values, outcome in rows if outcome]
    rejected = [values for values, outcome in rows if not outcome]
    if not supported or not rejected:
        return {**evidence, "reason": "missing_outcome"}
    witnesses = {}
    for index, field in enumerate(fields):
        for sign in (1, -1):
            # True iff sign*x >= cutoff. Integer observations give a closed
            # interval. On the rationals, the rejected maximum is excluded.
            rejected_max = max(sign * values[index] for values in rejected)
            lower = rejected_max if rational else 1 + rejected_max
            upper = min(sign * values[index] for values in supported)
            if lower > upper or (rational and lower == upper):
                continue
            interval = {"field": field, "sign": sign, "lower": lower, "upper": upper}
            value = sign * inputs[index]
            first = lower
            if rational:
                interval["lower_open"] = True
                edge = min(value, upper) if value > lower else upper
                first = (Fraction(lower) + Fraction(edge)) / 2
            evidence["thresholds"].append(interval)
            for cutoff in (first, upper):
                output = value >= cutoff
                if output not in witnesses:
                    if any((sign * values[index] >= cutoff) != observed for values, observed in rows):
                        raise ValueError("A threshold witness failed observation replay.")
                    witnesses[output] = {"field": field, "sign": sign, "cutoff": cutoff, "prediction": output}
    evidence["witnesses"] = list(witnesses.values())
    if not witnesses:
        return {**evidence, "reason": "no_fit"}
    if len(witnesses) > 1:
        probe = _distinguishing_reading(fields, rows, inputs, evidence["witnesses"])
        if probe is not None:
            evidence["proposed_observation"] = probe
        return _json_result({**evidence, "reason": "ambiguous"})
    (result,) = witnesses
    return _json_result({**evidence, "status": "proved", "reason": "consensus", "result": result})

def _json_result(value: Any) -> Any:
    """Keep rational witnesses exact in persisted evidence."""
    if isinstance(value, Fraction):
        return str(value)
    if isinstance(value, dict):
        return {key: _json_result(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_result(item) for item in value]
    return value
