"""Bound threshold predictions from observations with explicit outcome labels."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any


def _distinguishing_reading(
    fields: Sequence[str], rows: Sequence[tuple[Sequence[int], bool]],
    inputs: Sequence[int], rules: Sequence[dict[str, Any]],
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
    *, fields: Sequence[str], rows: Sequence[tuple[Sequence[int], bool]], inputs: Sequence[int],
) -> dict[str, Any]:
    """Check all integer cutoffs on a single input, with either orientation."""
    if (not fields or len(fields) != len(inputs) or len(set(fields)) != len(fields)
            or len(rows) > 24 or len(inputs) > 8
            or any(type(value) is not int for value in inputs)
            or any(len(values) != len(inputs) or type(outcome) is not bool
                   or any(type(value) is not int for value in values) for values, outcome in rows)):
        raise ValueError("Threshold observations require fixed integer inputs and Boolean outcomes.")
    evidence: dict[str, Any] = {
        "status": "unresolved", "family": "single_integer_cutoff",
        "observations": len(rows), "thresholds": [], "witnesses": [],
    }
    supported = [values for values, outcome in rows if outcome]
    rejected = [values for values, outcome in rows if not outcome]
    if not supported or not rejected:
        return {**evidence, "reason": "missing_outcome"}
    witnesses = {}
    for index, field in enumerate(fields):
        for sign in (1, -1):
            # True iff sign*x >= cutoff. For every solution the cutoff
            # belongs to this closed interval, tightened by two observations.
            lower = 1 + max(sign * values[index] for values in rejected)
            upper = min(sign * values[index] for values in supported)
            if lower > upper:
                continue
            evidence["thresholds"].append({"field": field, "sign": sign, "lower": lower, "upper": upper})
            value = sign * inputs[index]
            for cutoff in (lower, upper):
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
        return {**evidence, "reason": "ambiguous"}
    (result,) = witnesses
    return {**evidence, "status": "proved", "reason": "consensus", "result": result}
