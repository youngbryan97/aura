"""Fit and test an affine transition law by intervening in a resettable world."""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from core.runtime.chat_delivery_journal import canonical_request_hash


class MotionInvestigation(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    seed: int = Field(ge=0, lt=1 << 32)


def investigate_dynamics(
    reset: Callable[[int], Sequence[float]],
    advance: Callable[[tuple[float, ...]], Sequence[float]],
    *, controls: int, seed: int, tolerance: float,
) -> dict[str, Any]:
    """Select controls, construct a model, and test it on fresh reset trials.

    The instrument supplies finite vectors, bounded controls in [-1, 1] and
    reset trials. The fitted map concerns one observed step in the probe
    region. The held-out readings are taken after committing the prediction.
    """
    import numpy as np

    if not 1 <= controls <= 8 or not math.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("the investigation needs bounded controls and a positive tolerance")
    generator = random.Random(seed)
    design: list[tuple[float, ...]] = []
    observed: list[tuple[float, ...]] = []
    checks: list[dict[str, Any]] = []
    width = None

    def reading(values: Sequence[float]) -> tuple[float, ...]:
        value = tuple(map(float, values))
        if (not 1 <= len(value) <= 12 or (width is not None and len(value) != width)
                or any(not math.isfinite(item) or abs(item) > 1e6 for item in value)):
            raise ValueError("the instrument returned a reading outside the bounded vector contract")
        return value

    def action() -> tuple[float, ...]:
        return tuple(generator.randrange(-16, 17) / 16 for _ in range(controls))

    # Reset locations vary independently of the actuators. Retaining nonzero
    # velocity in later steps makes the effect of the past state measurable.
    for scene in range(8):
        state = reading(reset(seed * 16 + scene))
        width = len(state)
        for _ in range(5):
            selected = action()
            following = reading(advance(selected))
            design.append((*state, *selected, 1.0))
            observed.append(following)
            state = following
    columns = len(design[0])
    coefficients, _residuals, rank, singular = np.linalg.lstsq(np.asarray(design), np.asarray(observed), rcond=None)
    model = coefficients.tolist()
    supported = rank == columns and singular[-1] >= singular[0] * 1e-8
    for scene in range(8, 12):
        if not supported:
            break
        state = reading(reset(seed * 16 + scene))
        for _ in range(4):
            selected = action()
            features = (*state, *selected, 1.0)
            predicted = (np.asarray(features) @ coefficients).tolist()
            forecast = {"scene": scene, "inputs": features, "predicted": predicted}
            commitment = canonical_request_hash(forecast)
            following = reading(advance(selected))
            checks.append({
                **forecast, "forecast_sha256": commitment, "observed": following,
                "error": max(abs(got - expect) for got, expect in zip(following, predicted, strict=True)),
                "persistence_error": max(abs(got - before) for got, before in zip(following, state, strict=True)),
            })
            state = following
    maximum_error = max((row["error"] for row in checks), default=None)
    beats_persistence = bool(checks) and sum(row["error"] for row in checks) < sum(
        row["persistence_error"] for row in checks
    )
    model_checked = (maximum_error is not None and maximum_error <= tolerance and beats_persistence)
    result = {
        "schema": "aura.observed_affine_dynamics.v1",
        "status": "proved" if model_checked else "unresolved",
        "scope": "one-step predictions on fresh reset trials in the probed region",
        "termination": (
            "unidentified_coefficients" if not supported else "held_out_fit"
            if model_checked else "held_out_mismatch"
        ),
        "state_dimensions": width, "control_dimensions": controls,
        "coefficients": model if model_checked else None,
        "rank": int(rank), "columns": columns, "tolerance": tolerance, "maximum_error": maximum_error,
        "fit": [{"inputs": row, "observed": output} for row, output in zip(design, observed, strict=True)],
        "checks": checks,
    }
    return {**result, "receipt_sha256": canonical_request_hash(result)}
