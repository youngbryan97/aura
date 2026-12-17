"""Fit and test an affine transition law by intervening in a resettable world."""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from core.runtime.chat_delivery_journal import canonical_request_hash

_FIT_SCENES, _FIT_STEPS = 8, 5
_CHECK_SCENES, _CHECK_STEPS = 4, 4


class MotionInvestigation(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    seed: int = Field(ge=0, lt=1 << 32)
    try_goal: bool = False
    position_only: bool = False


def position_history_observer(
    reset: Callable[[int], Sequence[float]],
    advance: Callable[[tuple[float, ...]], Sequence[float]],
    *, controls: int,
) -> tuple[Callable[[int], tuple[float, ...]], Callable[[tuple[float, ...]], tuple[float, ...]]]:
    """Observe position and measured displacement without a velocity channel.

    One neutral step after reset obtains a genuine second position. Both
    readings travel into the subsequent history rather than assuming rest.
    """
    previous: tuple[float, ...] | None = None

    def step(action: tuple[float, ...]) -> tuple[float, ...]:
        nonlocal previous
        current = tuple(map(float, advance(action)))
        if previous is None or len(current) != len(previous):
            raise ValueError("position history needs two readings in the same coordinate space")
        displacement = tuple(got - before for got, before in zip(current, previous, strict=True))
        previous = current
        return (*current, *displacement)

    def begin(seed: int) -> tuple[float, ...]:
        nonlocal previous
        previous = tuple(map(float, reset(seed)))
        return step((0.0,) * controls)

    return begin, step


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
    for scene in range(_FIT_SCENES):
        state = reading(reset(seed * 16 + scene))
        width = len(state)
        for _ in range(_FIT_STEPS):
            selected = action()
            following = reading(advance(selected))
            design.append((*state, *selected, 1.0))
            observed.append(following)
            state = following
    columns = len(design[0])
    coefficients, _residuals, rank, singular = np.linalg.lstsq(np.asarray(design), np.asarray(observed), rcond=None)
    model = coefficients.tolist()
    supported = rank == columns and singular[-1] >= singular[0] * 1e-8
    for scene in range(_FIT_SCENES, _FIT_SCENES + _CHECK_SCENES):
        if not supported:
            break
        state = reading(reset(seed * 16 + scene))
        for _ in range(_CHECK_STEPS):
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


def recheck_observed_dynamics(law: dict[str, Any]) -> bool:
    """Recompute the fit and held-out errors before reusing a retained law."""
    import numpy as np

    try:
        if law["schema"] != "aura.observed_affine_dynamics.v1" or law["status"] != "proved":
            return False
        width, controls, tolerance = law["state_dimensions"], law["control_dimensions"], law["tolerance"]
        if (type(width) is not int or not 1 <= width <= 12 or type(controls) is not int
                or not 1 <= controls <= 8 or not math.isfinite(tolerance) or tolerance <= 0):
            return False
        columns = width + controls + 1
        fit, checks = law["fit"], law["checks"]
        if (len(fit) != _FIT_SCENES * _FIT_STEPS or len(checks) != _CHECK_SCENES * _CHECK_STEPS
                or law["columns"] != columns or law["rank"] != columns):
            return False
        digest = law["receipt_sha256"]
        if digest != canonical_request_hash({key: value for key, value in law.items() if key != "receipt_sha256"}):
            return False

        def pair(rows: Sequence[dict[str, Any]]) -> tuple[Any, Any]:
            inputs = np.asarray([row["inputs"] for row in rows], dtype=float)
            outputs = np.asarray([row["observed"] for row in rows], dtype=float)
            if (inputs.shape != (len(rows), columns) or outputs.shape != (len(rows), width)
                    or not np.isfinite(inputs).all() or not np.isfinite(outputs).all()
                    or np.any(np.abs(inputs[:, :width]) > 1e6) or np.any(np.abs(outputs) > 1e6)
                    or np.any(np.abs(inputs[:, width:-1]) > 1) or np.any(inputs[:, -1] != 1)):
                raise ValueError("invalid observations in a retained dynamics receipt")
            return inputs, outputs

        design, observed = pair(fit)
        coefficients, _, rank, singular = np.linalg.lstsq(design, observed, rcond=None)
        held = np.asarray(law["coefficients"], dtype=float)
        if (rank != columns or singular[-1] < singular[0] * 1e-8 or held.shape != coefficients.shape
                or not np.allclose(held, coefficients, rtol=1e-8, atol=1e-9)):
            return False
        inputs, outputs = pair(checks)
        predictions = inputs @ held
        if not np.isfinite(predictions).all():
            return False
        errors = np.max(np.abs(outputs - predictions), axis=1)
        baseline = np.max(np.abs(outputs - inputs[:, :width]), axis=1)
        if (max(errors) > tolerance or sum(errors) >= sum(baseline)
                or not math.isclose(max(errors), law["maximum_error"], rel_tol=1e-6, abs_tol=1e-8)):
            return False
        for row, predicted, error, prior_error in zip(checks, predictions, errors, baseline, strict=True):
            forecast = {key: row[key] for key in ("scene", "inputs", "predicted")}
            reported = np.asarray(row["predicted"], dtype=float)
            if (canonical_request_hash(forecast) != row["forecast_sha256"] or reported.shape != (width,)
                    or not np.allclose(reported, predicted, rtol=1e-9, atol=1e-8)
                    or not math.isclose(row["error"], error, rel_tol=1e-6, abs_tol=1e-8)
                    or not math.isclose(row["persistence_error"], prior_error, rel_tol=1e-9, abs_tol=1e-8)):
                return False
        return True
    except (KeyError, OverflowError, TypeError, ValueError, RecursionError, np.linalg.LinAlgError):
        return False


def pursue_observed_target(
    law: dict[str, Any],
    state: Sequence[float],
    target: Sequence[float],
    advance: Callable[[tuple[float, ...]], Sequence[float]],
    *, steps: int, arrival_error: float, stationary_error: float | None = None,
) -> dict[str, Any]:
    """Use a fitted law to move toward a measured goal in its experiment.

    The adapter's state pairs position with velocity or observed displacement. The
    controller plans a bounded action sequence to approach the target at
    rest, checks each first action against the instrument, and replans.
    """
    import numpy as np

    stationary_error = arrival_error if stationary_error is None else stationary_error
    if (not recheck_observed_dynamics(law) or not 1 <= steps <= 160
            or not math.isfinite(arrival_error) or arrival_error <= 0
            or not math.isfinite(stationary_error) or stationary_error <= 0):
        raise ValueError("target pursuit needs a checked law and a finite goal budget")
    dimensions = len(target)
    controls = law["control_dimensions"]
    if not 1 <= dimensions <= 6 or 2 * dimensions != law["state_dimensions"]:
        raise ValueError("the instrument needs paired position and velocity coordinates")
    coefficients = np.asarray(law["coefficients"], dtype=float).T
    matrix, control, bias = (
        coefficients[:, :2 * dimensions],
        coefficients[:, 2 * dimensions:-1],
        coefficients[:, -1],
    )
    current = np.asarray(state, dtype=float)
    destination = np.asarray((*target, *((0.0,) * dimensions)), dtype=float)
    if current.shape != destination.shape or not np.isfinite(current).all() or not np.isfinite(destination).all():
        raise ValueError("the instrument needs finite observations of state and target")

    # Terminal state is affine in the entire control sequence. Compute its
    # control matrix once and reuse it after every observed first action.
    horizon = 12
    powers = [np.eye(matrix.shape[0])]
    for _ in range(horizon):
        powers.append(matrix @ powers[-1])
    influence = np.concatenate([power @ control for power in reversed(powers[:-1])], axis=1)
    response = powers[-1]
    offset = sum(power @ bias for power in powers[:-1])
    step_size = 1 / (np.linalg.norm(influence, ord=2) ** 2 + 1e-6)
    planned = np.zeros(horizon * controls)
    trials = []
    reason = "step_budget"
    for _ in range(steps + 1):
        distance = float(np.linalg.norm(current[:dimensions] - destination[:dimensions]))
        speed = float(np.linalg.norm(current[dimensions:]))
        if distance <= arrival_error and speed <= stationary_error:
            reason = "goal_observed"
            break
        if len(trials) == steps:
            break
        remaining = destination - response @ current - offset
        for _ in range(32):
            delta = influence @ planned - remaining
            planned = np.clip(planned - step_size * (influence.T @ delta + 1e-6 * planned), -1.0, 1.0)
        action = tuple(map(float, planned[:controls]))
        expected = matrix @ current + control @ np.asarray(action) + bias
        proposal = {"before": current.tolist(), "action": action, "expected": expected.tolist()}
        root = canonical_request_hash(proposal)
        observed = np.asarray(advance(action), dtype=float)
        if observed.shape != current.shape or not np.isfinite(observed).all():
            trials.append({**proposal, "prediction_sha256": root, "observation_available": False})
            reason = "missing_observation"
            break
        error = float(np.max(np.abs(observed - expected)))
        trials.append({**proposal, "prediction_sha256": root, "observed": observed.tolist(), "error": error})
        current = observed
        if error > law["tolerance"]:
            reason = "dynamics_changed"
            break
        planned = np.concatenate((planned[controls:], np.zeros(controls)))

    body = {
        "schema": "aura.observed_target_pursuit.v1",
        "status": "proved" if reason == "goal_observed" else "unresolved",
        "termination": reason, "law_sha256": law["receipt_sha256"], "step_budget": steps,
        "target": list(target), "arrival_error": arrival_error, "stationary_error": stationary_error,
        "final_state": current.tolist(),
        "trials": trials,
    }
    return {**body, "receipt_sha256": canonical_request_hash(body)}
