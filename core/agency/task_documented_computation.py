"""Preserve the typed edges of a documented calculation through task recovery."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import asdict
from typing import TYPE_CHECKING, Any

from core.agency.calculation_values import calculation_port, calculation_result_text
from core.agency.task_result_bindings import output_digest
from core.cognition.documented_composition import _identity, verified_calculation
from core.cognition.invoking_herself import _validated_skill_arguments, result_form_of
from core.cognition.procedure import _same_constant
from core.runtime.chat_delivery_journal import canonical_request_hash

if TYPE_CHECKING:
    from core.agency.autonomous_task_engine import TaskPlan, TaskStep


def calculation_contract(plan_id: str, goal: str, step: TaskStep, registration: Any) -> str:
    """Commit to literal inputs, clause, implementation, dependency order and field mapping together."""
    if step.inquiry_source or step.bound_transform_digest or step.args.keys() & step.result_bindings.keys():
        raise ValueError("A calculation cannot replace or reinterpret a bound argument.")
    return canonical_request_hash([
        "documented-calculation-v1", plan_id, goal, step.step_id, step.depends_on,
        _identity(step.tool, registration, step.args, step.asked), step.calculation_output,
        {key: asdict(binding) for key, binding in step.result_bindings.items()},
    ])


def check_calculation(plan: TaskPlan, step: TaskStep, registration: Any, arguments: dict[str, Any]) -> None:
    if calculation_contract(plan.plan_id, plan.goal, step, registration) != step.bound_operation_digest:
        raise ValueError("The documented calculation or its input links changed.")
    if step.result_bindings and _same_constant(step.args, arguments):
        return  # admission check before any source observations exist
    if set(arguments) != step.args.keys() | step.result_bindings.keys() or not _same_constant(
        {key: arguments[key] for key in step.args}, step.args,
    ):
        raise ValueError("The calculation did not receive its admitted arguments.")
    checked, _ = _validated_skill_arguments(registration, given=deepcopy(arguments), inquiry="")
    if checked is None or not _same_constant(arguments, checked):
        raise ValueError("The observed values do not satisfy the receiving calculation.")
    _identity(step.tool, registration, checked, step.asked)


def _observation(plan: TaskPlan, step: TaskStep, registration: Any, result: Mapping[str, Any]) -> tuple[dict[str, Any], str]:
    """Make the display and follower read from exactly the same constrained value."""
    values = verified_calculation(registration, step.calculation_output, result)
    model = result_form_of(registration)
    if model is None:
        raise ValueError("The result declaration is missing.")
    fields = deepcopy({key: result[key] for key in model.model_fields if key in result})
    fields.update(ok=True, effect_verified=True)
    ports = {output: calculation_port(registration, output).identity() for output in values}
    observed = output_digest(plan.plan_id, step.step_id, step.tool, step.attempts, arguments=step.args,
                             inputs=step.result_bindings, parents=step.observed_input_digests,
                             outputs=values, ports=ports)
    if (step.observed_output_digest != observed or not _same_constant(step.observed_outputs, values)
            or step.observed_output_ports != ports):
        raise ValueError("The observed calculation disagrees with its retained output.")
    receipt = canonical_request_hash([step.bound_operation_digest, observed, fields])
    return {"ok": True, "effect_verified": True, "calculation_receipt": receipt, "observation": fields}, calculation_result_text(values)


def retain_calculation(
    plan: TaskPlan, step: TaskStep, registration: Any, result: Mapping[str, Any], max_bytes: int,
) -> None:
    import json

    raw, summary = _observation(plan, step, registration, result)
    if len(json.dumps(raw, allow_nan=False).encode()) > max_bytes:
        raise ValueError("Calculation evidence exceeds the retained result size limit.")
    step.raw_result, step.result_summary = raw, summary


def replay_calculation(plan: TaskPlan, step: TaskStep, registration: Any) -> None:
    raw = step.raw_result
    if not isinstance(raw, Mapping) or not isinstance(raw.get("observation"), Mapping):
        raise ValueError("The retained calculation lacks an observation.")
    expected, summary = _observation(plan, step, registration, raw["observation"])
    if not _same_constant(expected, raw) or step.result_summary != summary:
        raise ValueError("The reported value changed after observation.")
