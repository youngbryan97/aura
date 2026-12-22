"""Plan pure transformations between explicitly selected, typed results."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from core.agency.task_result_bindings import ResultPort, ResultTransform
from core.cognition.procedure import Backend, Effect, Precondition, ProcedureRegistry, Signature
from core.cognition.procedure_planning import plan_procedure_candidates


@dataclass(frozen=True, slots=True)
class CalculationContract:
    """A pure calculation admitted by the caller's current tool catalogue."""

    operation: ResultTransform
    inputs: Mapping[str, Any]
    outputs: Mapping[str, ResultPort]


@dataclass(frozen=True, slots=True)
class PlannedCalculation:
    tool: str
    source_port: str
    peer_port: str | None = None
    source_index: int = 0


@dataclass(frozen=True, slots=True)
class _OperandPlan:
    port: str | None = None
    calculations: tuple[PlannedCalculation, ...] = ()
    indeterminate: bool = False


def _select_port(ports: Mapping[str, ResultPort], annotation: Any) -> str | None:
    matches = [key for key, value in ports.items() if isinstance(value, ResultPort) and value.annotation == annotation]
    return matches[0] if len(matches) == 1 else None


def _plan_operand(
    projection: str, ports: Mapping[str, ResultPort], target: Any,
    calculations: Mapping[str, CalculationContract], *, max_steps: int, source_index: int,
) -> _OperandPlan:
    if not projection or projection in ports:
        available = {projection: ports[projection]} if projection else ports
        matches = [key for key, value in available.items() if isinstance(value, ResultPort) and value.annotation == target]
        return _OperandPlan(matches[0] if len(matches) == 1 else None, indeterminate=len(matches) > 1)
    if max_steps < 1:
        return _OperandPlan()

    registry = ProcedureRegistry()
    names: dict[str, str] = {}
    types: dict[Any, int] = {}

    def slot(kind: Any, role: str = "source") -> str:
        return f"{role}:{types.setdefault(kind, len(types))}"

    initial = {slot(port.annotation): True for port in ports.values() if isinstance(port, ResultPort)}
    for name, contract in calculations.items():
        op = contract.operation
        output = contract.outputs.get(op.derived_output)
        if op.peer_field or not op.derived_output or not isinstance(output, ResultPort) or op.input_field not in contract.inputs:
            continue
        needs = slot(contract.inputs[op.input_field])
        effect = slot(output.annotation, "named" if op.derived_output == projection else "source")
        signature = Signature((Precondition(needs, "boolean"),), (Effect(effect, "boolean"),))
        procedure = registry.register(name, Backend.TOOL, signature, program=name)
        names[procedure.procedure_id] = name
    search = plan_procedure_candidates(
        registry, initial, (Precondition(slot(target, "named"), "boolean"),), eligible=tuple(names),
        max_steps=max_steps, max_expansions=256, max_plans=2,
    )
    if not search.complete or len(search.plans) > 1:
        return _OperandPlan(indeterminate=True)
    if not search.plans:
        return _OperandPlan()

    steps = []
    available = ports
    for identity in search.plans[0].procedure_ids:
        name = names[identity]
        contract = calculations[name]
        op = contract.operation
        first_port = _select_port(available, contract.inputs[op.input_field])
        if first_port is None:
            return _OperandPlan(indeterminate=True)
        steps.append(PlannedCalculation(name, first_port, source_index=source_index))
        available = {op.derived_output: contract.outputs[op.derived_output]}
    if projection not in available or available[projection].annotation != target:
        return _OperandPlan(indeterminate=True)
    return _OperandPlan(projection, tuple(steps))


def plan_result_pair(
    predicate: str, projection: str, source: Mapping[str, ResultPort], peer: Mapping[str, ResultPort],
    calculations: Mapping[str, CalculationContract], *, max_steps: int, peer_projection: str = "",
) -> tuple[PlannedCalculation, ...]:
    """Plan a unique route from each explicitly selected source to a common consumer.

    Search each branch separately because its operations have no dependency
    on the other source. Permutations of the two branches are the same plan.
    A bare reference never authorizes inferred conversion. Each calculated
    output still goes through the caller's execution and verification path.
    """
    if max_steps < 1:
        return ()
    possible = []
    for name, contract in calculations.items():
        op = contract.operation
        if not op.peer_field or op.predicate != predicate or not set(op.input_fields) <= contract.inputs.keys():
            continue
        operands = (
            _plan_operand(projection, source, contract.inputs[op.input_field], calculations,
                          max_steps=max_steps - 1, source_index=0),
            _plan_operand(peer_projection, peer, contract.inputs[op.peer_field], calculations,
                          max_steps=max_steps - 1, source_index=1),
        )
        if any(not one.indeterminate and one.port is None for one in operands):
            continue
        if any(one.indeterminate for one in operands):
            return ()
        left, right = operands
        possible.append((*left.calculations, *right.calculations, PlannedCalculation(name, left.port, right.port)))
        if len(possible) > 1:
            return ()
    # A second way that is too long is still a second way, so it is counted before the length is looked at.
    return possible[0] if len(possible) == 1 and len(possible[0]) <= max_steps else ()
