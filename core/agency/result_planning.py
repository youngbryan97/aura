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


def plan_result_pair(
    predicate: str, projection: str, source: Mapping[str, ResultPort], peer: Mapping[str, ResultPort],
    calculations: Mapping[str, CalculationContract], *, max_steps: int,
) -> tuple[PlannedCalculation, ...]:
    """Find one complete route from the first source to a consumer of both results.

    The planner sees available port types only. Each calculation must still
    run through its caller's ordinary execution and verification steps.
    A bare result never authorizes an inferred conversion.
    """
    if max_steps < 1:
        return ()
    registry = ProcedureRegistry()
    names: dict[str, str] = {}
    types: dict[Any, int] = {}

    def slot(kind: Any, role: str) -> str:
        return f"{role}:{types.setdefault(kind, len(types))}"

    initial = {}
    for name, port in source.items():
        if isinstance(port, ResultPort):
            initial[slot(port.annotation, "source")] = True
            if projection and name == projection:
                initial[slot(port.annotation, "named")] = True
    for port in peer.values():
        if isinstance(port, ResultPort):
            initial[slot(port.annotation, "peer")] = True

    for name, contract in calculations.items():
        op = contract.operation
        if not set(op.input_fields) <= contract.inputs.keys():
            continue
        first = contract.inputs[op.input_field]
        if op.peer_field and op.predicate == predicate:
            needs = (slot(first, "named" if projection else "source"), slot(contract.inputs[op.peer_field], "peer"))
            effect = "requested"
        elif projection and projection not in source and not op.peer_field and op.derived_output:
            output = contract.outputs.get(op.derived_output)
            if not isinstance(output, ResultPort):
                continue
            needs = (slot(first, "source"),)
            effect = slot(output.annotation, "named" if op.derived_output == projection else "source")
        else:
            continue
        signature = Signature(tuple(Precondition(key, "boolean") for key in needs), (Effect(effect, "boolean"),))
        procedure = registry.register(name, Backend.TOOL, signature, program=name)
        names[procedure.procedure_id] = name
    search = plan_procedure_candidates(
        registry, initial, (Precondition("requested", "boolean"),), eligible=tuple(names),
        max_steps=max_steps, max_expansions=256, max_plans=2,
    )
    if not search.complete or len(search.plans) != 1:
        return ()

    def unique(ports: Mapping[str, ResultPort], annotation: Any) -> str | None:
        matches = [key for key, value in ports.items() if isinstance(value, ResultPort) and value.annotation == annotation]
        return matches[0] if len(matches) == 1 else None

    steps = []
    available = source
    for identity in search.plans[0].procedure_ids:
        name = names[identity]
        contract = calculations[name]
        op = contract.operation
        if op.peer_field and projection:
            if projection not in available:
                return ()
            available = {projection: available[projection]}
        first_port = unique(available, contract.inputs[op.input_field])
        if first_port is None:
            return ()
        other_port = None
        if op.peer_field:
            other_port = unique(peer, contract.inputs[op.peer_field])
            if other_port is None:
                return ()
        else:
            available = {op.derived_output: contract.outputs[op.derived_output]}
        steps.append(PlannedCalculation(name, first_port, other_port))
    return tuple(steps)
