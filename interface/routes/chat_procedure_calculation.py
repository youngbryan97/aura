"""Carry a replayed procedure result into explicitly requested pure calculations."""

from __future__ import annotations

import re
from dataclasses import replace
from hashlib import sha256
from typing import TYPE_CHECKING, Any

from core.agency.calculation_values import checked_value
from core.cognition.documented_composition import linked_computations, references_result, resolve_computation
from core.cognition.operation_requests import OperationClauses, operation_clauses
from core.language.action_authority import action_source
from core.runtime.executors import run_interactive_cpu

if TYPE_CHECKING:
    from fastapi.responses import JSONResponse

    from interface.routes.chat_http_shapes import OperationOutput
    from interface.routes.chat_readings_compared import GroupMember

_THEN = re.compile(r"[.,;]\s+(?:and\s+)?then\s+", re.I)


def _plan(
    first: str, continuation: str, result: OperationOutput, digest: str, owner: str, turn_id: str,
) -> tuple[GroupMember, ...] | None:
    from core.cognition.invoking_herself import discoverable_skills
    from interface.routes.chat_registered_binding import _MAX_GROUP_MEMBERS, ReplayedCalculation

    outputs = result.calculation_outputs
    if (not result.complete or result.status != "native_problem_checked" or not result.prerequisite_complete
            or result.approval or not outputs or outputs.keys() != {"value"}
            or len(result.computation_evidence) != 3 or result.computation_evidence[0] != digest
            or not all(re.fullmatch(r"[0-9a-f]{64}", part) for part in result.computation_evidence)):
        return None
    value = outputs["value"]
    # This learner emits integer series and integer scalars.
    # No object labels, model text or capability names cross this boundary.
    kind: Any = list[int] if type(value) is list else type(value)
    if kind not in (int, list[int]):
        return None
    try:
        literal = checked_value(kind, value)
    except ValueError:
        return None
    rest = operation_clauses(continuation, allow_single=True)
    if not rest or rest.denied or rest.normalized or not 1 <= len(rest.parts) < _MAX_GROUP_MEMBERS:
        return None
    # Step one is the already replayed rule. Later references keep the
    # owner's original numbering, including fan-out back to the first value.
    prerequisites = tuple(tuple(j + 1 for j in rest.dependencies(i)) for i in range(len(rest.parts)))
    clauses = OperationClauses((first, *rest.parts), prerequisites=((), *prerequisites))
    consumers = linked_computations(clauses, dict(discoverable_skills()), initial_type=kind)
    if not consumers:
        return None
    # Validate every branch whose values are already known, even when a
    # different branch comes first. Dispatch still checks each actual input.
    try:
        for part, step in zip(rest.parts, consumers, strict=True):
            if all(source == 0 for _, source, _ in step.inputs):
                resolve_computation(step, part, [{"value": literal}])
    except (TypeError, ValueError):
        return None
    checked = replace(result, calculation_outputs={"value": literal})
    tail = tuple(zip(rest.parts, consumers, strict=True))
    seed = ReplayedCalculation(
        "observed_procedure", None, "kept_procedure", "pure_compute", None, "",
        result=checked, replay_digest=ReplayedCalculation.digest(owner, turn_id, checked, first, tail),
    )
    return ((first, seed), *tail)


async def apply_then_calculate(said: str, owner: str, session: str) -> JSONResponse | None:
    """Only a complete owner application may supply the first result."""
    from core.runtime.turn_outcome import current_turn
    from interface.routes.chat_floor_analysis import _deliver_source_computation
    from interface.routes.chat_observed_procedure import _compute, _open, read_procedure_request
    from interface.routes.chat_registered_binding import _execute_operation_group

    if not (turn := current_turn()) or not (boundary := _THEN.search(said)) or not references_result(said):
        return None
    scope = action_source(said)
    if any(left < boundary.end() and right > boundary.start() for left, right in scope.quoted):
        return None
    first, rest = said[:boundary.start()].strip(), said[boundary.end():].strip()
    request = read_procedure_request(first)
    if request is None or not (request.reference or request.result_name):
        return None
    digest = sha256(said.encode()).hexdigest()
    result = await _compute(request, owner, digest, for_calculation=True)
    if result.complete:
        try:
            members = await run_interactive_cpu(_plan, first, rest, result, digest, owner, turn.turn_id, timeout_s=3.0)
        except TimeoutError:
            members = None
        if members:
            group = await _execute_operation_group(said, members)
            if group is not None:
                return group
        result = _open("I couldn't connect the procedure to every requested calculation. No linked tool ran.")
    return await _deliver_source_computation(said, result, "the requested procedure and its inputs", session)
