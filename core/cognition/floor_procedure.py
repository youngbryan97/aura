"""Make metered Floor proof search available to Aura's procedure planner."""
from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass
from functools import partial
from typing import Any

from core.cognition.floor_policy_memory import FloorPolicyMemory
from core.cognition.floor_problem import FloorProblemRequest, floor_proof_outcome, floor_receipt_matches, solve_floor_problem
from core.cognition.procedure import (
    Backend,
    Effect,
    Precondition,
    Procedure,
    ProcedureRegistry,
    Reversibility,
    Signature,
)
from core.cognition.procedure_execution import BackendResult
from core.cognition.procedure_planning import execute_procedure_plan, plan_procedure
from core.runtime.evidence_ancestry import MODEL_ROOT, UNKNOWN_ROOT, observed_roots

FLOOR_REQUEST = "floor:request"
FLOOR_RESULT = "floor:result"
FLOOR_STATUS = "floor:status"
FLOOR_CHECKED = "floor:checked"
_CHECK = "aura.floor_receipt_check.v1"
_CHECK_SIGNATURE = Signature(
    preconditions=(Precondition(FLOOR_REQUEST, "mapping"), Precondition(FLOOR_RESULT, "mapping"),
                   Precondition(FLOOR_STATUS, "string")),
    effects=(Effect(FLOOR_CHECKED, "mapping"),),
)
FLOOR_WAY = "proving an integer decision problem"
FLOOR_PROBLEM = "floor"
_CONTRACT = "aura.floor_problem.v1"
_SIGNATURE = Signature(
    preconditions=(Precondition(FLOOR_REQUEST, "mapping"),),
    effects=(Effect(FLOOR_RESULT, "mapping"), Effect(FLOOR_STATUS, "string")),
)


@dataclass(frozen=True, slots=True, init=False)
class ObservedFloorProblem:
    """An immutable snapshot of a checked input and its originating observation."""

    _request_json: str
    roots: frozenset[str]

    def __init__(self, request: FloorProblemRequest, roots: frozenset[str]) -> None:
        if not isinstance(request, FloorProblemRequest):
            raise TypeError("Floor problem needs a validated typed request")
        provenance = frozenset(roots)
        if (not provenance or provenance & {MODEL_ROOT, UNKNOWN_ROOT}
                or any(not isinstance(root, str) or not root.strip() for root in provenance)):
            raise ValueError("Floor observation needs known non-model provenance")
        object.__setattr__(self, "_request_json", request.model_dump_json(by_alias=True))
        object.__setattr__(self, "roots", provenance)

    @property
    def request(self) -> FloorProblemRequest:
        """Give the consumer its own execution value."""
        return FloorProblemRequest.model_validate_json(self._request_json)


def register_floor_analysis(registry: ProcedureRegistry) -> Procedure:
    return registry.intern(
        _CONTRACT, hashlib.sha256(_CONTRACT.encode()).hexdigest(), "Analyze an integer Floor problem",
        Backend.FLOOR, _SIGNATURE, program=_CONTRACT, reversibility=Reversibility.REVERSIBLE,
    )


def register_floor_procedures(registry: ProcedureRegistry) -> tuple[Procedure, ...]:
    """Only these contracts may participate in a metered integer proof."""
    check = registry.intern(
        _CHECK, hashlib.sha256(_CHECK.encode()).hexdigest(), "Check a Floor receipt against its request",
        Backend.FLOOR, _CHECK_SIGNATURE, program=_CHECK, reversibility=Reversibility.REVERSIBLE,
    )
    return check, register_floor_analysis(registry)


def floor_analysis_backend(
    procedure: Procedure, state: Mapping[str, Any], context: Mapping[str, Any],
    *, memory: FloorPolicyMemory | None = None,
) -> BackendResult:
    payload = state[FLOOR_REQUEST]
    roots = observed_roots()
    if not roots or MODEL_ROOT in roots or UNKNOWN_ROOT in roots:
        raise ValueError("Floor analysis needs an observed request with known provenance")
    request = FloorProblemRequest.model_validate(payload)
    if procedure.program == _CHECK and procedure.signature == _CHECK_SIGNATURE:
        receipt = state[FLOOR_RESULT]
        if not floor_receipt_matches(receipt, request):
            raise ValueError("Floor receipt does not match the admitted request")
        disposition = floor_proof_outcome(request, receipt).disposition
        if disposition != state[FLOOR_STATUS]:
            raise ValueError("Floor disposition does not match the requested obligations")
        return BackendResult({FLOOR_CHECKED: receipt}, evidence={
            "receipt_sha256": receipt["receipt_sha256"], "disposition": disposition,
        })
    if procedure.program != _CONTRACT or procedure.signature != _SIGNATURE:
        raise ValueError("unknown Floor procedure contract")
    receipt = solve_floor_problem(request, memory=memory)
    outcome = floor_proof_outcome(request, receipt)
    return BackendResult({FLOOR_RESULT: receipt, FLOOR_STATUS: outcome.disposition}, evidence=receipt)


def analyze_observed_floor_problem(
    request: FloorProblemRequest, registry: ProcedureRegistry, *, roots: frozenset[str],
    memory: FloorPolicyMemory | None = None,
) -> dict[str, Any]:
    """Plan and execute a proof from an already admitted observation."""
    if not roots or MODEL_ROOT in roots or UNKNOWN_ROOT in roots:
        raise ValueError("Floor analysis needs an observed request with known provenance")
    eligible = tuple(p.procedure_id for p in register_floor_procedures(registry))
    initial = {FLOOR_REQUEST: request.model_dump(mode="python", by_alias=True)}
    goal = Precondition(FLOOR_CHECKED, "mapping")
    backends = {Backend.FLOOR: partial(floor_analysis_backend, memory=memory)}
    sources = {FLOOR_REQUEST: roots}
    plan = plan_procedure(registry, initial, (goal,), eligible=eligible,
                          backends=backends, max_steps=len(eligible), max_expansions=2 ** len(eligible),
                          state_sources=sources, require_owned_inputs=True)
    worked = execute_procedure_plan(
        registry, plan, initial, backends=backends, closed_types=True, state_sources=sources,
    )
    if worked.execution is None:
        unprovided = ", ".join(item.key for item in plan.shared_provider_gaps() or ())
        if unprovided:
            raise ValueError(f"No active registered procedure supplies {unprovided} for this proof")
        detail = plan.reason
        if plan.inventory_status not in {None, "current"}:
            detail += f", procedure inventory {plan.inventory_status}"
        raise ValueError(f"Floor analysis could not be planned ({detail})")
    if not worked.requirements_met or not worked.execution.completed:
        raise ValueError(worked.execution.execution.failed or "Floor analysis did not produce a receipt")
    return worked.execution.resulting_state[FLOOR_CHECKED]
