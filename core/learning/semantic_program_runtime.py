"""Endogenous observed-state execution for a frozen semantic transducer."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final

from core.brain.llm.latent_cortex.runtime_identity import worker_representation_basis
from core.cognition.procedure import Backend, Precondition, Procedure, ProcedureRegistry
from core.cognition.procedure_execution import ProcedureExecution
from core.cognition.procedure_planning import execute_procedure_plan, plan_procedure
from core.learning.semantic_procedure_currency import (
    from_semantic_program,
    semantic_procedure_backend,
)
from core.learning.semantic_program_compositional_transducer import (
    CompositionalSemanticProgramTransducer,
)
from core.learning.semantic_program_floor import (
    SemanticFloorExecution,
    compile_semantic_program_to_floor,
    execute_semantic_floor_program,
)
from core.learning.semantic_program_ir import SemanticProgramIR, semantic_value_to_json
from core.learning.semantic_public_inputs import (
    SemanticPublicInputs,
    semantic_public_token_inputs,
)

COMPOSITIONAL_SEMANTIC_RUNTIME_SCHEMA: Final = (
    "aura.compositional_semantic_runtime.v1"
)


class SemanticProgramObservationError(Exception):
    """The measured source, tokenizer, or neural basis is not admissible."""


class SemanticProgramDecodeRejectedError(Exception):
    """The admitted observation did not produce an executable semantic program."""


def _sha(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        ).encode("ascii")
    ).hexdigest()


@dataclass(frozen=True, slots=True)
class CompositionalSemanticRuntimeOutcome:
    """One answer-blind neural parse executed by the universal floor."""

    public_inputs: SemanticPublicInputs
    ir: SemanticProgramIR
    execution: SemanticFloorExecution
    receipt: dict[str, Any]
    procedure: Procedure | None = None
    procedure_execution: ProcedureExecution | None = None

    def __post_init__(self) -> None:
        body = {key: value for key, value in self.receipt.items() if key != "receipt_sha256"}
        if (
            self.receipt.get("schema") != COMPOSITIONAL_SEMANTIC_RUNTIME_SCHEMA
            or self.receipt.get("receipt_sha256") != _sha(body)
            or self.receipt.get("result_sha256")
            != _sha(semantic_value_to_json(self.execution.result))
        ):
            raise ValueError("compositional semantic runtime receipt is invalid")


def execute_compositional_semantic_observation(
    *,
    model: CompositionalSemanticProgramTransducer,
    source_text: str,
    source_token_ids: Sequence[int],
    offset_mapping: Sequence[Sequence[int]],
    hidden_states: Any,
    worker_model_basis: Mapping[str, Any],
    expected_representation_basis_sha256: str,
    procedure_registry: ProcedureRegistry | None = None,
) -> CompositionalSemanticRuntimeOutcome:
    """Decode and execute one resident observation without external semantics."""

    representation = worker_representation_basis(worker_model_basis)
    representation_sha256 = _sha(representation)
    if representation_sha256 != expected_representation_basis_sha256:
        raise SemanticProgramObservationError(
            "compositional semantic representation basis differs"
        )
    tokens = tuple(source_token_ids)
    if not tokens or any(type(token) is not int or token < 0 for token in tokens):
        raise SemanticProgramObservationError(
            "compositional semantic source tokens are invalid"
        )
    try:
        public_inputs = semantic_public_token_inputs(source_text, offset_mapping)
    except (TypeError, ValueError) as exc:
        raise SemanticProgramObservationError(
            "compositional semantic public input observation is invalid"
        ) from exc
    inference_step_limit = model.inference_step_limit(len(public_inputs.literals))
    if inference_step_limit is None:
        raise SemanticProgramDecodeRejectedError(
            "compositional semantic public input count is unsupported"
        )
    for literal in public_inputs.literals:
        if literal.token_span not in model.input_grounding.candidate_spans(
            tokens,
            literal.value,
        ):
            raise SemanticProgramObservationError(
                "compositional semantic literal differs from token grammar"
            )

    decoded = model.decode(
        source_token_ids=tokens,
        hidden_states=hidden_states,
        public_inputs=public_inputs.values,
        source_text_sha256=public_inputs.source_text_sha256,
        model_basis_sha256=model.model_basis_sha256,
    )
    if decoded.ir is None:
        raise SemanticProgramDecodeRejectedError(
            f"compositional semantic decode rejected:{decoded.refusal}"
        )
    if set(decoded.ir.input_spans) != set(public_inputs.token_spans):
        raise SemanticProgramDecodeRejectedError(
            "compositional semantic decode did not use every public literal"
        )

    public_inputs_digest = public_inputs.receipt()["receipt_sha256"]
    procedure = None
    procedure_execution = None
    try:
        if procedure_registry is None:
            floor_program = compile_semantic_program_to_floor(decoded.ir, public_inputs.values)
            execution = execute_semantic_floor_program(floor_program)
            floor_program_receipt = floor_program.receipt
        else:
            procedure = from_semantic_program(decoded.ir, registry=procedure_registry)
            initial_state = {
                f"semantic:argument:{index}": value
                for index, value in enumerate(public_inputs.values)
            }
            plan = plan_procedure(
                procedure_registry, initial_state,
                (Precondition(procedure.program.output_key, procedure.program.output_type),),
                # The learned IR supplies meaning. Equal input/output types do
                # not make a different computation eligible for this request.
                eligible=(procedure.procedure_id,), max_steps=1, max_expansions=1,
            )
            goal_execution = execute_procedure_plan(
                procedure_registry, plan, initial_state,
                backends={Backend.RLC: semantic_procedure_backend},
                closed_types=True,
                state_sources={
                    key: frozenset({"semantic-public-inputs:" + public_inputs_digest}) for key in initial_state
                },
            )
            procedure_execution = goal_execution.execution
            if procedure_execution is None:
                raise ValueError(f"semantic procedure plan did not execute:{plan.reason}")
            if not procedure_execution.completed:
                raise ValueError(procedure_execution.execution.failed)
            if not goal_execution.requirements_met:
                raise ValueError("semantic procedure did not meet its typed result requirement")
            backend_execution = procedure_execution.steps[0].evidence
            execution = backend_execution.floor_execution
            floor_program_receipt = backend_execution.receipt["floor_program_receipt"]
    except (RuntimeError, TypeError, ValueError) as exc:
        raise SemanticProgramDecodeRejectedError(
            "compositional semantic program was not executable"
        ) from exc
    body = {
        "schema": COMPOSITIONAL_SEMANTIC_RUNTIME_SCHEMA,
        "source_text_sha256": public_inputs.source_text_sha256,
        "source_token_ids_sha256": _sha(list(tokens)),
        "representation_basis_sha256": representation_sha256,
        "training_session_basis_sha256": model.model_basis_sha256,
        "transducer_receipt_sha256": model.receipt_sha256,
        "public_inputs_receipt_sha256": public_inputs_digest,
        "public_input_recovery": "exact_source_parser",
        "observed_max_inputs": model.max_inputs,
        "observed_max_steps": model.max_steps,
        "inference_step_limit": inference_step_limit,
        "geometry_extrapolated": (
            len(public_inputs.literals) > model.max_inputs
            or inference_step_limit > model.max_steps
        ),
        "semantic_ir_receipt": decoded.ir.receipt(),
        "floor_program_receipt": floor_program_receipt,
        "floor_execution_receipt": execution.receipt,
        "result_sha256": _sha(semantic_value_to_json(execution.result)),
        "input_register_order": "source_character_order",
        "representation_rebound_across_session": True,
        "family_router_present": False,
        "oracle_public_values_available": False,
        "expected_answer_available": False,
        "verifier_trace_available": False,
        "generated_text_available": False,
        "correctness_authority": False,
        "procedure_currency_receipt_sha256": (
            procedure.program.receipt()["receipt_sha256"]
            if procedure is not None
            else None
        ),
        "procedure_execution": (
            {
                "completed": procedure_execution.completed,
                "closed_types_checked": procedure_execution.closed_types_checked,
                "backend_calls": procedure_execution.execution.tool_calls,
                "procedure_ids": [step.procedure_id for step in procedure_execution.steps],
                "selection_basis": "learned_ir_procedure_identity",
                "requirements_met": goal_execution.requirements_met,
                "correctness_measured": False,
            }
            if procedure_execution is not None else None
        ),
    }
    receipt = {**body, "receipt_sha256": _sha(body)}
    return CompositionalSemanticRuntimeOutcome(
        public_inputs,
        decoded.ir,
        execution,
        receipt,
        procedure,
        procedure_execution,
    )


__all__ = [
    "COMPOSITIONAL_SEMANTIC_RUNTIME_SCHEMA",
    "CompositionalSemanticRuntimeOutcome",
    "SemanticProgramDecodeRejectedError",
    "SemanticProgramObservationError",
    "execute_compositional_semantic_observation",
]
