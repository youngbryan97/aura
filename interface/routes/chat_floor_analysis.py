"""Deliver exact computations as ordinary chat turns."""
from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from typing import TYPE_CHECKING

from core.cognition.floor_execution import FLOOR_INPUT_DEFERRED, FLOOR_TASK_TOOL, FloorAnswer, FloorInputDeferred
from core.cognition.floor_execution import read_floor_input as read_floor_input
from core.cognition.floor_execution import work_out_floor_problem as work_out_floor_problem
from core.cognition.floor_source import FloorTurnInput
from core.cognition.floor_source import floor_problem_from_message as floor_problem_from_message

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable
    from typing import Any

    from fastapi.responses import JSONResponse

    from core.agency.task_result_bindings import ObservedFileText
    from core.cognition.operation_requests import OperationReading


@dataclass(frozen=True, slots=True)
class FileComputationRequest:
    source_clause: str
    source: OperationReading
    procedure: Callable[[ObservedFileText], Awaitable[dict[str, Any]]] | None = None


async def read_explicit_floor_problem(message: str, admitted: FloorTurnInput | None = None) -> tuple[str, str] | None:
    """Work out the admitted problem and keep the turn's checked result."""
    try:
        admitted = admitted if admitted is not None else await read_floor_input(message)
    except FloorInputDeferred as exc:
        return str(exc), FLOOR_INPUT_DEFERRED
    if admitted is None:
        return None
    answer = await work_out_floor_problem(message, admitted, task="conversation", origin="operator-floor-request")
    if answer is None:
        return None
    return _render_floor_answer(answer, admitted), answer.status


def _render_floor_answer(answer: FloorAnswer, admitted: FloorTurnInput) -> str:
    from core.conversation.session_scope import record_solved_answer
    from core.conversation.turn_evidence_custody import record_turn_grounding

    receipt = answer.receipt
    if receipt is not None:
        record_turn_grounding(
            f"Floor {receipt['kind']} request finished with {answer.status} under receipt {receipt['receipt_sha256']}."
        )
        if answer.status in {"floor_proved", "floor_refuted"}:
            record_solved_answer(f"Floor {receipt['kind']} proof", answer.text)
        if admitted.show_receipt and answer.status != "invalid_floor_request":
            return f"{answer.text}\n\n```json\n{json.dumps(receipt, sort_keys=True, indent=2)}\n```"
    return answer.text


async def run_bound_file_computation(
    said: str, request: FileComputationRequest, *, budget_s: float,
) -> JSONResponse | None:
    """Bind a governed observation to a pure computation on the entire file."""
    from core.cognition.invoking_herself import discoverable_skills
    from core.conversation.our_shared_past import current_shared_past_scope
    from core.conversation.turn_evidence_custody import current_turn_evidence_custody
    from core.runtime.chat_delivery_journal import canonical_request_hash
    from core.runtime.errors import record_degradation
    from core.runtime.the_turn_clock import time_for_supporting_read
    from core.runtime.turn_outcome import current_turn
    from core.verify.turn_receipt import record_response_path
    from interface.routes import chat_preflight
    from interface.routes.chat_common import _CHAT_RECOVERABLE_ERRORS
    from interface.routes.chat_file_binding import execute_bound_file_operation
    from interface.routes.chat_http_shapes import OperationOutput, observed_capability_response
    from interface.routes.chat_inquiry_clarification import _active_owner

    scope, custody, turn = current_shared_past_scope(), current_turn_evidence_custody(), current_turn()
    source = request.source
    if scope is None or custody is None or turn is None or not _active_owner(said):
        return None
    procedure = request.procedure
    compute = procedure.__name__ if procedure is not None else FLOOR_TASK_TOOL
    source_open = "file_proof_source_open" if procedure is None else "file_procedure_source_open"

    async def execute() -> OperationOutput:
        args = source.arguments
        if args is None or source.pending is not None:
            reason = source.pending.question if source.pending else "Which file should I use?"
            return OperationOutput(reason, status=source_open)
        if discoverable_skills().get(source.name) is not source.registration:
            return OperationOutput("The file reader changed before it could run. Please send the request again.",
                                   status="operation_registration_changed")
        if not custody.claim_capability_dispatches(frozenset({source.name, compute}),
                                                     f"{turn.turn_id}:bound-file-computation"):
            return OperationOutput("This turn already attempted the file read or computation.",
                                   status="operation_attempt_exists")
        output = await execute_bound_file_operation(request.source_clause, source.name, args,
                                                  effect_scope="read_only", observe_text=True)
        if output.status != "bound_file_observed":
            return output
        if (observation := output.file_text) is None:
            return OperationOutput("The file reader could not supply the whole text for the computation.",
                                   status=source_open)
        digest = canonical_request_hash(observation.model_dump())
        if procedure is not None:
            result = await procedure(observation)
            if result.get("ok") is not True or result.get("verified") is not True:
                reason = result.get("reason") or result["error"]
                status = "procedure_deferred" if result.get("status") == "deferred" else "procedure_open"
                return OperationOutput(reason, status=status)
            artifact = result["procedure_evidence"]
            turn.record_receipt("file_procedure_computation", {
                "file_observation_sha256": digest, "computation": compute,
                "procedure_receipt_sha256": artifact["receipt_sha256"],
            }, once=True)
            return OperationOutput(result["summary"], True, status="procedure_checked")
        message = observation.text
        admitted = await read_floor_input(message)
        if admitted is None:
            return OperationOutput("I read the file. I couldn't establish a complete integer problem from its contents.",
                                   status="file_proof_problem_open")
        answer = await work_out_floor_problem(message, admitted, task="conversation", origin="operator-floor-file",
                                              source_roots=frozenset({"file-reading:" + digest}))
        if answer is None:
            return OperationOutput("The proof worker did not return a checked result.", status="floor_unresolved")
        turn.record_receipt("file_floor_proof", {
            "file_observation_sha256": digest, "problem_sha256": admitted.source_sha256,
            "proof_sha256": answer.receipt["receipt_sha256"] if answer.receipt else None,
            "complete": answer.complete,
        }, once=True)
        return OperationOutput(_render_floor_answer(answer, admitted), answer.complete, status=answer.status)

    try:
        async with asyncio.timeout(time_for_supporting_read(budget_s)):
            output = await execute()
    except FloorInputDeferred as exc:
        output = OperationOutput(str(exc), status=FLOOR_INPUT_DEFERRED)
    except TimeoutError:
        output = OperationOutput("The file read and computation exceeded this turn's time budget.", status="timeout")
    except _CHAT_RECOVERABLE_ERRORS as exc:
        record_degradation("chat.bound_file_computation", exc, enforce_failure_policy=False)
        output = OperationOutput("The file read or computation did not return checked evidence.",
                                 status="floor_unresolved" if procedure is None else "procedure_open")
    record_response_path(output.status, model_generation=False)
    await chat_preflight._log_exchange(said, output.text, session_id=scope.session_id, record_experience=False)
    return observed_capability_response(said, output.text, status=output.status, complete=output.complete, approval=output.approval)
