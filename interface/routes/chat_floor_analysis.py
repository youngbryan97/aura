"""Admit an explicit Floor problem as an ordinary, grounded chat turn."""
from __future__ import annotations

import hashlib
import json
import logging
import time
from dataclasses import dataclass
from typing import Any

from pydantic import ValidationError

from core.cognition.floor_source import (
    FloorTurnInput,
    has_floor_problem_syntax,
)
from core.cognition.floor_source import (
    floor_problem_from_message as floor_problem_from_message,
)
from core.runtime.executors import run_interactive_cpu

logger = logging.getLogger(__name__)


async def read_floor_input(message: str) -> FloorTurnInput | None:
    """Compile the request on the interactive CPU lane before handing it to the proof worker."""
    if not has_floor_problem_syntax(message):
        return None
    try:
        return await run_interactive_cpu(floor_problem_from_message, message, timeout_s=3.0)
    except TimeoutError:
        logger.warning("The Floor request reader exceeded its interactive budget.")
        return None


@dataclass(frozen=True, slots=True)
class FloorAnswer:
    text: str
    status: str
    receipt: dict[str, Any] | None = None


async def work_out_floor_problem(
    message: str, admitted: FloorTurnInput, *, task: str, origin: str,
) -> FloorAnswer | None:
    """Use the same checked computation for conversational and retained work."""
    if admitted.source_sha256 != hashlib.sha256(message.encode()).hexdigest():
        return None

    from core.cognition.floor_problem import (
        FloorProblemRequest,
        floor_proof_outcome,
        seal_floor_result,
    )
    from core.cognition.floor_procedure import FLOOR_PROBLEM, FLOOR_WAY, ObservedFloorProblem
    from core.cognition.floor_result_text import floor_result_text
    from core.cognition.her_ways_of_thinking import integer_decision_proof
    from core.cognition.invoking_herself import Concern, record_closed_invocation
    from core.cognition.worked_apart import DeferredWork

    began = time.monotonic()
    try:
        request = FloorProblemRequest.model_validate_json(admitted.data)
        observation = ObservedFloorProblem(
            request, frozenset({origin + ":" + admitted.source_sha256}),
        )
        concern = Concern(message, "integer decision proof", task=task, private=True,
                          problems={FLOOR_PROBLEM: {"observation": observation}})
        receipt = await integer_decision_proof(concern)
        if isinstance(receipt, DeferredWork):
            reason = "The runtime deferred the proof worker under its resource budget."
            withheld = seal_floor_result(request, {
                "status": "unresolved", "reason": reason, "resource_admission": receipt.admission,
            })
            return FloorAnswer(reason, "floor_unresolved", withheld)
        if receipt is None:
            return FloorAnswer("The Floor proof did not produce a checked result.", "floor_unresolved")
    except ValidationError as exc:
        problems = [f"{'.'.join(map(str, error['loc']))} {error['msg']}"
                    for error in exc.errors(include_input=False)[:6]]
        return FloorAnswer("The Floor request needs a correction. " + "\n".join(problems), "invalid_floor_request")
    except ValueError as exc:
        return FloorAnswer(f"I couldn't run the Floor request. {exc}", "invalid_floor_request")

    outcome = floor_proof_outcome(request, receipt)
    status = outcome.status
    if status == "invalid":
        return FloorAnswer(f"I couldn't run the Floor request. {receipt['reason']}", "invalid_floor_request", receipt)
    from core.runtime.errors import record_degradation

    try:
        await record_closed_invocation(concern, FLOOR_WAY, receipt, time.monotonic() - began, verified=outcome.complete)
    except (OSError, ValueError, RuntimeError) as exc:
        record_degradation("floor_proof_outcome", exc, severity="warning",
                           action="kept the proof result and reported that its activity could not be recorded")
    return FloorAnswer(floor_result_text(request, receipt, outcome), "floor_" + outcome.disposition, receipt)


async def read_explicit_floor_problem(message: str, admitted: FloorTurnInput | None = None) -> tuple[str, str] | None:
    """Work out the admitted problem and keep the turn's checked result."""
    from core.conversation.session_scope import record_solved_answer
    from core.conversation.turn_evidence_custody import record_turn_grounding

    admitted = admitted if admitted is not None else await read_floor_input(message)
    if admitted is None:
        return None
    answer = await work_out_floor_problem(message, admitted, task="conversation", origin="operator-floor-request")
    if answer is None:
        return None
    receipt = answer.receipt
    if receipt is not None:
        record_turn_grounding(
            f"Floor {receipt['kind']} request finished with {answer.status} under receipt {receipt['receipt_sha256']}."
        )
        if answer.status in {"floor_proved", "floor_refuted"}:
            record_solved_answer(f"Floor {receipt['kind']} proof", answer.text)
        if admitted.show_receipt and answer.status != "invalid_floor_request":
            return f"{answer.text}\n\n```json\n{json.dumps(receipt, sort_keys=True, indent=2)}\n```", answer.status
    return answer.text, answer.status
