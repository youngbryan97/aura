"""Execute the Floor proof from a complete admitted observation."""
from __future__ import annotations

import hashlib
import logging
import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from pydantic import ValidationError

from core.cognition.floor_source import (
    FloorTurnInput,
    floor_problem_from_message,
    has_floor_problem_syntax,
)
from core.runtime.executors import run_interactive_cpu
from core.runtime.the_turn_clock import time_for_supporting_read

logger = logging.getLogger(__name__)
FLOOR_TASK_TOOL = "prove_floor"
FLOOR_INPUT_DEFERRED = "floor_input_deferred"


class FloorInputDeferred(TimeoutError):
    """A possible formal request did not get a conclusive input reading."""

    def __init__(self) -> None:
        super().__init__("The exact problem reader ran out of time. I can check the problem if you retry.")


async def read_floor_input(message: str) -> FloorTurnInput | None:
    """Compile the request on the interactive CPU lane before handing it to the proof worker."""
    if not has_floor_problem_syntax(message):
        return None
    try:
        return await run_interactive_cpu(floor_problem_from_message, message, timeout_s=time_for_supporting_read(6.0))
    except TimeoutError as exc:
        logger.warning("The Floor request reader exceeded its interactive budget.")
        raise FloorInputDeferred() from exc


@dataclass(frozen=True, slots=True)
class FloorAnswer:
    text: str
    status: str
    receipt: dict[str, Any] | None = None
    complete: bool = False

    @property
    def deferred(self) -> bool:
        return self.status == FLOOR_INPUT_DEFERRED or bool(self.receipt and self.receipt.get("resource_admission"))


async def work_out_floor_problem(
    message: str, admitted: FloorTurnInput, *, task: str, origin: str, source_roots: frozenset[str] = frozenset(),
) -> FloorAnswer | None:
    """Use the same checked computation for conversational and retained work."""
    if admitted.source_sha256 != hashlib.sha256(message.encode()).hexdigest():
        return None

    # Bind the entire interpretation, including any clause order and
    # corrections, even if a caller stripped all natural-language metadata.
    try:
        if await read_floor_input(message) != admitted:
            return None
    except FloorInputDeferred as exc:
        return FloorAnswer(str(exc), FLOOR_INPUT_DEFERRED)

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
            request, source_roots | {origin + ":" + admitted.source_sha256},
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
    return FloorAnswer(floor_result_text(request, receipt, outcome), "floor_" + outcome.disposition, receipt,
                       complete=outcome.complete)


def check_floor_result(result: Mapping[str, Any], source: str, *, source_root: str) -> bool:
    """Rebind a retained formal reading and check its reported outcome."""
    from core.cognition.floor_problem import (
        FloorCompoundGameProblem, FloorGameProblem, FloorProblemRequest,
        floor_proof_outcome, floor_receipt_matches, solve_floor_problem,
    )
    from core.cognition.floor_result_text import floor_result_text

    receipt = result.get("computation_receipt")
    if (not isinstance(receipt, dict) or result.get("proof_sha256") != receipt.get("receipt_sha256")
            or result.get("source_root") != source_root):
        return False
    try:
        admitted = floor_problem_from_message(source)
        if admitted is None or result.get("source_sha256") != admitted.source_sha256:
            return False
        request = FloorProblemRequest.model_validate_json(admitted.data)
        if not floor_receipt_matches(receipt, request):
            return False
        outcome = floor_proof_outcome(request, receipt)
        if not outcome.complete or result.get("summary") != floor_result_text(request, receipt, outcome):
            return False
        # Quantified-choice proofs have a deterministic metered replay.
        # This also rejects a rewritten value whose receipt digest was rebuilt.
        if isinstance(request.problem, FloorCompoundGameProblem):
            # Older receipts proved differently named components separately.
            # Both forms have a deterministic replay under the original request.
            transported = any("transported_from" in group for group in receipt.get("groups", []))
            checked = solve_floor_problem(request, allow_compound_renaming=transported)
            return checked["receipt_sha256"] == receipt["receipt_sha256"]
        if isinstance(request.problem, FloorGameProblem):
            return solve_floor_problem(request)["receipt_sha256"] == receipt["receipt_sha256"]
    except (TypeError, ValueError, KeyError, RecursionError):
        return False
    return True
