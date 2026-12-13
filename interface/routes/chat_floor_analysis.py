"""Deliver a checked Floor problem as an ordinary chat turn."""
from __future__ import annotations

import json

from core.cognition.floor_execution import read_floor_input as read_floor_input
from core.cognition.floor_execution import work_out_floor_problem as work_out_floor_problem
from core.cognition.floor_source import FloorTurnInput
from core.cognition.floor_source import floor_problem_from_message as floor_problem_from_message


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
