"""Admit an explicit Floor problem as an ordinary, grounded chat turn."""
from __future__ import annotations

import asyncio
import hashlib
import json
import time
from dataclasses import dataclass
from typing import Any

from pydantic import ValidationError

_SCHEMA = "aura.floor_problem.v1"


@dataclass(frozen=True, slots=True)
class FloorTurnInput:
    data: str
    source_sha256: str
    show_receipt: bool


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise ValueError("Floor request object has duplicate fields")
        out[key] = value
    return out


def floor_problem_from_message(message: str) -> FloorTurnInput | None:
    """Recognize a whole, explicitly expressed mathematical problem."""
    text = message.strip()
    if len(text) > 96_000:
        return None
    is_document = text.startswith("{")
    if is_document:
        try:
            row = json.loads(text, object_pairs_hook=_unique_object)
        except (ValueError, RecursionError):
            return None
    else:
        from core.reasoning.quantified_integer_problem import read_quantified_integer_problem

        row = read_quantified_integer_problem(text)
    if not isinstance(row, dict) or row.get("schema") != _SCHEMA:
        return None
    return FloorTurnInput(json.dumps(row, separators=(",", ":")), hashlib.sha256(message.encode()).hexdigest(),
                          show_receipt=is_document)


async def read_explicit_floor_problem(message: str, admitted: FloorTurnInput | None = None) -> tuple[str, str] | None:
    """Work out the admitted problem and keep the turn's checked result."""
    admitted = admitted if admitted is not None else floor_problem_from_message(message)
    if admitted is None:
        return None
    if admitted.source_sha256 != hashlib.sha256(message.encode()).hexdigest():
        return None

    from core.cognition.floor_problem import FloorProblemRequest
    from core.cognition.floor_procedure import FLOOR_PROBLEM, FLOOR_WAY, ObservedFloorProblem
    from core.cognition.her_ways_of_thinking import integer_decision_proof
    from core.cognition.invoking_herself import Concern, record_closed_invocation
    from core.conversation.session_scope import record_solved_answer
    from core.conversation.turn_evidence_custody import record_turn_grounding

    began = time.monotonic()
    try:
        request = FloorProblemRequest.model_validate_json(admitted.data)
        observation = ObservedFloorProblem(
            request, frozenset({"operator-floor-request:" + admitted.source_sha256}),
        )
        concern = Concern(message, "integer decision proof", task="conversation", private=True,
                          problems={FLOOR_PROBLEM: {"observation": observation}})
        receipt = await integer_decision_proof(concern)
        if receipt is None:
            return "The Floor proof did not produce a checked result.", "floor_unresolved"
    except ValidationError as exc:
        problems = [f"{'.'.join(map(str, error['loc']))} {error['msg']}"
                    for error in exc.errors(include_input=False)[:6]]
        return "The Floor request needs a correction. " + "\n".join(problems), "invalid_floor_request"
    except ValueError as exc:
        return f"I couldn't run the Floor request. {exc}", "invalid_floor_request"

    status = receipt["status"]
    record_turn_grounding(f"Floor {receipt['kind']} finished with {status} under receipt {receipt['receipt_sha256']}.")
    if status == "invalid":
        return f"I couldn't run the Floor request. {receipt['reason']}", "invalid_floor_request"
    from core.runtime.errors import record_degradation

    try:
        await asyncio.to_thread(record_closed_invocation, concern, FLOOR_WAY, receipt, time.monotonic() - began,
                                verified=status in {"proved", "refuted"})
    except (OSError, ValueError, RuntimeError) as exc:
        record_degradation("chat.floor_proof_outcome", exc, severity="warning",
                           action="kept the proof result and reported that its activity could not be recorded")
    if receipt["kind"] == "minimax" and status == "proved":
        summary = f"The exact minimax value is {receipt['value']}."
        if receipt["next_action"] is not None:
            name, value = receipt["next_action"]
            summary += f" The policy chooses {value} for {name} at the supplied position."
    elif status == "proved":
        summary = "I proved a safety invariant and a legal policy over the state space in this receipt."
        if receipt["proof_source"] == "reverified_prior_policy":
            summary = "I reused a policy from an earlier problem and checked it against this model. All safety obligations held."
    elif status == "refuted":
        summary = "The proposed regime cannot meet its entry obligations under this transition model."
    else:
        summary = "The proof is unresolved. " + (receipt.get("reason") or "Some proof obligations remain open.")
    if status in {"proved", "refuted"}:
        record_solved_answer(f"Floor {receipt['kind']} proof", summary)
    if not admitted.show_receipt:
        return summary, "floor_" + status
    return f"{summary}\n\n```json\n{json.dumps(receipt, sort_keys=True, indent=2)}\n```", "floor_" + status
