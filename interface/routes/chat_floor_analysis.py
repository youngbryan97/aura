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


@dataclass(frozen=True, slots=True)
class FloorAnswer:
    text: str
    status: str
    receipt: dict[str, Any] | None = None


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


async def work_out_floor_problem(
    message: str, admitted: FloorTurnInput, *, task: str, origin: str,
) -> FloorAnswer | None:
    """Use the same checked computation for conversational and retained work."""
    if admitted.source_sha256 != hashlib.sha256(message.encode()).hexdigest():
        return None

    from core.cognition.floor_problem import FloorProblemRequest
    from core.cognition.floor_procedure import FLOOR_PROBLEM, FLOOR_WAY, ObservedFloorProblem
    from core.cognition.her_ways_of_thinking import integer_decision_proof
    from core.cognition.invoking_herself import Concern, record_closed_invocation

    began = time.monotonic()
    try:
        request = FloorProblemRequest.model_validate_json(admitted.data)
        observation = ObservedFloorProblem(
            request, frozenset({origin + ":" + admitted.source_sha256}),
        )
        concern = Concern(message, "integer decision proof", task=task, private=True,
                          problems={FLOOR_PROBLEM: {"observation": observation}})
        receipt = await integer_decision_proof(concern)
        if receipt is None:
            return FloorAnswer("The Floor proof did not produce a checked result.", "floor_unresolved")
    except ValidationError as exc:
        problems = [f"{'.'.join(map(str, error['loc']))} {error['msg']}"
                    for error in exc.errors(include_input=False)[:6]]
        return FloorAnswer("The Floor request needs a correction. " + "\n".join(problems), "invalid_floor_request")
    except ValueError as exc:
        return FloorAnswer(f"I couldn't run the Floor request. {exc}", "invalid_floor_request")

    status = receipt["status"]
    if status == "invalid":
        return FloorAnswer(f"I couldn't run the Floor request. {receipt['reason']}", "invalid_floor_request", receipt)
    from core.runtime.errors import record_degradation

    try:
        await asyncio.to_thread(record_closed_invocation, concern, FLOOR_WAY, receipt, time.monotonic() - began,
                                verified=status in {"proved", "refuted"})
    except (OSError, ValueError, RuntimeError) as exc:
        record_degradation("floor_proof_outcome", exc, severity="warning",
                           action="kept the proof result and reported that its activity could not be recorded")
    if receipt["kind"] == "minimax" and status == "proved":
        position = " at the observed position" if receipt.get("observed_prefix") else ""
        summary = f"The exact minimax value{position} is {receipt['value']}."
        if receipt["next_action"] is not None:
            name, value = receipt["next_action"]
            summary += f" The policy chooses {value} for {name} at the supplied position."
    elif receipt["kind"] == "transition" and status == "proved":
        count = receipt["retained_count"]
        summary = (f"The transition and supplied observations leave {count} distinct possible states."
                   if count is not None else "The receipt contains the exact symbolic state after the transition.")
    elif receipt["kind"] == "transition" and status == "refuted":
        step = receipt["conflict_step"]
        summary = f"The observation at step {step} cannot follow from the preceding states and transition."
    elif status == "proved":
        summary = "I proved a safety invariant and a legal policy over the state space in this receipt."
        if receipt["proof_source"] in {"reverified_prior_policy", "reverified_analogue"}:
            summary = "I checked a policy from a related problem against this model. All safety obligations held."
    elif status == "refuted":
        summary = "The proposed regime cannot meet its entry obligations under this transition model."
    else:
        summary = "The proof is unresolved. " + (receipt.get("reason") or "Some proof obligations remain open.")
    return FloorAnswer(summary, "floor_" + status, receipt)


async def read_explicit_floor_problem(message: str, admitted: FloorTurnInput | None = None) -> tuple[str, str] | None:
    """Work out the admitted problem and keep the turn's checked result."""
    from core.conversation.session_scope import record_solved_answer
    from core.conversation.turn_evidence_custody import record_turn_grounding

    admitted = admitted if admitted is not None else floor_problem_from_message(message)
    if admitted is None:
        return None
    answer = await work_out_floor_problem(message, admitted, task="conversation", origin="operator-floor-request")
    if answer is None:
        return None
    receipt = answer.receipt
    if receipt is not None:
        record_turn_grounding(
            f"Floor {receipt['kind']} finished with {receipt['status']} under receipt {receipt['receipt_sha256']}."
        )
        if answer.status in {"floor_proved", "floor_refuted"}:
            record_solved_answer(f"Floor {receipt['kind']} proof", answer.text)
        if admitted.show_receipt and answer.status != "invalid_floor_request":
            return f"{answer.text}\n\n```json\n{json.dumps(receipt, sort_keys=True, indent=2)}\n```", answer.status
    return answer.text, answer.status
