"""Admit an explicit Floor problem as an ordinary, grounded chat turn."""
from __future__ import annotations

import asyncio
import hashlib
import json
from typing import Any

from pydantic import ValidationError

_SCHEMA = "aura.floor_problem.v1"


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise ValueError("Floor request object has duplicate fields")
        out[key] = value
    return out


async def read_explicit_floor_problem(message: str) -> tuple[str, str] | None:
    """Interpret the whole admitted message as data in a versioned language."""
    text = message.strip()
    if len(text) > 96_000:
        return None
    if text.startswith("{"):
        try:
            row = json.loads(text, object_pairs_hook=_unique_object)
        except (ValueError, RecursionError):
            return None
    else:
        from core.reasoning.quantified_integer_problem import read_quantified_integer_problem

        row = read_quantified_integer_problem(text)
    if not isinstance(row, dict) or row.get("schema") != _SCHEMA:
        return None

    from core.cognition.floor_policy_memory import floor_policy_memory
    from core.cognition.floor_problem import FloorProblemRequest
    from core.cognition.floor_procedure import analyze_observed_floor_problem
    from core.cognition.procedure import get_procedure_registry
    from core.conversation.session_scope import record_solved_answer
    from core.conversation.turn_evidence_custody import record_turn_grounding

    try:
        request = FloorProblemRequest.model_validate(row)
        receipt = await asyncio.to_thread(
            analyze_observed_floor_problem, request, get_procedure_registry(),
            roots=frozenset({"operator-floor-request:" + hashlib.sha256(message.encode()).hexdigest()}),
            memory=floor_policy_memory(),
        )
    except ValidationError as exc:
        problems = [f"{'.'.join(map(str, error['loc']))} {error['msg']}"
                    for error in exc.errors(include_input=False)[:6]]
        return "The Floor request needs a correction. " + "\n".join(problems), "invalid_floor_request"
    except ValueError as exc:
        return f"I couldn't run the Floor request. {exc}", "invalid_floor_request"

    status = receipt["status"]
    record_turn_grounding(f"Floor {receipt['kind']} finished with {status} under receipt {receipt['receipt_sha256']}.")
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
    if not text.startswith("{"):
        return summary, "floor_" + status
    return f"{summary}\n\n```json\n{json.dumps(receipt, sort_keys=True, indent=2)}\n```", "floor_" + status
