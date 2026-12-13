"""Admit an explicit Floor problem as an ordinary, grounded chat turn."""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from pydantic import ValidationError

from core.cognition.floor_source import (
    FloorTurnInput,
    floor_problem_from_message as floor_problem_from_message,
    has_floor_problem_syntax,
)
from core.runtime.executors import run_interactive_cpu

if TYPE_CHECKING:
    from core.cognition.floor_problem import FloorGameProblem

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


def _summarize_game_result(problem: FloorGameProblem, receipt: dict[str, Any]) -> str:
    remaining = problem.decisions[len(problem.observed_prefix):]
    value = receipt["value"]
    if not remaining:
        return f"With all choices fixed, the exact value is {value}."

    next_action = receipt["next_action"]
    if len({decision.objective for decision in remaining}) == 1:
        objective = "maximum" if remaining[0].objective == "max" else "minimum"
        scope = " with the observed choices fixed" if problem.observed_prefix else ""
        summary = f"The exact {objective}{scope} is {value}."
        if next_action is not None:
            name, choice = next_action
            if len(remaining) == 1:
                return f"{summary} It occurs at {name} = {choice}."
            return f"{summary} An optimal first choice is {name} = {choice}."
        return summary

    position = " at the observed position" if problem.observed_prefix else ""
    summary = f"The exact minimax value{position} is {value}."
    if next_action is not None:
        name, choice = next_action
        if receipt.get("proof_scope") == "current_position":
            summary += f" An optimal next choice at this position is {name} = {choice}."
        else:
            summary += f" The policy chooses {choice} for {name} at the supplied position."
    return summary


async def work_out_floor_problem(
    message: str, admitted: FloorTurnInput, *, task: str, origin: str,
) -> FloorAnswer | None:
    """Use the same checked computation for conversational and retained work."""
    if admitted.source_sha256 != hashlib.sha256(message.encode()).hexdigest():
        return None

    from core.cognition.floor_problem import FloorGameProblem, FloorProblemRequest, floor_proof_outcome, seal_floor_result
    from core.cognition.floor_procedure import FLOOR_PROBLEM, FLOOR_WAY, ObservedFloorProblem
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
    if isinstance(request.problem, FloorGameProblem) and status == "proved":
        summary = _summarize_game_result(request.problem, receipt)
    elif receipt["kind"] == "transition" and status == "proved":
        count = receipt["retained_count"]
        summary = (f"The transition and supplied observations leave {count} distinct possible states."
                   if count is not None else "The receipt contains the exact symbolic state after the transition.")
        steps = receipt["completed_steps"]
        if any("applications" in step for step in steps):
            summary += " Repeated updates were composed before checking the endpoint observations."
        if (symmetry_status := dict(outcome.subproofs).get("symmetry")) is not None:
            if symmetry_status == "proved":
                classes = receipt["symmetry"]["orbits"]
                if len(classes) <= 160:
                    summary += f" Under the checked symmetry, they form {classes} equivalence classes."
                else:
                    summary += " The receipt holds the exact number of classes under the checked symmetry."
            elif symmetry_status == "refuted":
                summary += " The proposed symmetry changes the states retained after those observations."
            else:
                summary += " The symmetry of the retained states remains unresolved."
        observation_status = dict(outcome.subproofs).get("observation")
        if observation_status == "proved":
            observation = receipt["observation"]
            if observation["readings"]:
                summary += f" The additional readings leave {observation['population']} possible states."
            best = observation["best_measurement"]
            if best:
                summary += f" I would measure {best} next."
            else:
                summary += " None of the proposed measurements repays its cost."
        elif observation_status == "refuted":
            reading = receipt["observation"]["conflicting_reading"]
            summary += f" None of those states can give a reading of {reading['value']} for {reading['probe']}."
        elif observation_status is not None:
            summary += " The measurement plan remains unresolved."
    elif receipt["kind"] == "transition" and status == "refuted":
        step = receipt["conflict_step"]
        summary = f"The observation at step {step} cannot follow from the preceding states and transition."
    elif receipt["kind"] == "observation" and status == "proved":
        best = receipt["best_measurement"]
        summary = (f"Under the supplied state model, I would measure {best}."
                   if best else "Under the supplied state model, none of the measurements repays its cost.")
        if receipt["readings"] and receipt["population"] is not None:
            summary = f"The supplied readings leave {receipt['population']} possible states. " + summary
    elif receipt["kind"] == "observation" and status == "refuted":
        reading = receipt["conflicting_reading"]
        summary = f"No state consistent with the preceding evidence gives {reading['value']} for {reading['probe']}."
    elif receipt["kind"] == "symmetry" and status == "proved":
        population, orbits = receipt["population"], receipt["orbits"]
        if len(population) + len(orbits) <= 320:
            summary = f"The symmetry groups {population} retained positions into {orbits} equivalence classes."
        else:
            summary = "I proved the number of rotational equivalence classes. The exact counts are in the receipt."
        summary += f" The group has {receipt['group_order']} distinct transformations."
        if receipt["scope"] == "retained_state_and_payoff":
            summary += " Each position in a class has the same payoff."
        if dict(outcome.subproofs).get("discover_exchanges") == "unresolved":
            summary += " This count covers the proved group. Some other coordinate exchanges remain unresolved."
    elif receipt["kind"] == "symmetry" and status == "refuted":
        summary = "The proposed symmetry does not hold. " + receipt["reason"].capitalize() + "."
    elif receipt["kind"] == "transport" and status == "proved":
        correction = receipt["correction"]
        summary = "The shifted calculation follows from the original over every retained source position."
        if receipt.get("excluded_by_target", "0") != "0":
            summary = "The shifted calculation follows for the source positions that map inside the target space."
        if correction == "supplied":
            summary += " The supplied correction holds throughout."
        elif receipt.get("correction_terms"):
            summary += " The receipt gives the polynomial correction in the original coordinates."
        elif len(correction) <= 80:
            summary += f" Multiply the original result by {receipt['source_scale']} and add {correction}."
    elif receipt["kind"] == "transport" and status == "refuted":
        if receipt["population"] == "0":
            summary = "No retained source position maps inside the target space."
        else:
            summary = "The retained source positions include a case where " + receipt["reason"] + "."
    elif status == "proved":
        summary = "I proved a safety invariant and a legal policy over the state space in this receipt."
        if receipt["proof_source"] in {"reverified_prior_policy", "reverified_analogue"}:
            summary = "I checked a policy from a related problem against this model. All safety obligations held."
    elif status == "refuted":
        summary = "The proposed regime cannot meet its entry obligations under this transition model."
    else:
        summary = "The proof is unresolved. " + (receipt.get("reason") or "Some proof obligations remain open.")
    return FloorAnswer(summary, "floor_" + outcome.disposition, receipt)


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
