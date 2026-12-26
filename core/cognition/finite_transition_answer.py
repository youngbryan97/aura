"""Return checked finite-transition results and their supporting diagrams."""
from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any


def settle_transition_account(given: Mapping[str, Any]) -> tuple[str, str, str, dict[str, Any]]:
    from core.cognition.transition_account import TransitionAccount, TranslationNeeded, account_reading, trial_question

    source = TransitionAccount.model_validate({key: value for key, value in given.items() if key != "within_s"})
    reading = account_reading(source.text, wording_source=source.wording_source)
    if isinstance(reading, TranslationNeeded):
        gap = {"kind": "translate_record", "entry": reading.entry, "record": reading.record}
        return ("identify the fields of an observed trial", "The trial wording is ambiguous.",
                trial_question(gap), {"status": "unresolved", "next_observation": gap})
    if reading is None:
        return ("learn a finite transition model from observed trials", "model unresolved",
                "The account needs identifiable trials with a stated goal and starting state.", {"status": "unresolved"})
    spec, explanation, _ = reading
    asked, _, method, receipt = finite_trace_answer(spec.model_dump(mode="json"), use_memory=False)
    if source.wording_source is not None:
        from core.runtime.chat_delivery_journal import canonical_request_hash

        receipt["wording_transfer"] = canonical_request_hash(source.model_dump(mode="json"))
    method = explanation + method
    if receipt["status"] != "proved":
        if question := trial_question(receipt.get("next_observation")):
            method += " " + question
        return asked, "The trials leave the question open.", method, receipt
    proof = receipt["abstraction"]
    value, _ = proof["outcomes"][proof["start_class"]]
    conclusion = ("The model guarantees reaching the goal." if value == 1
                  else "No policy guarantees reaching the goal in this model.")
    premise = ("This assumes the listed outcomes are exhaustive." if spec.require_outcome_inventories
               else "This assumes that repeating a choice in the same state always has the same result.")
    return asked, conclusion, f"{premise} {method}", receipt


def finite_trace_answer(
    given: Mapping[str, Any], *, use_memory: bool = True,
) -> tuple[str, str, str, dict[str, Any]]:
    from core.cognition.finite_outcome_memory import FiniteOutcomeMemory
    from core.cognition.finite_trace_model import (
        FiniteTraceSpec,
        learn_finite_trace,
        winning_policy_diagram,
    )

    memory = FiniteOutcomeMemory() if use_memory else None
    asked = "learn a finite transition model from observed trials"
    spec = FiniteTraceSpec.model_validate({key: value for key, value in given.items() if key != "within_s"})
    try:
        receipt = learn_finite_trace(spec, memory=memory, retain_outcomes=use_memory)
    except ValueError as exc:
        return asked, "model unresolved", str(exc), {"status": "unresolved"}
    if receipt.get("contradictory_read") is not None:
        return asked, "model unresolved", "The observations disagree about a state or route.", receipt
    if receipt["status"] == "proved":
        _, answer, method, _ = finite_abstraction_answer(receipt["abstraction"], asked, show_certificate=False)
        if receipt.get("environment_choices"):
            method += (" The policy covers every listed and observed outcome. The environment's choices are "
                       "adversarial in this calculation. Transition distances include their resolution steps.")
        if receipt.get("reuse") == "rechecked":
            method += " The prior certificate was rechecked against this transition model."
        elif receipt.get("reuse") == "recomputed":
            method += " The prior certificate did not cover this model. The worker proved the result from the current trials."
    else:
        answer = "model unresolved"
        missing_states = receipt.get("missing_state_observations", ())
        missing_inventories = receipt.get("missing_action_inventories", ())
        conflicting_inventories = receipt.get("conflicting_action_inventories", {})
        if missing_inventories or conflicting_inventories:
            method = f"Trials cover {receipt['observed_state_actions']} state and action pairs."
            if missing_inventories:
                method += f" The full list of legal actions at {missing_inventories[0]!r} is still unknown."
            if conflicting_inventories:
                name = next(iter(conflicting_inventories))
                method += f" Observations disagree about which actions are legal at {name!r}."
        else:
            method = f"{receipt['observed_state_actions']} of {receipt['declared_state_actions']} legal choices were observed."
        if receipt["missing"]:
            state, action = receipt["missing"][0]
            method += f" One unobserved choice is {action!r} at {state!r}."
        if receipt["conflicts"]:
            conflict = receipt["conflicts"][0]
            method += f" Trials of {conflict['action']!r} at {conflict['state']!r} disagree on the successor."
        if receipt.get("undeclared_outcome_inventories"):
            state, action = receipt["undeclared_outcome_inventories"][0]
            method += f" The outcome inventory for {action!r} at {state!r} still needs an admitted legal action."
        if receipt.get("conflicting_outcome_inventories"):
            conflict = receipt["conflicting_outcome_inventories"][0]
            method += f" The outcome readings for {conflict['action']!r} at {conflict['state']!r} conflict."
        if receipt.get("missing_outcomes"):
            missing_outcome = receipt["missing_outcomes"][0]
            method += (f" The listed outcome {missing_outcome['successors'][0]!r} for "
                       f"{missing_outcome['action']!r} at {missing_outcome['state']!r} has not been observed.")
        if missing_states:
            method += f" The trace identifies {len(missing_states)} states that still need descriptions."
        if observation := receipt.get("next_observation"):
            kind, state = observation["kind"], observation["state"]
            path = observation["path"]
            distance = len(path)
            if distance == 0:
                location = "at the starting state"
            else:
                steps = "action" if distance == 1 else "actions"
                location = f"{distance} {steps} from the start"
            method += f" The nearest gap is {location}."
            if observation.get("conditional_route"):
                method += " Reaching it depends on which outcomes occur along the route."
            if kind == "observe_state":
                method += f" Observe the state {state!r} and whether it is terminal."
            elif kind == "observe_actions":
                method += f" Observe the full list of legal actions at {state!r}."
            elif kind == "probe_action":
                method += f" Check whether {observation['action']!r} is available at {state!r} and observe its result if available."
            elif kind == "reconcile_actions":
                method += f" Reconcile the observations of legal actions at {state!r}."
            elif kind == "reconcile_outcomes":
                method += f" Reconcile the outcome inventory for {observation['action']!r} at {state!r}."
            elif kind == "observe_outcome_inventory":
                method += f" Obtain the full list of possible outcomes of {observation['action']!r} at {state!r}."
            elif kind == "observe_outcome":
                method += f" Obtain a trial of a missing outcome for {observation['action']!r} at {state!r}."
            else:
                verb = "Reconcile the trials of" if kind == "reconcile" else "Observe"
                method += f" {verb} {observation['action']!r} at {state!r}."
            if path:
                edge = path[-1]
                method += f" The supplied trial of {edge['action']!r} at {edge['before']!r} reached {edge['after']!r}."
    if spec.coverage == "reachable":
        method += (
            f" This check covers {receipt['states_in_scope']} states reached through observed trials."
            f" The inventory lists {receipt['states_in_inventory']} states."
        )
    if memory is not None:
        method += memory.report()
    if spec.show_policy and receipt["status"] == "proved":
        if diagram := winning_policy_diagram(receipt):
            method += ("\n\nOne checked policy reaches the goal for every response in the model."
                       f"\n\n```aura-policy\n{diagram}\n```")
        else:
            method += " The result has no winning policy that fits the chat diagram."
    if spec.show_certificate:
        method += f"\n\n```json\n{json.dumps(receipt, ensure_ascii=True, sort_keys=True)}\n```"
    return asked, answer, method, receipt


def finite_abstraction_answer(
    receipt: dict[str, Any], asked: str, *, show_certificate: bool, asked_start: str = "",
) -> tuple[str, str, str, dict[str, Any]]:
    value, turns = receipt["outcomes"][receipt["start_class"]]
    moves = (receipt["optimal_actions"][receipt["start_class"]] if "optimal_actions" in receipt
             else receipt["optimal_actions_by_state"][asked_start])
    if turns < 0:
        terminal = "At the start, the model's optimal choices have value 0. No terminal distance was established."
    elif turns == 0:
        terminal = f"The starting state is already terminal, with value {value}."
    else:
        actions = "action" if turns == 1 else "actions"
        terminal = f"With optimal choices in the model, the starting state reaches terminal value {value} in {turns} {actions}."
    if moves:
        description = "An optimal first action is" if len(moves) == 1 else "The optimal first actions are"
        named = json.dumps(moves[0] if len(moves) == 1 else moves)
        terminal += f" {description} {named}."
    basis = ("The classes preserve who acts, terminal values and reachable successor classes. "
             "Each state keeps its own legal actions." if asked_start and "optimal_actions_by_state" in receipt
             else "Every class preserves observations, legal actions and successor classes in the supplied model.")
    method = f"{basis} {terminal}"
    if show_certificate:
        method += f"\n\n```json\n{json.dumps(receipt, ensure_ascii=True, sort_keys=True)}\n```"
    states, classes = receipt["states"], receipt["classes"]
    return (
        asked,
        f"{classes} exact classes covering {states} states",
        method,
        receipt,
    )
