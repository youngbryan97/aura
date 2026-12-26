"""Render the observed contents of a checked Floor receipt."""
from __future__ import annotations

from typing import Any

from core.cognition.floor_problem import (
    FloorCompoundGameProblem,
    FloorDivisibilityProblem,
    FloorFixedDivisorProblem,
    FloorGameProblem,
    FloorProblemRequest,
    FloorProofOutcome,
)


def _summarize_divisibility(problem: FloorDivisibilityProblem, receipt: dict[str, Any]) -> str:
    divisor = str(problem.divisor)
    divisor = divisor if len(divisor) <= 80 else "the supplied divisor"
    if receipt["status"] == "proved":
        scope = " for every integer assignment" if problem.variables else ""
        conclusion = f"The polynomial is divisible by {divisor}{scope}."
        checked = receipt.get("checked")
        if receipt.get("proof_method") == "independent_product":
            return (f"{conclusion} I worked out the greatest common divisor of each factor's values on its own axes. "
                    f"Their product is a multiple of {divisor}. The proof needed {checked:,} evaluations.")
        if checked == 0:
            return f"{conclusion} Every coefficient is already a multiple of {divisor}."
        if problem.variables and type(checked) is int and checked > 0:
            assignments = "assignment" if checked == 1 else "assignments"
            return (
                f"{conclusion} I checked {checked:,} integer {assignments}. At any integer input, "
                "the polynomial's value is an integer combination of those checked values, "
                "up to a multiple of the divisor. Each checked value had remainder zero."
            )
        return conclusion
    remainder = str(receipt["remainder"])
    remainder = f"a remainder of {remainder}" if len(remainder) <= 80 else "a nonzero remainder"
    assignment = ", ".join(f"{name} = {receipt['counterexample'][name]}" for name in problem.variables)
    if assignment:
        return f"The polynomial is not always divisible by {divisor}. At {assignment}, it leaves {remainder}."
    return f"The constant is not divisible by {divisor}. It leaves {remainder}."


def _summarize_game_result(problem: FloorGameProblem, receipt: dict[str, Any]) -> str:
    remaining = problem.decisions[len(problem.observed_prefix):]
    value = receipt["value"]
    if not remaining:
        return f"With all choices fixed, the exact value is {value}."

    next_action = receipt["next_action"]
    if len({decision.objective for decision in remaining}) == 1:
        objective = "maximum" if remaining[0].objective == "max" else "minimum"
        scope = " with the observed choices fixed" if problem.observed_prefix else ""
        summary = f"The exact {objective}{scope} is {value} over the allowed integer choices."
        if next_action is not None:
            name, choice = next_action
            if (reflection := receipt.get("reflected_optimal_action")) is not None:
                _, other = reflection
                return f"{summary} Both {name} = {choice} and {name} = {other} attain it by reflection."
            if len(remaining) == 1:
                return f"{summary} One choice attaining it is {name} = {choice}."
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


def floor_result_text(
    request: FloorProblemRequest, receipt: dict[str, Any], outcome: FloorProofOutcome,
) -> str:
    """Use the same projection for current and restored proof results."""
    status = outcome.status
    subproofs = dict(outcome.subproofs)
    if isinstance(request.problem, FloorGameProblem) and status == "proved":
        summary = _summarize_game_result(request.problem, receipt)
    elif isinstance(request.problem, FloorCompoundGameProblem) and status == "proved":
        value = receipt["value"]
        count_proved = receipt["unique_components"]
        proof_label = "component policy" if count_proved == 1 else "component policies"
        if request.problem.shared_prefix:
            branches = receipt["branches_proved"]
            endings = "continuation" if branches == 1 else "continuations"
            scope = f"I checked {branches} possible shared {endings}, adding the component payoffs in each case."
            if receipt["next_action"] is not None:
                name, choice = receipt["next_action"]
                scope += f" An optimal shared choice is {name} = {choice}."
        else:
            scope = f"I proved {count_proved} distinct {proof_label} and composed the independent additive payoffs."
        if value is None:
            summary = f"{scope} The exact value is retained as a sum of products in the receipt."
        else:
            summary = f"{scope} The exact compound minimax value is {value}."
        count = receipt["possible_sequences"]
        if count is not None and len(count) <= 160:
            summary += f" The product contains {count} possible complete choice sequences."
        else:
            factors = " × ".join(f"{factor['base']}^{factor['exponent']}" for factor in receipt["possible_sequences_factors"])
            if len(factors) <= 160:
                summary += f" The exact number of possible choice sequences is {factors}."
            else:
                summary += " The exact product of sequence counts is in the receipt."
    elif isinstance(request.problem, FloorDivisibilityProblem) and status in {"proved", "refuted"}:
        summary = _summarize_divisibility(request.problem, receipt)
    elif isinstance(request.problem, FloorFixedDivisorProblem) and status == "proved":
        divisor = receipt["fixed_divisor"]
        domain = request.problem.lattice
        lattice = "the integer lattice"
        if domain is not None:
            lattice = "the supplied affine lattice"
            if domain.counts:
                lattice = "the specified part of the affine lattice"
        if divisor == "0":
            summary = f"The polynomial is zero throughout {lattice}, so every positive integer divides all its values there."
        else:
            value = divisor if len(divisor) <= 80 else "the exact integer in the receipt"
            summary = (
                f"The greatest common divisor of all values on {lattice} is {value}. "
                "Its positive factors are exactly the integers that divide the polynomial at every point there."
            )
            if receipt.get("proof_method") == "independent_product":
                summary += (" I computed the factors on their own axes and multiplied their greatest common divisors. "
                            f"The proof needed {receipt['checked']} evaluations.")
    elif receipt["kind"] == "position_index" and status == "proved":
        address = receipt["address"]
        assignment = ", ".join(f"{name} = {value}" for name, value in sorted(receipt["position"].items()))
        numerator, denominator = address["numerator"], address["denominator"]
        coordinate = f"`{numerator}/{denominator}`" if len(numerator) + len(denominator) <= 160 else "given in the receipt"
        point = f"`{assignment}`" if len(assignment) <= 512 else "given in the receipt"
        summary = f"The position {point} and its exact address {coordinate} correspond in the retained state space."
    elif receipt["kind"] == "position_index" and status == "refuted":
        summary = receipt["reason"].capitalize() + "."
    elif receipt["kind"] == "distinct_placements" and status == "proved":
        if "orbits" in receipt:
            summary = (f"The {receipt['position_count']} allowed placements form {receipt['orbits']} exact "
                       f"equivalence classes under the {receipt['group_order']} checked slot permutations.")
        else:
            address = receipt["address"]
            ordinal, population = address["numerator"], address["denominator"]
            summary = (f"The placement has ordinal {ordinal} among {population} collision-free placements."
                       if len(ordinal) + len(population) <= 160
                       else "The receipt gives the exact ordinal and population of collision-free placements.")
    elif receipt["kind"] == "interactions" and status == "proved":
        summary = (f"The exact additive decomposition covers {receipt['configurations']} on/off configurations "
                   f"with {len(receipt['independent_components'])} independent groups.")
    elif receipt["kind"] == "preimage" and (invariant := receipt.get("invariant")) is not None:
        if invariant["status"] == "proved":
            horizon = ("until a declared acceptable stop or indefinitely" if "acceptable_stops_count" in invariant
                       else "for any number of steps")
            summary = ("Every declared initial state is in the invariant. The candidate family can stay closed "
                       f"under the declared choices and replies {horizon}.")
            if "forbidden_overlap" in invariant["breaches"]:
                summary += " Every state in the invariant excludes the forbidden outcome."
        else:
            summary = ("The proposed invariant fails within the declared scope. The receipt identifies initial "
                       "or candidate states that violate the safety conditions.")
    elif receipt["kind"] == "preimage" and status == "proved":
        count = receipt["retained_count"]
        scope = ("have a legal action and reach the target under every legal action" if receipt.get("quantifier") == "all"
                 else "can reach the target under a legal action")
        if receipt.get("newly_reached_by_round"):
            scope = ("must eventually reach the target" if receipt.get("quantifier") == "all"
                     else "can eventually reach the target")
        if receipt.get("quantifier") == "by_owner":
            scope = ("can force eventual arrival in the target family" if receipt.get("newly_reached_by_round")
                     else "can force arrival in the target family on the next move")
        summary = (f"Exactly {count} allowed starting states {scope}."
                   if count is not None and len(count) <= 160
                   else "The receipt contains the symbolic family of starting states that lead into the target.")
    elif receipt["kind"] == "transition" and status == "proved":
        count = receipt["retained_count"]
        summary = (f"The transition and supplied observations leave {count} distinct possible states."
                   if count is not None else "The receipt contains the exact symbolic state after the transition.")
        steps = receipt["completed_steps"]
        if any("applications" in step for step in steps):
            summary += " Repeated updates were composed before checking the endpoint observations."
        if (symmetry_status := subproofs.get("symmetry")) is not None:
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
        observation_status = subproofs.get("observation")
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
            summary = "I proved the number of equivalence classes under the checked transformations. The exact counts are in the receipt."
        summary += f" The group has {receipt['group_order']} distinct transformations."
        fixed_point_count = receipt.get("fixed_counts") or receipt.get("counting_method") in {
            "weighted_cycle_types", "weighted_cyclic_divisors",
        }
        if fixed_point_count:
            summary += " The orbit count is the average number of retained positions fixed by a group element."
        if receipt["scope"] == "retained_state_and_payoff":
            summary += " Each position in a class has the same payoff."
        if subproofs.get("discover_exchanges") == "unresolved":
            summary += " This count covers the proved group. Some other coordinate exchanges remain unresolved."
        if fixed_point_count:
            summary += "\n\n" + r"\[|X/G|=\frac{1}{|G|}\sum_{g\in G}|\operatorname{Fix}(g)|\]"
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
        if calibration := receipt.get("calibration"):
            summary += f" The coordinate map is the unique affine map through the {calibration['anchor_pairs']} supplied pairs."
    elif receipt["kind"] == "transport" and status == "refuted":
        if receipt["population"] == "0":
            summary = "No retained source position maps inside the target space."
        else:
            summary = "The retained source positions include a case where " + receipt["reason"] + "."
    elif receipt["kind"] == "transport" and (probe := receipt.get("next_observation")):
        location = ", ".join(f"{name} = {value}" for name, value in probe["source"].items())
        axes = ", ".join(probe["needed_target_axes"])
        summary = (f"The supplied pairs leave the coordinate map open. Measuring {axes} at "
                   f"the source position {location} would resolve one more direction.")
    elif receipt["kind"] == "lattice_tiles" and status == "proved":
        from core.cognition.lattice_tiles import describe_tile_permutation

        summary = describe_tile_permutation(receipt)
    elif receipt["kind"] == "lattice_path" and status == "proved":
        from core.cognition.lattice_paths import describe_lattice_reach

        summary = describe_lattice_reach(receipt, show_plot=True)
    elif status == "proved":
        summary = "I proved a safety invariant and a legal policy over the state space in this receipt."
        if receipt["proof_source"] in {"reverified_prior_policy", "reverified_analogue"}:
            summary = "I checked a policy from a related problem against this model. All safety obligations held."
        if receipt.get("guarantee") == "eventual_acceptable_exit":
            summary += " The checked measure decreases at every continuing step, so the policy guarantees an acceptable exit."
    elif status == "refuted":
        summary = "The proposed regime cannot meet its entry obligations under this transition model."
    else:
        summary = "The proof is unresolved. " + (receipt.get("reason") or "Some proof obligations remain open.")
    return summary
