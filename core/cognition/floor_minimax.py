"""Typed minimax proofs and additive composition of independent components."""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from core.cognition.factored_floor_game import FloorDecision, prove_floor_turn, solve_factored_floor_game
from core.cognition.floor_domain_discovery import discover_decision_choices
from core.cognition.floor_problem import (
    FloorCompoundGameProblem, _MAX_BITS, _choices, _digest, _domain, _population, seal_floor_result,
)
from core.cognition.floor_symmetry import proved_payoff_symmetries
from core.cognition.integer_possibilities import choices_size
from core.cognition.the_floor_she_stands_on import FloorResourceLimit, OutOfFuel, _Meter

if TYPE_CHECKING:
    from core.cognition.floor_problem import FloorGameGroup, FloorGameProblem, FloorProblemRequest, _Compiler


def minimax(request: FloorProblemRequest, problem: FloorGameProblem, compiler: _Compiler,
             *, include_population_factors: bool = False) -> dict[str, Any]:
    """Settle the admitted local game and project its checked outcome."""
    moves = []
    inferred = {}
    work = 0
    for move in problem.decisions:
        choices = _choices(move.choices) if move.choices is not None else None
        if move.where is not None:
            if work >= request.fuel:
                return {"status": "unresolved", "reason": "choice discovery consumed the computation budget", "work": work}
            found = discover_decision_choices(compiler.program(move.where, (move.variable,)), choices,
                                              fuel=request.fuel - work, max_cells=request.space)
            work += found.steps
            if not found.choices:
                # An empty move domain is neither an optimum nor an
                # executable policy. Keep it out of the game solver.
                return {"status": "unresolved", "reason": found.reason, "blocked_decision": move.variable, "work": work}
            choices = found.choices
            inferred[move.variable] = _domain(choices)
        if choices is None:
            raise ValueError(f"{move.variable} needs a choice domain or a decision predicate")
        moves.append(FloorDecision(move.variable, move.objective, choices))
    payoff = compiler.program(problem.payoff, tuple(move.name for move in moves))
    if work >= request.fuel:
        return {"status": "unresolved", "reason": "choice discovery consumed the computation budget", "work": work}
    solved = solve_factored_floor_game(
        moves, payoff, observed_prefix=problem.observed_prefix,
        fuel=request.fuel - work, max_table_entries=request.space,
    )
    remaining = request.fuel - work - solved.work
    turn = (prove_floor_turn(solved, fuel=remaining, max_cache_entries=request.space)
            if solved.unresolved is not None and remaining > 0 else None)
    if turn is not None:
        work += turn.work
    turn_proved = turn is not None and turn.reason is None
    next_action = turn.next_action if turn_proved else solved.next_action(problem.observed_prefix)
    reflected_action = None
    if next_action is not None and len(moves) - len(problem.observed_prefix) == 1:
        name, choice = next_action
        if name in payoff.scope:
            domains = {move.name: frozenset({value})
                       for move, value in zip(moves, problem.observed_prefix)}
            domains[name] = moves[-1].choices
            proof = _Meter(max(0, request.fuel - work - solved.work), integer_bits=_MAX_BITS)
            _, reflections = proved_payoff_symmetries(payoff, domains, (name,), meter=proof)
            work += proof.used
            if reflections:
                ((_, offset),) = reflections
                image = offset - choice
                if image != choice:
                    reflected_action = name, image
    answer = {
        "status": "proved" if solved.unresolved is None or turn_proved else "unresolved",
        "reason": None if turn_proved else solved.unresolved,
        "value": turn.value if turn_proved else solved.value,
        "observed_prefix": problem.observed_prefix,
        "next_action": next_action,
        **({"reflected_optimal_action": reflected_action} if reflected_action is not None else {}),
        "proof_scope": "current_position" if turn_proved else "full_policy" if solved.unresolved is None else "open",
        "state_search": None if turn is None else {
            "visited": turn.visited, "open_reason": turn.reason,
            "equivalent_positions_reused": turn.equivalent_positions_reused,
            "payoff_coverage": None if not turn_proved else "symbolic" if turn.symbolic_coverage else "enumerated",
        },
        "work": work + solved.work,
        "discovered_choices": inferred,
        "possible_sequences": _population(solved.possible_sequences),
        "possible_sequences_bits": solved.possible_sequences.bit_length(),
        "payoff_evaluations": solved.payoff_evaluations + (turn.evaluated if turn is not None else 0),
        "symmetry_reused_rows": solved.symmetry_reused_rows,
        "component_reuses": solved.component_reuses,
        "conditional_reuses": solved.conditional_reuses,
        "abstract_factors": solved.abstract_factors,
        "reduction_rows": solved.reduction_rows,
        "largest_separator": solved.largest_separator,
        "peak_table_entries": solved.peak_table_entries,
    }
    if include_population_factors:
        counts = Counter(choices_size(move.choices) for move in solved.decisions)
        answer["population_factors"] = [
            {"base": str(base), "exponent": copies} for base, copies in sorted(counts.items()) if base > 1
        ]
    return answer


def _component_key(game: FloorGameProblem, *, allow_renaming: bool) -> str:
    data = game.model_dump(mode="json")
    if allow_renaming:
        if len({move.variable for move in game.decisions}) != len(game.decisions):
            raise ValueError("A component needs distinct decision names.")
        # Floor terms read positional arguments. Every other part of the
        # request, including the decision order and fixed prefix, stays exact.
        for index, move in enumerate(data["decisions"]):
            move["variable"] = index
    return _digest(data)


def _transport_component(
    request: FloorProblemRequest, game: FloorGameProblem, source: FloorGameProblem,
    proof: dict[str, Any], budget: int,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    names = {old.variable: new.variable for old, new in zip(source.decisions, game.decisions, strict=True)}
    if all(old == new for old, new in names.items()):
        return proof, None
    result = {key: value for key, value in proof.items()
              if key not in {"schema", "kind", "request_sha256", "receipt_sha256"}}
    for key in ("next_action", "reflected_optimal_action"):
        if result.get(key) is not None:
            name, action = result[key]
            result[key] = names[name], action
    result["discovered_choices"] = {names[name]: choice for name, choice in proof["discovered_choices"].items()}
    target = request.model_copy(update={"problem": game, "fuel": budget})
    return seal_floor_result(target, result), {"receipt_sha256": proof["receipt_sha256"], "names": names}


def compound_minimax(request: FloorProblemRequest, problem: FloorCompoundGameProblem,
                      compiler: _Compiler, *, allow_renaming: bool = True) -> dict[str, Any]:
    """Prove independent repeated games by contracting each distinct local policy once.

    Independence is part of the admitted construction: each copy has its
    own choices and its own payoff, and the total payoff is their sum. Local
    policies remain optimal under any interleaving that preserves local order.
    The receipt keeps exact population factors even when their product is
    larger than the materialized-integer reporting budget.
    """
    meter = _Meter(request.fuel, integer_bits=_MAX_BITS)
    pending: list[tuple[tuple[str, ...], int, FloorGameGroup]] = []
    groups, value_terms = [], []
    factors: Counter[int] = Counter()
    checked: dict[str, tuple[FloorGameProblem, dict[str, Any], int]] = {}
    reused = 0
    path: tuple[str, ...] = ()

    def append_children(parent: FloorCompoundGameProblem, prefix: tuple[str, ...], copies: int) -> None:
        names = [group.name for group in parent.groups]
        if len(set(names)) != len(names):
            raise ValueError("Compound group names must be distinct within each parent.")
        meter.step(len(names))
        pending.extend((prefix, copies, group) for group in reversed(parent.groups))

    def unresolved(reason: str, component: Mapping[str, Any] | None = None) -> dict[str, Any]:
        return {
            "status": "unresolved", "reason": reason, "work": meter.used,
            "groups": groups, "blocked_group": list(path),
            **({"blocked_component": component} if component is not None else {}),
        }

    try:
        append_children(problem, (), 1)
        while pending:
            prefix, parent_copies, group = pending.pop()
            path = (*prefix, group.name)
            meter.step()
            copies = meter.check_value(parent_copies * group.copies)
            if isinstance(group.game, FloorCompoundGameProblem):
                append_children(group.game, path, copies)
                continue
            key = _component_key(group.game, allow_renaming=allow_renaming)
            transport = None
            if key in checked:
                source_game, source_proof, budget = checked[key]
                proof, transport = _transport_component(request, group.game, source_game, source_proof, budget)
                if transport is not None:
                    meter.step(len(group.game.decisions))
                reused += 1
            else:
                budget = request.fuel - meter.used
                if budget <= 0:
                    raise OutOfFuel("the compound computation exhausted its proof budget")
                component = request.model_copy(update={"problem": group.game, "fuel": budget})
                local = minimax(component, group.game, compiler, include_population_factors=True)
                meter.step(local["work"])
                proof = seal_floor_result(component, local)
                if proof["status"] != "proved" or proof["proof_scope"] != "full_policy":
                    return unresolved("A local component still lacks a complete policy proof.", proof)
                checked[key] = (group.game, proof, budget)
            meter.step(len(proof["population_factors"]) + 1)
            for factor in proof["population_factors"]:
                factors[int(factor["base"])] += copies * factor["exponent"]
            value_terms.append({"copies": str(copies), "value": str(proof["value"])})
            groups.append({
                "path": list(path), "copies": str(copies), "value_per_copy": proof["value"],
                "optimal_next_action": proof["next_action"], "proof_fuel": budget,
                "request_sha256": proof["request_sha256"], "receipt_sha256": proof["receipt_sha256"],
                "possible_sequences_bits_per_copy": proof["possible_sequences_bits"],
                **({"transported_from": transport} if transport else {}),
            })
    except (FloorResourceLimit, OutOfFuel) as exc:
        return unresolved(str(exc))

    # Exact factorization is already a population proof. Materialize only
    # when the bit bound guarantees the ordinary receipt can carry it.
    lower = 1 + sum(exponent * (base.bit_length() - 1) for base, exponent in factors.items())
    upper = 1 + sum(exponent * ((base - 1).bit_length())
                    for base, exponent in factors.items())
    population = None
    bits = lower if lower == upper else None
    if upper <= 12_000:
        population = 1
        for base, exponent in factors.items():
            population *= base ** exponent
        bits = population.bit_length()
    value = sum(int(term["copies"]) * int(term["value"]) for term in value_terms)
    return {
        "status": "proved", "proof_scope": "independent_additive_product",
        "value": value if value.bit_length() <= _MAX_BITS else None,
        "value_terms": value_terms, "groups": groups, "unique_components": len(checked),
        "component_proofs_reused": reused, "work": meter.used,
        "possible_sequences": _population(population) if population is not None else None,
        "possible_sequences_bits": str(bits) if bits is not None else None,
        "possible_sequences_bit_bounds": [str(lower), str(upper)],
        "possible_sequences_factors": [{"base": str(base), "exponent": str(exponent)}
                                       for base, exponent in sorted(factors.items())],
    }
