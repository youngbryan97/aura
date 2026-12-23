"""Typed Floor proof requests and receipts for capabilities and procedures."""
from __future__ import annotations

import hashlib
from collections import Counter
from collections.abc import Mapping
import json
import sqlite3
from dataclasses import dataclass, replace
from itertools import combinations
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from core.cognition.distinct_placements import DistinctPlacementInput, address_distinct_placement
from core.cognition.exact_position_address import FloorPositionAddress, PositionNumber
from core.cognition.factored_floor_game import FloorDecision, prove_floor_turn, solve_factored_floor_game
from core.cognition.floor_classes import (
    OpenFloorProgram, classify_floor_program, joint_floor_outcomes, reorder_floor_inputs,
)
from core.cognition.floor_domain_discovery import (
    discover_action_domain, discover_action_witnesses, discover_decision_choices, discover_regime_domain,
)
from core.cognition.floor_policy_memory import FloorPolicyMemory
from core.cognition.floor_polynomial import polynomial_floor_form
from core.cognition.floor_polynomial_congruence import fixed_polynomial_divisor, prove_polynomial_divisibility
from core.cognition.floor_transport import affine_arguments, next_calibration_position, prove_floor_transport
from core.cognition.floor_regime import (
    FloorRegimeReading, FloorTransitionModel, _FloorRegimeVerifier, _if, _membership, ranking_from_exit, synthesize_floor_regime,
)
from core.cognition.floor_symmetry import proved_payoff_symmetries
from core.cognition.integer_affine_frame import (
    AffineCalibrationGap, AffineExpression, AffineProofLimit, AffineSymmetryRefutation, AffineWork, LinearIntegerFrame,
    infer_integer_affine_coordinates, lift_integer_symmetry, repeat_affine_map,
)
from core.cognition.integer_possibilities import (
    IntegerAffineCoordinate, IntegerAffineFrame, IntegerChoices, IntegerPossibilities, IntegerProgressions,
    affine_predecessors, choices_size, integer_choices,
)
from core.cognition.lattice_paths import LatticePathSpec
from core.cognition.lattice_tiles import LatticeTilesSpec
from core.cognition.the_floor_she_stands_on import HOW_MANY_PARTS, Code, FloorResourceLimit, OutOfFuel, V, _Meter, build, written_down

_MAX_BITS = 4096
_ACTIONS = 128
_POLICY_PROGRAMS = "aura.floor_policy_programs.v1"
_MAX_POLICY_NODES = 16_384
_Name = Annotated[str, Field(min_length=1, max_length=80)]


class _Request(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class FloorProgression(_Request):
    start: int
    stop: int
    step: int = 1

    def choices(self) -> range:
        if any(value.bit_length() > _MAX_BITS for value in (self.start, self.stop, self.step)):
            raise ValueError("integer range exceeds the Floor integer budget")
        return integer_choices(range(self.start, self.stop, self.step))


_Finite = Annotated[list[int], Field(min_length=1, max_length=4096)]


class FloorFiniteChoices(_Request):
    values: _Finite


class FloorProgressionUnion(_Request):
    progressions: list[FloorProgression] = Field(min_length=1, max_length=8192)


_Choices = FloorProgression | FloorProgressionUnion | FloorFiniteChoices | _Finite


def _choices(value: _Choices) -> IntegerChoices:
    if isinstance(value, FloorProgression):
        return value.choices()
    if isinstance(value, FloorProgressionUnion):
        return IntegerProgressions(tuple(part.choices() for part in value.progressions))
    if isinstance(value, FloorFiniteChoices):
        value = value.values
    if any(item.bit_length() > _MAX_BITS for item in value):
        raise ValueError("integer choice exceeds the Floor integer budget")
    return integer_choices(value)


class FloorTerm(_Request):
    head: Annotated[str, Field(max_length=32)]
    value: int | None = None
    parts: list[FloorTerm] = Field(default_factory=list, max_length=3)


class FloorMove(_Request):
    variable: _Name
    objective: Literal["min", "max"]
    choices: _Choices | None = None
    where: FloorTerm | None = None


class FloorGameProblem(_Request):
    kind: Literal["minimax"]
    decisions: list[FloorMove] = Field(min_length=1, max_length=48)
    payoff: FloorTerm
    observed_prefix: list[int] = Field(default_factory=list, max_length=48)


class FloorGameGroup(_Request):
    name: _Name
    copies: int = Field(ge=1, lt=1 << _MAX_BITS)
    game: FloorGameProblem | FloorCompoundGameProblem


class FloorCompoundGameProblem(_Request):
    """A sum of independent games, with disjoint local state per copy."""
    kind: Literal["compound_minimax"]
    groups: list[FloorGameGroup] = Field(min_length=1, max_length=48)


FloorGameGroup.model_rebuild()


class FloorRegimeProblem(_Request):
    kind: Literal["regime"]
    state: list[_Name] = Field(min_length=1, max_length=16)
    action: _Name
    action_space: _Choices | None = None
    disturbances: dict[_Name, _Choices] = Field(default_factory=dict, max_length=16)
    state_space: dict[_Name, _Choices] | None = Field(default=None, max_length=16)
    entry: FloorTerm
    exit: FloorTerm
    bad: FloorTerm
    legal: FloorTerm
    successor: list[FloorTerm] = Field(min_length=1, max_length=16)
    ranking: FloorTerm | None = None
    seek_ranking: bool = False


class FloorAffineChange(_Request):
    scale: int
    offset: int
    source: _Name | None = None


class FloorAffineCombination(_Request):
    coefficients: dict[_Name, int] = Field(max_length=16)
    offset: int = 0


class FloorSourceExclusion(_Request):
    where: dict[_Name, _Choices] = Field(max_length=16)
    because: str = Field(min_length=1, max_length=240)


class FloorTransitionStep(_Request):
    changes: dict[_Name, FloorAffineChange | FloorAffineCombination] = Field(max_length=16)
    repeat: int = Field(default=1, ge=1, le=(1 << _MAX_BITS) - 1)
    observations: dict[_Name, int] = Field(default_factory=dict, max_length=16)


class _FloorState(_Request):
    state_space: dict[_Name, _Choices] = Field(min_length=1, max_length=16)
    refutations: list[FloorSourceExclusion] = Field(default_factory=list, max_length=128)


_FloorGenerator = Annotated[dict[_Name, FloorAffineChange], Field(max_length=16)]


_AdditionalGenerators = Annotated[list[_FloorGenerator], Field(max_length=15)]


class FloorSymmetryGroup(_Request):
    generator: _FloorGenerator
    additional_generators: _AdditionalGenerators = Field(default_factory=list)


class FloorSymmetryProblem(FloorSymmetryGroup, _FloorState):
    kind: Literal["symmetry"]
    generator: _FloorGenerator = Field(default_factory=dict)
    payoff: FloorTerm | None = None
    discover_exchanges: bool = False


class FloorObservationProbe(_Request):
    measure: FloorTerm
    cost_in_bits: float = Field(ge=0, allow_inf_nan=False)


class FloorObservationReading(_Request):
    probe: _Name
    value: int


class FloorObservationPlan(_Request):
    hypothesis: FloorTerm
    probes: dict[_Name, FloorObservationProbe] = Field(min_length=1, max_length=32)
    readings: list[FloorObservationReading] = Field(default_factory=list, max_length=32)


class FloorObservationProblem(FloorObservationPlan, _FloorState):
    kind: Literal["observation"]
    generator: _FloorGenerator | None = None
    additional_generators: _AdditionalGenerators = Field(default_factory=list)


class FloorTransitionProblem(FloorTransitionStep, _FloorState):
    kind: Literal["transition"]
    following: list[FloorTransitionStep] = Field(default_factory=list, max_length=15)
    result_symmetry: FloorSymmetryGroup | None = None
    result_observation: FloorObservationPlan | None = None


class FloorPreimageAction(_Request):
    changes: _FloorGenerator = Field(default_factory=dict)
    where: dict[_Name, _Choices] = Field(default_factory=dict, max_length=16)


class FloorPreimageProblem(_FloorState):
    kind: Literal["preimage"]
    target: _FloorState
    changes: _FloorGenerator = Field(default_factory=dict)
    actions: dict[_Name, FloorPreimageAction] | None = Field(default=None, min_length=1, max_length=32)
    quantifier: Literal["any", "all"] = "any"
    closure_rounds: int | None = Field(default=None, ge=0, le=256)
    opposing_states: _FloorState | None = None
    initial: _FloorState | None = None
    forbidden: _FloorState | None = None
    invariant_rounds: int | None = Field(default=None, ge=1, le=256)
    acceptable_stops: _FloorState | None = None


class FloorCoordinateAnchor(_Request):
    source: dict[_Name, int] = Field(min_length=1, max_length=16)
    target: dict[_Name, int] = Field(min_length=1, max_length=16)


class FloorTransportProblem(_FloorState):
    kind: Literal["transport"]
    coordinates: dict[_Name, FloorAffineCombination] = Field(default_factory=dict, max_length=16)
    anchors: list[FloorCoordinateAnchor] = Field(default_factory=list, max_length=64)
    target_space: dict[_Name, _Choices] = Field(default_factory=dict, max_length=16)
    admit_within_target: bool = False
    source: FloorTerm
    target: FloorTerm
    source_scale: int = 1
    correction: FloorTerm | None = None


class FloorPositionIndexProblem(_FloorState):
    kind: Literal["position_index"]
    position: dict[_Name, int] | None = Field(default=None, max_length=16)
    ordinal: int | PositionNumber | None = None
    address: FloorPositionAddress | None = None


class FloorDistinctPlacementProblem(DistinctPlacementInput):
    kind: Literal["distinct_placements"]


class _FloorIntegerPolynomial(_Request):
    variables: list[_Name] = Field(max_length=48)
    polynomial: FloorTerm


class FloorDivisibilityProblem(_FloorIntegerPolynomial):
    kind: Literal["divisibility"]
    divisor: int = Field(gt=0, lt=1 << _MAX_BITS)


class FloorDivisorLattice(_Request):
    parameters: list[_Name] = Field(max_length=48)
    coordinates: dict[_Name, FloorAffineCombination] = Field(max_length=48)
    counts: dict[_Name, Annotated[int, Field(gt=0, lt=1 << _MAX_BITS)]] = Field(
        default_factory=dict, max_length=48,
    )


class FloorFixedDivisorProblem(_FloorIntegerPolynomial):
    kind: Literal["fixed_divisor"]
    lattice: FloorDivisorLattice | None = None


class FloorInteractionsProblem(_FloorIntegerPolynomial):
    kind: Literal["interactions"]
    removed: list[_Name] = Field(default_factory=list, max_length=48)
    partition: list[Annotated[list[_Name], Field(min_length=1, max_length=48)]] | None = Field(default=None, max_length=48)


class FloorLatticePathProblem(LatticePathSpec):
    kind: Literal["lattice_path"]


class FloorLatticeTilesProblem(LatticeTilesSpec):
    kind: Literal["lattice_tiles"]


class FloorProblemRequest(_Request):
    schema_id: Literal["aura.floor_problem.v1"] = Field(alias="schema")
    problem: Annotated[
        FloorGameProblem | FloorCompoundGameProblem | FloorRegimeProblem | FloorTransitionProblem | FloorObservationProblem | FloorSymmetryProblem
        | FloorTransportProblem | FloorPositionIndexProblem | FloorDivisibilityProblem | FloorFixedDivisorProblem
        | FloorLatticePathProblem | FloorLatticeTilesProblem | FloorDistinctPlacementProblem | FloorPreimageProblem
        | FloorInteractionsProblem,
        Field(discriminator="kind"),
    ]
    fuel: int = Field(default=50_000, ge=1, le=200_000)
    space: int = Field(default=1024, ge=1, le=8192)


class _Compiler:
    def __init__(self) -> None:
        self.remaining = 4096

    def program(self, term: FloorTerm, scope: tuple[str, ...]) -> OpenFloorProgram:
        return OpenFloorProgram(self._term(term, len(scope), 0), scope)

    def _term(self, term: FloorTerm, binders: int, depth: int) -> Code:
        self.remaining -= 1
        if depth > 64 or self.remaining < 0:
            raise ValueError("Floor term exceeds its syntax budget")
        needed = _validate_operation(term.head, term.value, len(term.parts))
        if needed > binders:
            raise ValueError("Floor term reads an undeclared input")
        children = tuple(self._term(child, binders + (term.head == "given a thing"), depth + 1)
                         for child in term.parts)
        return Code(term.head, children, term.value)


def _validate_operation(head: str, value: int | None, arity: int) -> int:
    """Validate an operation and report the outer inputs its literal needs."""
    if HOW_MANY_PARTS.get(head) != arity:
        raise ValueError("Floor term has an unknown operation or wrong arity")
    if head == "a number":
        if type(value) is not int or value.bit_length() > _MAX_BITS:
            raise ValueError("Floor number is missing or too large")
    elif head == "the one it was given":
        if type(value) is not int or not 0 <= value < _MAX_POLICY_NODES:
            raise ValueError("Floor term reads an undeclared input")
        return value + 1
    elif value is not None:
        raise ValueError("this Floor operation does not carry a literal")
    return 0


def _pack_policy_programs(invariant: Code, witness: Code) -> dict[str, Any]:
    """Share identical compiled terms across the two retained proof programs."""
    pending = [witness, invariant]
    references: dict[int, int] = {}
    nodes: list[tuple[str, int | None, tuple[int, ...]]] = []
    interned: dict[tuple[str, int | None, tuple[int, ...]], int] = {}
    while pending:
        term = pending[-1]
        identity = id(term)
        if identity in references:
            pending.pop()
            continue
        children = [part for part in term.parts if id(part) not in references]
        if children:
            pending.extend(reversed(children))
            continue
        key = term.head, term.value, tuple(references[id(part)] for part in term.parts)
        index = interned.setdefault(key, len(nodes))
        if index == len(nodes):
            if index >= _MAX_POLICY_NODES:
                raise ValueError("policy programs exceed the retention budget")
            nodes.append(key)
        references[identity] = index
        pending.pop()
    return {"schema": _POLICY_PROGRAMS, "nodes": nodes, "roots": [references[id(invariant)], references[id(witness)]]}


def _read_policy_programs(recipe: dict[str, Any], scope: tuple[str, ...]) -> tuple[OpenFloorProgram, OpenFloorProgram]:
    programs = recipe.get("programs")
    if programs is None:
        compiler = _Compiler()
        return (compiler.program(FloorTerm.model_validate(recipe.get("invariant")), scope),
                compiler.program(FloorTerm.model_validate(recipe.get("policy")), scope))
    if not isinstance(programs, dict) or programs.get("schema") != _POLICY_PROGRAMS:
        raise ValueError("unknown retained policy format")
    nodes, roots = programs.get("nodes"), programs.get("roots")
    if type(nodes) is not list or not 1 <= len(nodes) <= _MAX_POLICY_NODES or type(roots) is not list or len(roots) != 2:
        raise ValueError("retained policy programs exceed their syntax budget")
    admitted: list[tuple[Code, int]] = []
    for row in nodes:
        if type(row) is not list or len(row) != 3:
            raise ValueError("retained policy node is malformed")
        head, value, children = row
        if (type(head) is not str or type(children) is not list or len(children) > 3
                or any(type(index) is not int or not 0 <= index < len(admitted) for index in children)):
            raise ValueError("retained policy graph contains an invalid operation or reference")
        required = _validate_operation(head, value, len(children))
        child_inputs = max((admitted[index][1] for index in children), default=0)
        required = max(required, child_inputs - (head == "given a thing"))
        admitted.append((Code(head, tuple(admitted[index][0] for index in children), value), required))
    if any(type(root) is not int or not 0 <= root < len(admitted) or admitted[root][1] > len(scope) for root in roots):
        raise ValueError("retained policy reads an undeclared input")
    invariant, witness = (OpenFloorProgram(admitted[root][0], scope) for root in roots)
    return invariant, witness


def _domain(choices: IntegerChoices) -> dict[str, Any]:
    if isinstance(choices, range):
        return {"start": choices.start, "stop": choices.stop, "step": choices.step}
    if isinstance(choices, IntegerProgressions):
        return {"progressions": [_domain(part) for part in choices.pieces]}
    return {"values": sorted(choices)}


def _extremes(axis: IntegerChoices) -> tuple[int, ...]:
    if isinstance(axis, IntegerProgressions):
        return axis.pieces[0][0], axis.pieces[-1][-1]
    if isinstance(axis, range):
        return axis[0], axis[-1]
    return (min(axis), max(axis)) if axis else ()


def _population(count: int) -> str | None:
    return str(count) if count.bit_length() < 12_000 else None


def _minimax(request: FloorProblemRequest, problem: FloorGameProblem, compiler: _Compiler,
             *, include_population_factors: bool = False) -> dict[str, Any]:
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


def _compound_minimax(request: FloorProblemRequest, problem: FloorCompoundGameProblem,
                      compiler: _Compiler) -> dict[str, Any]:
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
    checked: dict[str, tuple[dict[str, Any], int]] = {}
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
            key = _digest(group.game.model_dump(mode="json"))
            if key in checked:
                proof, budget = checked[key]
                reused += 1
            else:
                budget = request.fuel - meter.used
                if budget <= 0:
                    raise OutOfFuel("the compound computation exhausted its proof budget")
                component = request.model_copy(update={"problem": group.game, "fuel": budget})
                local = _minimax(component, group.game, compiler, include_population_factors=True)
                meter.step(local["work"])
                proof = seal_floor_result(component, local)
                if proof["status"] != "proved" or proof["proof_scope"] != "full_policy":
                    return unresolved("A local component still lacks a complete policy proof.", proof)
                checked[key] = (proof, budget)
            meter.step(len(proof["population_factors"]) + 1)
            for factor in proof["population_factors"]:
                factors[int(factor["base"])] += copies * factor["exponent"]
            value_terms.append({"copies": str(copies), "value": str(proof["value"])})
            groups.append({
                "path": list(path), "copies": str(copies), "value_per_copy": proof["value"],
                "optimal_next_action": proof["next_action"], "proof_fuel": budget,
                "request_sha256": proof["request_sha256"], "receipt_sha256": proof["receipt_sha256"],
                "possible_sequences_bits_per_copy": proof["possible_sequences_bits"],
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


def _source_worlds(
    problem: _FloorState, *, fuel: int, space: int,
) -> tuple[IntegerPossibilities | None, int, str]:
    worlds = IntegerPossibilities({name: _choices(axis) for name, axis in problem.state_space.items()},
                                  max_terms=space)
    work = worlds.representation_work
    if work > fuel:
        return None, 0, "state admission exceeded the computation budget"
    for exclusion in problem.refutations:
        if exclusion.where.keys() - problem.state_space.keys():
            raise ValueError("a source refutation refers to an undeclared field")
        cell = tuple((name, _choices(values)) for name, values in exclusion.where.items())
        cut = worlds.exclude_product_within(cell, exclusion.because, max_work=fuel - work)
        work += cut.work
        if cut.reason:
            return None, work, cut.reason
    return worlds, work, ""


def _signed_support(worlds: IntegerPossibilities) -> dict[str, Any]:
    domain, products = worlds.retained_worlds_key()
    terms = [
        {"weight": weight, "axes": {name: _domain(axis) for name, axis in product if axis != worlds.unknowns[name]}}
        for product, weight in products
    ]
    terms.sort(key=lambda item: json.dumps(item, sort_keys=True, separators=(",", ":")))
    return {"envelope": {name: _domain(axis) for name, axis in domain}, "signed_products": terms}


def _preimage_coordinates(
    problem: FloorPreimageProblem, changes: dict[str, FloorAffineChange],
) -> dict[str, IntegerAffineCoordinate]:
    if changes.keys() - problem.target.state_space.keys():
        raise ValueError("each change must name a target coordinate")
    coordinates = {}
    for name in problem.target.state_space:
        change = changes.get(name)
        axis = IntegerAffineCoordinate(
            (change.source or name) if change.scale else None, change.scale, change.offset,
        ) if change is not None else IntegerAffineCoordinate(name, 1, 0)
        if any(value.bit_length() > _MAX_BITS for value in (axis.scale, axis.offset)):
            raise ValueError("preimage changes exceed the Floor integer budget")
        if axis.source is not None and axis.source not in problem.state_space:
            raise ValueError("the preimage map reads an undeclared source axis")
        coordinates[name] = axis
    return coordinates


def _preimage(request: FloorProblemRequest, problem: FloorPreimageProblem) -> dict[str, Any]:
    from core.cognition.integer_possibilities import IntegerProjection

    if problem.actions is not None and problem.changes:
        raise ValueError("supply a single map or named actions")
    actions = problem.actions or {"transition": FloorPreimageAction(changes=problem.changes)}
    models = {
        name: (_preimage_coordinates(problem, action.changes), {axis: _choices(values) for axis, values in action.where.items()})
        for name, action in actions.items()
    }
    if any(guard.keys() - problem.state_space.keys() for _, guard in models.values()):
        raise ValueError("preimage conditions must name a source coordinate")
    if problem.closure_rounds is not None and problem.target.state_space.keys() != problem.state_space.keys():
        raise ValueError("repeated reachability requires source and target to name the same axes")
    if problem.opposing_states is not None and (
        problem.quantifier != "any" or problem.opposing_states.state_space.keys() != problem.state_space.keys()
    ):
        raise ValueError("opposing states require the source axes and a separate existential choice region")
    if problem.initial is not None and (
        problem.closure_rounds is not None or problem.initial.state_space.keys() != problem.state_space.keys()
        or problem.target.state_space.keys() != problem.state_space.keys()
    ):
        raise ValueError("an invariant check needs matching source, initial and target axes without a closure request")
    if problem.forbidden is not None and (problem.initial is None or problem.forbidden.state_space.keys() != problem.state_space.keys()):
        raise ValueError("a safety proof needs initial states and forbidden states over the same axes")
    if problem.invariant_rounds is not None and problem.forbidden is None:
        raise ValueError("synthesizing a safety invariant needs a forbidden family")
    if problem.acceptable_stops is not None and (
        problem.initial is None or problem.acceptable_stops.state_space.keys() != problem.state_space.keys()
    ):
        raise ValueError("acceptable stops need an invariant check over the same axes")

    work = 0
    strata: list[int] = []
    safety_exclusions: list[int] = []
    invariant = None

    def unresolved(reason: str) -> dict[str, Any]:
        receipt: dict[str, Any] = {"status": "unresolved", "work": work, "reason": reason}
        if strata:
            receipt["newly_reached_by_round"] = [_population(value) for value in strata]
            receipt["proved_reachable_count"] = _population(sum(strata))
        if safety_exclusions:
            receipt["excluded_by_round"] = [_population(value) for value in safety_exclusions]
            receipt["excluded_from_safety_candidate_count"] = _population(sum(safety_exclusions))
        return receipt

    def keep(projection: IntegerProjection) -> IntegerPossibilities:
        nonlocal work
        work += projection.work
        if projection.worlds is None:
            raise OutOfFuel(projection.reason)
        return projection.worlds

    def add(left: IntegerPossibilities | None, right: IntegerPossibilities) -> IntegerPossibilities:
        return right if left is None else keep(left.combine_within(right, union=True, max_work=request.fuel - work))

    def count(worlds: IntegerPossibilities) -> int:
        nonlocal work
        value, spent = worlds.count_within(request.fuel - work)
        work += spent
        if value is None:
            raise OutOfFuel("the reachable population exceeded the counting budget")
        return value

    def difference(left: IntegerPossibilities, right: IntegerPossibilities) -> IntegerPossibilities:
        if left.unknowns != right.unknowns:
            right = keep(left.intersect_within(right, max_work=request.fuel - work))
        return keep(left.combine_within(right, union=False, max_work=request.fuel - work))

    def evidence(worlds: IntegerPossibilities) -> dict[str, Any]:
        nonlocal work
        population = count(worlds)
        item: dict[str, Any] = {"count": _population(population)}
        if population:
            witness, spent = worlds.witness_product_within((), max_work=request.fuel - work)
            work += spent
            if witness is None:
                raise OutOfFuel("the invariant counterexample exceeded the witness budget")
            item["counterexample"] = witness
        return item

    def at(worlds: IntegerPossibilities, point: dict[str, int]) -> bool:
        nonlocal work
        value, spent = worlds.count_within(request.fuel - work, **point)
        work += spent
        if value is None:
            raise OutOfFuel("the invariant action witness exceeded the verification budget")
        return bool(value)

    source, work, reason = _source_worlds(problem, fuel=request.fuel, space=request.space)
    if source is None:
        return unresolved(reason)
    target, spent, reason = _source_worlds(problem.target, fuel=request.fuel - work, space=request.space)
    work += spent
    if target is None:
        return unresolved(reason)
    def precedes(
        choice_target: IntegerPossibilities, reply_target: IntegerPossibilities,
    ) -> IntegerPossibilities:
        reached = None
        rejected = None
        pullbacks = {}

        def pulling(coordinates: dict[str, IntegerAffineCoordinate], destination: IntegerPossibilities) -> IntegerPossibilities:
            key = (id(destination), tuple(sorted(coordinates.items())))
            if key not in pullbacks:
                pullbacks[key] = keep(destination.pullback_affine(
                    coordinates, parameter_space=source.unknowns, max_work=request.fuel - work,
                ))
            return pullbacks[key]

        for coordinates, choices, replies in checked:
            if choices is not None:
                arriving = keep(choices.intersect_within(pulling(coordinates, choice_target), max_work=request.fuel - work))
                reached = add(reached, arriving)
            if replies is not None:
                arriving = keep(replies.intersect_within(pulling(coordinates, reply_target), max_work=request.fuel - work))
                refused = keep(replies.combine_within(arriving, union=False, max_work=request.fuel - work))
                rejected = add(rejected, refused)
        if all_replies is not None and rejected is not None:
            accepted = keep(all_replies.combine_within(rejected, union=False, max_work=request.fuel - work))
            reached = add(reached, accepted)
        assert reached is not None
        return reached

    try:
        opposing = None
        if problem.opposing_states is not None:
            proposed, spent, reason = _source_worlds(problem.opposing_states, fuel=request.fuel - work, space=request.space)
            work += spent
            if proposed is None:
                return unresolved(reason)
            opposing = keep(source.intersect_within(proposed, max_work=request.fuel - work))
        checked = []
        all_replies = None
        enabled_family = None
        for coordinates, guard in models.values():
            enabled = (keep(source.restrict_product_within(guard, max_work=request.fuel - work, keep_envelope=True))
                       if guard else source)
            if problem.acceptable_stops is not None:
                enabled_family = add(enabled_family, enabled)
            if opposing is not None:
                replies = keep(enabled.intersect_within(opposing, max_work=request.fuel - work))
                choices = keep(enabled.combine_within(replies, union=False, max_work=request.fuel - work))
            elif problem.quantifier == "all":
                choices, replies = None, enabled
            else:
                choices, replies = enabled, None
            if replies is not None:
                all_replies = add(all_replies, replies)
            checked.append((coordinates, choices, replies))
        if problem.initial is not None:
            initial, spent, reason = _source_worlds(problem.initial, fuel=request.fuel - work, space=request.space)
            work += spent
            if initial is None:
                return unresolved(reason)
            if not count(initial):
                return unresolved("the invariant needs a nonempty initial population")
            admitted = keep(source.intersect_within(target, max_work=request.fuel - work))
            outside_scope = difference(target, admitted)
            forbidden_overlap = None
            stops = None
            if problem.acceptable_stops is not None:
                stops, spent, reason = _source_worlds(problem.acceptable_stops, fuel=request.fuel - work, space=request.space)
                work += spent
                if stops is None:
                    return unresolved(reason)
                assert enabled_family is not None
                if (count(difference(stops, source))
                        or count(keep(stops.intersect_within(enabled_family, max_work=request.fuel - work)))):
                    raise ValueError("acceptable stops must belong to the modeled scope and have no enabled action")

            def continuing(candidate: IntegerPossibilities) -> IntegerPossibilities:
                result = keep(candidate.intersect_within(precedes(candidate, candidate), max_work=request.fuel - work))
                if stops is not None:
                    result = add(result, keep(candidate.intersect_within(stops, max_work=request.fuel - work)))
                return result

            if problem.forbidden is not None:
                forbidden, spent, reason = _source_worlds(problem.forbidden, fuel=request.fuel - work, space=request.space)
                work += spent
                if forbidden is None:
                    return unresolved(reason)
                forbidden_overlap = keep(admitted.intersect_within(forbidden, max_work=request.fuel - work))
                if problem.invariant_rounds is not None:
                    admitted = difference(admitted, forbidden_overlap)
                    for _ in range(problem.invariant_rounds):
                        safe = continuing(admitted)
                        excluded = count(difference(admitted, safe))
                        if not excluded:
                            break
                        safety_exclusions.append(excluded)
                        admitted = safe
                    else:
                        return unresolved("the invariant round budget ended before safety closure")
                    forbidden_overlap = keep(admitted.intersect_within(forbidden, max_work=request.fuel - work))
            retained = continuing(admitted)
            breaches = {
                "initial_outside": evidence(difference(initial, admitted)),
                "candidate_outside_scope": evidence(outside_scope),
                "continuation_fails": evidence(difference(admitted, retained)),
            }
            if forbidden_overlap is not None:
                breaches["forbidden_overlap"] = evidence(forbidden_overlap)
            invariant = {"status": "refuted" if any("counterexample" in item for item in breaches.values()) else "proved",
                         "breaches": breaches}
            if problem.invariant_rounds is not None:
                invariant["excluded_by_round"] = [_population(value) for value in safety_exclusions]
            if stops is not None:
                invariant["acceptable_stops_count"] = _population(count(keep(admitted.intersect_within(stops, max_work=request.fuel - work))))
            if forbidden_overlap is not None and invariant["status"] == "proved":
                unassigned = difference(admitted, opposing) if opposing is not None else admitted
                if stops is not None:
                    unassigned = difference(unassigned, stops)
                policy = {}
                if problem.quantifier == "any":
                    for name, (coordinates, choices, _) in zip(models, checked, strict=True):
                        if choices is None:
                            continue
                        arriving = keep(admitted.pullback_affine(
                            coordinates, parameter_space=source.unknowns, max_work=request.fuel - work,
                        ))
                        owned = keep(unassigned.intersect_within(choices, max_work=request.fuel - work))
                        allowed = keep(owned.intersect_within(arriving, max_work=request.fuel - work))
                        if count(allowed):
                            policy[name] = _signed_support(allowed)
                            unassigned = difference(unassigned, allowed)
                    if count(unassigned):
                        raise ValueError("the symbolic policy failed to cover the chooser's states")
                invariant["policy"] = policy
            if (point := breaches["continuation_fails"].get("counterexample")) is not None:
                replies = at(opposing, point) if opposing is not None else problem.quantifier == "all"
                moves = []
                for name, (coordinates, guard) in models.items():
                    if any(point[axis] not in values for axis, values in guard.items()):
                        continue
                    following = {axis: (point[change.source] * change.scale if change.source else 0) + change.offset
                                 for axis, change in coordinates.items()}
                    moves.append({"action": name, "successor": following, "inside": at(admitted, following)})
                invariant["continuation_witness"] = {"quantifier": "all" if replies else "any", "legal_actions": moves}
        elif problem.closure_rounds is None:
            retained = precedes(target, target)
        else:
            retained = keep(source.intersect_within(target, max_work=request.fuel - work))
            delta = retained
            initial_population = count(retained)
            strata.append(initial_population)
            if initial_population:
                for _ in range(problem.closure_rounds):
                    # Existential preimages distribute over union. Universal
                    # replies must instead be checked against the whole set.
                    earlier = precedes(delta, retained)
                    delta = keep(earlier.combine_within(retained, union=False, max_work=request.fuel - work))
                    population = count(delta)
                    if not population:
                        break
                    retained = add(retained, delta)
                    strata.append(population)
                else:
                    return unresolved("the reachability round budget ended before closure")
    except OutOfFuel as exc:
        return unresolved(str(exc))
    cost = source.representation_work + target.representation_work + 2 * retained.representation_work
    if work + cost > request.fuel:
        return unresolved("the preimage exceeded the counting and receipt budget")
    work += cost
    support = _signed_support(retained)
    if sum(map(len, json.JSONEncoder(separators=(",", ":")).iterencode((support, invariant)))) > 96_000:
        return unresolved("the preimage exceeded the receipt size budget")
    result = {
        "status": "proved", "work": work, "source_count": _population(source.count()),
        "target_count": _population(target.count()), "retained_count": _population(retained.count()),
        "quantifier": "by_owner" if problem.opposing_states is not None else problem.quantifier,
        "actions": list(models), "support": support,
    }
    if strata:
        result["newly_reached_by_round"] = [_population(value) for value in strata]
    if invariant is not None:
        result["invariant"] = invariant
        result["status"] = invariant["status"]
    return result


def _symmetry_coordinates(generator: dict[str, FloorAffineChange]) -> dict[str, IntegerAffineCoordinate]:
    coordinates = {
        name: IntegerAffineCoordinate(change.source or name, change.scale, change.offset)
        for name, change in generator.items()
    }
    if any(axis.offset.bit_length() > _MAX_BITS for axis in coordinates.values()):
        raise ValueError("symmetry translation exceeds the Floor integer budget")
    return coordinates


def _payoff_symmetry(
    program: OpenFloorProgram, worlds: IntegerPossibilities, transformation: dict[str, IntegerAffineCoordinate],
    *, fuel: int, space: int,
) -> tuple[str, int, dict[str, int] | None]:
    from core.cognition.floor_regime import _call
    from core.cognition.floor_symmetry import payoff_counterexample

    if fuel <= 0:
        return "unresolved", 0, None
    moved = []
    scope = program.scope
    for name in scope:
        axis = transformation.get(name, IntegerAffineCoordinate(name, 1, 0))
        assert axis.source is not None
        coordinate = build(V(axis.source), scope)
        if axis.scale == -1:
            coordinate = Code("minus", (Code("a number", value=axis.offset), coordinate))
        elif axis.offset:
            coordinate = Code("plus", (coordinate, Code("a number", value=axis.offset)))
        moved.append(coordinate)
    equal = Code("same as", (program.code, _call(program, tuple(moved))))
    witness, work = payoff_counterexample(equal, scope, worlds, fuel=fuel // 16, integer_bits=_MAX_BITS)
    if witness is not None:
        return "refuted", work, witness
    checked = classify_floor_program(OpenFloorProgram(equal, scope), worlds, fuel=fuel - work, max_cells=space)
    work += checked.steps
    failing = next((cell for cell in checked.classes if cell.outcome == 0 and cell.size), None)
    if failing is not None:
        witness, spent = worlds.witness_product_within(failing.domain, max_work=fuel - work)
        return "refuted", work + spent, witness
    return ("proved" if checked.complete else "unresolved"), work, None


def _discover_symmetry_exchanges(
    worlds: IntegerPossibilities, payoff: OpenFloorProgram | None, *, fuel: int, space: int,
) -> tuple[tuple[dict[str, IntegerAffineCoordinate], ...], dict[str, Any], int]:
    from core.cognition.integer_symmetry import prove_integer_support_symmetry

    groups = {axis: {axis} for axis in sorted(worlds.unknowns)}
    pairs = tuple(combinations(groups, 2))
    refuted = 0
    open_pairs = []
    accepted = []
    generators = []
    work = 0
    for index, (left, right) in enumerate(pairs):
        if right in groups[left]:
            continue
        transform = {left: IntegerAffineCoordinate(right, 1, 0), right: IntegerAffineCoordinate(left, 1, 0)}
        share = (fuel - work) // (len(pairs) - index)
        support = prove_integer_support_symmetry(worlds, transform, max_work=share)
        status = support.status
        work += support.work
        if status == "proved" and payoff is not None:
            status, spent, _ = _payoff_symmetry(payoff, worlds, transform, fuel=share - support.work, space=space)
            work += spent
        if status == "refuted":
            refuted += 1
        elif status == "unresolved":
            open_pairs.append((left, right))
        else:
            generators.append(transform)
            accepted.append((left, right))
            together = groups[left] | groups[right]
            for axis in together:
                groups[axis] = together
    unresolved = sum(right not in groups[left] for left, right in open_pairs)
    return tuple(generators), {
        "status": "unresolved" if unresolved else "proved",
        "scope": "coordinate_transpositions", "generators": accepted,
        "refuted_exchanges": refuted, "unresolved_exchanges": unresolved,
    }, work


def _symmetry(
    request: FloorProblemRequest, problem: FloorSymmetryProblem, compiler: _Compiler,
) -> dict[str, Any]:
    from core.cognition.integer_symmetry import count_integer_orbits

    worlds, work, reason = _source_worlds(problem, fuel=request.fuel, space=request.space)
    if worlds is None:
        return {"status": "unresolved", "reason": reason, "work": work}
    coordinates = _symmetry_coordinates(problem.generator)
    others = tuple(_symmetry_coordinates(other) for other in problem.additional_generators)
    payoff = compiler.program(problem.payoff, tuple(worlds.unknowns)) if problem.payoff is not None else None
    discovery = None
    generated = ()
    if problem.discover_exchanges:
        generated, discovery, spent = _discover_symmetry_exchanges(
            worlds, payoff, fuel=(request.fuel - work) // 2, space=request.space,
        )
        work += spent
    result = count_integer_orbits(
        worlds, coordinates, max_work=request.fuel - work, max_powers=request.space,
        additional_generators=(*others, *generated),
    )
    status, reason = result.status, result.reason
    counterexample = None
    work += result.work
    if status == "proved" and payoff is not None:
        declared = tuple(transform for transform in (coordinates, *others) if transform)
        # The discovered swaps have already passed the same equality check.
        # An identity-only payoff request still has to establish definedness.
        if not declared and not generated:
            declared = ({},)
        for transform in declared:
            status, spent, counterexample = _payoff_symmetry(payoff, worlds, transform, fuel=request.fuel - work, space=request.space)
            work += spent
            if status != "proved":
                reason = ("the transformation changes the payoff on a retained position" if status == "refuted"
                          else "payoff invariance could not be proved over every retained position")
                break

    def encoded_count(value: int | None) -> str | None:
        return None if value is None else _population(value) or hex(value)

    # Keep a bounded receipt even when each rotation fixes a large lattice.
    fixed = (tuple(encoded_count(count) for count in result.fixed_counts)
             if result.fixed_counts and sum(3 + (count.bit_length() + 2) // 3 for count in result.fixed_counts) < 32_000 else None)
    return {
        "status": status, "reason": reason, "work": work,
        "scope": "retained_state_and_payoff" if problem.payoff is not None else "retained_state_space",
        "population": encoded_count(result.population),
        "orbits": encoded_count(result.count) if status == "proved" else None,
        "group_order": result.group_order,
        "fixed_counts": fixed,
        **({"counting_method": result.method, "counting_terms": result.counting_terms} if result.method is not None else {}),
        "counterexample": counterexample,
        **({"discovery": discovery} if discovery is not None else {}),
    }


def _observations(
    request: FloorProblemRequest, problem: FloorObservationProblem, compiler: _Compiler,
) -> dict[str, Any]:
    scope = tuple(sorted(problem.state_space))
    hypothesis = compiler.program(problem.hypothesis, scope)
    probes = {name: compiler.program(probe.measure, scope) for name, probe in sorted(problem.probes.items())}
    _validate_observation_readings(problem)
    worlds, work, reason = _source_worlds(problem, fuel=request.fuel, space=request.space)
    if worlds is None:
        return {"status": "unresolved", "reason": reason, "work": work}
    generators = ([] if problem.generator is None else [problem.generator]) + problem.additional_generators
    return _measure_support(request, problem, hypothesis, probes, worlds, work=work,
                            generators=tuple(map(_symmetry_coordinates, generators)))


def _validate_observation_readings(plan: FloorObservationPlan) -> None:
    if any(reading.probe not in plan.probes or reading.value.bit_length() > _MAX_BITS for reading in plan.readings):
        raise ValueError("every reading must name a declared probe and fit the Floor integer budget")


def _measure_support(
    request: FloorProblemRequest, plan: FloorObservationPlan, hypothesis: OpenFloorProgram,
    probes: dict[str, OpenFloorProgram], worlds: IntegerPossibilities, *, work: int,
    generators: tuple[dict[str, IntegerAffineCoordinate], ...] = (),
    conditions: tuple[tuple[AffineExpression, int], ...] = (),
) -> dict[str, Any]:
    """Rank measurements over the exact support currently retained."""
    from core.cognition.floor_affine_observation import (
        count_affine_observations,
        count_modular_observations,
        restrict_modular_reading,
    )
    from core.cognition.floor_symmetry import rotated_observation_representatives
    from core.perception.expected_information_gain import CountedObservation, choose_counted

    admitted: list[dict[str, Any]] = []
    measured: dict[str, int] = {}

    def unresolved(reason: str) -> dict[str, Any]:
        return {"status": "unresolved", "reason": reason, "work": work, "readings": admitted}

    def incompatible(reading: FloorObservationReading) -> dict[str, Any]:
        return {"status": "refuted", "reason": "no retained world gives the supplied reading",
                "conflicting_reading": reading.model_dump(), "readings": admitted, "work": work}

    supplied = tuple((reading.probe, reading.value) for reading in plan.readings)
    counted, spent = count_affine_observations(
        hypothesis, probes, worlds, supplied,
        fuel=(request.fuel - work) // 3, integer_bits=_MAX_BITS, retained_region=conditions,
    )
    work += spent
    if counted is None and conditions:
        return unresolved("the probes could not be counted on the retained coupled observation region")
    method = "affine_lattice"
    if counted is None and not generators:
        counted, spent = count_modular_observations(
            hypothesis, probes, worlds, supplied, fuel=(request.fuel - work) // 3, integer_bits=_MAX_BITS,
        )
        work += spent
        method = "cyclic_residue_distribution"
    if counted is not None:
        for name, value, population in counted.readings:
            admitted.append({"probe": name, "value": value, "remaining": _population(population)})
            measured[name] = value
        if counted.conflict is not None:
            name, value = counted.conflict
            return incompatible(FloorObservationReading(probe=name, value=value))
    for reading in (() if counted is not None else plan.readings):
        name, value = reading.probe, reading.value
        if name in measured:
            if measured[name] != value:
                return incompatible(reading)
            continue
        if work >= request.fuel:
            return unresolved("measurement conditioning exhausted its work budget")
        modular, spent = restrict_modular_reading(
            probes[name], value, worlds, fuel=request.fuel - work, integer_bits=_MAX_BITS,
        )
        work += spent
        if modular is not None:
            work += modular.work
        if modular is not None and modular.worlds is not None:
            worlds = modular.worlds
            count, spent = worlds.count_within(request.fuel - work)
            work += spent
            if count is None:
                return unresolved("the restricted residue class exceeded its count budget")
            if not count:
                return incompatible(reading)
        else:
            if work >= request.fuel:
                return unresolved("measurement conditioning exhausted its work budget")
            observed = classify_floor_program(probes[name].matches_integer(value), worlds,
                                              fuel=request.fuel - work, max_cells=request.space)
            work += observed.steps
            if not observed.complete:
                return unresolved("the supplied reading could not be checked across all retained worlds")
            compatible = [cell for cell in observed.classes if cell.outcome == 1]
            if not compatible:
                return incompatible(reading)
            if len(compatible) != len(observed.classes):
                restriction = worlds._retain_disjoint_products(
                    (cell.domain for cell in compatible), max_work=request.fuel - work,
                )
                work += restriction.work
                if restriction.worlds is None:
                    return unresolved(restriction.reason)
                worlds = restriction.worlds
            count = sum(cell.size for cell in compatible)
        measured[name] = value
        admitted.append({"probe": name, "value": value, "remaining": _population(count)})

    if work >= request.fuel:
        return unresolved("the hypothesis partition exceeded the computation budget")
    known = None
    if counted is None:
        known = classify_floor_program(hypothesis, worlds, fuel=request.fuel - work, max_cells=request.space)
        work += known.steps
        if not known.complete:
            return unresolved("the hypothesis partition could not be proved for all worlds")
        hypothesis_counts = {str(key): count for key, count in known.counts}
    else:
        hypothesis_counts = {str(key): count for key, count in counted.hypotheses.items()}
    if not hypothesis_counts:
        return unresolved("the supplied evidence leaves no possible worlds")
    population = sum(hypothesis_counts.values())
    if len(hypothesis_counts) > request.fuel - work:
        return unresolved("the hypothesis counts exceeded the information calculation's work budget")
    work += len(hypothesis_counts)

    representatives: dict[str, str] = {}
    if generators and counted is None:
        representatives, spent = rotated_observation_representatives(
            worlds, hypothesis, {name: probe for name, probe in probes.items() if name not in measured},
            generators, fuel=(request.fuel - work) // 8, space=request.space,
            integer_bits=_MAX_BITS,
        )
        work += spent
    observations, counts_by_probe, reused = [], {}, {}
    joint_by_program: dict[OpenFloorProgram, Counter[tuple[int, int]]] = {}
    written_hypotheses = {key: _population(count) for key, count in hypothesis_counts.items()}
    if None in written_hypotheses.values():
        return unresolved("hypothesis counts exceeded the receipt budget")
    receipt_space = 96_000 - len(json.dumps(written_hypotheses, separators=(",", ":")))
    if receipt_space < 0:
        return unresolved("hypothesis counts exceeded the receipt budget")
    for name, probe in probes.items():
        if name in measured:
            continue
        if work >= request.fuel:
            return unresolved("the observation set exceeded the computation budget")
        representative = representatives.get(name, name)
        if representative != name:
            reused[name] = representative
        probe = probes[representative]
        joint = joint_by_program.get(probe)
        if joint is None:
            if counted is not None:
                joint = counted.joints[name]
            elif probe == hypothesis:
                # The hypothesis and instrument are the same term on the
                # same worlds, so their joint support is diagonal.
                joint = Counter({(value, value): count for value, count in known.counts})
            else:
                predicted = classify_floor_program(probe, worlds, fuel=request.fuel - work, max_cells=request.space)
                work += predicted.steps
                if not predicted.complete:
                    return unresolved("a measurement could not be predicted for all worlds")
                joint, spent = joint_floor_outcomes(known, predicted, worlds, fuel=request.fuel - work)
                work += spent
                if joint is None:
                    return unresolved("joint outcomes exceeded the computation budget")
            joint_by_program[probe] = joint
        # Reserve work per populated cell for constructing the table,
        # counting outcomes, and summing information contributions.
        table_work = 3 * len(joint)
        if table_work > request.fuel - work:
            return unresolved("measurement ranking exceeded the computation budget")
        work += table_work
        accounted: Counter[str] = Counter()
        counts: dict[str, dict[str, str]] = {}
        positive: dict[str, dict[str, int]] = {}
        for (key, reading), count in joint.items():
            written = _population(count)
            if written is None:
                return unresolved("joint outcomes exceeded the receipt budget")
            label, outcome = str(key), str(reading)
            accounted[label] += count
            counts.setdefault(outcome, {})[label] = written
            positive.setdefault(outcome, {})[label] = count
        if accounted != hypothesis_counts:
            return unresolved("joint outcomes did not cover exactly the retained worlds")
        receipt_space -= len(json.dumps(counts, separators=(",", ":")))
        if receipt_space < 0:
            return unresolved("joint outcomes exceeded the receipt budget")
        observations.append(CountedObservation(name, positive, cost=plan.probes[name].cost_in_bits))
        counts_by_probe[name] = counts

    scores = choose_counted(hypothesis_counts, observations)
    return {
        "status": "proved", "work": work, "population": _population(population),
        "distribution": "uniform over the retained integer worlds",
        "hypothesis_counts": written_hypotheses,
        "readings": admitted,
        "best_measurement": next((score.observation for score in scores if score.take), None),
        "measurements": [score.to_dict(preserve_precision=True) for score in scores],
        "joint_counts": counts_by_probe,
        **({"rotated_measurements": reused} if generators else {}),
        **({"counting_method": method} if counted is not None else {}),
    }


def _visible_affine_coordinates(
    frame: IntegerAffineFrame | None, linear: LinearIntegerFrame | None,
) -> Mapping[str, AffineExpression] | None:
    if linear is not None:
        return linear.coordinates
    if frame is not None:
        return {name: AffineExpression(((axis.source, axis.scale),) if axis.source is not None else (), axis.offset)
                for name, axis in frame.coordinates.items()}
    return None


def _transition_symmetry(
    worlds: IntegerPossibilities, group: FloorSymmetryGroup,
    visible: Mapping[str, AffineExpression] | None,
    *, fuel: int, space: int, conditions: tuple[tuple[AffineExpression, int], ...] = (),
) -> tuple[dict[str, Any], int]:
    """Check the symmetry of the new support after applying current observations."""
    from core.cognition.integer_symmetry import count_integer_orbits, validate_integer_symmetry

    budget = AffineWork(fuel, _MAX_BITS)
    transforms = tuple(_symmetry_coordinates(value) for value in (group.generator, *group.additional_generators))
    if visible is not None:
        for transform in transforms:
            validate_integer_symmetry(visible.keys(), transform)
        try:
            transforms = tuple(
                lift_integer_symmetry(worlds, visible, transform, budget, conditions=conditions)
                for transform in transforms
            )
        except AffineSymmetryRefutation as exc:
            return {"status": "refuted", "reason": str(exc), "orbits": None,
                    "counterexample": exc.point}, budget.spent
        except AffineProofLimit as exc:
            return {"status": "unresolved", "reason": str(exc), "orbits": None}, budget.spent
    result = count_integer_orbits(
        worlds, transforms[0], additional_generators=transforms[1:], max_work=budget.remaining, max_powers=space,
        conditions=conditions, integer_bits=_MAX_BITS,
    )
    return {
        "status": result.status, "reason": result.reason,
        "orbits": (_population(result.count) or hex(result.count)) if result.count is not None else None,
        **({"group_order": result.group_order, "counting_method": result.method,
            "counting_terms": result.counting_terms} if result.method is not None else {}),
    }, budget.spent + result.work


def _transport(request: FloorProblemRequest, problem: FloorTransportProblem, compiler: _Compiler) -> dict[str, Any]:
    """Prove that one checked formula supplies the other after changing coordinates."""
    if bool(problem.coordinates) == bool(problem.anchors):
        raise ValueError("supply one coordinate map or a set of calibration pairs")
    inputs = tuple(sorted(problem.state_space))
    outputs = tuple(sorted(problem.coordinates or problem.anchors[0].target))
    if problem.target_space.keys() - set(outputs):
        raise ValueError("target domains must name mapped coordinates")
    if any(change.coefficients.keys() - problem.state_space.keys() for change in problem.coordinates.values()):
        raise ValueError("coordinate maps must read source fields")
    source = compiler.program(problem.source, inputs)
    target = compiler.program(problem.target, outputs)
    expected = compiler.program(problem.correction, inputs) if problem.correction is not None else None
    worlds, spent, reason = _source_worlds(problem, fuel=request.fuel, space=request.space)
    if worlds is None:
        return {"status": "unresolved", "reason": reason, "work": spent}
    calibration: dict[str, Any] = {}
    if problem.anchors:
        budget = AffineWork(request.fuel - spent, _MAX_BITS)
        try:
            coordinates = infer_integer_affine_coordinates(
                inputs, outputs, [(pair.source, pair.target) for pair in problem.anchors], budget,
            )
        except AffineCalibrationGap as exc:
            result = {"status": "unresolved", "reason": str(exc), "calibration_rank": exc.rank,
                      "required_rank": len(inputs) + 1}
            try:
                position = next_calibration_position(worlds, inputs, exc.directions, work=budget, space=request.space)
            except AffineProofLimit:
                position = None
            if position is not None:
                result["next_observation"] = {"kind": "calibrate_coordinates", "source": position,
                                              "needed_target_axes": outputs}
            return {**result, "work": spent + budget.spent}
        except AffineProofLimit as exc:
            return {"status": "unresolved", "reason": str(exc), "work": spent + budget.spent}
        spent += budget.spent
        calibration = {
            "anchor_pairs": len(problem.anchors),
            "coordinates": {name: {"coefficients": dict(expression.terms), "offset": expression.offset}
                            for name, expression in coordinates.items()},
        }
    else:
        coordinates = {name: AffineExpression(tuple(sorted((axis, weight) for axis, weight in change.coefficients.items()
                                                           if weight)), change.offset)
                       for name, change in problem.coordinates.items()}
    checked = prove_floor_transport(
        source, target, worlds, coordinates, {name: _choices(axis) for name, axis in problem.target_space.items()},
        source_scale=problem.source_scale, expected=expected, admit_within_target=problem.admit_within_target,
        fuel=request.fuel - spent,
        space=request.space, integer_bits=_MAX_BITS,
    )
    for name in ("population", "source_population", "excluded_by_target"):
        if (population := checked.get(name)) is not None:
            checked[name] = _population(population) or hex(population)
    return {**checked, **({"calibration": calibration} if calibration else {}), "work": spent + checked["work"]}


def _read_position_number(value: int | str) -> int:
    if isinstance(value, str):
        base = 16 if value.startswith("0x") else 10
        if base == 10 and len(value) > 3_613:
            raise ValueError("use hexadecimal for a position index of this size")
        value = int(value, base)
    if value.bit_length() > 17 * _MAX_BITS:
        raise ValueError("the position index exceeds the integer budget")
    return value


def _position_index(request: FloorProblemRequest, problem: FloorPositionIndexProblem) -> dict[str, Any]:
    if sum(item is not None for item in (problem.position, problem.ordinal, problem.address)) != 1:
        raise ValueError("supply one position, ordinal or exact address")
    position = problem.position
    if position is not None and (
        position.keys() != problem.state_space.keys() or any(integer.bit_length() > _MAX_BITS for integer in position.values())
    ):
        raise ValueError("a position needs one bounded integer for each coordinate")
    worlds, work, reason = _source_worlds(problem, fuel=request.fuel, space=request.space)
    if worlds is None:
        return {"status": "unresolved", "reason": reason, "work": work}
    scope = _digest({
        "schema": "aura.floor_position_address.v1",
        "state_space": problem.model_dump(mode="json")["state_space"],
        "excluded": [exclusion.model_dump(mode="json")["where"] for exclusion in problem.refutations],
    })
    population, spent = worlds.count_within(request.fuel - work)
    work += spent
    unresolved = {"status": "unresolved", "reason": "the available work did not establish the position index"}
    if population is None:
        return {**unresolved, "work": work}
    if position is not None:
        present, spent = worlds.count_within(request.fuel - work, **position)
        work += spent
        if present is None:
            return {**unresolved, "work": work}
        if not present:
            return {"status": "refuted", "reason": "the supplied position is outside the retained state space",
                    "work": work, "counterexample": position}
        ordinal, spent = worlds.rank_within(position, max_work=request.fuel - work)
        work += spent
        if ordinal is None:
            return {**unresolved, "work": work}
    else:
        if problem.address is not None:
            address = problem.address
            if address.scope_sha256 != scope or _read_position_number(address.denominator) != population:
                return {"status": "refuted", "reason": "the exact address belongs to a different state space", "work": work}
            ordinal = _read_position_number(address.numerator)
        else:
            assert problem.ordinal is not None
            ordinal = _read_position_number(problem.ordinal)
        if not 0 <= ordinal < population:
            return {"status": "refuted", "reason": "the ordinal is outside the retained state space", "work": work}
        position, spent = worlds.witness_product_within((), max_work=request.fuel - work, ordinal=ordinal)
        work += spent
        if position is None:
            return {**unresolved, "work": work}
    return {
        "status": "proved", "position": position, "work": work,
        "address": {"numerator": _population(ordinal) or hex(ordinal),
                    "denominator": _population(population) or hex(population), "scope_sha256": scope},
    }


def _transition_observation(
    request: FloorProblemRequest, plan: FloorObservationPlan, worlds: IntegerPossibilities,
    visible: Mapping[str, AffineExpression] | None, *, scope: tuple[str, ...], work: int, compiler: _Compiler,
    conditions: tuple[tuple[AffineExpression, int], ...] = (),
) -> dict[str, Any]:
    from core.cognition.floor_regime import _call

    _validate_observation_readings(plan)
    hypothesis = compiler.program(plan.hypothesis, scope)
    probes = {name: compiler.program(probe.measure, scope) for name, probe in sorted(plan.probes.items())}
    if visible is None:
        return _measure_support(request, plan, hypothesis, probes, worlds, work=work)

    retained_scope = tuple(sorted(worlds.unknowns))
    meter = AffineWork(request.fuel - work, _MAX_BITS)
    try:
        meter.charge(2 * len(scope) * (1 + len(probes)))
        given = affine_arguments(visible, scope, retained_scope, meter)
    except AffineProofLimit as exc:
        return {"status": "unresolved", "reason": str(exc), "work": work + meter.spent}

    hypothesis = OpenFloorProgram(_call(hypothesis, given), retained_scope)
    probes = {name: OpenFloorProgram(_call(program, given), retained_scope) for name, program in probes.items()}
    return _measure_support(request, plan, hypothesis, probes, worlds, work=work + meter.spent, conditions=conditions)


def _advance(request: FloorProblemRequest, problem: FloorTransitionProblem, compiler: _Compiler) -> dict[str, Any]:
    known = problem.state_space.keys()
    steps = []
    coupled = False
    for step in (problem, *problem.following):
        simple = {name: change for name, change in step.changes.items() if isinstance(change, FloorAffineChange)}
        combinations = {name: change for name, change in step.changes.items() if isinstance(change, FloorAffineCombination)}
        sources = {name: change.source for name, change in simple.items() if change.source is not None}
        predecessors = set(sources.values()) | {axis for change in combinations.values() for axis in change.coefficients}
        if (step.changes.keys() | step.observations.keys() | predecessors) - known:
            raise ValueError("transition fields and observations must belong to the state space")
        changes = {name: (change.scale, change.offset) for name, change in simple.items()}
        coefficients = tuple(value for change in combinations.values() for value in (change.offset, *change.coefficients.values()))
        if any(value.bit_length() > _MAX_BITS
               for value in (*coefficients, *step.observations.values(), *(value for pair in changes.values() for value in pair))):
            raise ValueError("transition values exceed the Floor integer budget")
        coupled |= bool(combinations) or step.repeat > 1
        steps.append((changes, sources, combinations, step.repeat, step.observations))
    worlds, work, reason = _source_worlds(problem, fuel=request.fuel, space=request.space)
    if worlds is None:
        return {"status": "unresolved", "reason": reason, "work": work, "completed_steps": []}

    trace = []

    def unresolved(reason: str) -> dict[str, Any]:
        return {
            "status": "unresolved", "reason": reason, "work": work,
            "completed_steps": trace,
        }

    initial = worlds.count()
    retained = worlds
    frame = None
    linear = LinearIntegerFrame.from_worlds(worlds) if coupled else None
    for index, (changes, sources, combinations, repeat, observed) in enumerate(steps):
        if linear is not None:
            expressions = {
                **{name: AffineExpression(((sources.get(name, name), scale),) if scale else (), offset)
                   for name, (scale, offset) in changes.items()},
                **{name: AffineExpression(tuple((axis, weight) for axis, weight in change.coefficients.items() if weight),
                                          change.offset)
                   for name, change in combinations.items()},
            }
            budget = AffineWork(request.fuel - work, _MAX_BITS)
            try:
                if repeat > 1:
                    expressions = repeat_affine_map(expressions, repeat, budget)
                linear = linear.advance(expressions, budget)
                advanced = linear.worlds
                measured = linear.conditioned(observed, budget)
            except AffineProofLimit as exc:
                work += budget.spent
                return unresolved(str(exc))
            work += budget.spent
            conditioned = measured.worlds if measured is not None else None
            values = ()
        else:
            if frame is None:
                predecessors = affine_predecessors(known, changes, sources)
                if len(set(predecessors.values())) != len(predecessors):
                    frame = IntegerAffineFrame.from_worlds(retained)
            if frame is None:
                image = retained.transition_affine(changes, sources=sources, max_work=request.fuel - work)
                work += image.work
                if image.worlds is None:
                    return unresolved(image.reason)
                advanced, bindings = image.worlds, observed
                values = (value for axis in advanced.unknowns.values() for value in _extremes(axis))
            else:
                frame, spent, reason = frame.advance(changes, sources, max_work=request.fuel - work)
                work += spent
                if frame is None:
                    return unresolved(reason)
                advanced, bindings = frame.worlds, frame.observation_bindings(observed)
                values = (
                    value for axis in frame.coordinates.values()
                    for value in (axis.scale, axis.offset, *(
                        axis.scale * bound + axis.offset
                        for bound in (() if axis.source is None else _extremes(advanced.unknowns[axis.source]))
                    ))
                )
            conditioned = advanced
        cost = advanced.representation_work
        if conditioned is not None and conditioned is not advanced:
            cost += conditioned.representation_work
        if work + 4 * cost > request.fuel:
            return unresolved("transition observations exceeded the computation budget")
        work += 4 * cost
        if any(value.bit_length() > _MAX_BITS for value in values):
            return unresolved("the transition state exceeded the Floor integer budget")
        after = linear.count() if linear is not None else advanced.count()
        if linear is None:
            if bindings is None or any(value not in advanced.unknowns[name] for name, value in bindings.items()):
                conditioned = None
            elif bindings:
                conditioned = advanced.conditioned(bindings)
        kept = measured.count() if linear is not None and measured is not None else (
            conditioned.count() if conditioned is not None else 0
        )
        if observed and not kept:
            return {
                "status": "refuted", "reason": "the supplied observation has no predecessor in the specified state",
                "source_count": _population(initial), "transition_count": _population(after), "retained_count": "0",
                "observations": dict(observed), "work": work, "conflict_step": index + 1, "completed_steps": trace,
            }
        retained = conditioned if conditioned is not None else advanced
        if frame is not None:
            frame = replace(frame, worlds=retained)
        if linear is not None and measured is not None:
            linear = measured
        trace.append({"transition_count": _population(after), "retained_count": _population(kept),
                      **({"applications": repeat} if repeat > 1 else {})})

    cost = retained.representation_work
    if work + cost > request.fuel:
        return unresolved("the resulting state exceeded the receipt budget")
    work += cost
    support = _signed_support(retained)
    conditions = linear.conditions if linear is not None else ()
    if linear is not None:
        support["schema"] = "aura.floor_affine_support.v3" if conditions else "aura.floor_affine_support.v2"
        if conditions:
            support["affine_constraints"] = [
                {"coefficients": dict(expression.terms), "offset": expression.offset, "upper": upper}
                for expression, upper in conditions
            ]
        support["coordinates"] = {
            name: {"coefficients": dict(expression.terms), "offset": expression.offset}
            for name, expression in linear.coordinates.items()
        }
    elif frame is not None:
        support["schema"] = "aura.floor_affine_support.v1"
        support["coordinates"] = {
            name: {"source": axis.source, "scale": axis.scale, "offset": axis.offset}
            for name, axis in frame.coordinates.items()
        }
    size = 0
    for chunk in json.JSONEncoder(separators=(",", ":")).iterencode(support):
        size += len(chunk)
        if size > 96_000:
            return unresolved("the resulting state exceeded the receipt budget")
    result = {"status": "proved", "source_count": _population(initial), **trace[-1],
              "completed_steps": trace, "support": support}
    if problem.result_symmetry is not None or problem.result_observation is not None:
        visible = _visible_affine_coordinates(frame, linear)
        if problem.result_symmetry is not None:
            result["symmetry"], spent = _transition_symmetry(
                retained, problem.result_symmetry, visible, fuel=request.fuel - work, space=request.space,
                conditions=conditions,
            )
            work += spent
        if problem.result_observation is not None:
            observation = _transition_observation(request, problem.result_observation, retained, visible,
                                                  scope=tuple(sorted(known)), work=work, compiler=compiler,
                                                  conditions=conditions)
            total_work = observation.pop("work")
            result["observation"] = {**observation, "work": total_work - work}
            work = total_work
    return {**result, "work": work}


def _transition_structure(
    model: FloorTransitionModel, *, named_coordinates: bool = False,
) -> tuple[str, tuple[int, ...]]:
    """Read the shared roles and literal equalities from executable terms."""
    parameters: dict[int, int] = {}

    def shape(term: Code) -> tuple:
        if term.head == "a number":
            return term.head, parameters.setdefault(term.value, len(parameters))
        if term.head == "as it is written":
            return term.head, written_down(term)
        return term.head, term.value, tuple(shape(part) for part in term.parts)

    terms = [
        "aura.floor_policy_structure.v2" if named_coordinates else "aura.floor_policy_structure.v1",
        len(model.state), len(model.disturbance),
        shape(model.legal.code), [shape(program.code) for program in model.successor],
    ]
    if model.ranking is not None:
        terms.append(shape(model.ranking.code))
    return _digest(terms), tuple(parameters)


def _ordered_policy_model(model: FloorTransitionModel, meter: _Meter) -> FloorTransitionModel:
    """Express the transition's fields and terms in the same order for retrieval."""
    names = tuple(sorted(model.state))
    if names == model.state:
        return model
    successors = dict(zip(model.state, model.successor, strict=True))
    dynamics = (*names, model.action, *model.disturbance)
    return FloorTransitionModel(
        names, model.action, model.disturbance,
        reorder_floor_inputs(model.entry, names, meter=meter),
        reorder_floor_inputs(model.exit, names, meter=meter),
        reorder_floor_inputs(model.bad, names, meter=meter),
        reorder_floor_inputs(model.legal, (*names, model.action), meter=meter),
        tuple(reorder_floor_inputs(successors[name], dynamics, meter=meter) for name in names),
        reorder_floor_inputs(model.ranking, names, meter=meter) if model.ranking is not None else None,
    )


def _policy_dynamics(model: FloorTransitionModel) -> dict[str, Any]:
    result = {"state_arity": len(model.state), "legal": written_down(model.legal.code),
              "successor": [written_down(term.code) for term in model.successor]}
    if model.ranking is not None:
        result["ranking"] = written_down(model.ranking.code)
    return result


def _policy_family(dynamics: dict[str, Any], model: FloorTransitionModel, *, named_coordinates: bool) -> str:
    return _digest({**dynamics, "schema": "aura.floor_policy_family.v3" if named_coordinates else "aura.floor_policy_family.v2",
                    "disturbance_arity": len(model.disturbance)})


def _rebind_policy_term(term: Code, parameters: dict[int, int]) -> Code:
    pending = [term]
    rebound: dict[int, Code] = {}
    while pending:
        node = pending[-1]
        identity = id(node)
        if identity in rebound:
            pending.pop()
            continue
        if node.head == "a number":
            rebound[identity] = Code(node.head, value=parameters.get(node.value, node.value))
        elif not node.parts or node.head == "as it is written":
            rebound[identity] = node
        else:
            children = [part for part in node.parts if id(part) not in rebound]
            if children:
                pending.extend(reversed(children))
                continue
            rebound[identity] = Code(node.head, tuple(rebound[id(part)] for part in node.parts), node.value)
        pending.pop()
    return rebound[id(term)]


def _readable_policy_trees(programs: dict[str, Any]) -> bool:
    sizes: list[int] = []
    depths: list[int] = []
    for _, _, children in programs["nodes"]:
        sizes.append(min(4097, 1 + sum(sizes[index] for index in children)))
        depths.append(1 + max((depths[index] for index in children), default=0))
    roots = programs["roots"]
    return sum(sizes[root] for root in roots) <= 4096 and max(depths[root] for root in roots) <= 65


def _obligation_evidence(reading: FloorRegimeReading) -> dict[str, Any]:
    details: dict[str, Any] = {}
    for check in reading.obligations:
        if (partition := check.partition) is None:
            details[check.name] = {"measured": False}
            continue
        counts: dict[str, int] = {}
        example = None
        for cell in partition.classes:
            category = cell.status if cell.outcome is None else "holds" if cell.outcome else "fails"
            counts[category] = counts.get(category, 0) + cell.size
            if example is None and cell.outcome == 0 and not check.existential and cell.retained_size is None:
                example = {name: next(iter(values)) for name, values in cell.domain}
        evidence: dict[str, Any] = {
            "measured": True,
            "populations": {kind: {"count": _population(count), "bits": count.bit_length()}
                            for kind, count in counts.items()},
        }
        if example is not None:
            evidence["counterexample"] = example
        details[check.name] = evidence
    return details


def _regime(
    request: FloorProblemRequest, problem: FloorRegimeProblem, compiler: _Compiler, memory: FloorPolicyMemory | None,
) -> dict[str, Any]:
    names = tuple(problem.state)
    disturbance_names = tuple(sorted(problem.disturbances))
    dynamics = (*names, problem.action, *disturbance_names)
    exit = compiler.program(problem.exit, names)
    ranking = compiler.program(problem.ranking, names) if problem.ranking is not None else None
    if problem.seek_ranking:
        if ranking is not None:
            raise ValueError("supply a ranking measure or derive it from the exit condition")
        ranking = ranking_from_exit(exit)
        if ranking is None:
            return {"status": "unresolved", "reason": "the exit conditions did not supply a ranking candidate", "work": 0}
    model = FloorTransitionModel(
        names, problem.action, disturbance_names,
        compiler.program(problem.entry, names), exit, compiler.program(problem.bad, names),
        compiler.program(problem.legal, (*names, problem.action)),
        tuple(compiler.program(term, dynamics) for term in problem.successor),
        ranking,
    )
    disturbances = {name: _choices(problem.disturbances[name]) for name in disturbance_names}
    discovery_steps = 0
    declared_state = None
    if problem.state_space is not None:
        if problem.state_space.keys() != set(names):
            raise ValueError("the supplied state space must cover exactly the state fields")
        declared_state = {name: _choices(values) for name, values in problem.state_space.items()}
    if problem.action_space is None:
        actions, discovery_steps = discover_action_domain(model, fuel=request.fuel, state=declared_state)
        if discovery_steps >= request.fuel:
            return {"status": "unresolved", "reason": "action envelope discovery exhausted the proof budget",
                    "work": discovery_steps}
    else:
        actions = _choices(problem.action_space)
    wide_actions = actions is None or choices_size(actions) > _ACTIONS
    if declared_state is None:
        found = discover_regime_domain(model, disturbances, actions, fuel=request.fuel - discovery_steps)
        discovery_steps += found.steps
        if found.state is None or discovery_steps >= request.fuel:
            return {"status": "unresolved", "reason": found.reason or "domain discovery exhausted the work budget",
                    "work": discovery_steps}
        domain = dict(found.state)
    else:
        domain = declared_state
    world = {**domain, **disturbances}
    available = request.fuel - discovery_steps
    source = "synthesis"
    retained = "not_requested" if memory is None else "no_proof"
    reused = None
    current = model

    if actions is not None and (wide_actions or memory is not None):
        scope = model.legal.scope
        membership = _membership(build(V(model.action), scope), actions)
        current = replace(model, legal=OpenFloorProgram(
            _if(membership, model.legal.code, Code("a number", value=0)), scope,
        ))

    promote = False
    reuse_steps = reuse_attempts = frame_steps = 0
    if memory is not None:
        frame_meter = _Meter(available // 16)
        named_coordinates = len(names) > 1
        try:
            indexed = _ordered_policy_model(model, frame_meter) if named_coordinates else model
        except OutOfFuel:
            named_coordinates = False
            indexed = model
        frame_steps = frame_meter.used
        available -= frame_steps
        structure, parameters = _transition_structure(indexed, named_coordinates=named_coordinates)
        dynamics_key = _policy_dynamics(model)
        family = _policy_family(_policy_dynamics(indexed) if indexed is not model else dynamics_key,
                                indexed, named_coordinates=named_coordinates)
        legacy_family = _policy_family(dynamics_key, model, named_coordinates=False)
        try:
            exact = memory.candidates(family)
            previous = memory.candidates(legacy_family) if named_coordinates else ()
            if not exact and not previous and actions is not None:
                old_family = _digest({**dynamics_key, "schema": "aura.floor_policy_family.v1", "actions": _domain(actions)})
                previous = memory.candidates(old_family)
            related = memory.analogues(family, structure)
            if named_coordinates:
                legacy_structure, legacy_parameters = _transition_structure(model)
                previous_related = memory.analogues(legacy_family, legacy_structure)
            else:
                previous_related, legacy_parameters = (), ()
        except (sqlite3.Error, OSError, ValueError):
            exact = previous = related = previous_related = ()
            retained = "read_unavailable"
        if exact or previous or related or previous_related:
            # Every retrieved candidate is checked against the current model,
            # including state and action domains that retrieval did not read.
            reuse_budget = available // 2
            verifier = _FloorRegimeVerifier(current, world, max_cells=request.space, integer_bits=_MAX_BITS)
            groups = ((exact, indexed.state, None, False), (previous, names, None, True),
                      (related, indexed.state, parameters, True), (previous_related, names, legacy_parameters, True))
            for recipes, coordinate_order, current_parameters, needs_promotion in groups:
                for index, recipe in enumerate(recipes):
                    left = reuse_budget - reuse_steps
                    if left <= 0:
                        break
                    share = max(1, left // (len(recipes) - index))
                    transport = _Meter(share)
                    try:
                        invariant, policy = _read_policy_programs(recipe, coordinate_order)
                        if current_parameters is not None:
                            prior = recipe.get("parameters")
                            if (type(prior) is not list or len(prior) != len(current_parameters)
                                    or any(type(value) is not int or value.bit_length() > _MAX_BITS for value in prior)
                                    or len(set(prior)) != len(prior)):
                                continue
                            substitutions = dict(zip(prior, current_parameters, strict=True))
                            invariant = OpenFloorProgram(_rebind_policy_term(invariant.code, substitutions), coordinate_order)
                            policy = OpenFloorProgram(_rebind_policy_term(policy.code, substitutions), coordinate_order)
                        invariant = reorder_floor_inputs(invariant, names, meter=transport)
                        policy = reorder_floor_inputs(policy, names, meter=transport)
                    except (ValidationError, ValueError, OutOfFuel):
                        continue
                    finally:
                        reuse_steps += transport.used
                    if transport.used >= share:
                        continue
                    checked = verifier.check(invariant, policy, fuel=share - transport.used)
                    reuse_attempts += 1
                    reuse_steps += checked.steps
                    if checked.status == "proved":
                        reused, promote = checked, needs_promotion
                        source = "reverified_analogue" if current_parameters is not None else "reverified_prior_policy"
                        retained = "kept"
                        break
                if reused is not None:
                    break

    witness_steps = 0
    witnesses: tuple[OpenFloorProgram, ...] = ()
    reason = ""
    if reused is not None:
        proof, last, status, steps, refinements = reused, reused, "proved", 0, 0
    else:
        remaining = available - reuse_steps
        if wide_actions:
            witnesses, witness_steps = discover_action_witnesses(
                model, actions, world, fuel=remaining // 4, max_candidates=min(_ACTIONS, request.space),
            )
        enumerated = tuple(sorted(actions)) if actions is not None and not wide_actions else None
        solved = synthesize_floor_regime(
            current if wide_actions else model, world, enumerated,
            witnesses=witnesses, fuel=remaining - witness_steps, max_cells=request.space,
        )
        proof, last, status, steps, refinements = solved.proof, solved.last_attempt, solved.status, solved.steps, solved.refinements
        reason = solved.reason
    invariant = policy = programs = None
    if proof is not None:
        try:
            programs = _pack_policy_programs(proof.invariant.code, proof.witness.code)
        except ValueError:
            retained = "retention_budget" if memory is not None else retained
        if programs is not None and _readable_policy_trees(programs):
            invariant = written_down(proof.invariant.code)
            policy = written_down(proof.witness.code)
        if programs is not None and memory is not None and (reused is None or promote):
            transport = _Meter(available - steps - reuse_steps - witness_steps)
            try:
                stored = programs
                if indexed.state != names:
                    stored_invariant = reorder_floor_inputs(proof.invariant, indexed.state, meter=transport)
                    stored_policy = reorder_floor_inputs(proof.witness, indexed.state, meter=transport)
                    stored = _pack_policy_programs(stored_invariant.code, stored_policy.code)
                recipe = {"programs": stored, "parameters": parameters}
                retained = "kept" if memory.keep(family, recipe, structure=structure) else "retention_budget"
            except OutOfFuel:
                retained = "retention_budget"
            except (sqlite3.Error, OSError, ValueError):
                retained = "write_unavailable"
            finally:
                frame_steps += transport.used
    return {
        "status": status,
        **({"guarantee": "eventual_acceptable_exit", "ranking": written_down(ranking.code),
            "ranking_source": "exit_predicate" if problem.seek_ranking else "supplied"}
           if status == "proved" and ranking is not None else {}),
        "state_space": {name: _domain(values) for name, values in domain.items()},
        "state_space_source": "discovered" if problem.state_space is None else "declared",
        "actions": _domain(actions) if actions is not None else None,
        "action_space_source": (
            "legality_guard" if actions is None else "discovered" if problem.action_space is None else "declared"
        ),
        "discovery_work": discovery_steps + witness_steps,
        "work": discovery_steps + witness_steps + steps + reuse_steps + frame_steps,
        "action_search": "symbolic_witnesses" if wide_actions else "enumerated_domain",
        "witness_candidates": len(witnesses),
        **({"reason": reason} if reason else {}),
        "refinements": refinements,
        "reuse_attempts": reuse_attempts,
        "reuse_work": reuse_steps,
        "proof_source": source,
        "retention": retained,
        "obligations": {check.name: check.status for check in last.obligations} if last else {},
        "last_candidate_evidence": _obligation_evidence(last) if last else {},
        "invariant": invariant,
        "policy": policy,
        **({"proof_programs": programs} if proof is not None and policy is None else {}),
        "excludes_a_state": proof.excludes_a_state if proof else None,
    }


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _request_digest(request: FloorProblemRequest) -> str:
    body = request.model_dump(mode="json", by_alias=True)
    if isinstance(request.problem, FloorRegimeProblem):
        if request.problem.ranking is None:
            body["problem"].pop("ranking", None)
        if not request.problem.seek_ranking:
            body["problem"].pop("seek_ranking", None)
    if isinstance(request.problem, FloorPreimageProblem):
        for key in ("initial", "forbidden", "invariant_rounds", "acceptable_stops"):
            if body["problem"][key] is None:
                body["problem"].pop(key)
    if isinstance(request.problem, FloorObservationProblem):
        if not request.problem.readings:
            body["problem"].pop("readings", None)
        if request.problem.generator is None:
            body["problem"].pop("generator", None)
        if not request.problem.additional_generators:
            body["problem"].pop("additional_generators", None)
    if isinstance(request.problem, FloorSymmetryProblem):
        if not request.problem.additional_generators:
            body["problem"].pop("additional_generators", None)
        if not request.problem.discover_exchanges:
            body["problem"].pop("discover_exchanges", None)
        if request.problem.payoff is not None:
            # Positional Floor operands follow the supplied state axis order.
            # JSON key sorting must not identify requests with different operands.
            body["problem"]["payoff_scope"] = tuple(request.problem.state_space)
    if isinstance(request.problem, FloorTransportProblem):
        if not request.problem.admit_within_target:
            body["problem"].pop("admit_within_target")
        if not request.problem.anchors:
            body["problem"].pop("anchors")
    if isinstance(request.problem, FloorFixedDivisorProblem):
        lattice = request.problem.lattice
        if lattice is None:
            body["problem"].pop("lattice")
        elif not lattice.counts:
            body["problem"]["lattice"].pop("counts")
    if isinstance(request.problem, FloorTransitionProblem):
        if request.problem.result_symmetry is None:
            body["problem"].pop("result_symmetry", None)
        if request.problem.result_observation is None:
            body["problem"].pop("result_observation", None)
        # Same-axis transitions retain the established v1 receipt identity.
        for step in (body["problem"], *body["problem"]["following"]):
            if step["repeat"] == 1:
                step.pop("repeat")
            for name, change in step["changes"].items():
                if "source" in change and change["source"] in (None, name):
                    change.pop("source")
    return _digest(body)


def floor_receipt_matches(receipt: dict[str, Any], request: FloorProblemRequest) -> bool:
    """Check that the worker's receipt belongs to this exact admitted problem."""
    body = {key: value for key, value in receipt.items() if key != "receipt_sha256"}
    return (receipt.get("schema") == "aura.floor_analysis.v1"
            and receipt.get("kind") == request.problem.kind
            and receipt.get("status") in ("proved", "refuted", "unresolved", "invalid")
            and receipt.get("request_sha256") == _request_digest(request)
            and receipt.get("receipt_sha256") == _digest(body))


@dataclass(frozen=True, slots=True)
class FloorProofOutcome:
    """The primary result and the disposition of the whole admitted request."""

    status: str
    subproofs: tuple[tuple[str, str], ...] = ()

    @property
    def disposition(self) -> str:
        if self.status == "proved" and any(status not in {"proved", "refuted"} for _, status in self.subproofs):
            return "unresolved"
        return self.status

    @property
    def complete(self) -> bool:
        return self.disposition in {"proved", "refuted"}


def floor_proof_outcome(request: FloorProblemRequest, receipt: Mapping[str, Any]) -> FloorProofOutcome:
    """Read completion after checking that the receipt belongs to this request."""
    problem = request.problem
    status = receipt["status"]
    if isinstance(problem, FloorTransitionProblem):
        subproofs = []
        for name, requested in (("symmetry", problem.result_symmetry), ("observation", problem.result_observation)):
            if requested is None:
                continue
            checked = receipt.get(name)
            verdict = checked.get("status") if isinstance(checked, Mapping) else None
            subproofs.append((name, verdict if verdict in ("proved", "refuted", "unresolved") else "unavailable"))
        return FloorProofOutcome(status, tuple(subproofs))
    if isinstance(problem, FloorSymmetryProblem) and problem.discover_exchanges:
        discovery = receipt.get("discovery")
        result = discovery.get("status") if isinstance(discovery, Mapping) else None
        return FloorProofOutcome(status, (("discover_exchanges", "proved" if result == "proved" else "unresolved"),))
    return FloorProofOutcome(status)


def seal_floor_result(request: FloorProblemRequest, answer: dict[str, Any]) -> dict[str, Any]:
    receipt = {"schema": "aura.floor_analysis.v1", "kind": request.problem.kind,
               "request_sha256": _request_digest(request), **answer}
    return {**receipt, "receipt_sha256": _digest(receipt)}


def _divisibility(
    request: FloorProblemRequest, problem: FloorDivisibilityProblem, compiler: _Compiler,
) -> dict[str, Any]:
    program = compiler.program(problem.polynomial, tuple(problem.variables))
    meter = _Meter(request.fuel, integer_bits=_MAX_BITS)
    check = prove_polynomial_divisibility(program, problem.divisor, meter=meter, space=request.space)
    answer: dict[str, Any] = {"status": check.status, "checked": check.checked, "work": meter.used}
    if check.proof_method == "independent_product":
        answer.update(proof_method=check.proof_method, reused_factors=check.reused_factors)
    if check.status == "refuted":
        answer["counterexample"] = dict(check.counterexample)
        answer["remainder"] = check.remainder
    return answer


def _interactions(
    request: FloorProblemRequest, problem: FloorInteractionsProblem, compiler: _Compiler,
) -> dict[str, Any]:
    names = tuple(problem.variables)
    name_set = set(names)
    removed = set(problem.removed)
    if len(name_set) != len(names) or removed - name_set:
        raise ValueError("interventions require distinct declared components")
    assignment: dict[str, int] = {}
    if problem.partition is not None:
        assignment = {name: group for group, members in enumerate(problem.partition) for name in members}
        if assignment.keys() != name_set or sum(map(len, problem.partition)) != len(names):
            raise ValueError("the proposed partition must assign each component once")

    program = compiler.program(problem.polynomial, names)
    meter = _Meter(request.fuel, integer_bits=_MAX_BITS)
    try:
        form = polynomial_floor_form(program.code, (None,) * len(names), meter=meter, boolean=True)
        if form is None or len(form) > request.space:
            return {"status": "unresolved", "reason": "the Boolean interaction form could not be represented",
                    "work": meter.used}
        meter.step((1 + len(names)) * len(form))
    except OutOfFuel as exc:
        return {"status": "unresolved", "reason": str(exc), "work": meter.used}
    interactions = {
        tuple(name for name, power in zip(names, reversed(powers), strict=True) if power): coefficient
        for powers, coefficient in form.items()
    }
    linked: dict[str, set[str]] = {}
    crossing = None
    baseline = interactions.pop((), 0)
    total = remaining = baseline
    for support, coefficient in interactions.items():
        first, *rest = support
        linked.setdefault(first, set()).update(rest)
        for other in rest:
            linked.setdefault(other, set()).add(first)
        total += coefficient
        if removed.isdisjoint(support):
            remaining += coefficient
        if crossing is None and assignment and len({assignment[name] for name in support}) > 1:
            crossing = {"components": list(support), "coefficient": str(coefficient)}
    active = set(linked)
    components = []
    while active:
        name = min(active)
        pending = [name]
        active.remove(name)
        for member in pending:
            added = linked[member] & active
            active.difference_update(added)
            pending.extend(added)
        components.append(sorted(pending))
    answer = {
        "status": "proved", "work": meter.used, "configurations": str(1 << len(names)),
        "baseline": str(baseline), "full_value": str(total), "after_removal": str(remaining),
        "removal_effect": str(total - remaining), "independent_components": components,
        "irrelevant_components": sorted(name_set - linked.keys()),
        "terms": [{"components": list(support), "coefficient": str(coefficient)}
                  for support, coefficient in sorted(interactions.items())],
    }
    if problem.partition is not None:
        answer["partition_preserves_additive_output"] = crossing is None
        if crossing is not None:
            answer["crossing_interaction"] = crossing
    size = 0
    for part in json.JSONEncoder(separators=(",", ":")).iterencode(answer):
        size += len(part)
        if size > 96_000:
            return {"status": "unresolved", "reason": "the interactions exceeded the receipt size budget",
                    "work": meter.used}
    return answer


def _fixed_divisor(
    request: FloorProblemRequest, problem: FloorFixedDivisorProblem, compiler: _Compiler,
) -> dict[str, Any]:
    program = compiler.program(problem.polynomial, tuple(problem.variables))
    axis_counts = None
    affine = AffineWork(request.fuel, _MAX_BITS)
    if (lattice := problem.lattice) is not None:
        from core.cognition.floor_regime import _call

        free = tuple(lattice.parameters)
        parameters = set(free)
        if len(parameters) != len(free) or set(lattice.coordinates) != set(program.scope):
            raise ValueError("the lattice requires distinct parameters and a map for each polynomial input")
        if lattice.counts.keys() - parameters:
            raise ValueError("a bounded axis must name a lattice parameter")
        axis_counts = tuple(lattice.counts.get(name) for name in free)
        if any(change.coefficients.keys() - parameters for change in lattice.coordinates.values()):
            raise ValueError("the lattice map reads an undeclared parameter")
        try:
            coordinates = {
                name: AffineExpression(tuple((axis, weight) for axis, weight in change.coefficients.items() if weight),
                                       change.offset)
                for name, change in lattice.coordinates.items()
            }
            given = affine_arguments(coordinates, program.scope, free, affine)
            affine.charge(2 * len(given))
            program = OpenFloorProgram(_call(program, given), free)
        except AffineProofLimit as exc:
            return {"status": "unresolved", "reason": str(exc), "work": affine.spent}
    meter = _Meter(request.fuel - affine.spent, integer_bits=_MAX_BITS)
    proof = fixed_polynomial_divisor(program, meter=meter, space=request.space, axis_counts=axis_counts)
    spent = affine.spent + meter.used
    if proof is None:
        return {"status": "unresolved", "reason": "No complete fixed-divisor proof within the supplied form and budget.",
                "work": spent}
    return {"status": "proved", "fixed_divisor": str(proof.divisor), "checked": proof.checked, "work": spent,
            "proof_method": "independent_product" if proof.product is not None else "newton_grid",
            "reused_factors": proof.reused_factors}


def solve_floor_problem(request: FloorProblemRequest, *, memory: FloorPolicyMemory | None = None) -> dict[str, Any]:
    """Execute the typed problem and bind its result to the supplied input."""
    compiler = _Compiler()
    problem = request.problem
    if isinstance(problem, FloorGameProblem):
        answer = _minimax(request, problem, compiler)
    elif isinstance(problem, FloorCompoundGameProblem):
        answer = _compound_minimax(request, problem, compiler)
    elif isinstance(problem, FloorTransitionProblem):
        answer = _advance(request, problem, compiler)
    elif isinstance(problem, FloorPreimageProblem):
        answer = _preimage(request, problem)
    elif isinstance(problem, FloorSymmetryProblem):
        answer = _symmetry(request, problem, compiler)
    elif isinstance(problem, FloorObservationProblem):
        answer = _observations(request, problem, compiler)
    elif isinstance(problem, FloorTransportProblem):
        answer = _transport(request, problem, compiler)
    elif isinstance(problem, FloorPositionIndexProblem):
        answer = _position_index(request, problem)
    elif isinstance(problem, FloorDistinctPlacementProblem):
        meter = _Meter(request.fuel)
        try:
            if sum(problem.groups.values()) > request.space:
                raise OutOfFuel("the placement exceeds the available Floor space")
            answer = address_distinct_placement(problem, meter=meter)
        except OutOfFuel as exc:
            answer = {"status": "unresolved", "reason": str(exc)}
        answer["work"] = meter.used
    elif isinstance(problem, (FloorLatticePathProblem, FloorLatticeTilesProblem)):
        answer = problem.prove(fuel=request.fuel, max_bits=_MAX_BITS)
        answer["work"] = answer["proof_steps"]
    elif isinstance(problem, FloorDivisibilityProblem):
        answer = _divisibility(request, problem, compiler)
    elif isinstance(problem, FloorInteractionsProblem):
        answer = _interactions(request, problem, compiler)
    elif isinstance(problem, FloorFixedDivisorProblem):
        answer = _fixed_divisor(request, problem, compiler)
    else:
        answer = _regime(request, problem, compiler, memory)
    return seal_floor_result(request, answer)
