"""Check an invariant and its witness policy against a finite transition model."""
from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from core.cognition.floor_classes import (
    Domain,
    FloorPartition,
    IntegerChoices,
    OpenFloorProgram,
    classify_floor_program,
    integer_choices,
)
from core.cognition.integer_possibilities import IntegerProgressions
from core.cognition.the_floor_she_stands_on import ENOUGH_STEPS, Code, V, build

_FALSE = Code("a number", value=0)
_TRUE = Code("a number", value=1)


def _if(test: Code, then: Code, otherwise: Code) -> Code:
    return Code("if", (test, then, otherwise))


def _call(program: OpenFloorProgram, given: tuple[Code, ...]) -> Code:
    if len(program.scope) != len(given):
        raise ValueError("the composed term requires exactly its declared arguments")
    code = program.code
    for _ in given:
        code = Code("given a thing", (code,))
    for argument in given:
        code = Code("of", (code, argument))
    return code


def ranking_from_exit(exit: OpenFloorProgram) -> OpenFloorProgram | None:
    """Derive nonnegative deficits for comparisons and Boolean combinations."""
    def derive(test: Code, complemented: bool = False, depth: int = 0) -> Code | None:
        if depth >= 8:
            return None
        if test == _FALSE or test == _TRUE:
            return _TRUE if (test == _FALSE) != complemented else _FALSE
        if test.head == "below":
            left, right = test.parts
            if complemented:
                left, right = right, left
            delta = Code("minus", (left, right))
            if not complemented:
                delta = Code("plus", (delta, _TRUE))
            return _if(Code("below", (delta, _FALSE)), _FALSE, delta)
        if test.head == "same as" and not complemented:
            left, right = test.parts
            return _if(Code("below", (left, right)), Code("minus", (right, left)), Code("minus", (left, right)))
        if test.head == "if":
            condition, yes, no = test.parts
            if yes == _TRUE and no == _FALSE:
                return derive(condition, complemented, depth + 1)
            if yes == _FALSE and no == _TRUE:
                return derive(condition, not complemented, depth + 1)
            if no == _FALSE:
                other, conjunction = yes, not complemented
            elif yes == _TRUE:
                other, conjunction = no, complemented
            else:
                return None
            left = derive(condition, complemented, depth + 1)
            right = derive(other, complemented, depth + 1)
            if left is not None and right is not None:
                return (Code("plus", (left, right)) if conjunction
                        else _if(Code("below", (left, right)), left, right))
        return None

    rank = derive(exit.code)
    return OpenFloorProgram(rank, exit.scope) if rank is not None else None


def _membership(value: Code, choices: IntegerChoices) -> Code:
    def number(n: int) -> Code:
        return Code("a number", value=n)

    if isinstance(choices, IntegerProgressions):
        def members(first: int, last: int) -> Code:
            if last - first == 1:
                return _membership(value, choices.pieces[first])
            middle = (first + last) // 2
            split = Code("below", (value, number(choices.pieces[middle][0])))
            return _if(split, members(first, middle), members(middle, last))

        return members(0, len(choices.pieces))

    if isinstance(choices, range):
        low, high = number(choices.start), number(choices[-1])
        within = _TRUE
        if choices.step != 1:
            offset = Code("minus", (value, low))
            residue = Code("left over", (offset, number(choices.step)))
            within = Code("same as", (residue, _FALSE))
        return _if(Code("below", (value, low)), _FALSE, _if(Code("below", (high, value)), _FALSE, within))

    ordered = sorted(choices)

    def search(first: int, last: int) -> Code:
        if first == last:
            return _FALSE
        index = (first + last) // 2
        split = number(ordered[index])
        equal = Code("same as", (value, split))
        return _if(Code("below", (value, split)), search(first, index), _if(equal, _TRUE, search(index + 1, last)))

    return search(0, len(ordered))


def _state_guard(domain: Domain, state: tuple[str, ...], available: int) -> tuple[Code, Domain, int] | None:
    by_name = dict(domain)
    projected = tuple((name, by_name[name]) for name in state)
    cost = len(state) + sum(_membership_size(values) for _, values in projected)
    if cost > available:
        return None
    guard = _TRUE
    for name, values in reversed(projected):
        admitted = _membership(build(V(name), state), values)
        guard = _if(admitted, guard, _FALSE)
    return guard, projected, cost


def _membership_size(values: IntegerChoices) -> int:
    if isinstance(values, IntegerProgressions):
        return len(values.pieces)
    return len(values) if isinstance(values, frozenset) else 0


@dataclass(frozen=True, slots=True)
class FloorTransitionModel:
    """A total successor function under legal actions and all declared disturbances.

    Every disturbance in the supplied product is considered possible. Each next
    state field has its own integer expression. Predicates use Floor truth.
    """

    state: tuple[str, ...]
    action: str
    disturbance: tuple[str, ...]
    entry: OpenFloorProgram
    exit: OpenFloorProgram
    bad: OpenFloorProgram
    legal: OpenFloorProgram
    successor: tuple[OpenFloorProgram, ...]
    ranking: OpenFloorProgram | None = None

    def __post_init__(self) -> None:
        scope = (*self.state, self.action, *self.disturbance)
        if (not self.state or any(type(name) is not str or not name for name in scope)
                or len(set(scope)) != len(scope)):
            raise ValueError("the model requires distinct, named state, action and disturbance fields")
        if any(term.scope != self.state for term in (self.entry, self.exit, self.bad)):
            raise ValueError("entry, exit and bad-state predicates must read the state")
        if self.legal.scope != (*self.state, self.action):
            raise ValueError("action legality must read the state and action")
        if len(self.successor) != len(self.state) or any(term.scope != scope for term in self.successor):
            raise ValueError("successor terms must produce each state field from state, action and disturbance")
        if self.ranking is not None and self.ranking.scope != self.state:
            raise ValueError("a ranking measure must read exactly the state fields")


@dataclass(frozen=True, slots=True)
class InvariantObligation:
    name: str
    partition: FloorPartition | None
    existential: bool = False

    @property
    def status(self) -> Literal["proved", "refuted", "unresolved"]:
        partition = self.partition
        if partition is None:
            return "unresolved"
        counts = dict(partition.counts)
        if self.existential and counts.get(1, 0):
            return "proved"
        if not self.existential and counts.get(0, 0):
            return "refuted"
        if not partition.complete:
            return "unresolved"
        return "refuted" if self.existential else "proved"


@dataclass(frozen=True, slots=True)
class FloorRegimeReading:
    model: FloorTransitionModel
    invariant: OpenFloorProgram
    witness: OpenFloorProgram
    domain: Domain
    obligations: tuple[InvariantObligation, ...]
    excludes_a_state: bool | None
    steps: int

    @property
    def status(self) -> Literal["proved", "refuted", "unresolved"]:
        statuses = {check.status for check in self.obligations}
        if "refuted" in statuses:
            return "refuted"
        return "unresolved" if "unresolved" in statuses else "proved"


def check_floor_regime(
    model: FloorTransitionModel,
    invariant: OpenFloorProgram,
    witness: OpenFloorProgram,
    inputs: Mapping[str, Iterable[int]],
    *,
    fuel: int = ENOUGH_STEPS,
    max_cells: int = 1024,
    integer_bits: int = 4096,
) -> FloorRegimeReading:
    """Prove the supplied safety policy, or retain refuted and unfinished classes.

    Exit ends the regime. The proof has no liveness or post-exit obligation.
    """
    verifier = _FloorRegimeVerifier(model, inputs, max_cells=max_cells, integer_bits=integer_bits)
    return verifier.check(invariant, witness, fuel=fuel)


class _FloorRegimeVerifier:
    """Reuse complete obligations while the model and domains stay fixed."""

    def __init__(
        self, model: FloorTransitionModel, inputs: Mapping[str, Iterable[int]], *, max_cells: int, integer_bits: int,
    ) -> None:
        if any(type(value) is not int or value < 1 for value in (max_cells, integer_bits)):
            raise ValueError("invariant proof budgets must be positive integers")
        self.model = model
        self.span = (*model.state, *model.disturbance)
        if inputs.keys() != set(self.span):
            raise ValueError("the domain must describe all state fields and disturbances")
        self.domain = {name: integer_choices(inputs[name]) for name in self.span}
        self.max_cells = max_cells
        self.integer_bits = integer_bits
        self.entry: FloorPartition | None = None
        self.invariant: Code | None = None
        self.invariant_checks: dict[str, FloorPartition] = {}
        self.state_memberships: tuple[Code, ...] | None = None

    def check(
        self, invariant: OpenFloorProgram, witness: OpenFloorProgram, *, fuel: int,
    ) -> FloorRegimeReading:
        if type(fuel) is not int or fuel < 1:
            raise ValueError("invariant proof budgets must be positive integers")
        return _check_floor_regime(self, invariant, witness, fuel=fuel)


def _check_floor_regime(
    verifier: _FloorRegimeVerifier, invariant: OpenFloorProgram, witness: OpenFloorProgram, *, fuel: int,
) -> FloorRegimeReading:
    model = verifier.model
    if invariant.scope != model.state or witness.scope != model.state:
        raise ValueError("the invariant and witness must read exactly the declared state")
    span = verifier.span
    domain = verifier.domain
    if invariant.code is not verifier.invariant:
        verifier.invariant = invariant.code
        verifier.invariant_checks.clear()
    initial_fuel = fuel

    active = _if(invariant.code, _if(model.exit.code, _FALSE, _TRUE), _FALSE)
    state_after_action = (*model.state, model.action)
    guarded_action = Code("plus", (witness.code, _FALSE))
    legal = _call(model.legal, (
        *(build(V(name), model.state) for name in model.state), guarded_action,
    ))

    lifted = (*span, model.action)
    arguments = tuple(build(V(name), lifted) for name in (*state_after_action, *model.disturbance))
    successor = tuple(Code("plus", (_call(term, arguments), _FALSE)) for term in model.successor)
    def read(code: Code, names: tuple[str, ...]) -> FloorPartition | None:
        nonlocal fuel
        if fuel <= 0:
            return None
        partition = classify_floor_program(
            OpenFloorProgram(code, names), {name: domain[name] for name in names},
            fuel=fuel, max_cells=verifier.max_cells, integer_bits=verifier.integer_bits,
        )
        fuel -= partition.steps
        return partition

    def read_invariant(name: str, code: Code) -> FloorPartition | None:
        if name in verifier.invariant_checks:
            return verifier.invariant_checks[name]
        partition = read(code, model.state)
        if partition is not None and partition.complete:
            verifier.invariant_checks[name] = partition
        return partition

    entry = verifier.entry
    if entry is None:
        entry = read(_if(model.entry.code, _if(model.exit.code, _FALSE, _TRUE), _FALSE), model.state)
        if entry is not None and entry.complete:
            verifier.entry = entry
    checks = [
        InvariantObligation("entry_exists", entry, existential=True),
        InvariantObligation(
            "initiation", read_invariant("initiation", _if(model.entry.code, _if(invariant.code, _TRUE, _FALSE), _TRUE)),
        ),
        InvariantObligation("exclusion", read_invariant("exclusion", _if(
            invariant.code if model.ranking is not None else active, _if(model.bad.code, _FALSE, _TRUE), _TRUE,
        ))),
        InvariantObligation("legal_witness", read(_if(active, _if(legal, _TRUE, _FALSE), _TRUE), model.state)),
    ]
    if model.ranking is not None:
        nonnegative = _if(Code("below", (model.ranking.code, _FALSE)), _FALSE, _TRUE)
        checks.append(InvariantObligation("rank_nonnegative", read_invariant(
            "rank_nonnegative", _if(active, nonnegative, _TRUE),
        )))
    preservation = None
    if verifier.state_memberships is None:
        domain_terms = sum(_membership_size(domain[name]) for name in model.state)
        if fuel > domain_terms:
            fuel -= domain_terms
            verifier.state_memberships = tuple(
                _membership(build(V(name), model.state), domain[name]) for name in reversed(model.state)
            )
    if verifier.state_memberships is not None:
        # Check closure of the declared state space as well as the invariant.
        # The predicates alone cannot validate an out-of-domain successor.
        acceptable = _TRUE if model.ranking is None else _if(model.bad.code, _FALSE, _TRUE)
        survives = _if(model.exit.code, acceptable, invariant.code)
        for membership in verifier.state_memberships:
            survives = _if(membership, survives, _FALSE)
        next_holds = _call(OpenFloorProgram(survives, model.state), successor)
        legal_here = _call(model.legal, arguments[:len(state_after_action)])
        current = tuple(build(V(name), span) for name in model.state)
        if model.ranking is not None:
            decrease = Code("below", (_call(model.ranking, successor), _call(model.ranking, arguments[:len(model.state)])))
            next_exit = _call(model.exit, successor)
            next_holds = _if(next_holds, _if(next_exit, _TRUE, decrease), _FALSE)
        transition = Code("of", (
            Code("given a thing", (_if(legal_here, next_holds, _TRUE),)),
            Code("plus", (_call(witness, current), _FALSE)),
        ))
        currently_active = _call(OpenFloorProgram(active, model.state), current)
        preservation = read(_if(currently_active, _if(transition, _TRUE, _FALSE), _TRUE), span)
    checks.append(InvariantObligation("preservation", preservation))
    coverage = read_invariant("coverage", _if(invariant.code, _TRUE, _FALSE))
    excludes_a_state = None
    if coverage is not None:
        if 0 in dict(coverage.counts):
            excludes_a_state = True
        elif coverage.complete:
            excludes_a_state = False
    return FloorRegimeReading(
        model, invariant, witness, tuple(domain.items()), tuple(checks), excludes_a_state, initial_fuel - fuel,
    )


@dataclass(frozen=True, slots=True)
class FloorPolicySearch:
    """The checked policy if one was found, and the obligation that last failed."""

    proof: FloorRegimeReading | None
    last_attempt: FloorRegimeReading | None
    attempts: int
    steps: int


def synthesize_floor_policy(
    model: FloorTransitionModel,
    invariant: OpenFloorProgram,
    inputs: Mapping[str, Iterable[int]],
    actions: Sequence[int],
    *,
    fuel: int = ENOUGH_STEPS,
    max_candidates: int = 32,
    max_cells: int = 1024,
    integer_bits: int = 4096,
) -> FloorPolicySearch:
    """Search policies by changing actions on state classes with counterexamples.

    A failed transition can include a disturbance. Its repair may only depend
    on the projected state. Every candidate is checked against all disturbances.
    """
    if any(type(value) is not int or value < 1 for value in (fuel, max_candidates, max_cells, integer_bits)):
        raise ValueError("policy synthesis budgets must be positive integers")
    if not actions or any(type(action) is not int for action in actions):
        raise ValueError("policy synthesis needs a nonempty integer action domain")
    actions = tuple(dict.fromkeys(actions))
    verifier = _FloorRegimeVerifier(model, inputs, max_cells=max_cells, integer_bits=integer_bits)
    pending = deque(Code("a number", value=action) for action in actions[:max_candidates])
    scheduled = len(pending)
    remaining = fuel
    attempts = 0
    last = None
    independent = {"entry_exists", "initiation", "exclusion"}

    while pending and remaining > 0:
        candidate = pending.popleft()
        last = verifier.check(invariant, OpenFloorProgram(candidate, model.state), fuel=remaining)
        remaining -= last.steps
        attempts += 1
        if last.status == "proved":
            return FloorPolicySearch(last, last, attempts, fuel - remaining)
        if any(check.status == "refuted" and check.name in independent for check in last.obligations):
            break
        if scheduled >= max_candidates:
            continue
        counterexample = next((
            cell for check in last.obligations if check.name not in independent and check.partition is not None
            for cell in check.partition.classes if cell.outcome == 0
        ), None)
        if counterexample is None:
            continue

        refinement = _state_guard(counterexample.domain, model.state, remaining)
        if refinement is None:
            continue
        guard, _, cost = refinement
        remaining -= cost
        for action in actions:
            replacement = Code("a number", value=action)
            if replacement == candidate:
                continue
            pending.append(_if(guard, replacement, candidate))
            scheduled += 1
            if scheduled >= max_candidates:
                break

    return FloorPolicySearch(None, last, attempts, fuel - remaining)


@dataclass(frozen=True, slots=True)
class FloorRegionSearch:
    """The result of checking and tightening a region under one fixed policy."""

    proof: FloorRegimeReading | None
    last_attempt: FloorRegimeReading
    excluded: tuple[Domain, ...]
    steps: int


def synthesize_floor_region(
    model: FloorTransitionModel,
    witness: OpenFloorProgram,
    inputs: Mapping[str, Iterable[int]],
    *,
    fuel: int = ENOUGH_STEPS,
    max_refinements: int = 32,
    max_cells: int = 1024,
    integer_bits: int = 4096,
) -> FloorRegionSearch:
    """Close a state region under a fixed policy by removing proved failures."""
    if any(type(value) is not int or value < 1 for value in (fuel, max_refinements, max_cells, integer_bits)):
        raise ValueError("invariant synthesis budgets must be positive integers")
    verifier = _FloorRegimeVerifier(model, inputs, max_cells=max_cells, integer_bits=integer_bits)
    candidate = _TRUE
    excluded: list[Domain] = []
    remaining = fuel
    for index in range(max_refinements + 1):
        reading = verifier.check(OpenFloorProgram(candidate, model.state), witness, fuel=remaining)
        remaining -= reading.steps
        if reading.status == "proved":
            return FloorRegionSearch(reading, reading, tuple(excluded), fuel - remaining)
        if (index == max_refinements or remaining <= 0
                or any(check.status == "refuted" and check.name in {"entry_exists", "initiation"}
                       for check in reading.obligations)):
            break
        failure = next((
            cell for check in reading.obligations if check.name in {"exclusion", "legal_witness", "preservation", "rank_nonnegative"}
            and check.partition is not None for cell in check.partition.classes if cell.outcome == 0
        ), None)
        if failure is None:
            break
        refinement = _state_guard(failure.domain, model.state, remaining)
        if refinement is None or refinement[2] >= remaining:
            break
        guard, projected, cost = refinement
        remaining -= cost
        candidate = _if(guard, _FALSE, candidate)
        excluded.append(projected)
    return FloorRegionSearch(None, reading, tuple(excluded), fuel - remaining)


@dataclass(frozen=True, slots=True)
class FloorJointRegimeSearch:
    """A checked safety policy, a refuted entry, or a bounded unresolved search."""

    proof: FloorRegimeReading | None
    last_attempt: FloorRegimeReading | None
    refinements: int
    steps: int
    entry_refuted: bool
    reason: str = ""

    @property
    def status(self) -> Literal["proved", "refuted", "unresolved"]:
        if self.proof is not None:
            return "proved"
        return "refuted" if self.entry_refuted else "unresolved"


def _policy_regions(
    reading: FloorRegimeReading, available: int,
) -> tuple[Code, Code, int] | None:
    """Project losing and unproved cases onto the information the policy sees."""
    state = reading.model.state
    lost: list[Domain] = []
    open_cells: list[Domain] = []
    for obligation in reading.obligations:
        if obligation.name not in {"legal_witness", "preservation"}:
            continue
        if obligation.partition is None:
            open_cells.append(tuple((name, choices) for name, choices in reading.domain if name in state))
            continue
        for cell in obligation.partition.classes:
            if cell.outcome == 1:
                continue
            product = tuple((name, choices) for name, choices in cell.domain if name in state)
            (lost if cell.outcome == 0 else open_cells).append(product)
    refused = _compile_state_cells(lost, state, available)
    if refused is None:
        return None
    failure, work = refused
    uncertain = _compile_state_cells(open_cells, state, available - work)
    if uncertain is None:
        return None
    unresolved, extra = uncertain
    all_blockers = _if(failure, _TRUE, unresolved) if open_cells else failure
    return failure, all_blockers, work + extra


def _compile_state_cells(cells: Iterable[Domain], state: tuple[str, ...], available: int) -> tuple[Code, int] | None:
    guards = []
    used = 0
    for cell in dict.fromkeys(cells):
        result = _state_guard(cell, state, available - used)
        if result is None:
            return None
        guard, _, cost = result
        used += cost
        guards.append(guard)
    while len(guards) > 1:
        combined = [_if(a, _TRUE, b) for a, b in zip(guards[::2], guards[1::2])]
        guards = combined + guards[len(combined) * 2:]
    return (guards[0] if guards else _FALSE), used


def synthesize_floor_regime(
    model: FloorTransitionModel,
    inputs: Mapping[str, Iterable[int]],
    actions: tuple[int, ...] | None,
    *,
    witnesses: Sequence[OpenFloorProgram] = (),
    fuel: int = ENOUGH_STEPS,
    max_refinements: int = 32,
    max_cells: int = 1024,
    integer_bits: int = 4096,
) -> FloorJointRegimeSearch:
    """Discover a region and an associated policy from proved transitions.

    In one round, an action loses on a state class if its legality fails or
    even one allowed disturbance leaves the region. Only states lost by all
    declared actions are ruled out. A witness subset can propose a narrower
    invariant that preserves all entries. It cannot refute the full action set.
    The assembled state-only policy must pass the original verifier.
    """
    if any(type(value) is not int or value < 1 for value in (fuel, max_refinements, max_cells, integer_bits)):
        raise ValueError("joint regime budgets must be positive integers")
    if actions is not None and (
        not isinstance(actions, tuple) or not actions or any(type(action) is not int for action in actions)
    ):
        raise ValueError("joint regime synthesis needs a declared tuple of integer actions")
    if actions is not None and witnesses:
        raise ValueError("choose exhaustive actions or symbolic witness proposals")
    if any(witness.scope != model.state for witness in witnesses):
        raise ValueError("each witness may only read the declared state")
    candidates = tuple(dict.fromkeys([
        *(Code("a number", value=action) for action in actions or ()),
        *(witness.code for witness in witnesses),
    ]))
    verifier = _FloorRegimeVerifier(model, inputs, max_cells=max_cells, integer_bits=integer_bits)
    candidate = _if(model.exit.code, _TRUE, _if(model.bad.code, _FALSE, _TRUE))
    if model.ranking is not None:
        nonnegative = _if(Code("below", (model.ranking.code, _FALSE)), _FALSE, _TRUE)
        candidate = _if(model.bad.code, _FALSE, _if(model.exit.code, _TRUE, nonnegative))
    available = fuel
    refinements = 0
    last: FloorRegimeReading | None = None

    def checked(policy: Code) -> FloorRegimeReading:
        nonlocal available, last
        last = verifier.check(
            OpenFloorProgram(candidate, model.state), OpenFloorProgram(policy, model.state), fuel=available,
        )
        available -= last.steps
        return last

    def result(
        proof: FloorRegimeReading | None = None, *, entry_refuted: bool = False, reason: str = "",
    ) -> FloorJointRegimeSearch:
        return FloorJointRegimeSearch(proof, last, refinements, fuel - available, entry_refuted, reason)

    if not candidates:
        return result(reason="no state-based witness was derived from the action constraints")

    while available > 0:
        loses_under_all = _TRUE
        action_regions: list[tuple[Code, Code, Code]] = []
        for policy in candidates:
            if available <= 0:
                return result(reason="the witness checks used the proof budget")
            reading = checked(policy)
            if reading.status == "proved":
                return result(reading)
            if any(check.status == "refuted" and check.name in {"entry_exists", "initiation"}
                   for check in reading.obligations):
                # A symbolic cut tests a candidate region. It says nothing
                # about other policies that could survive the discarded states.
                complete = actions is not None or refinements == 0
                return result(entry_refuted=complete, reason="" if complete else "the candidate region lost an entry")
            regions = _policy_regions(reading, available)
            if regions is None:
                return result(reason="the witness projections exceeded the proof budget")
            failure, blockers, cost = regions
            available -= cost
            loses_under_all = _if(failure, loses_under_all, _FALSE)
            action_regions.append((policy, failure, blockers))

        if available <= 0:
            return result(reason="the witness checks used the proof budget")
        lost = _if(candidate, _if(model.exit.code, _FALSE, loses_under_all), _FALSE)
        if actions is None:
            lost = _if(model.entry.code, _FALSE, lost)
        losses = classify_floor_program(
            OpenFloorProgram(lost, model.state), {name: verifier.domain[name] for name in model.state},
            fuel=available, max_cells=max_cells, integer_bits=integer_bits,
        )
        available -= losses.steps
        if dict(losses.counts).get(1, 0):
            if refinements >= max_refinements:
                return result(reason="the candidate regions reached the refinement limit")
            cut = _compile_state_cells(
                (cell.domain for cell in losses.classes if cell.outcome == 1), model.state, available,
            )
            if cut is None:
                return result(reason="the candidate regions exceeded the proof budget")
            excluded, cost = cut
            available -= cost
            candidate = _if(excluded, _FALSE, candidate)
            refinements += 1
            continue
        if available <= 0:
            return result(reason="the witness checks used the proof budget")

        fallback = action_regions[-1][0]
        for choice, failure, _ in reversed(action_regions[:-1]):
            fallback = _if(failure, fallback, choice)
        policy = fallback
        if any(failure != blockers for _, failure, blockers in action_regions):
            for choice, _, blockers in reversed(action_regions):
                policy = _if(blockers, policy, choice)
        reading = checked(policy)
        if reading.status == "proved":
            return result(reading)
        return result(reason="the verified local regions did not establish a complete policy")
    return result(reason="the witness checks used the proof budget")
