"""Check an invariant and its witness policy against a finite transition model."""
from __future__ import annotations

from collections.abc import Iterable, Mapping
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


def _membership(value: Code, choices: IntegerChoices) -> Code:
    def number(n: int) -> Code:
        return Code("a number", value=n)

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
    if any(type(value) is not int or value < 1 for value in (fuel, max_cells, integer_bits)):
        raise ValueError("invariant proof budgets must be positive integers")
    if invariant.scope != model.state or witness.scope != model.state:
        raise ValueError("the invariant and witness must read exactly the declared state")
    span = (*model.state, *model.disturbance)
    if inputs.keys() != set(span):
        raise ValueError("the domain must describe all state fields and disturbances")
    domain = {name: integer_choices(inputs[name]) for name in span}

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
            fuel=fuel, max_cells=max_cells, integer_bits=integer_bits,
        )
        fuel -= partition.steps
        return partition

    checks = [
        InvariantObligation(
            "entry_exists", read(_if(model.entry.code, _if(model.exit.code, _FALSE, _TRUE), _FALSE), model.state),
            existential=True,
        ),
        InvariantObligation("initiation", read(_if(model.entry.code, _if(invariant.code, _TRUE, _FALSE), _TRUE), model.state)),
        InvariantObligation("exclusion", read(_if(active, _if(model.bad.code, _FALSE, _TRUE), _TRUE), model.state)),
        InvariantObligation("legal_witness", read(_if(active, _if(legal, _TRUE, _FALSE), _TRUE), model.state)),
    ]
    preservation = None
    domain_terms = sum(
        len(domain[name]) for name in model.state if isinstance(domain[name], frozenset)
    )
    if fuel > domain_terms:
        fuel -= domain_terms
        # Check closure of the declared state space as well as the invariant.
        # The predicates alone cannot validate an out-of-domain successor.
        survives = _if(model.exit.code, _TRUE, invariant.code)
        for name in reversed(model.state):
            membership = _membership(build(V(name), model.state), domain[name])
            survives = _if(membership, survives, _FALSE)
        next_holds = _call(OpenFloorProgram(survives, model.state), successor)
        legal_here = _call(model.legal, arguments[:len(state_after_action)])
        current = tuple(build(V(name), span) for name in model.state)
        transition = Code("of", (
            Code("given a thing", (_if(legal_here, next_holds, _TRUE),)),
            Code("plus", (_call(witness, current), _FALSE)),
        ))
        currently_active = _call(OpenFloorProgram(active, model.state), current)
        preservation = read(_if(currently_active, _if(transition, _TRUE, _FALSE), _TRUE), span)
    checks.append(InvariantObligation("preservation", preservation))
    coverage = read(_if(invariant.code, _TRUE, _FALSE), model.state)
    excludes_a_state = None
    if coverage is not None:
        if 0 in dict(coverage.counts):
            excludes_a_state = True
        elif coverage.complete:
            excludes_a_state = False
    return FloorRegimeReading(model, invariant, witness, tuple(domain.items()), tuple(checks), excludes_a_state)
