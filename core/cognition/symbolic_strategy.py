"""Prove guarded affine strategies over integer regions without visiting their states."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from fractions import Fraction
from itertools import islice, permutations, product
from math import prod
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from core.cognition.finite_nonloss import Side
from core.reasoning.linear_arithmetic import (
    FarkasCertificate,
    LinConstraint,
    check_farkas,
    find_farkas,
)
from core.runtime.chat_delivery_journal import canonical_request_hash

_SCHEMA = "aura.symbolic_strategy.v1"
_MAX_OBLIGATIONS = 512
_MAX_RANK_TEMPLATES = 32
type _Multipliers = dict[str, list[list[int | str]]]
type _Proof = tuple[str, tuple[LinConstraint, ...]]
_Integer = Annotated[int, Field(gt=-(1 << 256), lt=1 << 256)]
_Name = Annotated[str, Field(min_length=1, max_length=80)]
_Interval = Annotated[list[_Integer], Field(min_length=2, max_length=2)]
type _Box = dict[_Name, _Interval]


class _Input(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


class AffineExpression(_Input):
    terms: dict[_Name, _Integer] = Field(default_factory=dict, max_length=8)
    constant: _Integer = 0


class GuardedAction(_Input):
    target: _Name
    # All inequalities have the form expression <= 0.
    guards: list[AffineExpression] = Field(default_factory=list, max_length=4)
    updates: dict[_Name, AffineExpression] = Field(default_factory=dict, max_length=8)


class StrategyLocation(_Input):
    owner: Side = "hers"
    terminal: Literal[-1, 0, 1] | None = None
    invariant: list[AffineExpression] = Field(default_factory=list, max_length=6)
    actions: dict[_Name, GuardedAction] = Field(default_factory=dict, max_length=8)


class SymbolicStrategy(_Input):
    """A declared transition system, initial family, and candidate invariant."""

    bounds: _Box = Field(min_length=1, max_length=8)
    initial: _Box = Field(min_length=1, max_length=8)
    start: _Name
    locations: dict[_Name, StrategyLocation] = Field(min_length=1, max_length=16)
    side: Side = "hers"
    objective: Literal["win", "nonloss"] = "win"
    rank: dict[_Name, list[AffineExpression]] = Field(default_factory=dict, max_length=16)


def _constraint(terms: Mapping[str, int], constant: int = 0) -> LinConstraint:
    return LinConstraint(tuple((axis, Fraction(value)) for axis, value in sorted(terms.items()) if value),
                         Fraction(-constant))


def _form(expression: AffineExpression) -> LinConstraint:
    return _constraint(expression.terms, expression.constant)


def _box(bounds: _Box) -> tuple[LinConstraint, ...]:
    return tuple(constraint for axis, (low, high) in sorted(bounds.items())
                 for constraint in (_constraint({axis: -1}, low), _constraint({axis: 1}, -high)))


def _negate_integer(row: LinConstraint) -> LinConstraint:
    # The rows are integer expressions, so their strict negation is closed at the next integer.
    return LinConstraint(tuple((axis, -value) for axis, value in row.coeffs), -row.rhs - 1)


def _after(row: LinConstraint, action: GuardedAction) -> LinConstraint:
    terms: dict[str, Fraction] = {}
    rhs = row.rhs
    for axis, coefficient in row.coeffs:
        update = action.updates.get(axis)
        if update is None:
            terms[axis] = terms.get(axis, Fraction(0)) + coefficient
            continue
        rhs -= coefficient * update.constant
        for name, value in update.terms.items():
            terms[name] = terms.get(name, Fraction(0)) + coefficient * value
    return LinConstraint(tuple((axis, value) for axis, value in sorted(terms.items()) if value), rhs)


def _rank_difference(before: AffineExpression, after: AffineExpression, action: GuardedAction) -> LinConstraint:
    following = _after(_form(after), action)
    terms = dict(following.coeffs)
    for axis, coefficient in before.terms.items():
        terms[axis] = terms.get(axis, Fraction(0)) - coefficient
    return LinConstraint(tuple((axis, value) for axis, value in sorted(terms.items()) if value),
                         following.rhs + before.constant)


def _included(spec: SymbolicStrategy) -> dict[str, tuple[LinConstraint, ...]]:
    axes = spec.bounds.keys()
    if spec.initial.keys() != axes or spec.start not in spec.locations:
        raise ValueError("the initial family needs a declared location and bounds for every coordinate")
    for axis, (low, high) in spec.bounds.items():
        begin, end = spec.initial[axis]
        if not low <= begin <= end <= high:
            raise ValueError("the initial family must be a nonempty box inside the declared bounds")
    if spec.rank:
        if spec.objective != "win":
            raise ValueError("a non-loss invariant does not need a rank")
        if (spec.rank.keys() != spec.locations.keys()
                or len(spec.rank[spec.start]) not in (1, 2, 3)
                or any(len(rows) != len(spec.rank[spec.start]) for rows in spec.rank.values())):
            raise ValueError("a win needs one to three equally sized affine rank components at every location")
    base = _box(spec.bounds)
    regions = {}
    for name, row in sorted(spec.locations.items()):
        if row.terminal is not None and row.actions:
            raise ValueError("terminal locations cannot declare outgoing actions")
        for action in row.actions.values():
            if action.target not in spec.locations or action.updates.keys() - axes:
                raise ValueError("actions must target declared locations and update declared coordinates")
        expressions = [*row.invariant, *spec.rank.get(name, ())]
        for action in row.actions.values():
            expressions.extend(action.guards)
            expressions.extend(action.updates.values())
        if any(expression.terms.keys() - axes for expression in expressions):
            raise ValueError("affine expressions must use declared coordinates")
        regions[name] = base + tuple(map(_form, row.invariant))
    return regions


def _guarded_region(region: tuple[LinConstraint, ...], action: GuardedAction) -> tuple[LinConstraint, ...]:
    return region + tuple(map(_form, action.guards))


def _closure_rows(
    source: tuple[LinConstraint, ...], target: tuple[LinConstraint, ...], action: GuardedAction,
) -> Iterator[tuple[LinConstraint, ...]]:
    return (source + (_negate_integer(_after(limit, action)),) for limit in target)


def _transition(
    spec: SymbolicStrategy, regions: Mapping[str, tuple[LinConstraint, ...]],
    location: str, name: str,
) -> Iterator[_Proof]:
    action = spec.locations[location].actions[name]
    source = _guarded_region(regions[location], action)
    for index, constraints in enumerate(_closure_rows(source, regions[action.target], action)):
        yield f"closure {index}", constraints
    if spec.rank:
        yield from _rank_changes(source, spec.rank[location], spec.rank[action.target], action)


def _rank_changes(
    source: tuple[LinConstraint, ...], before: list[AffineExpression],
    after: list[AffineExpression], action: GuardedAction,
) -> Iterator[_Proof]:
    equalities: tuple[LinConstraint, ...] = ()
    for index, (then, following) in enumerate(zip(before, after, strict=True)):
        delta = _rank_difference(then, following, action)
        # No increase at the first different component, and not all components may stay equal.
        nondecrease = LinConstraint(tuple((axis, -value) for axis, value in delta.coeffs), -delta.rhs)
        yield f"rank increase {index}", source + equalities + (_negate_integer(delta),)
        equalities += (delta, nondecrease)
    yield "rank unchanged", source + equalities


def _coverage(
    region: tuple[LinConstraint, ...], actions: list[GuardedAction],
) -> Iterator[_Proof]:
    blocked = [tuple(_negate_integer(_form(row)) for row in action.guards) for action in actions]
    # An unguarded action covers the region, and the Cartesian product is then empty.
    if prod(map(len, blocked)) > _MAX_OBLIGATIONS:
        raise ValueError("guard coverage exceeds the symbolic proof budget")
    for index, case in enumerate(product(*blocked)):
        yield f"coverage {index}", region + case


def _local_obligations(
    spec: SymbolicStrategy, regions: Mapping[str, tuple[LinConstraint, ...]], name: str,
) -> Iterator[_Proof]:
    region = regions[name]
    for index, rank in enumerate(spec.rank.get(name, ())):
        negative = LinConstraint(_form(rank).coeffs, Fraction(-rank.constant - 1))
        yield f"negative rank {index}", region + (negative,)
    terminal = spec.locations[name].terminal
    if terminal is not None:
        value = terminal if spec.side == "hers" else -terminal
        if value < (1 if spec.objective == "win" else 0):
            yield "unacceptable terminal", region


def _constitution(
    spec: SymbolicStrategy, regions: Mapping[str, tuple[LinConstraint, ...]], policy: Mapping[str, list[str]],
) -> Iterator[_Proof]:
    for index, row in enumerate(spec.locations[spec.start].invariant):
        yield f"initial {index}", _box(spec.initial) + (_negate_integer(_form(row)),)
    for location, row in sorted(spec.locations.items()):
        for name, constraints in _local_obligations(spec, regions, location):
            yield f"{location!r} {name}", constraints
        if row.terminal is not None:
            continue
        moves = policy[location] if row.owner == spec.side else sorted(row.actions)
        for name in moves:
            for obligation, constraints in _transition(spec, regions, location, name):
                yield f"{location!r} {name!r} {obligation}", constraints
        for name, constraints in _coverage(regions[location], [row.actions[action] for action in moves]):
            yield f"{location!r} {name}", constraints


def _phase_ranks(
    spec: SymbolicStrategy, regions: Mapping[str, tuple[LinConstraint, ...]],
    measures: list[AffineExpression], prove: Callable[[tuple[LinConstraint, ...]], bool],
) -> dict[str, list[AffineExpression]] | None:
    """Resolve locations in rounds where equal-measure choices lead to earlier rounds."""
    ranked = {name: [AffineExpression() for _ in range(len(measures) + 1)]
              for name, row in spec.locations.items() if row.terminal is not None}
    routes: dict[str, list[tuple[GuardedAction, bool]]] = {}
    for name, row in sorted(spec.locations.items()):
        if row.terminal is not None:
            continue
        candidates = []
        for action in row.actions.values():
            source = _guarded_region(regions[name], action)
            if not all(prove(constraints) for constraints in _closure_rows(source, regions[action.target], action)):
                if row.owner != spec.side:
                    return None
                continue
            if action.target in ranked:
                candidates.append((action, False))
                continue
            *increases, (_, unchanged) = _rank_changes(source, measures, measures, action)
            if all(prove(constraints) for _, constraints in increases):
                candidates.append((action, prove(unchanged)))
            elif row.owner != spec.side:
                return None
        routes[name] = candidates
    for phase in range(1, len(routes) + 1):
        ready = []
        for name, candidates in routes.items():
            allowed = [action for action, decreases in candidates if decreases or action.target in ranked]
            if spec.locations[name].owner != spec.side and len(allowed) != len(candidates):
                continue
            if all(prove(constraints) for _, constraints in _coverage(regions[name], allowed)):
                ready.append(name)
        if not ready:
            break
        for name in ready:
            ranked[name] = [*measures, AffineExpression(constant=phase)]
            del routes[name]
    return ranked if not routes else None


def _discover_rank(
    spec: SymbolicStrategy, regions: Mapping[str, tuple[LinConstraint, ...]],
    prove: Callable[[tuple[LinConstraint, ...]], bool],
) -> dict[str, list[AffineExpression]] | None:
    if rank := _phase_ranks(spec, regions, [], prove):
        return rank
    for width in (1, 2):
        ordered = (tuple(zip(axes, signs, strict=True)) for axes in permutations(sorted(spec.bounds), width)
                   for signs in product((1, -1), repeat=width))
        limit = _MAX_RANK_TEMPLATES if width == 2 else 2 * len(spec.bounds)
        for candidate in islice(ordered, limit):
            measures = [AffineExpression(terms={axis: sign},
                                         constant=-sign * spec.bounds[axis][0 if sign == 1 else 1])
                        for axis, sign in candidate]
            if rank := _phase_ranks(spec, regions, measures, prove):
                return rank
    return None


def _policy_locations(spec: SymbolicStrategy) -> Iterator[tuple[str, StrategyLocation]]:
    return ((name, row) for name, row in sorted(spec.locations.items())
            if row.owner == spec.side and row.terminal is None)


def _scope(spec: SymbolicStrategy) -> dict[str, Any]:
    return {
        "schema": _SCHEMA,
        "request_sha256": canonical_request_hash(spec.model_dump(mode="json")),
        "objective": spec.objective,
        "side": spec.side,
        "initial_configurations": str(prod(high - low + 1 for low, high in spec.initial.values())),
    }


def prove_symbolic_strategy(spec: SymbolicStrategy) -> dict[str, Any]:
    """Synthesize safe action alternatives, then replay every symbolic obligation."""
    regions = _included(spec)
    proofs: dict[tuple[LinConstraint, ...], FarkasCertificate | None] = {}

    def find(constraints: tuple[LinConstraint, ...]) -> FarkasCertificate | None:
        if constraints not in proofs:
            if len(proofs) >= _MAX_OBLIGATIONS:
                raise ValueError("the symbolic proof budget was exhausted")
            proofs[constraints] = find_farkas(constraints)
        return proofs[constraints]

    scope = _scope(spec)
    policy: dict[str, list[str]] = {}
    multipliers: _Multipliers = {}
    submitted = spec
    try:
        if spec.objective == "win" and not spec.rank:
            rank = _discover_rank(spec, regions, lambda constraints: find(constraints) is not None)
            if rank is None:
                return {**scope, "status": "unresolved", "reason": "the tested rank templates did not prove a win"}
            spec = spec.model_copy(update={"rank": rank})
        for location, row in _policy_locations(spec):
            policy[location] = [action for action in sorted(row.actions) if all(
                find(constraints) is not None for _, constraints in _transition(spec, regions, location, action)
            )]
        for name, constraints in _constitution(spec, regions, policy):
            proof = find(constraints)
            if proof is None:
                return {**scope, "status": "unresolved", "first_unproved_obligation": name}
            if len(multipliers) >= _MAX_OBLIGATIONS:
                raise ValueError("the symbolic proof budget was exhausted")
            multipliers[name] = proof.to_dict()["multipliers"]
    except ValueError as exc:
        return {**scope, "status": "unresolved", "reason": str(exc)}
    body = {**scope, "status": "proved", "policy": policy, "multipliers": multipliers,
            "rank": spec.model_dump(mode="json")["rank"],
            "obligations": len(multipliers), "explicit_states_visited": 0}
    certificate = {**body, "receipt_sha256": canonical_request_hash(body)}
    if not recheck_symbolic_strategy(submitted, certificate):
        raise ValueError("the symbolic strategy certificate failed replay")
    return certificate


def recheck_symbolic_strategy(spec: SymbolicStrategy, receipt: Mapping[str, Any]) -> bool:
    """Check rational witnesses against reconstructed obligations, without solving them."""
    scope = _scope(spec)
    body = dict(receipt)
    rank = body.get("rank")
    if not isinstance(rank, dict) or (spec.rank and rank != spec.model_dump(mode="json")["rank"]):
        return False
    if spec.objective == "win" and not rank:
        return False
    try:
        spec = SymbolicStrategy.model_validate({**spec.model_dump(), "rank": rank})
        regions = _included(spec)
    except ValueError:
        return False
    digest = body.pop("receipt_sha256", None)
    policy = body.get("policy")
    proof = body.get("multipliers")
    locations = dict(_policy_locations(spec))
    if (not isinstance(policy, dict) or policy.keys() != locations.keys() or not isinstance(proof, dict)
            or len(proof) > _MAX_OBLIGATIONS or body.get("obligations") != len(proof)
            or body.get("status") != "proved" or body.get("explicit_states_visited") != 0
            or any(body.get(key) != value for key, value in scope.items())):
        return False
    for location, moves in policy.items():
        if (not isinstance(moves, list) or len(moves) > len(locations[location].actions)
                or any(not isinstance(move, str) or move not in locations[location].actions for move in moves)
                or moves != sorted(set(moves))):
            return False
    checked: set[str] = set()
    try:
        for name, constraints in _constitution(spec, regions, policy):
            rows = proof.get(name)
            if not isinstance(rows, list) or not rows or len(rows) > len(constraints):
                return False
            if any(not isinstance(row, list) or len(row) != 2 or type(row[0]) is not int
                   or not isinstance(row[1], str) or len(row[1]) > 4096 for row in rows):
                return False
            if not check_farkas(constraints, FarkasCertificate.from_dict({"multipliers": rows})).verified:
                return False
            checked.add(name)
        return checked == proof.keys() and digest == canonical_request_hash(body)
    except (ValueError, TypeError, ZeroDivisionError):
        return False
