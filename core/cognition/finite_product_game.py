"""Lift a checked finite game through exact modular coordinate maps."""
from __future__ import annotations

import math
from collections import defaultdict, deque
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache
from itertools import product
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from core.cognition.exact_position_address import FloorPositionAddress
from core.cognition.finite_state_abstraction import (
    FINITE_STATE_LIMIT,
    FiniteActionProgram,
    FiniteObservationWorld,
    abstract_finite_outcomes,
    recheck_finite_outcomes,
    repair_finite_outcomes,
)
from core.runtime.chat_delivery_journal import canonical_request_hash

_Radix = Annotated[int, Field(ge=1, lt=1 << 256)]
_Shift = Annotated[int, Field(gt=-(1 << 256), lt=1 << 256)]
_GuardModulus = Annotated[int, Field(ge=2, le=1024)]
_Residue = Annotated[int, Field(ge=0, lt=1024)]
_Guard = Annotated[list[_Residue], Field(min_length=1, max_length=1024)]
_LinearRow = Annotated[dict[str, _Shift], Field(max_length=16)]


class LinearObservation(BaseModel):
    """Observe the residue of an exact linear combination of coordinates."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    terms: _LinearRow
    modulus: _GuardModulus


class LinearGuard(LinearObservation):
    """Admit an action when a modular linear observation has an allowed residue."""

    residues: _Guard


class RelationGuard(BaseModel):
    """Admit or exclude tuples of relative observations together."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    observations: list[LinearObservation] = Field(min_length=2, max_length=8)
    rows: list[Annotated[list[_Residue], Field(min_length=2, max_length=8)]] = Field(min_length=1, max_length=1024)
    exclude: bool = False


class FiniteProductGame(BaseModel):
    """The finite game controls action availability, observation and outcome.

    Coordinates wind about independent bounded axes. Every declared edge acts
    on them by an exact modular affine map. The coordinates
    can enable or disable an edge through a declared congruence guard. The
    solver then refines the base by the residues that decide those guards.
    Legal choices and their results agree throughout each projected state.
    """

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    world: FiniteObservationWorld
    radices: dict[str, _Radix] = Field(min_length=1, max_length=16)
    shifts: dict[str, dict[str, dict[str, _Shift]]] = Field(default_factory=dict, max_length=1024)
    permutations: dict[str, dict[str, dict[str, str]]] = Field(default_factory=dict, max_length=1024)
    signs: dict[str, dict[str, dict[str, Literal[-1, 1]]]] = Field(default_factory=dict, max_length=1024)
    linear_terms: dict[str, dict[str, dict[str, _LinearRow]]] = Field(default_factory=dict, max_length=1024)
    guard_moduli: dict[str, _GuardModulus] = Field(default_factory=dict, max_length=16)
    guards: dict[str, dict[str, dict[str, _Guard]]] = Field(default_factory=dict, max_length=1024)
    linear_guards: dict[str, dict[str, Annotated[list[LinearGuard], Field(max_length=16)]]] = Field(
        default_factory=dict, max_length=1024,
    )
    relation_guards: dict[str, dict[str, Annotated[list[RelationGuard], Field(max_length=16)]]] = Field(
        default_factory=dict, max_length=1024,
    )
    observables: dict[str, LinearObservation] = Field(default_factory=dict, max_length=16)
    invariant_moduli: list[Annotated[int, Field(ge=2, le=257)]] = Field(default_factory=list, max_length=4)
    base_certificate: dict[str, Any] | None = None
    defend: Literal["hers", "against"] | None = None
    program: FiniteActionProgram | None = None
    address: FloorPositionAddress | None = None
    ordinal: int | None = Field(default=None, ge=0, lt=1 << 4112)


class FiniteProductComparison(BaseModel):
    """Compare two rule sets on the same addressed population."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    before: FiniteProductGame
    after: FiniteProductGame
    consequence: Literal["value", "value and distance"] = "value"


class FiniteProductBarrier(BaseModel):
    """Check whether conserved affine forms exclude an entire target coordinate family."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    product: FiniteProductGame
    origin: _LinearRow
    target_fixed: _LinearRow
    target_state: str | None = Field(default=None, min_length=1, max_length=128)


def _parse_number(text: str) -> int:
    return int(text, 16 if text.startswith("0x") else 10)


# A row gives its nonzero input coefficients and its translation.
type _Coefficients = tuple[tuple[int, int], ...]
type _CoordinateMap = tuple[tuple[_Coefficients, int], ...]
type _Effects = dict[str, tuple[str, _CoordinateMap]]
type _ActionEffects = dict[str, _Effects]
type _ProjectedState = tuple[str, tuple[int, ...]]


@dataclass(frozen=True, slots=True)
class _LinearProductProjection:
    start: str
    effects: _ActionEffects
    witnesses: dict[str, _ProjectedState]
    sizes: dict[str, int]
    local: str
    observations: dict[str, Any]


def _coordinate_map(spec: FiniteProductGame, axes: tuple[str, ...], state: str, action: str) -> _CoordinateMap:
    permutation = spec.permutations.get(state, {}).get(action, {})
    signs = spec.signs.get(state, {}).get(action, {})
    shifts = spec.shifts.get(state, {}).get(action, {})
    linear = spec.linear_terms.get(state, {}).get(action, {})
    if linear:
        if permutation or signs:
            raise ValueError("an affine action must declare each coordinate map only once")
        if any(terms.keys() - spec.radices.keys() for terms in linear.values()):
            raise ValueError("the affine map reads an undeclared axis")
        for target, terms in linear.items():
            if any(coefficient * spec.radices[source] % spec.radices[target]
                   for source, coefficient in terms.items()):
                raise ValueError("an affine coefficient does not preserve the source axis period")
        indices = {axis: index for index, axis in enumerate(axes)}
        return tuple((tuple(sorted((indices[source], coefficient)
                                  for source, coefficient in linear.get(axis, {axis: 1}).items() if coefficient)),
                      shifts.get(axis, 0)) for axis in axes)
    sources = tuple(permutation.get(axis, axis) for axis in axes)
    if set(sources) != set(axes) or any(spec.radices[source] != spec.radices[axis]
                                       for source, axis in zip(sources, axes, strict=True)):
        raise ValueError("an axis permutation must be bijective and preserve each axis modulus")
    return tuple((((axes.index(source), signs.get(axis, 1)),), shifts.get(axis, 0))
                 for source, axis in zip(sources, axes, strict=True))


def _composed_shift(
    effects: _ActionEffects, radices: tuple[int, ...], start: str, program: FiniteActionProgram,
) -> tuple[str, _CoordinateMap] | None:
    """Compose partial edge maps and exponentiate the coordinate action."""
    identity_map = tuple((((index, 1),), 0) for index in range(len(radices)))
    identity = {name: (name, identity_map) for name in effects}

    @lru_cache(maxsize=1024)
    def compose(left: _CoordinateMap, right: _CoordinateMap) -> _CoordinateMap:
        rows = []
        for (terms, shift), base in zip(right, radices, strict=True):
            coefficients: dict[int, int] = defaultdict(int)
            for axis, scale in terms:
                inputs, delta = left[axis]
                shift += scale * delta
                for source, coefficient in inputs:
                    coefficients[source] += scale * coefficient
            # Keep unit signs as written for signed permutations.
            row = tuple((source, reduced) for source, coefficient in sorted(coefficients.items())
                        if (reduced := coefficient if abs(coefficient) == 1 else coefficient % base))
            rows.append((row, shift % base))
        return tuple(rows)

    def then(first: _Effects, second: _Effects) -> _Effects:
        return {
            source: (target, compose(left, right))
            for source, (middle, left) in first.items() if middle in second
            for target, right in (second[middle],)
        }

    power = identity
    for action in program.steps:
        edges = {name: row[action] for name, row in effects.items() if action in row}
        power = then(power, edges)

    accumulated = {start: identity[start]}
    repeats = program.repeat
    while repeats and accumulated:
        if repeats & 1:
            accumulated = then(accumulated, power)
        repeats >>= 1
        if repeats:
            power = then(power, power)
    return accumulated.get(start)


def _apply_map(transform: _CoordinateMap, values: tuple[int, ...], moduli: tuple[int, ...] | list[int]) -> tuple[int, ...]:
    return tuple((sum(values[axis] * coefficient for axis, coefficient in terms) + shift) % modulus
                 for (terms, shift), modulus in zip(transform, moduli, strict=True))


def _guarded_projection(
    spec: FiniteProductGame, axes: tuple[str, ...], effects: _ActionEffects,
) -> tuple[FiniteObservationWorld, _ActionEffects, dict[_ProjectedState, str], dict[str, str], dict[str, list[int]]]:
    """Construct the finite game that retains exactly the information used by the guards."""
    if spec.guard_moduli.keys() - spec.radices.keys():
        raise ValueError("guard moduli must name declared axes")
    if any(spec.radices[axis] % modulus for axis, modulus in spec.guard_moduli.items()):
        raise ValueError("every guard modulus must divide its axis size")
    axis_indices = {axis: index for index, axis in enumerate(axes)}
    moduli = {name: [1] * len(axes) for name in effects}
    pending = deque()
    for state, rows in spec.guards.items():
        if state not in effects or rows.keys() - effects[state].keys():
            raise ValueError("guards must belong to observed transitions")
        for guards in rows.values():
            if (guards.keys() - spec.guard_moduli.keys()
                    or any(len(set(values)) != len(values) or max(values) >= spec.guard_moduli[axis]
                           for axis, values in guards.items())):
                raise ValueError("each guard needs distinct allowed residues on a declared modulus")
            for axis in guards:
                index = axis_indices[axis]
                if moduli[state][index] == 1:
                    moduli[state][index] = spec.guard_moduli[axis]
                    pending.append((state, index))
    # A later guard on an output coordinate requires its modulus at the
    # source coordinate too, even when the source axis has no direct guard.
    predecessors: dict[tuple[str, int], set[tuple[str, int, int]]] = defaultdict(set)
    for state, row in effects.items():
        for target, transform in row.values():
            for output, (terms, _) in enumerate(transform):
                for source, coefficient in terms:
                    predecessors[target, output].add((state, source, coefficient))
    while pending:
        target, output = pending.popleft()
        modulus = moduli[target][output]
        for state, source, coefficient in predecessors[target, output]:
            old = moduli[state][source]
            new = math.lcm(old, modulus // math.gcd(modulus, coefficient))
            if old != new:
                moduli[state][source] = new
                pending.append((state, source))
    if sum(math.prod(row) for row in moduli.values()) > FINITE_STATE_LIMIT:
        raise ValueError("the guard projection exceeds the finite state budget")

    projected = {
        key: str(index) for index, key in enumerate(
            (state, residues) for state in sorted(effects) for residues in product(*(range(m) for m in moduli[state]))
        )
    }
    state_rows = {}
    projected_effects: _ActionEffects = {}
    base_names = {}
    for (name, residues), index in projected.items():
        guard_by_action = spec.guards.get(name, {})
        transitions = {}
        for action, (target, transform) in effects[name].items():
            if any(residues[axis_indices[axis]] % spec.guard_moduli[axis] not in allowed
                   for axis, allowed in guard_by_action.get(action, {}).items()):
                continue
            following = _apply_map(transform, residues, moduli[target])
            transitions[action] = projected[target, following], transform
        projected_effects[index] = transitions
        state_rows[index] = spec.world.states[name].model_copy(update={
            "transitions": {action: target for action, (target, _) in transitions.items()},
        })
        base_names[index] = name
    start = projected[spec.world.start, (0,) * len(axes)]
    return FiniteObservationWorld(states=state_rows, start=start), projected_effects, projected, base_names, moduli


def _linear_projection(
    spec: FiniteProductGame, axes: tuple[str, ...], effects: _ActionEffects, state: str, coordinates: tuple[int, ...],
) -> _LinearProductProjection:
    """Close the subgroup of observable linear forms under transition pullback.

    The dual subgroup determines equality of observations. Its size is the
    index of the common kernel, so every class represents the same number
    of coordinates at a given base state.
    """
    if spec.guard_moduli.keys() - spec.radices.keys():
        raise ValueError("guard moduli must name declared axes")
    if any(spec.radices[axis] % modulus for axis, modulus in spec.guard_moduli.items()):
        raise ValueError("every guard modulus must divide its axis size")

    radices = tuple(spec.radices[axis] for axis in axes)
    common = math.lcm(
        *spec.guard_moduli.values(),
        *(guard.modulus for actions in spec.linear_guards.values() for guards in actions.values() for guard in guards),
        *(obs.modulus for actions in spec.relation_guards.values() for guards in actions.values()
          for guard in guards for obs in guard.observations),
        *(observation.modulus for observation in spec.observables.values()),
    )
    zero = (0,) * len(axes)
    groups = {name: {zero} for name in effects}
    generators: dict[str, list[tuple[int, ...]]] = {name: [] for name in effects}
    pending: deque[tuple[str, tuple[int, ...]]] = deque()
    size = len(effects)

    def add_form(name: str, form: tuple[int, ...]) -> None:
        nonlocal size
        prior = groups[name]
        if form in prior:
            return
        added = set()
        offset = form
        while offset not in prior:
            if size + len(added) + len(prior) > FINITE_STATE_LIMIT:
                raise ValueError("the linear guard projection exceeds the finite state budget")
            added.update(tuple((x + y) % common for x, y in zip(row, offset, strict=True)) for row in prior)
            offset = tuple((x + y) % common for x, y in zip(offset, form, strict=True))
        prior.update(added)
        size += len(added)
        generators[name].append(form)
        pending.append((name, form))

    def register(name: str, observation: LinearObservation) -> tuple[tuple[int, ...], int]:
        if observation.terms.keys() - spec.radices.keys():
            raise ValueError("linear observations need declared axes")
        scale = common // observation.modulus
        form = tuple(observation.terms.get(axis, 0) * scale % common for axis in axes)
        if any(coefficient * radix % common for coefficient, radix in zip(form, radices, strict=True)):
            raise ValueError("a linear observation must preserve each source axis period")
        add_form(name, form)
        return form, scale

    observed_forms: dict[str, tuple[tuple[int, ...], int]] = {}
    for label, observation in sorted(spec.observables.items()):
        if not label or len(label) > 128:
            raise ValueError("each collective observation needs a bounded identity")
        for name in sorted(effects):
            observed_forms[label] = register(name, observation)

    conditions = defaultdict(list)
    for name in sorted(spec.guards.keys() | spec.linear_guards.keys() | spec.relation_guards.keys()):
        unary = spec.guards.get(name, {})
        linear = spec.linear_guards.get(name, {})
        relations = spec.relation_guards.get(name, {})
        actions = unary.keys() | linear.keys() | relations.keys()
        if name not in effects or actions - effects[name].keys():
            raise ValueError("guards must belong to observed transitions")
        for action in sorted(actions):
            if unary.get(action, {}).keys() - spec.guard_moduli.keys():
                raise ValueError("guards need a declared modulus")
            guards = [
                LinearGuard(terms={axis: 1}, modulus=spec.guard_moduli[axis], residues=residues)
                for axis, residues in sorted(unary.get(action, {}).items())
            ] + linear.get(action, [])
            for guard in guards:
                if len(set(guard.residues)) != len(guard.residues) or max(guard.residues) >= guard.modulus:
                    raise ValueError("linear guards need distinct residues within their modulus")
                form, scale = register(name, guard)
                conditions[name, action].append(((form,), frozenset((value * scale,) for value in guard.residues), False))
            for guard in relations.get(action, ()):
                registered = [register(name, obs) for obs in guard.observations]
                allowed = set()
                for row in guard.rows:
                    if (len(row) != len(registered)
                            or any(value >= obs.modulus for value, obs in zip(row, guard.observations, strict=True))):
                        raise ValueError("relation rows need one in-range residue per observation")
                    allowed.add(tuple(value * scale for value, (_, scale) in zip(row, registered, strict=True)))
                if len(allowed) != len(guard.rows):
                    raise ValueError("a relation must not repeat a row")
                conditions[name, action].append((tuple(form for form, _ in registered), allowed, guard.exclude))

    incoming = defaultdict(list)
    for name, actions in sorted(effects.items()):
        for _, (target, transform) in sorted(actions.items()):
            incoming[target].append((name, transform))
    while pending:
        target, form = pending.popleft()
        for source, transform in incoming[target]:
            pulled = [0] * len(axes)
            for coefficient, (terms, _) in zip(form, transform, strict=True):
                for axis, factor in terms:
                    pulled[axis] += coefficient * factor
            add_form(source, tuple(value % common for value in pulled))

    def observes(form: tuple[int, ...], point: tuple[int, ...]) -> int:
        return sum(x * y for x, y in zip(form, point, strict=True)) % common

    def key(name: str, point: tuple[int, ...]) -> tuple[int, ...]:
        return tuple(observes(form, point) for form in generators[name])

    projected: dict[_ProjectedState, str] = {}
    witnesses = {}
    for name in sorted(effects):
        at_zero = key(name, zero)
        representatives = {at_zero: zero}
        # Each axis generates one cyclic subgroup of the observation image.
        # Add its distinct cosets and keep one concrete point in each class.
        for axis, radix in enumerate(radices):
            step = tuple(form[axis] for form in generators[name])
            prior = tuple(representatives.items())
            shift = step
            offset = 1
            while shift not in representatives:
                for residue, point in prior:
                    image = tuple((x + y) % common for x, y in zip(residue, shift, strict=True))
                    representatives[image] = (*point[:axis], offset % radix, *point[axis + 1:])
                offset += 1
                shift = tuple((x + y) % common for x, y in zip(shift, step, strict=True))
        if len(representatives) != len(groups[name]):
            raise ValueError("the linear guard quotient does not match its checked index")
        for residue, point in representatives.items():
            index = str(len(projected))
            projected[name, residue] = index
            witnesses[index] = name, point

    projected_effects = {}
    for index, (name, point) in witnesses.items():
        transitions = {}
        for action, (target, transform) in effects[name].items():
            if all((tuple(observes(form, point) for form in forms) in allowed) != exclude
                   for forms, allowed, exclude in conditions.get((name, action), ())):
                following = key(target, _apply_map(transform, point, radices))
                transitions[action] = projected[target, following], transform
        projected_effects[index] = transitions
    base_names = {index: name for index, (name, _) in witnesses.items()}
    local = projected[state, key(state, coordinates)]
    start = projected[spec.world.start, key(spec.world.start, zero)]
    sizes = {name: len(group) for name, group in groups.items()}
    width = math.prod(radices)
    checked = {}
    if observed_forms:
        weights = {index: width // sizes[base_name] for index, base_name in base_names.items()}
        edges = [(index, action, target) for index, actions in projected_effects.items()
                 for action, (target, _) in sorted(actions.items())]
        opportunities = sum(weights[index] for index, _, _ in edges)
        for label, (form, scale) in observed_forms.items():
            values = {index: observes(form, point) // scale for index, (_, point) in witnesses.items()}
            populations: dict[int, int] = defaultdict(int)
            for index, value in values.items():
                populations[value] += weights[index]
            changed = 0
            witness = None
            for index, action, target in edges:
                if values[index] != values[target]:
                    changed += weights[index]
                    if witness is None:
                        witness = index, action, target
            observation = {
                "modulus": spec.observables[label].modulus, "residue": values[local], "conserved": witness is None,
                "populations": {str(value): str(count) for value, count in sorted(populations.items())},
                "checked_projected_edges": len(edges), "changing_state_action_pairs": str(changed),
                "legal_state_action_pairs": str(opportunities),
            }
            if witness is not None:
                index, action, target = witness
                observation["counterexample"] = {
                    "before_state": base_names[index], "after_state": base_names[target], "action": action,
                    "coordinates": dict(zip(axes, map(str, witnesses[index][1]), strict=True)),
                    "before_residue": values[index], "after_residue": values[target],
                }
            checked[label] = observation
    return _LinearProductProjection(start, projected_effects, witnesses, sizes, local, checked)


def _checked_effects(spec: FiniteProductGame, axes: tuple[str, ...]) -> _ActionEffects:
    states = spec.world.checked()
    if any(not axis or len(axis) > 128 for axis in axes):
        raise ValueError("each product coordinate needs a bounded identity")
    for field in (spec.shifts, spec.permutations, spec.signs, spec.linear_terms):
        for state, actions in field.items():
            for action, values in actions.items():
                if state not in states or action not in states[state].transitions or values.keys() - spec.radices.keys():
                    raise ValueError("coordinate maps must belong to observed transitions and declared axes")
    return {name: {action: (target, _coordinate_map(spec, axes, name, action))
                   for action, target in row.transitions.items()} for name, row in states.items()}


def _nullspace(width: int, modulus: int, rows: Iterable[tuple[int, ...]]) -> list[tuple[int, ...]]:
    pivots: dict[int, tuple[int, ...]] = {}
    for coefficients in rows:
        row = tuple(value % modulus for value in coefficients)
        for column, other in sorted(pivots.items()):
            if weight := row[column]:
                row = tuple((value - weight * fixed) % modulus for value, fixed in zip(row, other, strict=True))
        if any(row):
            column = next(index for index, value in enumerate(row) if value)
            inverse = pow(row[column], -1, modulus)
            pivots[column] = tuple(value * inverse % modulus for value in row)
            if len(pivots) == width:
                return []
    basis = []
    for free in range(width):
        if free in pivots:
            continue
        vector = [int(index == free) for index in range(width)]
        for where, row in sorted(pivots.items(), reverse=True):
            vector[where] = -sum(value * weight for value, weight in zip(row, vector, strict=True)) % modulus
        basis.append(tuple(vector))
    return basis


def _control_offsets(start: str, dimensions: int, effects: _ActionEffects) -> dict[str, tuple[int, ...]]:
    """Choose one path per reachable state and accumulate its negative shifts."""
    offsets = {start: (0,) * dimensions}
    queue = deque([start])
    while queue:
        source = queue.popleft()
        for target, transform in effects[source].values():
            if target not in offsets:
                offsets[target] = tuple(value - shift for value, (_, shift) in zip(offsets[source], transform, strict=True))
                queue.append(target)
    return offsets


def _discovered_invariants(
    spec: FiniteProductGame, axes: tuple[str, ...], coordinates: tuple[int, ...], effects: _ActionEffects,
    *, offsets: dict[str, tuple[int, ...]] | None = None,
) -> dict[str, Any]:
    width = len(axes)
    radices = tuple(spec.radices[axis] for axis in axes)
    zero = (0,) * width
    edges = [
        (transform, tuple(shift + target_offset - source_offset for (_, shift), source_offset, target_offset in
                          zip(transform, offsets[source] if offsets else zero, offsets[target] if offsets else zero, strict=True)))
        for source, actions in effects.items() if offsets is None or source in offsets
        for target, transform in actions.values()
    ]
    transforms = sorted({transform for transform, _ in edges})
    translations = sorted({translation for _, translation in edges})

    def dot(coefficients: tuple[int, ...], values: tuple[int, ...]) -> int:
        return sum(multiple * value for multiple, value in zip(coefficients, values, strict=True))

    def obligations(modulus: int) -> Iterable[tuple[int, ...]]:
        for axis, radix in enumerate(radices):
            if radix % modulus:
                yield tuple(int(other == axis) for other in range(width))
        yield from translations
        for transform in transforms:
            columns = [[-int(axis == target) for target in range(width)] for axis in range(width)]
            for target, (terms, _) in enumerate(transform):
                for axis, factor in terms:
                    columns[axis][target] += factor
            yield from map(tuple, columns)

    found = {}
    for modulus in sorted(set(spec.invariant_moduli)):
        if any(modulus % factor == 0 for factor in range(2, math.isqrt(modulus) + 1)):
            raise ValueError("linear invariant discovery needs a prime modulus")
        basis = _nullspace(width, modulus, obligations(modulus))
        for vector in basis:
            if any(weight * radix % modulus for weight, radix in zip(vector, radices, strict=True)):
                raise ValueError("a discovered invariant does not preserve an axis period")
            for transform in transforms:
                pulled = [0] * width
                for scalar, (terms, _) in zip(vector, transform, strict=True):
                    for axis, scale in terms:
                        pulled[axis] += scalar * scale
                if any((after - before) % modulus for after, before in zip(pulled, vector, strict=True)):
                    raise ValueError("a discovered invariant failed replay against an action")
            if any(dot(vector, translation) % modulus for translation in translations):
                raise ValueError("a discovered invariant failed replay against an action translation")
        found[str(modulus)] = {
            "basis": [{"terms": {axis: value for axis, value in zip(axes, vector, strict=True) if value},
                       "residue": dot(vector, coordinates) % modulus} for vector in basis],
            "represented_residue_classes": str(modulus ** len(basis)),
            "positions_per_residue_class": str(math.prod(radices) // modulus ** len(basis)),
            "checked_actions": len(edges), "distinct_transforms": len(transforms),
        }
    return found


def prove_finite_product_barrier(spec: FiniteProductBarrier) -> dict[str, Any]:
    game = spec.product
    axes = tuple(sorted(game.radices))
    if not game.invariant_moduli:
        raise ValueError("an affine barrier needs at least one prime modulus to check")
    if (spec.origin.keys() != game.radices.keys() or not spec.target_fixed or spec.target_fixed.keys() - game.radices.keys()
            or any(not 0 <= value < game.radices[axis]
                   for row in (spec.origin, spec.target_fixed) for axis, value in row.items())):
        raise ValueError("the origin and fixed target coordinates must belong to the declared coordinate ranges")
    effects = _checked_effects(game, axes)
    coordinates = tuple(spec.origin[axis] for axis in axes)
    width = math.prod(game.radices.values())
    free = tuple(axis for axis in axes if axis not in spec.target_fixed)
    body: dict[str, Any] = {
        "schema": "aura.finite_product_barrier.v1", "status": "proved",
        "request_sha256": canonical_request_hash(spec.model_dump(
            mode="json", exclude={"target_state"} if spec.target_state is None else None,
        )),
        "target_count_per_base_state": str(math.prod(game.radices[axis] for axis in free)),
        "positions_per_base_state": str(width),
    }
    offsets = None
    target_state = spec.target_state
    if target_state is not None:
        if target_state not in effects:
            raise ValueError("the target state must belong to the declared world")
        offsets = _control_offsets(game.world.start, len(axes), effects)
        body["target_state"] = target_state
        if target_state not in offsets:
            body.update(checked_reachable_states=sorted(offsets), method="control reachability")
            return {**body, "receipt_sha256": canonical_request_hash(body)}
    invariants = _discovered_invariants(game, axes, coordinates, effects, offsets=offsets)
    # A linear combination of the basis may cancel all free target axes
    # even when none of the individual basis vectors does.
    for mod, form in invariants.items():
        modulus = int(mod)
        basis = form["basis"]
        combinations = _nullspace(len(basis), modulus, (tuple(row["terms"].get(axis, 0) for row in basis) for axis in free))
        for coefficients in combinations:
            potentials = {}
            terms = {axis: sum(factor * row["terms"].get(axis, 0) for factor, row in zip(coefficients, basis, strict=True)) % modulus
                     for axis in spec.target_fixed}
            origin = sum(weight * spec.origin[axis] for axis, weight in terms.items()) % modulus
            target = sum(weight * spec.target_fixed[axis] for axis, weight in terms.items()) % modulus
            if offsets is not None and target_state is not None:
                potentials = {state: sum(terms.get(axis, 0) * value for axis, value in zip(axes, offset, strict=True)) % modulus
                              for state, offset in offsets.items()}
                target = (target + potentials[target_state]) % modulus
            if origin == target:
                continue
            if potentials:
                body["state_potentials"] = potentials
            body.update(modulus=modulus, terms={axis: weight for axis, weight in terms.items() if weight},
                        origin_residue=origin, target_residue=target, checked_transforms=form["distinct_transforms"])
            return {**body, "receipt_sha256": canonical_request_hash(body)}
    return {"schema": "aura.finite_product_barrier.v1", "status": "unresolved",
            "reason": "the checked conserved forms do not separate the origin from the target family"}


def solve_finite_product(spec: FiniteProductGame) -> dict[str, Any]:
    states = spec.world.states
    axes = tuple(sorted(spec.radices))
    effects = _checked_effects(spec, axes)
    names = tuple(sorted(states))
    index_by_name = dict(zip(names, range(len(names)), strict=True))
    if spec.address is not None and spec.ordinal is not None:
        raise ValueError("supply one address or ordinal")

    definition = spec.model_dump(mode="json", exclude={"ordinal", "address", "program", "base_certificate", "defend", "invariant_moduli"})
    for key in ("permutations", "signs", "guard_moduli", "guards", "linear_terms", "linear_guards", "relation_guards", "observables"):
        if not definition[key]:
            definition.pop(key)
    scope = canonical_request_hash(definition)
    width = math.prod(spec.radices.values())
    population = len(names) * width
    if spec.address is not None:
        address = spec.address
        if address.scope_sha256 != scope or _parse_number(address.denominator) != population:
            raise ValueError("the address belongs to a different product game")
        ordinal = _parse_number(address.numerator)
    else:
        ordinal = spec.ordinal if spec.ordinal is not None else index_by_name[spec.world.start] * width
    if not 0 <= ordinal < population:
        raise ValueError("the address is outside the product game")

    def address_for(index: int) -> dict[str, str]:
        return FloorPositionAddress(
            numerator=str(index), denominator=str(population), scope_sha256=scope,
        ).model_dump(mode="json")

    state_index, remainder = divmod(ordinal, width)
    state = names[state_index]
    decoded = {}
    for axis in reversed(axes):
        remainder, decoded[axis] = divmod(remainder, spec.radices[axis])
    world = spec.world
    local = state
    base_names = {name: name for name in states}
    projection_widths = dict.fromkeys(states, width)
    coordinates = tuple(decoded[axis] for axis in axes)
    invariants = _discovered_invariants(spec, axes, coordinates, effects) if spec.invariant_moduli else {}
    moduli = ()
    collective = {}
    linear = bool(spec.linear_guards or spec.relation_guards or spec.observables)
    if linear:
        projection = _linear_projection(spec, axes, effects, state, coordinates)
        effects, sizes = projection.effects, projection.sizes
        local, collective = projection.local, projection.observations
        base_names = {index: name for index, (name, _) in projection.witnesses.items()}
        world = FiniteObservationWorld(start=projection.start, states={
            index: states[name].model_copy(update={"transitions": {action: target for action, (target, _) in effects[index].items()}})
            for index, name in base_names.items()
        })
        projection_widths = {name: width // size for name, size in sizes.items()}
    elif spec.guards or spec.guard_moduli:
        world, effects, projected, base_names, moduli_by_state = _guarded_projection(spec, axes, effects)
        projection_widths = {name: width // math.prod(row) for name, row in moduli_by_state.items()}
        moduli = tuple(moduli_by_state[state])
        local = projected[state, tuple(decoded[axis] % modulus for axis, modulus in zip(axes, moduli, strict=True))]
    certificate = spec.base_certificate
    if certificate is None:
        certificate = abstract_finite_outcomes(world)
    elif not recheck_finite_outcomes(world, certificate):
        raise ValueError("the retained outcome certificate does not prove this base game")
    score, turns = certificate["outcomes"][certificate["class_by_state"][local]]
    radices = tuple(spec.radices[axis] for axis in axes)

    def after_shift(target: str, transform: _CoordinateMap) -> dict[str, str]:
        ordinal_within = 0
        for coordinate, radix in zip(_apply_map(transform, coordinates, radices), radices, strict=True):
            ordinal_within = ordinal_within * radix + coordinate
        return address_for(index_by_name[base_names[target]] * width + ordinal_within)

    choices = [{
        "action": action, "state": base_names[target], "address": after_shift(target, transform),
    } for action, (target, transform) in sorted(effects[local].items())]
    outcome_counts = {-1: 0, 0: 0, 1: 0}
    for projected_name, base_name in base_names.items():
        outcome, _ = certificate["outcomes"][certificate["class_by_state"][projected_name]]
        outcome_counts[outcome] += projection_widths[base_name]
    result = {
        "schema": "aura.finite_product_game.v1", "status": "proved", "scope_sha256": scope,
        "represented_positions": str(population), "positions_per_base_state": str(width),
        "examined_base_states": len(world.states), "base_certificate": certificate,
        "base_certificate_rechecked": spec.base_certificate is not None,
        "address": address_for(ordinal), "state": state,
        "coordinates": {axis: str(decoded[axis]) for axis in axes}, "outcome": score, "distance": turns,
        "outcome_counts": {str(outcome): str(count) for outcome, count in outcome_counts.items()},
        "optimal_actions": certificate["optimal_actions_by_state"][local], "transitions": choices,
    }
    if moduli:
        result["projection_moduli"] = dict(zip(axes, moduli, strict=True))
    if linear:
        result["projection_classes_per_base_state"] = sizes
    if collective:
        result["collective_observations"] = collective
    if invariants:
        result["discovered_invariants"] = invariants
    if spec.defend is not None:
        from core.cognition.finite_nonloss import FiniteNonLoss, prove_finite_nonloss

        defended = FiniteNonLoss(world=world.model_copy(update={"start": local}), side=spec.defend)
        proof = prove_finite_nonloss(defended)
        result["defense"] = {"certificate": proof}
        if proof["status"] == "proved":
            represented = sum(projection_widths[base_names[name]] for name in proof["invariant"])
            result["defense"].update(represented_positions=str(represented), local_action=proof["policy"].get(local))
    if spec.program is not None:
        announced = {action for row in states.values() for action in row.transitions}
        if set(spec.program.steps) - announced:
            raise ValueError("the product program uses an undeclared action")
        effect = _composed_shift(effects, radices, local, spec.program)
        reading = {"steps": spec.program.steps, "repeat": str(spec.program.repeat), "available": effect is not None}
        if effect is not None:
            target, transform = effect
            reading.update(state=base_names[target], address=after_shift(target, transform),
                           translation={name: str(delta) for name, (_, delta) in zip(axes, transform, strict=True)})
            if (all(len(terms) == 1 and abs(terms[0][1]) == 1 for terms, _ in transform)
                    and len({terms[0][0] for terms, _ in transform}) == len(axes)):
                mapping = tuple(terms[0] for terms, _ in transform)
                reading["permutation"] = {name: axes[axis] for name, (axis, _) in zip(axes, mapping, strict=True)}
                reading["signs"] = {name: sign for name, (_, sign) in zip(axes, mapping, strict=True)}
            else:
                reading["linear_terms"] = {name: {axes[axis]: str(coefficient) for axis, coefficient in terms}
                                            for name, (terms, _) in zip(axes, transform, strict=True)}
        result["program"] = reading
    return {**result, "receipt_sha256": canonical_request_hash(result)}


def compare_finite_products(spec: FiniteProductComparison) -> dict[str, Any]:
    before, after = spec.before, spec.after
    if (before.radices != after.radices or before.world.states.keys() != after.world.states.keys()
            or before.world.start != after.world.start):
        raise ValueError("product comparison requires the same coordinates, base state identities and start")
    axes = tuple(sorted(before.radices))
    shared: _ActionEffects = {name: {} for name in before.world.states}
    linear = defaultdict(dict)
    relations = defaultdict(dict)
    action_names: dict[str, tuple[int, str]] = {}
    # Use both rules' guard forms and pullbacks in one coordinate quotient.
    # Its classes preserve both consequences on exactly the same points.
    for side, scenario in enumerate((before, after)):
        if any(item is not None for item in (scenario.address, scenario.ordinal, scenario.program,
                                             scenario.base_certificate, scenario.defend)) or scenario.observables or scenario.invariant_moduli:
            raise ValueError("a product comparison takes complete transition rules without separate local queries")
        effects = _checked_effects(scenario, axes)
        if any(axis not in scenario.radices or scenario.radices[axis] % modulus
               for axis, modulus in scenario.guard_moduli.items()):
            raise ValueError("every guard modulus must describe a declared coordinate period")
        for field in (scenario.guards, scenario.linear_guards, scenario.relation_guards):
            if any(name not in effects or rules.keys() - effects[name].keys() for name, rules in field.items()):
                raise ValueError("guards must belong to observed transitions")
        for name, actions in sorted(effects.items()):
            for action, effect in sorted(actions.items()):
                tagged = str(len(action_names))
                action_names[tagged] = side, action
                shared[name][tagged] = effect
                unary = scenario.guards.get(name, {}).get(action, {})
                if unary.keys() - scenario.guard_moduli.keys():
                    raise ValueError("guards need a declared modulus")
                linear[name][tagged] = [
                    LinearGuard(terms={axis: 1}, modulus=scenario.guard_moduli[axis], residues=residues)
                    for axis, residues in unary.items()
                ] + scenario.linear_guards.get(name, {}).get(action, [])
                relations[name][tagged] = scenario.relation_guards.get(name, {}).get(action, [])
    merged = before.model_copy(update={"guard_moduli": {}, "guards": {}, "linear_guards": linear,
                                      "relation_guards": relations})
    quotient = _linear_projection(merged, axes, shared, before.world.start, (0,) * len(axes))
    views = [{}, {}]
    for index, (base, _) in quotient.witnesses.items():
        transitions = [{}, {}]
        for tagged, (target, _) in quotient.effects[index].items():
            side, action = action_names[tagged]
            transitions[side][action] = target
        for side, scenario in enumerate((before, after)):
            views[side][index] = scenario.world.states[base].model_copy(update={"transitions": transitions[side]})
    source, target = (FiniteObservationWorld(start=quotient.start, states=view) for view in views)
    base_proof = abstract_finite_outcomes(source)
    repaired = repair_finite_outcomes(source, base_proof, target)
    compared = repaired["certificate"]
    population = math.prod(before.radices.values())
    width = 1 if spec.consequence == "value" else 2
    changes: dict[tuple[tuple[int, ...], tuple[int, ...]], int] = defaultdict(int)
    witnesses = {}
    for index, (base, point) in quotient.witnesses.items():
        earlier = tuple(base_proof["outcomes"][base_proof["class_by_state"][index]][:width])
        later = tuple(compared["outcomes"][compared["class_by_state"][index]][:width])
        changes[earlier, later] += population // quotient.sizes[base]
        if earlier != later:
            witnesses.setdefault((earlier, later), {"state": base, "coordinates": dict(zip(axes, map(str, point), strict=True))})
    body = {
        "schema": "aura.finite_product_comparison.v1", "status": "proved",
        "request_sha256": canonical_request_hash(spec.model_dump(mode="json")), "compared_consequence": spec.consequence,
        "represented_positions": str(population * len(shared)),
        "changed_positions": str(sum(count for (earlier, later), count in changes.items() if earlier != later)),
        "examined_classes": len(quotient.witnesses),
        "consequences": [{"before": list(earlier), "after": list(later), "count": str(count),
                          "counterexample": witnesses.get((earlier, later))} for (earlier, later), count in sorted(changes.items())],
        "before_certificate": base_proof, "outcome_repair": repaired,
    }
    return {**body, "receipt_sha256": canonical_request_hash(body)}
