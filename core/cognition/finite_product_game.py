"""Lift a checked finite game through exact modular coordinate maps."""
from __future__ import annotations

import math
from collections import defaultdict, deque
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
)
from core.runtime.chat_delivery_journal import canonical_request_hash

_Radix = Annotated[int, Field(ge=1, lt=1 << 256)]
_Shift = Annotated[int, Field(gt=-(1 << 256), lt=1 << 256)]
_GuardModulus = Annotated[int, Field(ge=2, le=1024)]
_Residue = Annotated[int, Field(ge=0, lt=1024)]
_Guard = Annotated[list[_Residue], Field(min_length=1, max_length=1024)]


class FiniteProductGame(BaseModel):
    """The finite game controls action availability, observation and outcome.

    Coordinates wind about independent bounded axes. Every declared edge acts
    on them by an exact signed axis permutation and translation. The coordinates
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
    guard_moduli: dict[str, _GuardModulus] = Field(default_factory=dict, max_length=16)
    guards: dict[str, dict[str, dict[str, _Guard]]] = Field(default_factory=dict, max_length=1024)
    base_certificate: dict[str, Any] | None = None
    program: FiniteActionProgram | None = None
    address: FloorPositionAddress | None = None
    ordinal: int | None = Field(default=None, ge=0, lt=1 << 4112)


def _parse_number(text: str) -> int:
    return int(text, 16 if text.startswith("0x") else 10)


# A row of a coordinate map gives its input axis, sign and translation.
type _CoordinateMap = tuple[tuple[int, int, int], ...]
type _Effects = dict[str, tuple[str, _CoordinateMap]]
type _ActionEffects = dict[str, _Effects]
type _ProjectedState = tuple[str, tuple[int, ...]]


def _coordinate_map(spec: FiniteProductGame, axes: tuple[str, ...], state: str, action: str) -> _CoordinateMap:
    permutation = spec.permutations.get(state, {}).get(action, {})
    signs = spec.signs.get(state, {}).get(action, {})
    shifts = spec.shifts.get(state, {}).get(action, {})
    sources = tuple(permutation.get(axis, axis) for axis in axes)
    if set(sources) != set(axes) or any(spec.radices[source] != spec.radices[axis]
                                       for source, axis in zip(sources, axes, strict=True)):
        raise ValueError("an axis permutation must be bijective and preserve each axis modulus")
    return tuple((axes.index(source), signs.get(axis, 1), shifts.get(axis, 0))
                 for source, axis in zip(sources, axes, strict=True))


def _composed_shift(
    effects: _ActionEffects, radices: tuple[int, ...], start: str, program: FiniteActionProgram,
) -> tuple[str, _CoordinateMap] | None:
    """Compose partial edge maps and exponentiate the coordinate action."""
    identity_map = tuple((index, 1, 0) for index in range(len(radices)))
    identity = {name: (name, identity_map) for name in effects}

    def then(first: _Effects, second: _Effects) -> _Effects:
        return {
            source: (target, tuple((left[axis][0], sign * left[axis][1], (sign * left[axis][2] + shift) % base)
                                   for (axis, sign, shift), base in zip(right, radices, strict=True)))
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
    predecessors: dict[tuple[str, int], set[tuple[str, int]]] = defaultdict(set)
    for state, row in effects.items():
        for target, transform in row.values():
            for output, (source, _, _) in enumerate(transform):
                predecessors[target, output].add((state, source))
    while pending:
        target, output = pending.popleft()
        for state, source in predecessors[target, output]:
            old = moduli[state][source]
            new = math.lcm(old, moduli[target][output])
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
            following = tuple((sign * residues[axis] + shift) % modulus
                              for (axis, sign, shift), modulus in zip(transform, moduli[target], strict=True))
            transitions[action] = projected[target, following], transform
        projected_effects[index] = transitions
        state_rows[index] = spec.world.states[name].model_copy(update={
            "transitions": {action: target for action, (target, _) in transitions.items()},
        })
        base_names[index] = name
    start = projected[spec.world.start, (0,) * len(axes)]
    return FiniteObservationWorld(states=state_rows, start=start), projected_effects, projected, base_names, moduli


def solve_finite_product(spec: FiniteProductGame) -> dict[str, Any]:
    states = spec.world.checked()
    names = tuple(sorted(states))
    index_by_name = dict(zip(names, range(len(names)), strict=True))
    axes = tuple(sorted(spec.radices))
    if any(not axis or len(axis) > 128 for axis in axes):
        raise ValueError("each product coordinate needs a bounded identity")
    for field in (spec.shifts, spec.permutations, spec.signs):
        for state, actions in field.items():
            for action, values in actions.items():
                if state not in states or action not in states[state].transitions or values.keys() - spec.radices.keys():
                    raise ValueError("coordinate maps must belong to observed transitions and declared axes")
                _coordinate_map(spec, axes, state, action)
    if spec.address is not None and spec.ordinal is not None:
        raise ValueError("supply one address or ordinal")

    definition = spec.model_dump(mode="json", exclude={"ordinal", "address", "program", "base_certificate"})
    for key in ("permutations", "signs", "guard_moduli", "guards"):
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
    effects = {
        name: {action: (target, _coordinate_map(spec, axes, name, action))
               for action, target in row.transitions.items()}
        for name, row in states.items()
    }
    world = spec.world
    local = state
    base_names = {name: name for name in states}
    moduli = ()
    if spec.guards or spec.guard_moduli:
        world, effects, projected, base_names, moduli_by_state = _guarded_projection(spec, axes, effects)
        moduli = tuple(moduli_by_state[state])
        local = projected[state, tuple(decoded[axis] % modulus for axis, modulus in zip(axes, moduli, strict=True))]
    certificate = spec.base_certificate
    if certificate is None:
        certificate = abstract_finite_outcomes(world)
    elif not recheck_finite_outcomes(world, certificate):
        raise ValueError("the retained outcome certificate does not prove this base game")
    score, turns = certificate["outcomes"][certificate["class_by_state"][local]]

    def after_shift(target: str, transform: _CoordinateMap) -> dict[str, str]:
        ordinal_within = 0
        for output, (axis, sign, shift) in zip(axes, transform, strict=True):
            radix = spec.radices[output]
            ordinal_within = ordinal_within * radix + (sign * decoded[axes[axis]] + shift) % radix
        return address_for(index_by_name[base_names[target]] * width + ordinal_within)

    choices = [{
        "action": action, "state": base_names[target], "address": after_shift(target, transform),
    } for action, (target, transform) in sorted(effects[local].items())]
    result = {
        "schema": "aura.finite_product_game.v1", "status": "proved", "scope_sha256": scope,
        "represented_positions": str(population), "positions_per_base_state": str(width),
        "examined_base_states": len(world.states), "base_certificate": certificate,
        "base_certificate_rechecked": spec.base_certificate is not None,
        "address": address_for(ordinal), "state": state,
        "coordinates": {axis: str(decoded[axis]) for axis in axes}, "outcome": score, "distance": turns,
        "optimal_actions": certificate["optimal_actions_by_state"][local], "transitions": choices,
    }
    if moduli:
        result["projection_moduli"] = dict(zip(axes, moduli, strict=True))
    if spec.program is not None:
        announced = {action for row in states.values() for action in row.transitions}
        if set(spec.program.steps) - announced:
            raise ValueError("the product program uses an undeclared action")
        effect = _composed_shift(effects, tuple(spec.radices[axis] for axis in axes), local, spec.program)
        reading = {"steps": spec.program.steps, "repeat": str(spec.program.repeat), "available": effect is not None}
        if effect is not None:
            target, transform = effect
            reading.update(state=base_names[target], address=after_shift(target, transform),
                           permutation={name: axes[axis] for name, (axis, _, _) in zip(axes, transform, strict=True)},
                           signs={name: sign for name, (_, sign, _) in zip(axes, transform, strict=True)},
                           translation={name: str(delta) for name, (_, _, delta) in zip(axes, transform, strict=True)})
        result["program"] = reading
    return {**result, "receipt_sha256": canonical_request_hash(result)}
