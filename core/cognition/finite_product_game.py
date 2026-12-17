"""Lift a checked finite game through exact modular coordinate maps."""
from __future__ import annotations

import math
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from core.cognition.finite_state_abstraction import (
    FiniteActionProgram,
    FiniteObservationWorld,
    FiniteStateObservation,
    abstract_finite_outcomes,
    recheck_finite_outcomes,
)
from core.cognition.floor_problem import FloorPositionAddress
from core.runtime.chat_delivery_journal import canonical_request_hash

_Radix = Annotated[int, Field(ge=1, lt=1 << 256)]
_Shift = Annotated[int, Field(gt=-(1 << 256), lt=1 << 256)]


class FiniteProductGame(BaseModel):
    """The finite game controls action availability, observation and outcome.

    Coordinates wind about independent bounded axes. Every declared edge acts
    on them by an exact signed axis permutation and translation. The coordinates
    cannot enable or disable an edge. The projection preserves legal choices after any word
    of actions. Perfect-information game outcomes therefore lift to every
    coordinate in the product.
    """

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    world: FiniteObservationWorld
    radices: dict[str, _Radix] = Field(min_length=1, max_length=16)
    shifts: dict[str, dict[str, dict[str, _Shift]]] = Field(default_factory=dict, max_length=1024)
    permutations: dict[str, dict[str, dict[str, str]]] = Field(default_factory=dict, max_length=1024)
    signs: dict[str, dict[str, dict[str, Literal[-1, 1]]]] = Field(default_factory=dict, max_length=1024)
    base_certificate: dict[str, Any] | None = None
    program: FiniteActionProgram | None = None
    address: FloorPositionAddress | None = None
    ordinal: int | None = Field(default=None, ge=0, lt=1 << 4112)


def _parse_number(text: str) -> int:
    return int(text, 16 if text.startswith("0x") else 10)


# A row of a coordinate map gives its input axis, sign and translation.
type _CoordinateMap = tuple[tuple[int, int, int], ...]
type _Effects = dict[str, tuple[str, _CoordinateMap]]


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
    spec: FiniteProductGame, states: dict[str, FiniteStateObservation], axes: tuple[str, ...],
    start: str, program: FiniteActionProgram,
) -> tuple[str, _CoordinateMap] | None:
    """Compose partial edge maps and exponentiate the coordinate action."""
    radices = tuple(spec.radices[axis] for axis in axes)
    announced = {action for row in states.values() for action in row.transitions}
    if set(program.steps) - announced:
        raise ValueError("the product program uses an undeclared action")
    identity_map = tuple((index, 1, 0) for index in range(len(axes)))
    identity = {name: (name, identity_map) for name in states}

    def then(first: _Effects, second: _Effects) -> _Effects:
        return {
            source: (target, tuple((left[axis][0], sign * left[axis][1], (sign * left[axis][2] + shift) % base)
                                   for (axis, sign, shift), base in zip(right, radices, strict=True)))
            for source, (middle, left) in first.items() if middle in second
            for target, right in (second[middle],)
        }

    power = identity
    for action in program.steps:
        edges = {
            name: (row.transitions[action], _coordinate_map(spec, axes, name, action))
            for name, row in states.items() if action in row.transitions
        }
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
    for key in ("permutations", "signs"):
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
    certificate = spec.base_certificate
    if certificate is None:
        certificate = abstract_finite_outcomes(spec.world)
    elif not recheck_finite_outcomes(spec.world, certificate):
        raise ValueError("the retained outcome certificate does not prove this base game")
    score, turns = certificate["outcomes"][certificate["class_by_state"][state]]
    def after_shift(target: str, transform: _CoordinateMap) -> dict[str, str]:
        ordinal_within = 0
        for output, (axis, sign, shift) in zip(axes, transform, strict=True):
            radix = spec.radices[output]
            ordinal_within = ordinal_within * radix + (sign * decoded[axes[axis]] + shift) % radix
        return address_for(index_by_name[target] * width + ordinal_within)

    choices = [{
        "action": action, "state": target,
        "address": after_shift(target, _coordinate_map(spec, axes, state, action)),
    } for action, target in sorted(states[state].transitions.items())]
    result = {
        "schema": "aura.finite_product_game.v1", "status": "proved", "scope_sha256": scope,
        "represented_positions": str(population), "positions_per_base_state": str(width),
        "examined_base_states": len(states), "base_certificate": certificate,
        "base_certificate_rechecked": spec.base_certificate is not None,
        "address": address_for(ordinal), "state": state,
        "coordinates": {axis: str(decoded[axis]) for axis in axes}, "outcome": score, "distance": turns,
        "optimal_actions": certificate["optimal_actions_by_state"][state], "transitions": choices,
    }
    if spec.program is not None:
        effect = _composed_shift(spec, states, axes, state, spec.program)
        reading = {"steps": spec.program.steps, "repeat": str(spec.program.repeat), "available": effect is not None}
        if effect is not None:
            target, transform = effect
            reading.update(state=target, address=after_shift(target, transform),
                           permutation={name: axes[axis] for name, (axis, _, _) in zip(axes, transform, strict=True)},
                           signs={name: sign for name, (_, sign, _) in zip(axes, transform, strict=True)},
                           translation={name: str(delta) for name, (_, _, delta) in zip(axes, transform, strict=True)})
        result["program"] = reading
    return {**result, "receipt_sha256": canonical_request_hash(result)}
