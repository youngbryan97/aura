"""Exact payoff reuse under permutations of finite integer coordinates."""
from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from itertools import product

from core.cognition.floor_classes import (
    IntegerChoices,
    OpenFloorProgram,
    bound_integer_floor_program,
)
from core.cognition.floor_polynomial import polynomial_floor_form
from core.cognition.integer_possibilities import IntegerPossibilities, IntegerProgressions
from core.cognition.the_floor_she_stands_on import (
    Code,
    FloorResourceLimit,
    OutOfFuel,
    Stuck,
    _Meter,
    run,
)

type CoordinatePermutation = tuple[int, ...]


def proved_payoff_rotations(
    program: OpenFloorProgram,
    domains: Mapping[str, IntegerChoices],
    coordinates: Sequence[str],
    *,
    meter: _Meter,
) -> tuple[CoordinatePermutation, ...]:
    """Find cyclic generators with identical coefficients and admissible domains."""
    if len(coordinates) < 2:
        return ()
    # Optional proof work cannot exhaust the caller's evaluation budget.
    proof = _Meter((meter.limit - meter.used) // 16, integer_bits=meter.integer_bits)
    generators = []
    try:
        groups: dict[IntegerChoices, list[int]] = {}
        for index, name in enumerate(coordinates):
            choices = domains[name]
            proof.step(len(choices) if isinstance(choices, frozenset) else 1)
            groups.setdefault(choices, []).append(index)
        groups_to_test = [group for group in groups.values() if len(group) > 1]
        if not groups_to_test:
            return ()
        positions = {name: index for index, name in enumerate(reversed(program.scope))}
        fixed = tuple(None if name in coordinates else next(iter(domains[name]))
                      for name in reversed(program.scope))
        # The interval proof covers the original program's intermediate values.
        # Polynomial equality alone could hide a runtime overflow on a skipped row.
        if bound_integer_floor_program(program, domains, meter=proof) is None:
            return ()
        form = polynomial_floor_form(program.code, fixed, meter=proof)
        if form is None:
            return ()
        varying = sorted(positions[name] for name in coordinates)
        frame_index = {position: index for index, position in enumerate(varying)}
        axes = [frame_index[positions[name]] for name in coordinates]
        identity = tuple(range(len(coordinates)))
        for group in groups_to_test:
            for shift in range(1, len(group)):
                proof.step(len(coordinates))
                transform = list(identity)
                powers_transform = list(identity)
                for target, source in zip(group, group[shift:] + group[:shift], strict=True):
                    transform[target] = source
                    powers_transform[axes[target]] = axes[source]
                for powers, coefficient in form.items():
                    proof.step(len(powers) + 1)
                    if form.get(tuple(powers[i] for i in powers_transform)) != coefficient:
                        break
                else:
                    generators.append(tuple(transform))
                    break
    except OutOfFuel:
        pass
    finally:
        meter.step(proof.used)
    return tuple(generators)


def payoff_orbit(
    point: tuple[int, ...],
    generators: Sequence[CoordinatePermutation],
    *,
    meter: _Meter,
) -> Iterator[tuple[int, ...]]:
    """Enumerate the distinct images of one evaluation under proved generators."""
    yield point
    if not generators:
        return
    seen = {point}
    frontier = [point]
    for current in frontier:
        for transform in generators:
            meter.step()
            image = tuple(current[index] for index in transform)
            if image not in seen:
                seen.add(image)
                frontier.append(image)
                yield image


def payoff_counterexample(
    equality: Code, scope: tuple[str, ...], worlds: IntegerPossibilities, *, fuel: int, integer_bits: int,
) -> tuple[dict[str, int] | None, int]:
    """Try exact support corners to witness a failed scalar symmetry."""
    meter = _Meter(fuel, integer_bits=integer_bits)
    endpoints = []
    for name in scope:
        values = worlds.unknowns[name]
        if isinstance(values, range):
            ends = (values[0], values[-1])
        elif isinstance(values, IntegerProgressions):
            ends = (values.pieces[0][0], values.pieces[-1][-1])
        elif len(values) <= meter.limit - meter.used:
            meter.step(len(values))
            ends = (min(values), max(values))
        else:
            return None, meter.used
        endpoints.append(tuple(dict.fromkeys(ends)))
    try:
        for point in product(*endpoints):
            meter.step(len(scope) + 1)
            bindings = dict(zip(scope, point, strict=True))
            present, work = worlds.count_within(meter.limit - meter.used, **bindings)
            if present is None:
                break
            meter.step(work)
            if present and run(equality, point[::-1], meter=meter) == 0:
                return bindings, meter.used
    except (OutOfFuel, FloorResourceLimit, Stuck):
        pass
    return None, meter.used
