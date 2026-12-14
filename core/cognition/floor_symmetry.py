"""Exact payoff and observation reuse under transformations of integer coordinates."""
from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations, product
from math import gcd

from core.cognition.floor_classes import (
    IntegerChoices,
    OpenFloorProgram,
    bound_integer_floor_program,
    commutative_floor_key,
    compare_floor_programs,
)
from core.cognition.floor_polynomial import polynomial_floor_form, polynomial_has_reflection
from core.cognition.integer_affine_frame import AffineProofLimit, AffineWork
from core.cognition.integer_possibilities import (
    IntegerAffineCoordinate,
    IntegerPossibilities,
    IntegerProgressions,
    _affine_preimage,
    _axis_work,
    _intersect_axis,
    _intersection_size_work,
    choices_size,
)
from core.cognition.integer_symmetry import (
    integer_symmetry_generator,
    prove_integer_support_symmetry,
)
from core.cognition.the_floor_she_stands_on import (
    Code,
    FloorResourceLimit,
    OutOfFuel,
    Stuck,
    _Meter,
    run,
)

type CoordinatePermutation = tuple[int, ...]
type CoordinateReflection = tuple[int, int]


def proved_payoff_symmetries(
    program: OpenFloorProgram,
    domains: Mapping[str, IntegerChoices],
    coordinates: Sequence[str],
    *,
    meter: _Meter,
) -> tuple[tuple[CoordinatePermutation, ...], tuple[CoordinateReflection, ...]]:
    """Prove exchanges, cycles, and independent reflections of the payoff."""
    if not coordinates:
        return (), ()
    # Optional proof work cannot exhaust the caller's evaluation budget.
    proof = _Meter((meter.limit - meter.used) // 16, integer_bits=meter.integer_bits)
    generators: list[CoordinatePermutation] = []
    reflected: list[CoordinateReflection] = []
    try:
        groups: dict[IntegerChoices, list[int]] = {}
        for index, name in enumerate(coordinates):
            choices = domains[name]
            proof.step(len(choices) if isinstance(choices, frozenset) else 1)
            groups.setdefault(choices, []).append(index)
        groups_to_test = [group for group in groups.values() if len(group) > 1]
        symmetric_axes = []
        for index, name in enumerate(coordinates):
            choices = domains[name]
            if choices_size(choices) < 2:
                continue
            proof.step(_axis_work(choices))
            if isinstance(choices, range):
                offset = choices[0] + choices[-1]
            elif isinstance(choices, IntegerProgressions):
                offset = choices.pieces[0][0] + choices.pieces[-1][-1]
            else:
                proof.step(len(choices))
                offset = min(choices) + max(choices)
            mirror = _affine_preimage(choices, -1, offset)
            proof.step(_intersection_size_work(choices, mirror))
            if choices_size(_intersect_axis(choices, mirror)) == choices_size(choices):
                symmetric_axes.append((index, offset))
        if not groups_to_test and not symmetric_axes:
            return (), ()
        positions = {name: index for index, name in enumerate(reversed(program.scope))}
        fixed = tuple(None if name in coordinates else next(iter(domains[name]))
                      for name in reversed(program.scope))
        # The interval proof covers the original program's intermediate values.
        # Polynomial equality alone could hide a runtime overflow on a skipped row.
        if bound_integer_floor_program(program, domains, meter=proof) is None:
            return (), ()
        form = polynomial_floor_form(program.code, fixed, meter=proof)
        if form is None:
            return (), ()
        varying = sorted(positions[name] for name in coordinates)
        frame_index = {position: index for index, position in enumerate(varying)}
        axes = [frame_index[positions[name]] for name in coordinates]
        identity = tuple(range(len(coordinates)))
        for index, offset in symmetric_axes:
            if offset == 0 and polynomial_has_reflection(form, axes[index], 0, meter=proof):
                reflected.append((index, 0))

        def preserved(transform: list[int]) -> bool:
            proof.step(2 * len(coordinates))
            powers_transform = list(identity)
            for target, source in enumerate(transform):
                powers_transform[axes[target]] = axes[source]
            for powers, coefficient in form.items():
                proof.step(len(powers) + 1)
                if form.get(tuple(powers[i] for i in powers_transform)) != coefficient:
                    return False
            generators.append(tuple(transform))
            return True

        for group in groups_to_test:
            # A third direction can break a cycle without distinguishing two
            # of its axes. Prove those exchanges independently. An exchange
            # with a representative also proves exchange with its whole class.
            representatives = []
            for axis in group:
                for representative in representatives:
                    swap = list(identity)
                    swap[axis], swap[representative] = representative, axis
                    if preserved(swap):
                        break
                else:
                    representatives.append(axis)
            if len(representatives) == 1 or len(group) == 2:
                continue
            for shift in range(1, len(group)):
                transform = list(identity)
                for target, source in zip(group, group[shift:] + group[:shift], strict=True):
                    transform[target] = source
                if preserved(transform):
                    break

        for index, offset in symmetric_axes:
            if not offset:
                continue
            try:
                invariant = polynomial_has_reflection(form, axes[index], offset, meter=proof)
            except FloorResourceLimit:
                continue
            if invariant:
                reflected.append((index, offset))
    except OutOfFuel:
        pass
    finally:
        meter.step(proof.used)
    return tuple(generators), tuple(reflected)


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


def coordinate_cycles(permutation: CoordinatePermutation) -> tuple[tuple[int, ...], ...]:
    remaining = set(range(len(permutation)))
    cycles = []
    for first in range(len(permutation)):
        if first not in remaining:
            continue
        cycle = []
        position = first
        while position in remaining:
            remaining.remove(position)
            cycle.append(position)
            position = permutation[position]
        if position != first:
            raise ValueError("a rotation requires a coordinate permutation")
        cycles.append(tuple(cycle))
    return tuple(cycles)


def _least_cyclic_shift(values: tuple[int, ...], meter: _Meter) -> int:
    """Booth's comparison walk, with no copy of any rotated sequence."""
    length = len(values)
    left, right, shared = 0, 1, 0
    while left < length and right < length and shared < length:
        meter.step()
        a, b = values[(left + shared) % length], values[(right + shared) % length]
        if a == b:
            shared += 1
            continue
        if a > b:
            left += shared + 1
            if left == right:
                left += 1
        else:
            right += shared + 1
            if right == left:
                right += 1
        shared = 0
    return min(left, right)


def _cyclic_period(values: tuple[int, ...], meter: _Meter) -> int:
    """Least positive shift fixing the sequence, from its prefix function."""
    lengths = [0] * len(values)
    matched = 0
    for i in range(1, len(values)):
        meter.step()
        while matched and values[i] != values[matched]:
            meter.step()
            matched = lengths[matched - 1]
        if values[i] == values[matched]:
            matched += 1
        lengths[i] = matched
    period = len(values) - matched
    return len(values) if len(values) % period else period


def cyclic_payoff_key(
    point: tuple[int, ...], cycles: tuple[tuple[int, ...], ...], *, meter: _Meter,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Identify a cyclic orbit using local rotations and their relative phases."""
    canonical = list(point)
    phases = []
    for cycle in cycles:
        meter.step(len(cycle))
        values = tuple(point[i] for i in cycle)
        shift = _least_cyclic_shift(values, meter)
        for i, value in zip(cycle, values[shift:] + values[:shift], strict=True):
            canonical[i] = value
        phases.append((shift, _cyclic_period(values, meter)))

    # Equal local rotations are in the same global orbit precisely when
    # their phase differences admit one common shift. The generalized
    # Chinese remainder theorem checks that pair by pair.
    relative = []
    for (earlier, earlier_period), (later, later_period) in combinations(phases, 2):
        meter.step()
        relative.append((later - earlier) % gcd(earlier_period, later_period))
    return tuple(canonical), tuple(relative)


@dataclass(frozen=True, slots=True)
class PayoffRepresentatives:
    """Canonical coordinates from proved independent flips, exchanges and cycles."""

    exchanges: tuple[tuple[int, ...], ...]
    cycles: tuple[tuple[tuple[int, ...], tuple[tuple[int, ...], ...]], ...]
    reflections: tuple[CoordinateReflection, ...] = ()

    @property
    def has_reuse(self) -> bool:
        return bool(self.exchanges or self.cycles or self.reflections)

    def key(self, prefix: tuple[int, ...], *, meter: _Meter) -> tuple[tuple[int, ...], tuple[int, ...]]:
        # A symmetry of the full payoff can identify histories only on axes
        # the future cannot touch. Restrict exchanges to the observed prefix.
        representatives = list(prefix)
        relative_phases = []
        meter.step(len(self.exchanges) + len(self.cycles) + len(self.reflections))
        for index, offset in self.reflections:
            if index < len(prefix):
                value = representatives[index]
                representatives[index] = min(value, offset - value)
        for group in self.exchanges:
            past = tuple(index for index in group if index < len(prefix))
            if len(past) > 1:
                meter.step(len(past) * len(past).bit_length())
                values = sorted(representatives[index] for index in past)
                for index, value in zip(past, values, strict=True):
                    representatives[index] = value
        for axes, decomposition in self.cycles:
            if axes[-1] < len(prefix):
                values = tuple(representatives[index] for index in axes)
                canonical, phases = cyclic_payoff_key(values, decomposition, meter=meter)
                for index, value in zip(axes, canonical, strict=True):
                    representatives[index] = value
                relative_phases.extend(phases)
        return tuple(representatives), tuple(relative_phases)


def payoff_representatives(
    generators: Sequence[CoordinatePermutation], dimension: int, *, meter: _Meter,
    reflections: tuple[CoordinateReflection, ...] = (),
) -> PayoffRepresentatives:
    """Use transposition closures and keep cyclic generators on separate axes."""
    membership = {index: {index} for index in range(dimension)}
    moved_axes = []
    for permutation in generators:
        meter.step(dimension)
        moved = tuple(index for index, source in enumerate(permutation) if index != source)
        moved_axes.append(moved)
        if len(moved) == 2:
            left, right = moved
            together = membership[left] | membership[right]
            meter.step(len(together))
            for index in together:
                membership[index] = together
    exchanges = tuple(tuple(sorted(group)) for index, group in membership.items()
                      if len(group) > 1 and index == min(group))
    occupied = {index for group in exchanges for index in group}
    cycles = []
    for permutation, axes in zip(generators, moved_axes, strict=True):
        if len(axes) <= 2 or occupied.intersection(axes):
            continue
        meter.step(len(axes))
        positions = {axis: index for index, axis in enumerate(axes)}
        cycle = tuple(positions[permutation[axis]] for axis in axes)
        cycles.append((axes, coordinate_cycles(cycle)))
        occupied.update(axes)
    return PayoffRepresentatives(exchanges, tuple(cycles), reflections)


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


def rotated_observation_representatives(
    worlds: IntegerPossibilities,
    hypothesis: OpenFloorProgram,
    probes: dict[str, OpenFloorProgram],
    candidates: Sequence[Mapping[str, IntegerAffineCoordinate]],
    *, fuel: int, space: int, integer_bits: int,
) -> tuple[dict[str, str], int]:
    """Share joint tables only when the conditioned distribution is invariant."""
    scope = hypothesis.scope
    arguments = tuple(reversed(scope))
    indices = {name: index for index, name in enumerate(arguments)}

    def rotate(term: Code, generator: Mapping[str, IntegerAffineCoordinate], meter: AffineWork, depth: int = 0) -> Code:
        meter.charge(1)
        if term.head == "as it is written":
            return term
        if term.head == "the one it was given" and term.value >= depth:
            axis = generator[arguments[term.value - depth]]
            variable = Code("the one it was given", value=indices[axis.source] + depth)
            offset = Code("a number", value=axis.offset)
            if axis.scale == -1:
                return Code("minus", (offset, variable))
            return Code("plus", (variable, offset)) if axis.offset else variable
        inside = depth + (term.head == "given a thing")
        return Code(term.head, tuple(rotate(part, generator, meter, inside) for part in term.parts), term.value)

    def equivalent_key(code: Code, meter: AffineWork) -> Code | tuple:
        normalization = _Meter(meter.remaining // 4, integer_bits=integer_bits)
        key = commutative_floor_key(code, meter=normalization)
        meter.charge(normalization.used)
        return key if key is not None else code

    links = {name: set() for name in probes}
    by_program = {program.code: name for name, program in reversed(tuple(probes.items()))}
    generators = tuple(integer_symmetry_generator(worlds, coordinates) for coordinates in candidates)
    used = 0
    for index, generator in enumerate(generators):
        # Divide the remaining proof allowance among the remaining generators.
        share = (fuel - used) // (len(generators) - index)
        support = prove_integer_support_symmetry(worlds, generator, max_work=share)
        used += support.work
        if support.status != "proved":
            continue
        meter = AffineWork(share - support.work, integer_bits)
        try:
            rotated = rotate(hypothesis.code, generator, meter)
            if rotated != hypothesis.code and equivalent_key(rotated, meter) != equivalent_key(hypothesis.code, meter):
                if meter.remaining <= 0:
                    continue
                checked = compare_floor_programs(
                    hypothesis, OpenFloorProgram(rotated, scope), worlds, fuel=meter.remaining, max_cells=space,
                    integer_bits=integer_bits,
                )
                meter.charge(checked.steps)
                if not checked.complete or dict(checked.counts).get(0):
                    continue
            by_computation = {equivalent_key(code, meter): name for code, name in by_program.items()}
            for name, program in probes.items():
                image = rotate(program.code, generator, meter)
                target = by_program.get(image)
                if target is None:
                    target = by_computation.get(equivalent_key(image, meter))
                if target is not None:
                    links[name].add(target)
                    links[target].add(name)
        except AffineProofLimit:
            # Keep prior edges whose equivalence already completed.
            pass
        finally:
            used += meter.spent

    representatives: dict[str, str] = {}
    for name in probes:
        if name in representatives:
            continue
        pending = [name]
        while pending:
            member = pending.pop()
            if member not in representatives:
                representatives[member] = name
                pending.extend(links[member])
    return representatives, used
