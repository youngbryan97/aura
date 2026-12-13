"""Count orbits of exact retained worlds under a finite signed coordinate rotation."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from core.cognition.integer_possibilities import IntegerAffineCoordinate, IntegerPossibilities


@dataclass(frozen=True, slots=True)
class OrbitCount:
    status: str
    work: int
    population: int | None = None
    count: int | None = None
    fixed_counts: tuple[int, ...] = ()
    reason: str = ""


def _fixed_coordinates(
    motion: Mapping[str, IntegerAffineCoordinate],
) -> dict[str, IntegerAffineCoordinate] | None:
    """Solve the fixed equations of a signed permutation, one cycle at a time."""
    by_source = {coordinate.source: (name, coordinate) for name, coordinate in motion.items()}
    lattice: dict[str, IntegerAffineCoordinate] = {}
    for first in motion:
        if first in lattice:
            continue
        cycle = {first: IntegerAffineCoordinate(first, 1, 0)}
        current = first
        while True:
            output, axis = by_source[current]
            image = cycle[current].then(axis.scale, axis.offset)
            if output == first:
                break
            cycle[output] = image
            current = output
        if image.scale == 1:
            if image.offset:
                return None
        else:
            if image.offset % 2:
                return None
            point = image.offset // 2
            cycle = {name: IntegerAffineCoordinate(None, 0, coordinate.scale * point + coordinate.offset)
                     for name, coordinate in cycle.items()}
        lattice.update(cycle)
    return lattice


def integer_symmetry_generator(
    worlds: IntegerPossibilities, motion: Mapping[str, IntegerAffineCoordinate],
) -> dict[str, IntegerAffineCoordinate]:
    """Complete a signed permutation with identities and check its type and bijectivity."""
    names = worlds.unknowns.keys()
    if (not set(motion) <= names or any(
        type(axis.scale) is not int or axis.scale not in {-1, 1}
        or type(axis.offset) is not int or axis.source not in names for axis in motion.values()
    )):
        raise ValueError("a symmetry needs signed affine coordinates drawn from the state space")
    identity = {name: IntegerAffineCoordinate(name, 1, 0) for name in names}
    generator = {**identity, **motion}
    if {axis.source for axis in generator.values()} != names:
        raise ValueError("a symmetry needs each source coordinate exactly once")
    return generator


@dataclass(frozen=True, slots=True)
class SupportSymmetry:
    status: str
    work: int
    population: int | None = None
    reason: str = ""


def prove_integer_support_symmetry(
    worlds: IntegerPossibilities, motion: Mapping[str, IntegerAffineCoordinate], *, max_work: int,
) -> SupportSymmetry:
    """Prove equality of the current support and its image under a bijection."""
    generator = integer_symmetry_generator(worlds, motion)
    sources = {name: axis.source for name, axis in generator.items() if axis.source is not None}
    if max_work < 1:
        return SupportSymmetry("unresolved", 0, reason="the symmetry proof has no remaining budget")

    population, work = worlds.count_within(max_work)
    if population is None:
        return SupportSymmetry("unresolved", work, reason="the retained worlds exceed the counting budget")

    transforms = worlds.transition_affine(
        {name: (axis.scale, axis.offset) for name, axis in generator.items()},
        sources=sources, max_work=max_work - work,
    )
    work += transforms.work
    moved = transforms.worlds
    if moved is None:
        return SupportSymmetry("unresolved", work, population, reason=transforms.reason)
    if worlds.retained_worlds_key() != moved.retained_worlds_key():
        matched, spent = worlds.intersection_count(moved, max_work=max_work - work)
        work += spent
        if matched is None:
            return SupportSymmetry("unresolved", work, population, reason="the support comparison exceeded the budget")
        # The signed permutation is a bijection, so both supports have this population.
        if matched != population:
            return SupportSymmetry("refuted", work, population, reason="the generator changes the retained worlds")

    return SupportSymmetry("proved", work, population)


def count_integer_orbits(
    worlds: IntegerPossibilities,
    motion: Mapping[str, IntegerAffineCoordinate],
    *,
    max_work: int,
    max_powers: int,
) -> OrbitCount:
    """Use Burnside's identity after proving the generator preserves support."""
    if max_powers < 1:
        return OrbitCount("unresolved", 0, reason="the symmetry proof has no remaining budget")
    support = prove_integer_support_symmetry(worlds, motion, max_work=max_work)
    work, population = support.work, support.population
    if support.status != "proved":
        return OrbitCount(support.status, work, population, reason=support.reason)
    assert population is not None
    names = worlds.unknowns.keys()
    identity = {name: IntegerAffineCoordinate(name, 1, 0) for name in names}
    generator = {**identity, **motion}
    sources = {name: axis.source for name, axis in generator.items() if axis.source is not None}
    fixed = [population]
    power = generator
    while power != identity:
        if len(fixed) >= max_powers or work + 4 * len(names) > max_work:
            return OrbitCount("unresolved", work, population, reason="the group order exceeded the proof budget")
        work += 4 * len(names)
        lattice = _fixed_coordinates(power)
        count = 0
        if lattice is not None:
            restriction = worlds.pullback_affine(lattice, max_work=max_work - work)
            work += restriction.work
            if restriction.worlds is None:
                return OrbitCount("unresolved", work, population, reason=restriction.reason)
            count, spent = restriction.worlds.count_within(max_work - work)
            work += spent
            if count is None:
                return OrbitCount("unresolved", work, population, reason="fixed points exceeded the counting budget")
        fixed.append(count)
        power = {name: power[sources[name]].then(axis.scale, axis.offset) for name, axis in generator.items()}
    count, remainder = divmod(sum(fixed), len(fixed))
    if remainder:
        raise ArithmeticError("a finite group orbit count must be integral")
    return OrbitCount("proved", work, population, count, tuple(fixed))
