"""Count orbits of exact retained worlds under a finite group of signed coordinate transformations."""
from __future__ import annotations

from collections import Counter
from collections.abc import Iterator, Mapping, Sequence, Set
from dataclasses import dataclass, replace
from itertools import product
from math import comb, factorial, prod

from core.cognition.integer_possibilities import IntegerAffineCoordinate, IntegerPossibilities, choices_size


@dataclass(frozen=True, slots=True)
class OrbitCount:
    status: str
    work: int
    population: int | None = None
    count: int | None = None
    fixed_counts: tuple[int, ...] = ()
    reason: str = ""
    group_order: int | None = None
    method: str | None = None
    counting_terms: int | None = None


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
    """Complete and verify a signed permutation of the retained coordinates."""
    return validate_integer_symmetry(worlds.unknowns.keys(), motion)


def validate_integer_symmetry(
    names: Set[str], motion: Mapping[str, IntegerAffineCoordinate],
) -> dict[str, IntegerAffineCoordinate]:
    """Complete a signed permutation with identities and check its type and bijectivity."""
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
    if all(axis.source == name and axis.scale == 1 and not axis.offset for name, axis in generator.items()):
        return SupportSymmetry("proved", work, population)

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


def _exchangeable_groups(
    generators: Sequence[Mapping[str, IntegerAffineCoordinate]], names: tuple[str, ...],
) -> tuple[tuple[str, ...], ...] | None:
    """Connected transpositions generate every permutation of their axes."""
    groups = {name: {name} for name in names}
    for generator in generators:
        if any(axis.scale != 1 or axis.offset for axis in generator.values()):
            return None
        moved = [name for name, axis in generator.items() if name != axis.source]
        if len(moved) == 2:
            left, right = moved
            merged = groups[left] | groups[right]
            for name in merged:
                groups[name] = merged
    # A longer cycle is already generated if it stays within these groups.
    if any(axis.source not in groups[name] for generator in generators for name, axis in generator.items()):
        return None
    return tuple(tuple(sorted(group)) for name, group in groups.items() if name == min(group))


def _cycle_sizes(size: int) -> Iterator[tuple[int, ...]]:
    """Enumerate integer partitions in decreasing order within each partition."""
    parts = [size]
    while parts:
        yield tuple(parts)
        ones = 0
        while parts and parts[-1] == 1:
            parts.pop()
            ones += 1
        if not parts:
            return
        parts[-1] -= 1
        value = parts[-1]
        quotient, remainder = divmod(ones + 1, value)
        parts.extend([value] * quotient)
        if remainder:
            parts.append(remainder)


def _fixed_points(
    worlds: IntegerPossibilities, frame: Mapping[str, IntegerAffineCoordinate], *, max_work: int,
) -> tuple[int | None, int, str]:
    lattice = _fixed_coordinates(frame)
    if lattice is None:
        return 0, 0, ""
    restriction = worlds.pullback_affine(lattice, max_work=max_work)
    if restriction.worlds is None:
        return None, restriction.work, restriction.reason
    count, spent = restriction.worlds.count_within(max_work - restriction.work)
    return count, restriction.work + spent, "fixed points exceeded the counting budget" if count is None else ""


def _count_exchangeable(
    worlds: IntegerPossibilities, groups: tuple[tuple[str, ...], ...], order: int, population: int,
    *, max_work: int, max_types: int,
) -> OrbitCount:
    axes = worlds.unknowns
    work = len(axes) + 1
    if work > max_work:
        return OrbitCount("unresolved", 0, population, reason="exchangeable axes exceeded the proof budget")
    if population == prod(choices_size(axis) for axis in axes.values()):
        # The support is exactly its product envelope. Each fully permutable
        # group keeps only a multiset of values. The admitted swaps prove
        # that all axes within a group have the same choices.
        count = prod(comb(choices_size(axes[group[0]]) + len(group) - 1, len(group)) for group in groups)
        return OrbitCount("proved", work, population, count, group_order=order,
                          method="product_multisets", counting_terms=len(groups))

    # The correlated case uses a weighted Burnside sum. Conjugate
    # permutations have equal fixed counts on the proved invariant support.
    # In a symmetric group, their cycle lengths identify the conjugacy class.
    classes: list[list[tuple[dict[str, IntegerAffineCoordinate], int]]] = []
    types = 1
    for group in groups:
        size = len(group)
        options = []
        for lengths in _cycle_sizes(size):
            cost = 3 * size
            if work + cost > max_work or types * (len(options) + 1) > max_types:
                return OrbitCount("unresolved", work, population, reason="cycle types exceeded the proof budget")
            work += cost
            representatives = {}
            start = 0
            for length in lengths:
                cycle = group[start:start + length]
                for name, source in zip(cycle, (*cycle[1:], cycle[0]), strict=True):
                    representatives[name] = IntegerAffineCoordinate(source, 1, 0)
                start += length
            multiplicity = factorial(size) // prod(length**total * factorial(total)
                                                    for length, total in Counter(lengths).items())
            options.append((representatives, multiplicity))
        types *= len(options)
        classes.append(options)

    weighted = 0
    for terms in product(*classes):
        cost = 4 * len(axes) + 1
        if work + cost > max_work:
            return OrbitCount("unresolved", work, population, reason="cycle type fixed points exceeded the proof budget")
        work += cost
        frame = {name: axis for representative, _ in terms for name, axis in representative.items()}
        count, spent, reason = _fixed_points(worlds, frame, max_work=max_work - work)
        work += spent
        if count is None:
            return OrbitCount("unresolved", work, population, reason=reason)
        weighted += count * prod(multiplicity for _, multiplicity in terms)
    count, remainder = divmod(weighted, order)
    if remainder:
        raise ArithmeticError("a finite group orbit count must be integral")
    return OrbitCount("proved", work, population, count, group_order=order,
                      method="weighted_cycle_types", counting_terms=types)


def count_integer_orbits(
    worlds: IntegerPossibilities,
    motion: Mapping[str, IntegerAffineCoordinate],
    *,
    max_work: int,
    max_powers: int,
    additional_generators: Sequence[Mapping[str, IntegerAffineCoordinate]] = (),
) -> OrbitCount:
    """Use Burnside's identity after proving each generator preserves support."""
    if max_powers < 1:
        return OrbitCount("unresolved", 0, reason="the symmetry proof has no remaining budget")
    names = tuple(worlds.unknowns)
    identity = {name: IntegerAffineCoordinate(name, 1, 0) for name in names}
    generators = []
    work = 0
    for transform in (motion, *additional_generators):
        support = prove_integer_support_symmetry(worlds, transform, max_work=max_work - work)
        work += support.work
        if support.status != "proved":
            return OrbitCount(support.status, work, support.population, reason=support.reason)
        generator = {**identity, **transform}
        if generator != identity and generator not in generators:
            generators.append(generator)
    population = support.population
    assert population is not None

    # Retain the direct path for single-generator proofs. A generated full
    # permutation group can use its exact structure instead of its elements.
    recognition = len(names) * (2 * len(generators) + 1)
    if work + recognition <= max_work and generators:
        work += recognition
        groups = _exchangeable_groups(generators, names)
        if groups is not None:
            order = prod(factorial(len(group)) for group in groups)
            if len(generators) > 1 or order > max_powers:
                compressed = _count_exchangeable(worlds, groups, order, population,
                                                 max_work=max_work - work, max_types=max_powers)
                return replace(compressed, work=work + compressed.work)

    # Walk the generated group, keeping one copy of each exact composition.
    # The worlds never participate in this search and retain their compressed form.
    elements = [identity]
    seen = {tuple(identity.values())}
    for frame in elements:
        for generator in generators:
            if work + 2 * len(names) > max_work:
                return OrbitCount("unresolved", work, population, reason="the group order exceeded the proof budget")
            work += 2 * len(names)
            image = {name: frame[axis.source].then(axis.scale, axis.offset) for name, axis in generator.items()}
            key = tuple(image.values())
            if key not in seen:
                if len(elements) >= max_powers:
                    return OrbitCount("unresolved", work, population, reason="the group order exceeded the proof budget")
                elements.append(image)
                seen.add(key)

    fixed = [population]
    for power in elements[1:]:
        if work + 3 * len(names) > max_work:
            return OrbitCount("unresolved", work, population, reason="fixed points exceeded the counting budget")
        work += 3 * len(names)
        count, spent, reason = _fixed_points(worlds, power, max_work=max_work - work)
        work += spent
        if count is None:
            return OrbitCount("unresolved", work, population, reason=reason)
        fixed.append(count)
    count, remainder = divmod(sum(fixed), len(fixed))
    if remainder:
        raise ArithmeticError("a finite group orbit count must be integral")
    return OrbitCount("proved", work, population, count, tuple(fixed), group_order=len(elements))
