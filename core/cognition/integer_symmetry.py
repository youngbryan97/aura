"""Count orbits of exact retained worlds under a finite group of signed coordinate transformations."""
from __future__ import annotations

from collections import Counter
from collections.abc import Iterator, Mapping, Sequence, Set
from dataclasses import dataclass, replace
from itertools import product
from math import comb, factorial, lcm, prod

from core.cognition.integer_affine_count import count_affine_region
from core.cognition.integer_affine_frame import AffineExpression, AffineProofLimit, AffineWork, _substitute_affine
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


@dataclass(frozen=True, slots=True)
class _OrbitRegion:
    bounds: tuple[tuple[AffineExpression, int], ...]
    integer_bits: int

    def pullback(
        self, lattice: Mapping[str, IntegerAffineCoordinate], budget: AffineWork,
    ) -> tuple[tuple[AffineExpression, int], ...]:
        budget.charge(len(lattice))
        coordinates = {
            name: AffineExpression(((axis.source, axis.scale),) if axis.source is not None else (), axis.offset)
            for name, axis in lattice.items()
        }
        return tuple((_substitute_affine(expression, coordinates, budget), upper)
                     for expression, upper in self.bounds)

    def count(self, worlds: IntegerPossibilities, max_work: int) -> tuple[int | None, int]:
        budget = AffineWork(max_work, self.integer_bits)
        return count_affine_region(self.bounds, worlds, work=budget), budget.spent

    def check_motion(
        self, worlds: IntegerPossibilities, generator: Mapping[str, IntegerAffineCoordinate],
        population: int, max_work: int,
    ) -> SupportSymmetry:
        # Pull back both the ambient support and the measurements. Outside
        # the measured slice, changes in the ambient domain are immaterial.
        budget = AffineWork(max_work, self.integer_bits)
        try:
            pulled = self.pullback(generator, budget)
        except AffineProofLimit as exc:
            return SupportSymmetry("unresolved", budget.spent, population, str(exc))
        preimage = worlds.pullback_affine(generator, max_work=budget.remaining)
        budget.charge(preimage.work)
        if preimage.worlds is None:
            return SupportSymmetry("unresolved", budget.spent, population, preimage.reason)
        common = worlds
        if preimage.worlds.retained_worlds_key() != worlds.retained_worlds_key():
            intersection = worlds.intersect_within(preimage.worlds, max_work=budget.remaining)
            budget.charge(intersection.work)
            if intersection.worlds is None:
                return SupportSymmetry("unresolved", budget.spent, population, intersection.reason)
            common = intersection.worlds
        elif frozenset(pulled) == frozenset(self.bounds):
            return SupportSymmetry("proved", budget.spent, population)
        matched = count_affine_region((*self.bounds, *pulled), common, work=budget)
        if matched is None:
            return SupportSymmetry("unresolved", budget.spent, population,
                                   "the measured support comparison exceeded the affine counting fragment")
        if matched != population:
            return SupportSymmetry("refuted", budget.spent, population, "the generator changes the measured support")
        return SupportSymmetry("proved", budget.spent, population)


def _fixed_points(
    worlds: IntegerPossibilities, frame: Mapping[str, IntegerAffineCoordinate], *, max_work: int,
    region: _OrbitRegion | None = None,
) -> tuple[int | None, int, str]:
    lattice = _fixed_coordinates(frame)
    if lattice is None:
        return 0, 0, ""
    restriction = worlds.pullback_affine(lattice, max_work=max_work)
    if restriction.worlds is None:
        return None, restriction.work, restriction.reason
    remaining = max_work - restriction.work
    if region is not None:
        if not restriction.worlds.term_count:
            return 0, restriction.work, ""
        budget = AffineWork(remaining, region.integer_bits)
        try:
            bounds = region.pullback(lattice, budget)
        except AffineProofLimit as exc:
            return None, restriction.work + budget.spent, str(exc)
        count = count_affine_region(bounds, restriction.worlds, work=budget)
        return (count, restriction.work + budget.spent,
                "fixed points exceeded the affine counting fragment" if count is None else "")
    count, spent = restriction.worlds.count_within(remaining)
    return count, restriction.work + spent, "fixed points exceeded the counting budget" if count is None else ""


def _count_exchangeable(
    worlds: IntegerPossibilities, groups: tuple[tuple[str, ...], ...], order: int, population: int,
    *, max_work: int, max_types: int, region: _OrbitRegion | None = None,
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
        count, spent, reason = _fixed_points(worlds, frame, max_work=max_work - work, region=region)
        work += spent
        if count is None:
            return OrbitCount("unresolved", work, population, reason=reason)
        weighted += count * prod(multiplicity for _, multiplicity in terms)
    count, remainder = divmod(weighted, order)
    if remainder:
        raise ArithmeticError("a finite group orbit count must be integral")
    return OrbitCount("proved", work, population, count, group_order=order,
                      method="weighted_cycle_types", counting_terms=types)


def _signed_cycle_periods(motion: Mapping[str, IntegerAffineCoordinate]) -> tuple[int, ...] | None:
    """Compute generator periods without visiting any world or group element."""
    visited: set[str] = set()
    periods = []
    for origin in motion:
        if origin in visited:
            continue
        name, length, sign, shift = origin, 0, 1, 0
        while name not in visited:
            visited.add(name)
            axis = motion[name]
            shift += sign * axis.offset
            sign *= axis.scale
            name = axis.source
            length += 1
        if sign == 1 and shift != 0:
            return None
        periods.append(length if sign == 1 else 2 * length)
    return tuple(periods)


def _prime_powers(periods: tuple[int, ...]) -> dict[int, int]:
    """Factor the LCM by factoring each coordinate period before multiplying."""
    factors: dict[int, int] = {}
    for period in set(periods):
        divisor = 2
        while divisor * divisor <= period:
            exponent = 0
            while period % divisor == 0:
                period //= divisor
                exponent += 1
            if exponent:
                factors[divisor] = max(exponent, factors.get(divisor, 0))
            divisor += 1
        if period != 1:
            factors[period] = max(1, factors.get(period, 0))
    return factors


def _compose(
    inward: Mapping[str, IntegerAffineCoordinate], outward: Mapping[str, IntegerAffineCoordinate],
) -> dict[str, IntegerAffineCoordinate]:
    return {name: inward[axis.source].then(axis.scale, axis.offset) for name, axis in outward.items()}


def _count_cyclic(
    worlds: IntegerPossibilities, generator: dict[str, IntegerAffineCoordinate],
    periods: tuple[int, ...], order: int, population: int,
    *, max_work: int, max_types: int, region: _OrbitRegion | None = None,
) -> OrbitCount:
    # Factoring each period costs at most its length in divisions. The sum
    # of periods is at most twice the number of coordinates.
    work = sum(set(periods))
    if work > max_work:
        return OrbitCount("unresolved", 0, population, reason="cyclic order factoring exceeded the proof budget")
    factors = _prime_powers(periods)
    count_types = prod(exponent + 1 for exponent in factors.values())
    if count_types > max_types:
        return OrbitCount("unresolved", work, population, reason="cyclic divisor classes exceeded the proof budget")
    if work + count_types * (len(factors) + 1) > max_work:
        return OrbitCount("unresolved", work, population, reason="cyclic divisor construction exceeded the proof budget")
    work += count_types * (len(factors) + 1)
    # All powers with gcd(k, order) = d generate the same subgroup and
    # therefore have the same fixed set. Their multiplicity is phi(order/d).
    classes = [(1, 1)]
    for prime, exponent in sorted(factors.items()):
        options = [(prime**k, 1 if k == exponent else (prime - 1) * prime**(exponent - k - 1))
                   for k in range(exponent + 1)]
        classes = [(divisor * p, multiple * m) for divisor, multiple in classes for p, m in options]

    power_count = (order - 1).bit_length()
    composition_cost = 2 * len(generator)
    if work + (power_count - 1) * composition_cost > max_work:
        return OrbitCount("unresolved", work, population, reason="cyclic powers exceeded the proof budget")
    powers = [generator]
    for _ in range(1, power_count):
        powers.append(_compose(powers[-1], powers[-1]))
        work += composition_cost

    weighted = population  # Identity is the sole class with divisor equal to the order.
    for divisor, multiplicity in classes:
        if divisor == order:
            continue
        cost = (divisor.bit_count() - 1) * composition_cost + 3 * len(generator)
        if work + cost > max_work:
            return OrbitCount("unresolved", work, population, reason="cyclic fixed points exceeded the proof budget")
        work += cost
        sections = (powers[i] for i in range(divisor.bit_length()) if divisor & (1 << i))
        power = next(sections)
        for section in sections:
            power = _compose(power, section)
        count, spent, reason = _fixed_points(worlds, power, max_work=max_work - work, region=region)
        work += spent
        if count is None:
            return OrbitCount("unresolved", work, population, reason=reason)
        weighted += count * multiplicity
    count, remainder = divmod(weighted, order)
    if remainder:
        raise ArithmeticError("a finite group orbit count must be integral")
    return OrbitCount("proved", work, population, count, group_order=order,
                      method="weighted_cyclic_divisors", counting_terms=count_types)


def _binary_pivots(rows: Sequence[int], mask: int) -> tuple[int, ...]:
    """Pivot columns of the reflection masks over the field with two elements."""
    basis: dict[int, int] = {}
    for row in rows:
        row &= mask
        while row:
            pivot = row.bit_length() - 1
            previous = basis.get(pivot)
            if previous is None:
                basis[pivot] = row
                break
            row ^= previous
    return tuple(sorted(basis))


def _reflection_representatives(
    worlds: IntegerPossibilities, generators: Sequence[Mapping[str, IntegerAffineCoordinate]],
    population: int, *, max_work: int, max_powers: int, region: _OrbitRegion | None = None,
) -> tuple[OrbitCount | None, int]:
    """Find an exact half-space product containing one point per reflection orbit."""
    names = tuple(worlds.unknowns)
    work = len(names) * len(generators)
    if work > max_work:
        return None, 0
    centers: dict[int, int] = {}
    rows = []
    for generator in generators:
        row = 0
        for i, name in enumerate(names):
            axis = generator[name]
            if axis.source != name or (axis.scale == 1 and axis.offset != 0):
                return None, work
            if axis.scale == -1:
                if centers.setdefault(i, axis.offset) != axis.offset:
                    return None, work
                row |= 1 << i
        rows.append(row)

    rank_work = len(rows) * (1 + min(len(rows), len(centers)))
    if work + rank_work > max_work:
        return None, work
    work += rank_work
    pivots = _binary_pivots(rows, (1 << len(names)) - 1)
    order = 1 << len(pivots)
    if order <= max_powers:
        return None, work

    if len(pivots) < len(centers):
        # Projection onto a pivot orientation must be reliable everywhere.
        # If an axis can sit on its own reflection plane, the half-space
        # comparison on it cannot select a unique image for coupled flips.
        if work + rank_work + len(centers) > max_work:
            return None, work
        work += rank_work + len(centers)
        nonfixed = sum(
            1 << i for i, axis in centers.items()
            if axis % 2 or axis // 2 not in worlds.unknowns[names[i]]
        )
        nonfixed_pivots = _binary_pivots(rows, nonfixed)
        if len(nonfixed_pivots) != len(pivots):
            return None, work
        pivots = nonfixed_pivots

    # Full rank on all moved axes proves each can reflect independently.
    # Otherwise the pivot orientation identifies a unique group element.
    # Either way the inequalities below retain exactly one world per orbit.
    if region is not None:
        bounds = tuple((AffineExpression(((names[pivot], 1),), 0), centers[pivot] // 2) for pivot in pivots)
        count, spent = replace(region, bounds=(*region.bounds, *bounds)).count(worlds, max_work - work)
        work += spent
    else:
        count, spent = _count_reflection_product(worlds, names, pivots, centers, max_work - work)
        work += spent
    if count is None:
        return OrbitCount("unresolved", work, population, reason="reflection representatives exceeded the proof budget"), work
    return OrbitCount("proved", work, population, count, group_order=order,
                      method="reflection_representatives", counting_terms=1), work


def _count_reflection_product(
    worlds: IntegerPossibilities, names: Sequence[str], pivots: Sequence[int], centers: Mapping[int, int],
    max_work: int,
) -> tuple[int | None, int]:
    work = 0
    domain = []
    for pivot in pivots:
        name = names[pivot]
        choices = worlds.unknowns[name]
        cost = len(choices) if isinstance(choices, frozenset) else 1
        if work + cost > max_work:
            return None, work
        work += cost
        lower = min(choices) if isinstance(choices, frozenset) else next(iter(choices))
        domain.append((name, range(lower, centers[pivot] // 2 + 1)))
    count, spent = worlds.count_product_within(tuple(domain), max_work=max_work - work)
    return count, work + spent


def count_integer_orbits(
    worlds: IntegerPossibilities,
    motion: Mapping[str, IntegerAffineCoordinate],
    *,
    max_work: int,
    max_powers: int,
    additional_generators: Sequence[Mapping[str, IntegerAffineCoordinate]] = (),
    conditions: tuple[tuple[AffineExpression, int], ...] = (),
    integer_bits: int = 4096,
) -> OrbitCount:
    """Use Burnside's identity after proving each generator preserves support."""
    if max_powers < 1:
        return OrbitCount("unresolved", 0, reason="the symmetry proof has no remaining budget")
    names = tuple(worlds.unknowns)
    identity = {name: IntegerAffineCoordinate(name, 1, 0) for name in names}
    generators = []
    work = 0
    region = _OrbitRegion(conditions, integer_bits) if conditions else None
    population = None
    if region is not None:
        population, work = region.count(worlds, max_work)
        if population is None:
            return OrbitCount("unresolved", work, reason="the measured support exceeded the affine counting fragment")
    for transform in (motion, *additional_generators):
        generator = integer_symmetry_generator(worlds, transform)
        if region is not None:
            assert population is not None
            if generator == identity or generator in generators:
                continue
            support = region.check_motion(worlds, generator, population, max_work - work)
        else:
            support = prove_integer_support_symmetry(worlds, transform, max_work=max_work - work)
            population = support.population
        work += support.work
        if support.status != "proved":
            return OrbitCount(support.status, work, population, reason=support.reason)
        if generator == identity or generator in generators:
            continue
        generators.append(generator)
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
                                                 max_work=max_work - work, max_types=max_powers, region=region)
                return replace(compressed, work=work + compressed.work)

    if len(generators) == 1 and work + 4 * len(names) <= max_work:
        work += 4 * len(names)
        periods = _signed_cycle_periods(generators[0])
        if periods is not None:
            order = lcm(*periods)
            if order > max_powers:
                compressed = _count_cyclic(worlds, generators[0], periods, order, population,
                                           max_work=max_work - work, max_types=max_powers, region=region)
                return replace(compressed, work=work + compressed.work)

    if len(generators) > 1:
        reflected, spent = _reflection_representatives(
            worlds, generators, population, max_work=max_work - work, max_powers=max_powers, region=region,
        )
        if reflected is not None:
            return replace(reflected, work=work + spent)
        work += spent

    # Walk the generated group, keeping one copy of each exact composition.
    # The worlds never participate in this search and retain their compressed form.
    elements = [identity]
    seen = {tuple(identity.values())}
    for frame in elements:
        for generator in generators:
            if work + 2 * len(names) > max_work:
                return OrbitCount("unresolved", work, population, reason="the group order exceeded the proof budget")
            work += 2 * len(names)
            image = _compose(frame, generator)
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
        count, spent, reason = _fixed_points(worlds, power, max_work=max_work - work, region=region)
        work += spent
        if count is None:
            return OrbitCount("unresolved", work, population, reason=reason)
        fixed.append(count)
    count, remainder = divmod(sum(fixed), len(fixed))
    if remainder:
        raise ArithmeticError("a finite group orbit count must be integral")
    return OrbitCount("proved", work, population, count, tuple(fixed), group_order=len(elements))
