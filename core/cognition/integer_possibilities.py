"""Exact possible worlds over integer products and their proved exclusions."""

from __future__ import annotations

import math
from bisect import bisect_right
from collections.abc import Collection, Iterable, Iterator, Mapping, Set
from dataclasses import dataclass, field
from itertools import chain
from types import MappingProxyType


@dataclass(frozen=True, slots=True)
class IntegerProgressions:
    """A finite union of progressions with disjoint integer envelopes."""

    pieces: tuple[range, ...]
    starts: tuple[int, ...] = field(init=False, repr=False, compare=False)
    count: int = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if type(self.pieces) is not tuple or not self.pieces or any(
            not isinstance(part, range) or not part or part.step <= 0 for part in self.pieces
        ):
            raise ValueError("integer progressions must be nonempty and ascending")
        if any(left[-1] >= right[0] for left, right in zip(self.pieces, self.pieces[1:])):
            raise ValueError("integer progression envelopes must be ordered and disjoint")
        object.__setattr__(self, "starts", tuple(part[0] for part in self.pieces))
        object.__setattr__(self, "count", sum(choices_size(part) for part in self.pieces))

    def __contains__(self, value: object) -> bool:
        if type(value) is not int:
            return False
        part = bisect_right(self.starts, value) - 1
        return part >= 0 and value in self.pieces[part]

    def __iter__(self) -> Iterator[int]:
        return (value for part in self.pieces for value in part)

    def __reversed__(self) -> Iterator[int]:
        return (value for part in reversed(self.pieces) for value in reversed(part))


IntegerChoices = frozenset[int] | range | IntegerProgressions
Domain = tuple[tuple[str, IntegerChoices], ...]
RetainedWorldsKey = tuple[Domain, frozenset[tuple[Domain, int]]]


def choices_size(choices: IntegerChoices) -> int:
    if isinstance(choices, IntegerProgressions):
        return choices.count
    if isinstance(choices, range):
        return max(0, (choices.stop - choices.start - 1) // choices.step + 1)
    return len(choices)


def integer_choices(values: Iterable[int]) -> IntegerChoices:
    """Normalize a nonempty integer domain without expanding a progression."""
    if isinstance(values, IntegerProgressions):
        return values
    if isinstance(values, range):
        if values:
            return values if values.step > 0 else values[::-1]
    else:
        choices = frozenset(values)
        if choices and all(type(value) is int for value in choices):
            return choices
    raise ValueError("floor inputs need named, nonempty integer domains")


def _axis_work(values: IntegerChoices) -> int:
    if isinstance(values, IntegerProgressions):
        return len(values.pieces)
    return len(values) if isinstance(values, frozenset) else 1


def _bounds(values: IntegerChoices) -> tuple[int, int]:
    if isinstance(values, IntegerProgressions):
        return values.pieces[0][0], values.pieces[-1][-1]
    if isinstance(values, range):
        first, last = values[0], values[-1]
        return (first, last) if first <= last else (last, first)
    return min(values), max(values)


def _axis_value_at(values: IntegerChoices, at: int) -> int:
    if isinstance(values, IntegerProgressions):
        for part in values.pieces:
            size = choices_size(part)
            if at < size:
                return part[at]
            at -= size
        raise IndexError(at)
    if isinstance(values, range):
        return values[at]
    return sorted(values)[at]


def _intersection_work(left: IntegerChoices, right: IntegerChoices) -> int:
    return _axis_work(left) + _axis_work(right)


def _intersect_axis(left: IntegerChoices, right: IntegerChoices) -> IntegerChoices:
    if left is right:
        return left
    if not left or not right:
        return range(0)
    if isinstance(left, IntegerProgressions) and isinstance(right, (range, IntegerProgressions)):
        rest = right.pieces if isinstance(right, IntegerProgressions) else (right,)
        out = []
        a = b = 0
        while a < len(left.pieces) and b < len(rest):
            first, second = left.pieces[a], rest[b]
            overlap = _intersect_axis(first, second)
            if isinstance(overlap, range) and overlap:
                out.append(overlap)
            elif overlap:
                value = next(iter(overlap))
                out.append(range(value, value + 1))
            if first[-1] <= second[-1]:
                a += 1
            else:
                b += 1
        return IntegerProgressions(tuple(out)) if len(out) > 1 else out[0] if out else range(0)
    if isinstance(right, IntegerProgressions) and isinstance(left, range):
        return _intersect_axis(right, left)
    if isinstance(left, IntegerProgressions):
        return frozenset(value for value in right if value in left)
    if isinstance(right, IntegerProgressions):
        return frozenset(value for value in left if value in right)
    if not isinstance(left, range):
        return frozenset(value for value in left if value in right)
    if not isinstance(right, range):
        return frozenset(value for value in right if value in left)
    lower, upper = max(left.start, right.start), min(left[-1], right[-1])
    if lower > upper:
        return range(0)
    solution = affine_congruence(left.step, right.start - left.start, right.step)
    if solution is None:
        return range(0)
    alignment, modulus = solution
    first_base = left.start + left.step * alignment
    step = left.step * modulus
    first = lower + (first_base - lower) % step
    if first > upper:
        return range(0)
    return frozenset((first,)) if first + step > upper else range(first, upper + 1, step)


def _intersection_size(left: IntegerChoices, right: IntegerChoices) -> int:
    if left is right:
        return choices_size(left)
    if isinstance(left, frozenset) and (not isinstance(right, frozenset) or len(left) <= len(right)):
        return sum(value in right for value in left)
    if isinstance(right, frozenset):
        return sum(value in left for value in right)
    return choices_size(_intersect_axis(left, right))


def affine_congruence(scale: int, target: int, modulus: int) -> tuple[int, int] | None:
    """Solve scale * value ≡ target (mod modulus) as one integer residue class."""
    common = math.gcd(scale, modulus)
    if target % common:
        return None
    period = modulus // common
    return (target // common * pow(scale // common, -1, period)) % period, period


def _affine_preimage(values: IntegerChoices, scale: int, offset: int) -> IntegerChoices:
    """Find the integer parameters whose image lies in an ascending axis."""
    if scale == 1 and offset == 0:
        return values
    if isinstance(values, frozenset):
        return frozenset((value - offset) // scale for value in values if (value - offset) % scale == 0)

    def preimage(part: range) -> range:
        first, last = (part[0], part[-1]) if scale > 0 else (part[-1], part[0])
        low, high = -((offset - first) // scale), (last - offset) // scale
        solution = affine_congruence(scale, part.start - offset, part.step)
        if solution is None:
            return range(0)
        residue, period = solution
        return range(low + (residue - low) % period, high + 1, period)

    if isinstance(values, range):
        return preimage(values)
    parts = values.pieces if scale > 0 else reversed(values.pieces)
    kept = tuple(axis for part in parts if (axis := preimage(part)))
    return IntegerProgressions(kept) if len(kept) > 1 else kept[0] if kept else range(0)


def _intersection_size_work(left: IntegerChoices, right: IntegerChoices) -> int:
    if left is right:
        return 1
    if isinstance(left, frozenset) and isinstance(right, frozenset):
        return 1 + min(len(left), len(right))
    if isinstance(right, frozenset):
        left, right = right, left
    if isinstance(left, frozenset):
        membership = len(right.pieces).bit_length() if isinstance(right, IntegerProgressions) else 1
        return 1 + len(left) * membership
    return _intersection_work(left, right)


def _intersect(left: Domain, right: Mapping[str, IntegerChoices]) -> Domain | None:
    result = []
    for name, values in left:
        if name in right:
            overlap = _intersect_axis(values, right[name])
            if not overlap:
                return None
            # A full intersection must keep the existing term's identity.
            # A range and an explicit set can describe the same integers.
            if choices_size(overlap) < choices_size(values):
                values = overlap
        result.append((name, values))
    return tuple(result)


@dataclass(frozen=True, slots=True)
class IntegerRefutation:
    domain: Domain
    because: str


@dataclass(frozen=True, slots=True)
class IntegerProjection:
    worlds: IntegerPossibilities | None
    work: int
    reason: str = ""


@dataclass(frozen=True, slots=True)
class IntegerExclusion:
    removed: int
    work: int
    reason: str = ""


class _ProjectionLimit(Exception):
    pass


def _volume(domain: Domain) -> int:
    return math.prod(choices_size(choices) for _, choices in domain)


def affine_predecessors(
    names: Iterable[str], changes: Mapping[str, tuple[int, int]], sources: Mapping[str, str],
) -> dict[str, str]:
    return {name: sources.get(name, name) for name in names if changes.get(name, (1, 0))[0]}


def _validate_affine_transition(
    names: Set[str], changes: Mapping[str, tuple[int, int]], sources: Mapping[str, str], max_work: int,
) -> None:
    if (changes.keys() | sources.keys() | set(sources.values())) - names:
        raise KeyError("the transition belongs to a different coordinate space")
    if type(max_work) is not int or max_work < 0:
        raise ValueError("transition work must be a nonnegative integer")
    if any(type(pair) is not tuple or len(pair) != 2 or any(type(value) is not int for value in pair)
           for pair in changes.values()):
        raise ValueError("affine transitions require integer scales and offsets: (scale, offset)")


class IntegerPossibilities:
    """Keep the exact remaining integer products implicitly.

    The signed products are a compact counting representation. Removing an
    arithmetic progression does not require generating each retained residue
    or each gap. If the representation would exceed the term allowance, the
    corresponding exclusion remains deferred and the previous count survives.
    """

    def __init__(self, unknowns: Mapping[str, Iterable[int]], *, max_terms: int = 1024) -> None:
        if type(max_terms) is not int or max_terms < 1 or any(type(name) is not str or not name for name in unknowns):
            raise ValueError("integer possibilities require named axes and a positive term budget")
        domain = tuple((name, integer_choices(values)) for name, values in unknowns.items())
        self._initialize(domain, max_terms)

    def _initialize(self, domain: Domain, max_terms: int) -> None:
        self._domain = domain
        self.unknowns: Mapping[str, IntegerChoices] = MappingProxyType(dict(self._domain))
        self._terms: dict[Domain, int] = {self._domain: 1}
        self._max_terms = max_terms
        self._applied: list[IntegerRefutation] = []
        self._deferred: tuple[IntegerRefutation, ...] = ()

    @property
    def refutations(self) -> tuple[IntegerRefutation, ...]:
        return tuple(self._applied)

    @property
    def deferred(self) -> tuple[IntegerRefutation, ...]:
        return self._deferred

    @property
    def term_count(self) -> int:
        return len(self._terms)

    @property
    def representation_work(self) -> int:
        """Charge one pass over the base and retained product representations."""
        return sum(1 + sum(_axis_work(values) for _, values in domain)
                   for domain in chain((self._domain,), self._terms))

    def retained_worlds_key(self) -> RetainedWorldsKey:
        """An immutable key for the actual worlds used by a proof."""
        return self._domain, frozenset(self._terms.items())

    def count(self, /, **bindings: int) -> int:
        """Count retained worlds extending a partial assignment."""
        if bindings.keys() - self.unknowns.keys():
            raise KeyError("the assignment belongs to a different possibility space")
        if any(type(value) is not int for value in bindings.values()):
            raise TypeError("integer possibilities require integer assignments")
        return sum(
            coefficient * math.prod(choices_size(values) for name, values in domain if name not in bindings)
            for domain, coefficient in self._terms.items()
            if all(name not in bindings or bindings[name] in values for name, values in domain)
        )

    def count_within(self, max_work: int, /, **bindings: int) -> tuple[int | None, int]:
        """Count under a work limit, keeping an unaffordable count distinct from zero."""
        # Every signed term retains the same axes. Cardinalities are already
        # available on each axis, and progression membership uses binary search.
        axes = len(self._domain)
        work = self.term_count * (1 + axes)
        if work > max_work:
            return None, 0
        return self.count(**bindings), work

    def count_product(self, domain: Domain) -> int:
        """Count retained worlds inside a normalized integer product."""
        count, _ = self._count_product(domain, None)
        assert count is not None
        return count

    def count_product_within(self, domain: Domain, *, max_work: int) -> tuple[int | None, int]:
        """Bound the work of a count over a normalized integer product."""
        return self._count_product(domain, max_work)

    def _count_product(self, domain: Domain, budget: int | None) -> tuple[int | None, int]:
        axes = dict(domain)
        if axes.keys() - self.unknowns.keys():
            raise KeyError("the product belongs to a different possibility space")
        work = 0
        if budget is not None:
            minimum = self.term_count * (1 + len(self._domain))
            if minimum > budget:
                return None, 0
            # The cost of a slice must not depend on the order of its
            # coordinates, including if one of them has no intersection.
            work = sum(
                1 + sum(_intersection_size_work(values, axes[name]) if name in axes else 1
                        for name, values in product)
                for product in self._terms
            )
            if work > budget:
                return None, minimum
        count = 0
        for product, coefficient in self._terms.items():
            volume = 1
            for name, values in product:
                other = axes.get(name)
                volume *= choices_size(values) if other is None else _intersection_size(values, other)
                if not volume:
                    break
            count += coefficient * volume
        return count, work

    def rank_within(self, point: Mapping[str, int], *, max_work: int) -> tuple[int | None, int]:
        """Count retained assignments before a retained point, in sorted axis order."""
        if point.keys() != self.unknowns.keys() or any(type(value) is not int for value in point.values()):
            raise ValueError("ranking requires one integer for each state coordinate")
        present, work = self.count_within(max_work, **point)
        if not present:
            return None, work
        rank = 0
        prefix: dict[str, IntegerChoices] = {}
        for name, values in sorted(self.unknowns.items()):
            cost = _axis_work(values)
            if work + cost > max_work:
                return None, work
            work += cost
            value = point[name]
            low, _ = _bounds(values)
            if low < value:
                prefix[name] = range(low, value)
                count, spent = self.count_product_within(tuple(prefix.items()), max_work=max_work - work)
                work += spent
                if count is None:
                    return None, work
                rank += count
            prefix[name] = frozenset((value,))
        return rank, work

    def witness_product_within(
        self, domain: Domain, *, max_work: int, ordinal: int | None = None,
    ) -> tuple[dict[str, int] | None, int]:
        """Select a retained point by exact slice counts. An ordinal uses sorted axes."""
        candidates = {**self.unknowns, **dict(domain)}
        rank = 0
        if ordinal is not None:
            if type(ordinal) is not int or ordinal < 0:
                raise ValueError("a retained position needs a nonnegative integer index")
            candidates = dict(sorted(candidates.items()))
            rank = ordinal
            if not domain and self._terms == {self._domain: 1}:
                cost = sum(
                    1 + (_axis_work(values) * len(values).bit_length()
                         if isinstance(values, frozenset) else _axis_work(values))
                    for values in candidates.values()
                )
                if cost > max_work:
                    return None, 0
                witness = {}
                for name, values in reversed(candidates.items()):
                    rank, coordinate = divmod(rank, choices_size(values))
                    witness[name] = _axis_value_at(values, coordinate)
                return (None if rank else witness), cost
        population, work = self.count_product_within(tuple(candidates.items()), max_work=max_work)
        if population is None or rank >= population:
            return None, work
        witness = {}
        for name, values in candidates.items():
            cost = _axis_work(values)
            if work + cost > max_work:
                return None, work
            work += cost
            low, high = _bounds(values)
            if low < high:
                candidates[name] = frozenset({low})
                found, spent = self.count_product_within(tuple(candidates.items()), max_work=max_work - work)
                work += spent
                if found is None:
                    return None, work
                if rank < found:
                    high = low
                else:
                    rank -= found
                    low += 1
            while low < high:
                if work + cost > max_work:
                    return None, work
                work += cost
                middle = (low + high) // 2
                candidates[name] = _intersect_axis(values, range(low, middle + 1))
                found, spent = self.count_product_within(tuple(candidates.items()), max_work=max_work - work)
                work += spent
                if found is None:
                    return None, work
                if rank < found:
                    high = middle
                else:
                    rank -= found
                    low = middle + 1
            candidates[name] = frozenset({low})
            witness[name] = low
        return witness, work


    def intersection_count(self, other: IntegerPossibilities, *, max_work: int) -> tuple[int | None, int]:
        """Count common retained worlds using signed products under a shared budget."""
        if self.unknowns.keys() != other.unknowns.keys():
            raise ValueError("possibility intersection requires the same axes")
        used = count = 0
        if self.term_count * other.term_count > max_work:
            return None, used
        for right, right_weight in other._terms.items():
            axes = dict(right)
            for left, left_weight in self._terms.items():
                cost = 1 + sum(_intersection_work(values, axes[name]) for name, values in left)
                if used + cost > max_work:
                    return None, used
                used += cost
                intersection = _intersect(left, axes)
                if intersection is not None:
                    count += left_weight * right_weight * math.prod(choices_size(values) for _, values in intersection)
        return count, used

    def intersect_within(self, other: IntegerPossibilities, *, max_work: int) -> IntegerProjection:
        """Retain the pointwise intersection of two signed supports for later queries."""
        if self.unknowns.keys() != other.unknowns.keys():
            raise ValueError("possibility intersection requires the same axes")
        max_terms = min(self._max_terms, other._max_terms)
        terms: dict[Domain, int] = {}
        work = 1 + len(self._domain)
        if work + self.term_count * other.term_count > max_work:
            return IntegerProjection(None, 0, "support intersection exceeded its work budget")
        for right, right_weight in other._terms.items():
            axes = dict(right)
            for left, left_weight in self._terms.items():
                cost = 1 + sum(_intersection_work(values, axes[name]) for name, values in left)
                if work + cost > max_work:
                    return IntegerProjection(None, work, "support intersection exceeded its work budget")
                work += cost
                shared = _intersect(left, axes)
                if shared is None:
                    continue
                weight = terms.get(shared, 0) + left_weight * right_weight
                if weight:
                    terms[shared] = weight
                    if len(terms) > max_terms:
                        return IntegerProjection(None, work, "support intersection exceeded its term budget")
                else:
                    terms.pop(shared, None)
        retained = IntegerPossibilities.__new__(IntegerPossibilities)
        retained._initialize(self._domain, max_terms)
        retained._terms = terms
        return IntegerProjection(retained, work)

    def combine_within(self, other: IntegerPossibilities, *, union: bool, max_work: int) -> IntegerProjection:
        """Form a union or subtract another support using their shared indicator."""
        if self._domain != other._domain:
            raise ValueError("support combination requires the same enclosing product")
        if self._terms == other._terms and union:
            return IntegerProjection(self, 0)
        overlap = self.intersect_within(other, max_work=max_work)
        if overlap.worlds is None:
            return overlap
        work = overlap.work + self.representation_work + overlap.worlds.representation_work
        if union:
            work += other.representation_work
        if work > max_work:
            return IntegerProjection(None, overlap.work, "support combination exceeded its work budget")

        terms = self._terms.copy()
        if union:
            for domain, weight in other._terms.items():
                terms[domain] = terms.get(domain, 0) + weight
        for domain, weight in overlap.worlds._terms.items():
            terms[domain] = terms.get(domain, 0) - weight
        terms = {domain: weight for domain, weight in terms.items() if weight}
        max_terms = min(self._max_terms, other._max_terms)
        if len(terms) > max_terms:
            return IntegerProjection(None, work, "support combination exceeded its term budget")
        retained = IntegerPossibilities.__new__(IntegerPossibilities)
        retained._initialize(self._domain, max_terms)
        retained._terms = terms
        return IntegerProjection(retained, work)

    def conditioned(self, bindings: Mapping[str, int]) -> IntegerPossibilities:
        """Read a new exact possibility space conditioned on observed values."""
        if bindings.keys() - self.unknowns.keys():
            raise KeyError("the assignment belongs to a different possibility space")
        if any(type(value) is not int or value not in self.unknowns[name] for name, value in bindings.items()):
            raise ValueError("conditioning requires observed values within the initial integer domains")
        fixed = {name: frozenset((value,)) for name, value in bindings.items()}
        domain = tuple((name, fixed.get(name, values)) for name, values in self._domain)
        conditioned = IntegerPossibilities.__new__(IntegerPossibilities)
        conditioned._initialize(domain, self._max_terms)
        if not fixed:
            conditioned._terms = self._terms.copy()
        else:
            terms: dict[Domain, int] = {}
            for product, coefficient in self._terms.items():
                if any(name in bindings and bindings[name] not in values for name, values in product):
                    continue
                # A fixed coordinate is a membership test. Only replace it
                # if it narrows the term, retaining the identity of singletons.
                intersection = tuple(
                    (name, fixed[name] if name in fixed and choices_size(values) > 1 else values)
                    for name, values in product
                )
                terms[intersection] = terms.get(intersection, 0) + coefficient
            conditioned._terms = {term: coefficient for term, coefficient in terms.items() if coefficient}
        conditioned._applied = self._applied.copy()
        conditioned._deferred = self._deferred
        return conditioned

    def conditioned_within(
        self, bindings: Mapping[str, int], *, max_work: int,
    ) -> tuple[IntegerPossibilities | None, int]:
        """Keep a snapshot only when the caller can pay for its representation."""
        axes = len(self._domain)
        work = 1 + axes + len(self._applied) + self.term_count * (1 + (axes if bindings else 0))
        if work > max_work:
            return None, 0
        return self.conditioned(bindings), work

    def restrict_product_within(
        self, axes: Mapping[str, IntegerChoices], *, max_work: int, keep_envelope: bool = False,
    ) -> IntegerProjection:
        """Restrict the signed support and the evaluator's enclosing product together."""
        if axes.keys() - self.unknowns.keys():
            raise ValueError("the restriction refers to undeclared state fields")
        cost = 1 + len(self._domain) + sum(_intersection_work(self.unknowns[name], values)
                                           for name, values in axes.items())
        if cost > max_work:
            return IntegerProjection(None, 0, "product restriction exhausted its work budget")
        base = _intersect(self._domain, axes)
        cells = () if base is None else (tuple(axes.items()),)
        result = self._retain_disjoint_products(cells, max_work=max_work - cost)
        if result.worlds is not None and base is not None and not keep_envelope:
            result.worlds._domain = base
            result.worlds.unknowns = MappingProxyType(dict(base))
        return IntegerProjection(result.worlds, cost + result.work, result.reason)

    def retain_points_within(
        self, points: Collection[tuple[int, ...]], *, max_work: int,
    ) -> IntegerProjection:
        """Restrict to distinct complete assignments in the envelope's axis order."""
        work = len(points) * (1 + len(self.unknowns))
        if work > max_work:
            return IntegerProjection(None, 0, "point selection exhausted its work budget")
        cells = (
            tuple((name, frozenset((value,))) for name, value in zip(self.unknowns, point, strict=True))
            for point in dict.fromkeys(points)
        )
        result = self._retain_disjoint_products(cells, max_work=max_work - work)
        return IntegerProjection(result.worlds, result.work + work, result.reason)

    def _retain_disjoint_products(self, cells: Iterable[Domain], *, max_work: int) -> IntegerProjection:
        """Intersect with disjoint cells from a verified partition of this state."""
        terms: dict[Domain, int] = {}
        work = 0
        for cell in cells:
            axes = dict(cell)
            if axes.keys() - self.unknowns.keys():
                raise ValueError("the restriction refers to undeclared state fields")
            for product, coefficient in self._terms.items():
                cost = 1 + sum(_intersection_work(values, axes[name]) for name, values in product if name in axes)
                if work + cost > max_work:
                    return IntegerProjection(None, work, "measurement restriction exhausted its work budget")
                work += cost
                intersection = _intersect(product, axes)
                if intersection is not None:
                    terms[intersection] = terms.get(intersection, 0) + coefficient
                    if not terms[intersection]:
                        del terms[intersection]
            if len(terms) > self._max_terms:
                return IntegerProjection(None, work, "measurement restriction exhausted its representation budget")
        retained = IntegerPossibilities(self.unknowns, max_terms=self._max_terms)
        retained._terms = terms
        retained._applied = self._applied.copy()
        retained._deferred = self._deferred
        return IntegerProjection(retained, work)

    def project(self, keep: Iterable[str], *, max_work: int) -> IntegerProjection:
        """Count each surviving projected assignment once, irrespective of its predecessors."""
        retained = frozenset(keep)
        if retained - self.unknowns.keys():
            raise KeyError("projection belongs to a different possibility space")
        if type(max_work) is not int or max_work < 0:
            raise ValueError("projection work must be a nonnegative integer")
        base = tuple((name, values) for name, values in self._domain if name in retained)
        work = 0

        def spend(cost: int) -> None:
            nonlocal work
            if work + cost > max_work:
                raise _ProjectionLimit("projection work budget exhausted")
            work += cost

        def complete(terms: dict[Domain, int]) -> IntegerProjection:
            image = IntegerPossibilities(dict(base), max_terms=self._max_terms)
            image._terms = terms
            return IntegerProjection(image, work)

        def intersection(left: Domain, right: dict[str, IntegerChoices]) -> Domain | None:
            spend(1 + sum(_intersection_work(values, right[name]) for name, values in left))
            return _intersect(left, right)

        # Integrating the dropped coordinates gives the number of predecessors
        # of each retained assignment. This function can exceed one.
        try:
            spend(1 + len(self._domain))
            marginal: dict[Domain, int] = {}
            for domain, coefficient in self._terms.items():
                spend(1 + sum(_axis_work(values) for _, values in domain))
                key = tuple((name, values) for name, values in domain if name in retained)
                count = coefficient * math.prod(choices_size(values) for name, values in domain if name not in retained)
                marginal[key] = marginal.get(key, 0) + count
            universal = marginal.get(base, 0)
            other = [weight for domain, weight in marginal.items() if domain != base]
            if universal + sum(min(0, weight) for weight in other) > 0:
                return complete({base: 1})
            if universal + sum(max(0, weight) for weight in other) <= 0:
                return complete({})

            # Every assignment's tightest containing rectangle is an
            # intersection of the marginal supports. Equal rectangles can
            # arise from different progression decompositions.
            volumes = {base: _volume(base)}
            by_volume: dict[int, list[Domain]] = {volumes[base]: [base]}

            def admit(domain: Domain) -> Domain:
                spend(1 + len(domain))
                if domain in volumes:
                    return domain
                size = _volume(domain)
                axes = dict(domain)
                for prior in by_volume.get(size, ()):
                    meet = intersection(prior, axes)
                    if meet is not None and _volume(meet) == size:
                        return prior
                if len(volumes) >= self._max_terms:
                    raise _ProjectionLimit("projection intersection budget exhausted")
                volumes[domain] = size
                by_volume.setdefault(size, []).append(domain)
                return domain

            weights = {base: universal}
            for domain, coefficient in marginal.items():
                if domain == base or not coefficient:
                    continue
                spend(len(volumes))
                earlier = tuple(volumes)
                key = admit(domain)
                weights[key] = weights.get(key, 0) + coefficient
                axes = dict(key)
                for prior in earlier:
                    meet = intersection(prior, axes)
                    if meet is not None:
                        admit(meet)

            spend(len(volumes) * max(1, len(volumes).bit_length()))
            ordered = sorted(volumes, key=volumes.__getitem__, reverse=True)
            result: dict[Domain, int] = {}
            for index, domain in enumerate(ordered):
                spend(index)
                axes = dict(domain)
                fiber_size = weights.get(domain, 0)
                covered = 0
                for superset in ordered[:index]:
                    if volumes[superset] == volumes[domain]:
                        continue
                    meet = intersection(superset, axes)
                    if meet is not None and _volume(meet) == volumes[domain]:
                        fiber_size += weights.get(superset, 0)
                        covered += result.get(superset, 0)
                # Larger supports already contribute on this cell. Add only
                # the difference from the desired Boolean membership.
                adjustment = int(fiber_size > 0) - covered
                if adjustment:
                    result[domain] = adjustment
            return complete(result)
        except _ProjectionLimit as exc:
            return IntegerProjection(None, work, str(exc))

    def transition_affine(
        self, changes: Mapping[str, tuple[int, int]], *, max_work: int,
        sources: Mapping[str, str] | None = None,
    ) -> IntegerProjection:
        """Apply simultaneous affine routing from distinct predecessor axes."""
        sources = {} if sources is None else sources
        _validate_affine_transition(self.unknowns.keys(), changes, sources, max_work)
        fixed = {name: frozenset((offset,)) for name, (scale, offset) in changes.items() if not scale}
        predecessors = affine_predecessors(self.unknowns, changes, sources)
        used = set(predecessors.values())
        if len(used) != len(predecessors):
            return IntegerProjection(None, 0, "multiple outputs depend on one predecessor axis")
        movable = {predecessors[name]: move for name, move in changes.items() if name not in fixed}
        source, work = self, 0
        if used != self.unknowns.keys():
            projection = self.project(used, max_work=max_work)
            if projection.worlds is None:
                return projection
            source, work = projection.worlds, projection.work
        renamed = sum(name != predecessor for name, predecessor in predecessors.items())
        domains = chain((source._domain,), source._terms,
                        (refutation.domain for refutation in chain(source._applied, source._deferred)))
        for domain in domains:
            cost = 1 + len(fixed) + renamed + sum(_axis_work(values) for _, values in domain)
            if work + cost > max_work:
                return IntegerProjection(None, work, "transition work budget exhausted")
            work += cost
        moved = source.affine_image(movable)
        if not fixed and not renamed:
            return IntegerProjection(moved, work)
        names = tuple(self.unknowns)

        def restore(domain: Domain) -> Domain:
            axes = dict(domain)
            return tuple((name, fixed[name] if name in fixed else axes[predecessors[name]]) for name in names)

        image = IntegerPossibilities(dict(restore(moved._domain)), max_terms=self._max_terms)
        image._terms = {restore(domain): coefficient for domain, coefficient in moved._terms.items()}
        image._applied = [IntegerRefutation(restore(cut.domain), cut.because) for cut in moved._applied]
        image._deferred = tuple(IntegerRefutation(restore(cut.domain), cut.because) for cut in moved._deferred)
        return IntegerProjection(image, work)

    def pullback_affine(
        self, coordinates: Mapping[str, IntegerAffineCoordinate], *, max_work: int,
        parameter_space: Mapping[str, IntegerChoices] | None = None,
    ) -> IntegerProjection:
        """Restrict to an integer lattice described by unary affine coordinates.

        Parameters absent from the map retain their declared domains when
        parameter_space is supplied. Substitution preserves each indicator.
        """
        if coordinates.keys() != self.unknowns.keys():
            raise ValueError("the lattice must describe each source coordinate")
        if type(max_work) is not int or max_work < 0:
            raise ValueError("lattice pullback work must be a nonnegative integer")
        if any((coordinate.source is None) != (coordinate.scale == 0) for coordinate in coordinates.values()):
            raise ValueError("each lattice coordinate must be constant or depend injectively on one parameter")
        if parameter_space is not None and any(
            coordinate.source is not None and coordinate.source not in parameter_space for coordinate in coordinates.values()
        ):
            raise ValueError("the preimage map reads an undeclared parameter")
        work = 0

        def spend(cost: int) -> None:
            nonlocal work
            if work + cost > max_work:
                raise _ProjectionLimit("lattice pullback exhausted the computation budget")
            work += cost

        def pullback(domain: Domain) -> Domain | None:
            result = dict(parameter_space or {})
            for name, axis in domain:
                spend(1 + _axis_work(axis))
                coordinate = coordinates[name]
                if coordinate.source is None:
                    if coordinate.offset not in axis:
                        return None
                    continue
                parameter = coordinate.source
                preimage = _affine_preimage(axis, coordinate.scale, coordinate.offset)
                if not preimage:
                    return None
                if parameter in result:
                    spend(_intersection_work(result[parameter], preimage))
                    preimage = _intersect_axis(result[parameter], preimage)
                    if not preimage:
                        return None
                result[parameter] = preimage
            return tuple(sorted(result.items()))

        try:
            if parameter_space is not None:
                spend(sum(1 + _axis_work(axis) for axis in parameter_space.values()))
            base = pullback(self._domain)
            envelope = base if base is not None else (parameter_space or {})
            retained = IntegerPossibilities(dict(envelope), max_terms=self._max_terms)
            terms: dict[Domain, int] = {}
            if base is not None:
                for domain, weight in self._terms.items():
                    spend(1)
                    key = base if domain is self._domain else pullback(domain)
                    if key is not None:
                        terms[key] = terms.get(key, 0) + weight
            retained._terms = {domain: weight for domain, weight in terms.items() if weight}
            return IntegerProjection(retained, work)
        except _ProjectionLimit as exc:
            return IntegerProjection(None, work, str(exc))

    def affine_image(self, changes: Mapping[str, tuple[int, int]]) -> IntegerPossibilities:
        """Move each changed axis by `scale * value + offset`, preserving exact counts.

        The caller supplies the transition. A nonzero integer scale makes
        each axis injective, so weights and refutations can move through it
        without collisions. All other axes keep their existing values.
        """
        if changes.keys() - self.unknowns.keys():
            raise KeyError("the transition belongs to a different possibility space")
        if any(
            type(pair) is not tuple or len(pair) != 2 or any(type(value) is not int for value in pair) or pair[0] == 0
            for pair in changes.values()
        ):
            raise ValueError("affine transitions require a nonzero integer scale and an integer offset")

        def image(domain: Domain) -> Domain:
            mapped = []
            for name, values in domain:
                change = changes.get(name)
                if change is None:
                    mapped.append((name, values))
                    continue
                scale, offset = change
                def transform(part: range) -> range:
                    step = part.step * scale
                    first, last = part.start * scale + offset, part[-1] * scale + offset
                    result = range(first, last + step, step)
                    return result if scale > 0 else result[::-1]

                if isinstance(values, IntegerProgressions):
                    parts = values.pieces if scale > 0 else reversed(values.pieces)
                    moved = IntegerProgressions(tuple(transform(part) for part in parts))
                elif isinstance(values, range):
                    moved = transform(values)
                else:
                    moved = frozenset(value * scale + offset for value in values)
                mapped.append((name, moved))
            return tuple(mapped)

        advanced = IntegerPossibilities(dict(image(self._domain)), max_terms=self._max_terms)
        advanced._terms = {image(domain): coefficient for domain, coefficient in self._terms.items()}
        advanced._applied = [IntegerRefutation(image(cut.domain), cut.because) for cut in self._applied]
        advanced._deferred = tuple(IntegerRefutation(image(cut.domain), cut.because) for cut in self._deferred)
        return advanced

    def _one_refutation(self, axes: Mapping[str, Iterable[int]], reason: str) -> IntegerRefutation | None:
        if axes.keys() - self.unknowns.keys():
            raise KeyError("the refutation belongs to a different possibility space")
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("a refutation needs its evidence")
        overlap = _intersect(self._domain, {name: integer_choices(values) for name, values in axes.items()})
        return IntegerRefutation(overlap, reason) if overlap is not None else None

    def _subtract(self, refutation: IntegerRefutation) -> int | None:
        axes = dict(refutation.domain)
        revised = self._terms.copy()
        removed = 0
        for term, coefficient in self._terms.items():
            intersection = _intersect(term, axes)
            if intersection is None:
                continue
            removed += coefficient * _volume(intersection)
            revised[intersection] = revised.get(intersection, 0) - coefficient
            if not revised[intersection]:
                del revised[intersection]
        if len(revised) > self._max_terms:
            return None
        self._terms = revised
        if refutation not in self._applied:
            self._applied.append(refutation)
        return removed

    def exclude_product_within(self, cell: Domain, reason: str, *, max_work: int) -> IntegerExclusion:
        """Apply one already normalized cut if the caller can pay for its representation."""
        axes = dict(cell)
        # Charge the envelope and every signed term before constructing an
        # intersection. Progressions are charged by pieces, not cardinality.
        work = self.representation_work + (1 + self.term_count) * sum(_axis_work(axis) for axis in axes.values())
        if work > max_work:
            return IntegerExclusion(0, 0, "the refutation exceeded the work budget")
        refutation = self._one_refutation(axes, reason)
        if refutation is None:
            return IntegerExclusion(0, work)
        removed = self._subtract(refutation)
        if removed is None:
            return IntegerExclusion(0, work, "the refutation exceeded the representation budget")
        self._deferred = tuple(item for item in self._deferred if item != refutation)
        return IntegerExclusion(removed, work)

    def exclude_products(self, exclusions: Iterable[tuple[Mapping[str, Iterable[int]], str]]) -> int:
        """Apply proved exclusions only, preserving unsupported and deferred worlds."""
        pending = [refutation for axes, reason in exclusions
                   if (refutation := self._one_refutation(axes, reason)) is not None]
        deferred = dict.fromkeys(self._deferred)
        total = 0
        for refutation in pending:
            removed = self._subtract(refutation)
            if removed is None:
                deferred[refutation] = None
                continue
            total += removed
            deferred.pop(refutation, None)
        self._deferred = tuple(deferred)
        return total


@dataclass(frozen=True, slots=True)
class IntegerAffineCoordinate:
    source: str | None
    scale: int
    offset: int

    def then(self, scale: int, offset: int) -> IntegerAffineCoordinate:
        composed_scale = self.scale * scale
        return IntegerAffineCoordinate(self.source if composed_scale else None, composed_scale,
                                       self.offset * scale + offset)


@dataclass(frozen=True, slots=True)
class IntegerAffineFrame:
    """A joint state where several visible coordinates can share a free axis.

    Every retained free axis appears in at least one injective coordinate, so
    counting the retained tuples of free axes counts distinct visible states.
    """

    worlds: IntegerPossibilities
    coordinates: Mapping[str, IntegerAffineCoordinate]

    @classmethod
    def from_worlds(cls, worlds: IntegerPossibilities) -> IntegerAffineFrame:
        return cls(worlds, MappingProxyType({name: IntegerAffineCoordinate(name, 1, 0) for name in worlds.unknowns}))

    def advance(
        self, changes: Mapping[str, tuple[int, int]], sources: Mapping[str, str], *, max_work: int,
    ) -> tuple[IntegerAffineFrame | None, int, str]:
        _validate_affine_transition(self.coordinates.keys(), changes, sources, max_work)
        work = 1 + 3 * len(self.coordinates)
        if work > max_work:
            return None, 0, "coordinate composition exceeded the computation budget"
        coordinates = {
            name: self.coordinates[sources.get(name, name)].then(*changes.get(name, (1, 0)))
            for name in self.coordinates
        }
        used = {axis.source for axis in coordinates.values() if axis.source is not None}
        worlds = self.worlds
        if used != worlds.unknowns.keys():
            projected = worlds.project(used, max_work=max_work - work)
            work += projected.work
            if projected.worlds is None:
                return None, work, projected.reason
            worlds = projected.worlds
        return IntegerAffineFrame(worlds, MappingProxyType(coordinates)), work, ""

    def observation_bindings(self, observed: Mapping[str, int]) -> dict[str, int] | None:
        bound: dict[str, int] = {}
        for name, observed_value in observed.items():
            axis = self.coordinates[name]
            if axis.source is None:
                if observed_value != axis.offset:
                    return None
                continue
            value, remainder = divmod(observed_value - axis.offset, axis.scale)
            if remainder or (axis.source in bound and bound[axis.source] != value):
                return None
            bound[axis.source] = value
        return bound
