"""Derive finite integer ranges from exact constraints and replay the original system."""
from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from core.reasoning.linear_arithmetic import LinConstraint
from core.reasoning.numbers_that_fit import NoOneValueError, Told, _bounded_substitution, _holds


@dataclass
class Bounds:
    low: int | None = None
    high: int | None = None

    def restrict(self, value: int, *, upper: bool) -> bool:
        prior = self.high if upper else self.low
        tightened = prior is None or (value < prior if upper else value > prior)
        if tightened:
            if upper:
                self.high = value
            else:
                self.low = value
        return tightened

    @property
    def empty(self) -> bool:
        return self.low is not None and self.high is not None and self.low > self.high


def _fraction(value: Any) -> Fraction:
    if type(value) is int:
        exact = Fraction(value)
    elif getattr(value, "is_Rational", False):
        exact = Fraction(int(value.p), int(value.q))
    else:
        raise NoOneValueError("nonrational range endpoint or coefficient")
    if max(exact.numerator.bit_length(), exact.denominator.bit_length()) > 256:
        raise NoOneValueError("range coefficient outside the proof budget")
    return exact


def _factor_support(row: Any) -> tuple[Any, Any, set[tuple[int, int]]] | None:
    """Joint integer support for a relation bilinear in integer powers.

    In coordinates u = x**m and v = y**n the primitive numerator has
    form Auv + Bu + Cv + D. Every solution gives signed factors of
    BC-AD. Pull each factor pair back through the exact integer powers
    before keeping the joint assignment. The original relation stays in
    the solver for replay.
    """
    import sympy as sp

    if not isinstance(row, sp.Eq) or len(row.free_symbols) != 2:
        return None
    x, y = sorted(row.free_symbols, key=sp.default_sort_key)
    difference = row.lhs - row.rhs
    if (difference.count_ops() > 48 or any(not term.exp.is_Integer or abs(term.exp) > 8
                                            for term in difference.atoms(sp.Pow))):
        return None
    numerator, _ = sp.together(difference).as_numer_denom()
    if not numerator.is_polynomial(x, y):
        return None
    poly = sp.Poly(numerator, x, y)
    m, n = poly.degree_list()
    if not 1 <= m <= 8 or not 1 <= n <= 8 or not all(c.is_Rational for c in poly.coeffs()):
        return None
    if any(i not in (0, m) or j not in (0, n) for i, j in poly.monoms()):
        return None
    _, whole = poly.clear_denoms(convert=True)
    _, primitive = whole.primitive()
    a, b, c, d = (int(primitive.coeff_monomial(term)) for term in ((m, n), (m, 0), (0, n), (0, 0)))
    product = b*c - a*d
    if not a or not product or abs(product) > 10**8:
        return None
    supported: set[tuple[int, int]] = set()
    for div in range(1, math.isqrt(abs(product)) + 1):
        if product % div:
            continue
        for first in (div, -div, product // div, -product // div):
            second = product // first
            if (first - c) % a == 0 and (second - b) % a == 0:
                left = _integer_preimages((first - c) // a, m)
                right = _integer_preimages((second - b) // a, n)
                supported.update(itertools.product(left, right))
    return x, y, supported


def _integer_preimages(value: int, exponent: int) -> tuple[int, ...]:
    """Invert a positive power over the integers without approximations."""
    import sympy as sp

    if exponent == 1:
        return (value,)
    if value < 0 and exponent % 2 == 0:
        return ()
    root, exact = sp.integer_nthroot(abs(value), exponent)
    if not exact:
        return ()
    if value < 0:
        return (-root,)
    return (-root, root) if root and exponent % 2 == 0 else (root,)


def _linked_assignments(
    domains: dict[int, Sequence[int]],
    supports: dict[tuple[int, int], set[tuple[int, int]]],
    cost: int,
) -> list[dict[int, int]] | None:
    """Intersect pair relations before widening to whole assignments.

    Work is bounded by the number of assignments actually inspected.
    This avoids charging for the Cartesian product of two linked domains.
    """
    parents: dict[tuple[int, int], dict[int, set[int]]] = {}
    for (left, right), entries in supports.items():
        if left not in domains or right not in domains:
            continue
        for a, b in entries:
            parents.setdefault((left, right), {}).setdefault(a, set()).add(b)
            parents.setdefault((right, left), {}).setdefault(b, set()).add(a)
    if not parents:
        return None
    order = sorted(domains, key=lambda axis: (len(domains[axis]), axis))
    frontier: list[dict[int, int]] = [{}]
    checked = 0
    for index, axis in enumerate(order):
        linked = [(p, parents[p, axis]) for p in order[:index] if (p, axis) in parents]
        steps = []
        for point in frontier:
            allowed = domains[axis]
            if linked:
                choices = [mapping.get(point[parent], set()) for parent, mapping in linked]
                allowed = tuple(v for v in set.intersection(*choices) if v in allowed)
            checked += len(allowed)
            if checked > 16_384:
                raise NoOneValueError("joint support exceeds the proof budget")
            steps.extend({**point, axis: value} for value in allowed)
        frontier = steps
    if len(frontier) > 4096 or len(frontier) * max(cost, 1) > 65_536:
        raise NoOneValueError("joint support exceeds the replay budget")
    return frontier


def _restrict(bounds: dict[str, Bounds], rows: Sequence[LinConstraint]) -> None:
    """Each bound uses a lower bound on the sum of all other terms in a row."""
    for _ in range(24):
        changed = False
        for row in rows:
            lower = {}
            for name, coefficient in row.coeffs:
                axis = bounds[name]
                endpoint = axis.low if coefficient > 0 else axis.high
                lower[name] = None if endpoint is None else coefficient * endpoint
            for name, scale in row.coeffs:
                terms = [value for other, value in lower.items() if other != name]
                if any(value is None for value in terms):
                    continue
                threshold = (row.rhs - sum(terms, Fraction())) / scale
                if scale > 0:
                    endpoint = math.ceil(threshold) - 1 if row.strict else math.floor(threshold)
                else:
                    endpoint = math.floor(threshold) + 1 if row.strict else math.ceil(threshold)
                changed |= bounds[name].restrict(endpoint, upper=scale > 0)
            if any(axis.empty for axis in bounds.values()):
                return
        if not changed:
            return


def _power_bounds(difference: Any, strict: bool, axes: dict[Any, Bounds]) -> bool:
    """Enclose coordinates of a sum of nonnegative monomials bounded above.

    For each monomial all other summands cost at least their minima. In
    the product, divide only by proved positive lower bounds. An even
    power needs no sign assumption. An odd one needs a known half-line.
    False proves an empty interval. Unsupported rows leave bounds intact.
    """
    import sympy as sp

    terms = []
    room = Fraction()
    for term in sp.Add.make_args(difference):
        scalar, factors = term.as_coeff_mul()
        coefficient = _fraction(scalar)
        if not factors:
            room -= coefficient
            continue
        powers = []
        for factor in factors:
            symbol, exponent = factor.as_base_exp()
            if symbol not in axes or not exponent.is_Integer or not 1 <= exponent <= 32:
                return True
            bound = axes[symbol]
            if bound.low is not None and bound.low >= 0:
                floor = bound.low
            elif bound.high is not None and bound.high <= 0:
                floor = -bound.high
                if exponent % 2:
                    coefficient = -coefficient
            elif exponent % 2:
                return True
            else:
                floor = 0
            if floor.bit_length() > 256:
                return True
            powers.append((symbol, int(exponent), floor ** int(exponent)))
        if coefficient <= 0:
            return True
        minimum = coefficient * math.prod(amount for _, _, amount in powers)
        terms.append((coefficient, powers, minimum))
        room -= minimum
    if room < 0 or strict and not room:
        return False
    for coefficient, powers, minimum in terms:
        for letter, degree, _ in powers:
            scale = coefficient * math.prod(v for x, _, v in powers if x != letter)
            if not scale:
                continue
            limit = (room + minimum) / scale
            maximum = math.ceil(limit) - 1 if strict else math.floor(limit)
            endpoint, _ = sp.integer_nthroot(maximum, degree)
            axes[letter].restrict(endpoint, upper=True)
            axes[letter].restrict(-endpoint, upper=False)
    return True


def bounded_integer_points(
    told: Told, letters: Sequence[Any], *, targets: Sequence[Any] = (), require_fraction: bool = False,
) -> list[dict[Any, Any]] | None:
    """Return the complete bounded integer solution set, if it fits the work budget."""
    import sympy as sp
    from sympy.solvers.solveset import NonlinearError

    if not 1 <= len(told.things) <= 8 or len(told.relations) > 24 or told.functions:
        return None
    if not told.relations and not any(domain.tests for domain in told.things.values()) and not told.tests:
        return None
    axes = tuple(sorted(told.things, key=sp.default_sort_key))
    labels = tuple(str(i) for i in range(len(axes)))
    domains = [told.things[letter] for letter in axes]
    if not all(domain.whole for domain in domains):
        return None
    linked = [domain.goes_into for domain in domains if domain.goes_into is not None and type(domain.goes_into) is not int]
    used = set(letters).union(*(row.free_symbols for row in told.relations), *(keys for keys, _ in told.tests),
                             *(term.free_symbols for term in (*linked, *targets)))
    if not used.issubset(axes):
        return None

    equalities = []
    projections: dict[Any, set[int]] = {}
    supports: dict[tuple[int, int], set[tuple[int, int]]] = {}
    cleared = set()
    restrictions = []
    nonlinear = []
    try:
        cost = sum(map(_bounded_substitution, (*told.relations, *linked, *targets)))
        limits = {}
        for label, domain in zip(labels, domains, strict=True):
            limits[label] = Bounds(math.ceil(_fraction(domain.low)) if domain.low is not None else None,
                                   math.floor(_fraction(domain.high)) if domain.high is not None else None)
            if domain.listed is not None:
                if not domain.listed:
                    return []
                limits[label].restrict(math.ceil(min(map(_fraction, domain.listed))), upper=False)
                limits[label].restrict(math.floor(max(map(_fraction, domain.listed))), upper=True)
        from core.reasoning.integer_fraction_support import fraction_support

        for label, letter, domain in zip(labels, axes, domains, strict=True):
            tests = (*domain.tests, *(test for keys, test in told.tests if keys == {letter}))
            if len(tests) > 24:
                return None
            for test in tests:
                support = fraction_support(test, letter)
                if support is None:
                    continue
                allowed = projections[letter] = projections.get(letter, support) & support
                if not allowed:
                    return []
                limits[label].restrict(min(allowed), upper=False)
                limits[label].restrict(max(allowed), upper=True)
        if require_fraction and not projections:
            return None
        for row in told.relations:
            if not isinstance(row, (sp.Eq, sp.Le, sp.Ge, sp.Lt, sp.Gt)):
                continue
            direction = (1, -1) if isinstance(row, sp.Eq) else (1,) if isinstance(row, (sp.Le, sp.Lt)) else (-1,)
            try:
                matrix, constant = sp.linear_eq_to_matrix([row.lhs - row.rhs], axes)
            except NonlinearError:
                if (factor := _factor_support(row)) is not None:
                    cleared.add(row)
                    left, right, pairs = factor
                    pair = axes.index(left), axes.index(right)
                    entries = supports[pair] = supports.get(pair, pairs) & pairs
                    if not entries:
                        return []
                    for i, name in enumerate((left, right)):
                        supported = {values[i] for values in entries}
                        allowed = projections[name] = projections.get(name, supported) & supported
                        if not allowed:
                            return []
                        axis = limits[labels[axes.index(name)]]
                        axis.restrict(min(allowed), upper=False)
                        axis.restrict(max(allowed), upper=True)
                nonlinear.extend((sign * (row.lhs - row.rhs), isinstance(row, (sp.Lt, sp.Gt))) for sign in direction)
                continue
            for sign in direction:
                terms = tuple((name, sign * _fraction(value)) for name, value in zip(labels, matrix, strict=True) if value)
                restrictions.append(LinConstraint(terms, sign * _fraction(constant[0]), isinstance(row, (sp.Lt, sp.Gt))))
            if isinstance(row, sp.Eq):
                equalities.append([*matrix, constant[0]])
        if not restrictions and not nonlinear and not projections:
            return None
        _restrict(limits, restrictions)
        if nonlinear:
            by_axis = {axis: limits[label] for axis, label in zip(axes, labels, strict=True)}
            # A power can bound a linear neighbour, which can prove the
            # sign of a factor in another product. Every pass only narrows
            # the outer ranges. Stopping early leaves a safe superset.
            for _ in range(2 * len(axes) + 1):
                before = tuple((axis.low, axis.high) for axis in limits.values())
                for difference, strict in nonlinear:
                    if not _power_bounds(difference, strict, by_axis):
                        return []
                _restrict(limits, restrictions)
                if any(axis.empty for axis in limits.values()):
                    return []
                if before == tuple((axis.low, axis.high) for axis in limits.values()):
                    break
    except (NoOneValueError, ArithmeticError, TypeError, ValueError):
        return None
    if any(axis.empty for axis in limits.values()):
        return []

    # Row reduction yields exact values for pivot coordinates in terms of
    # the free coordinates. Only the latter need enumerated ranges.
    if equalities:
        reduced, pivots = sp.Matrix(equalities).rref()
        if len(axes) in pivots:
            return []
    else:
        reduced, pivots = None, ()
    free = tuple(i for i in range(len(axes)) if i not in pivots)
    ranges = []
    size = 1
    for i in free:
        limit = limits[labels[i]]
        if limit.low is None or limit.high is None:
            return None
        step = domains[i].every
        if type(step) is not int or step < 1:
            return None
        first = -(-limit.low // step) * step
        values: Sequence[int] = range(first, limit.high + 1, step)
        count = max(0, 1 + (limit.high - first) // step)
        if axes[i] in projections:
            values = tuple(sorted(n for n in projections[axes[i]] if n in values))
            count = len(values)
        if domains[i].listed is not None:
            values = tuple(sorted({int(value) for value in domains[i].listed if value.is_Integer and int(value) in values}))
            count = len(values)
        if not count:
            return []
        size *= count
        ranges.append(values)

    try:
        assignments = _linked_assignments(dict(zip(free, ranges, strict=True)), supports, cost)
    except (NoOneValueError, OverflowError):
        return None
    if assignments is None:
        if size > 4096 or size * max(cost, 1) > 65_536:
            return None
        assignments = [dict(zip(free, values, strict=True)) for values in itertools.product(*ranges)]

    # The cleared equation may contain a removable singularity, or
    # substituting directly into two poles may compare zoo with itself.
    denominators = {power.base for row in cleared for power in row.atoms(sp.Pow)
                    if power.exp.is_negative is True}
    found = []
    for values in assignments:
        point = {i: sp.Integer(value) for i, value in values.items()}
        for row, pivot in enumerate(pivots):
            point[pivot] = reduced[row, -1] - sum(reduced[row, col] * point[col] for col in free)
        if not all(value.is_Integer for value in point.values()):
            continue
        if any((point[i], point[j]) not in support for (i, j), support in supports.items()):
            continue
        assignment = {letter: point[i] for i, letter in enumerate(axes)}
        try:
            if any(base.xreplace(assignment).is_zero is True for base in denominators):
                continue
            result = _holds(told, assignment)
        except (ArithmeticError, TypeError, ValueError):
            # A bounded point with an undefined original predicate is
            # insufficient evidence to certify the entire projection.
            return None
        if result is None:
            return None
        if result:
            found.append(assignment)
    return found
