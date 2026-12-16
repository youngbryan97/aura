"""Prove universal integer divisibility on the Floor's exact polynomial form."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from itertools import product
from math import gcd
from typing import Literal

from core.cognition.floor_classes import OpenFloorProgram
from core.cognition.floor_polynomial import Monomial, polynomial_floor_form
from core.cognition.the_floor_she_stands_on import FloorResourceLimit, OutOfFuel, Stuck, _Meter, run


@dataclass(frozen=True, slots=True)
class PolynomialCongruence:
    status: Literal["proved", "refuted", "unresolved"]
    checked: int
    counterexample: tuple[tuple[str, int], ...] = ()
    remainder: int | None = None


@dataclass(frozen=True, slots=True)
class FixedPolynomialDivisor:
    divisor: int
    checked: int
    values: tuple[tuple[Monomial, int], ...] = field(repr=False)
    product: tuple[FixedPolynomialDivisor, FixedPolynomialDivisor, frozenset[int]] | None = field(
        default=None, repr=False,
    )

    def counterexample(self, modulus: int) -> Monomial | None:
        """Return an integer point that rules out an incompatible divisor."""
        if type(modulus) is not int or modulus <= 0:
            raise ValueError("integer divisibility requires a positive divisor")
        return self._counterexample(modulus)[0] if self.divisor % modulus else None

    def _counterexample(self, modulus: int) -> tuple[Monomial, int]:
        if self.product is None:
            return next((point, value) for point, value in self.values if value % modulus)
        left, right, right_axes = self.product
        # Preserve a residue that the other factor cannot erase at all of
        # its points. This gives a witness without factoring the modulus.
        left_point, left_value = left._counterexample(modulus // gcd(modulus, right.divisor))
        right_point, right_value = right._counterexample(modulus // gcd(modulus, left_value))
        point = tuple(b if axis in right_axes else a
                      for axis, (a, b) in enumerate(zip(left_point, right_point, strict=True)))
        return point, left_value * right_value


def _independent_product_divisor(
    program: OpenFloorProgram, *, meter: _Meter, space: int | None,
    axis_counts: tuple[int | None, ...],
) -> FixedPolynomialDivisor | None:
    if program.code.head != "times" or len(program.code.parts) != 2 or len(program.scope) < 2:
        return None
    from core.cognition.factored_floor_game import _dependencies

    left_code, right_code = program.code.parts
    left_axes = _dependencies(left_code, program.scope, meter)
    right_axes = _dependencies(right_code, program.scope, meter)
    if not left_axes or not right_axes or left_axes & right_axes:
        return None
    left = fixed_polynomial_divisor(OpenFloorProgram(left_code, program.scope),
                                    meter=meter, space=space, axis_counts=axis_counts)
    if left is None:
        return None
    remaining = None if space is None else space - left.checked
    right = fixed_polynomial_divisor(OpenFloorProgram(right_code, program.scope),
                                     meter=meter, space=remaining, axis_counts=axis_counts)
    if right is None:
        return None
    # Every product is a multiple of the product of the two GCDs. Multiplying
    # the factors' integer Bézout combinations expresses that multiple using
    # actual points of the product domain, including for clipped axes.
    meter.step(1 + (left.divisor.bit_length() + right.divisor.bit_length()) // 64)
    divisor = meter.check_value(left.divisor * right.divisor)
    indices = frozenset(index for index, name in enumerate(reversed(program.scope)) if name in right_axes)
    return FixedPolynomialDivisor(divisor, left.checked + right.checked, (), (left, right, indices))


def fixed_polynomial_divisor(
    program: OpenFloorProgram, *, meter: _Meter, space: int | None = None,
    axis_counts: tuple[int | None, ...] | None = None,
) -> FixedPolynomialDivisor | None:
    """Compute the GCD of a polynomial on an integer lattice or a clipped box.

    Each monomial determines a lower set of Newton indices. An index at
    or above a finite axis count contributes zero at every point on that
    axis. The remaining coefficients are integer combinations of the
    measured grid values. Unbounded axes retain all their Newton indices
    and allow negative integers.
    """
    counts = (None,) * len(program.scope) if axis_counts is None else axis_counts
    if len(counts) != len(program.scope) or any(
        count is not None and (type(count) is not int or count < 1) for count in counts
    ):
        raise ValueError("the polynomial grid needs a positive count for each bounded axis")
    try:
        product_proof = _independent_product_divisor(program, meter=meter, space=space, axis_counts=counts)
        if product_proof is not None:
            return product_proof
        form = polynomial_floor_form(program.code, (None,) * len(program.scope), meter=meter)
        if form is None:
            return None
        if not form:
            return FixedPolynomialDivisor(0, 0, ())
        divisor = 0
        values: dict[Monomial, int] = {}
        for powers in sorted(form, key=sum, reverse=True):
            # itertools materializes each input pool before its first yield.
            stops = tuple(degree + 1 if count is None else min(degree + 1, count)
                          for degree, count in zip(powers, reversed(counts), strict=True))
            meter.step(sum(stops))
            for point in product(*(range(stop) for stop in stops)):
                meter.step(len(point) + 1)
                if point in values:
                    continue
                if space is not None and len(values) >= space:
                    return None
                observed = run(program.code, point, meter=meter)
                if type(observed) is not int:
                    return None
                meter.step(max(1, (abs(observed).bit_length() + divisor.bit_length()) // 64))
                divisor = gcd(divisor, observed)
                values[point] = observed
                if divisor == 1:
                    return FixedPolynomialDivisor(divisor, len(values), tuple(values.items()))
    except (FloorResourceLimit, OutOfFuel, Stuck):
        return None
    return FixedPolynomialDivisor(divisor, len(values), tuple(values.items()))


def _box(stops: Monomial, factorials: list[int], divisor: int, meter: _Meter) -> Iterator[Monomial]:
    """Visit only Newton indices whose factorial product may survive modulo the divisor."""
    point = [0] * len(stops)
    axes = [(axis, stop) for axis, stop in enumerate(stops) if stop > 1]
    modulus_cost = max(1, divisor.bit_length() // 64)

    def visit(depth: int, remaining: int) -> Iterator[Monomial]:
        if depth == len(axes):
            yield tuple(point)
            return
        axis, stop = axes[depth]
        for coordinate in range(stop):
            meter.step(modulus_cost if coordinate > 1 else 1)
            need = remaining if coordinate < 2 else remaining // gcd(remaining, factorials[coordinate])
            if need == 1:
                # Further factorials are multiples of this one, so the
                # whole suffix above this coordinate is already covered.
                break
            point[axis] = coordinate
            yield from visit(depth + 1, need)
        point[axis] = 0

    yield from visit(0, divisor)


def prove_polynomial_divisibility(
    program: OpenFloorProgram, divisor: int, *, meter: _Meter, space: int | None = None,
) -> PolynomialCongruence:
    """Check a polynomial on the integer grid that determines its Newton coefficients.

    Only the lower set under its monomials is needed. Mixed forward differences
    in that set are integer linear combinations of its grid values. The Newton
    basis multiplies those coefficients by integer-valued binomials, even for
    negative arguments. Values at coordinates beyond a full residue system
    repeat, since the original coefficients are integers.

    In the falling-factorial basis an integer polynomial has integer
    coefficients: multiplying (x)_k by x gives (x)_{k+1} + k(x)_k.
    Thus the Newton coefficient at index alpha is divisible by the
    product of alpha's factorials. The indices whose product does not
    absorb the divisor are a lower set, so their grid values determine
    every remaining coefficient without using any of the skipped points.
    """
    if type(divisor) is not int or divisor <= 0:
        raise ValueError("integer divisibility requires a positive divisor")
    checked: set[Monomial] = set()
    try:
        meter.check_value(divisor)
        form = polynomial_floor_form(program.code, (None,) * len(program.scope), meter=meter)
        if form is None:
            return PolynomialCongruence("unresolved", 0)
        terms = {powers: residue for powers, coefficient in form.items() if (residue := coefficient % divisor)}
        if not terms:
            return PolynomialCongruence("proved", 0)
        modulus_cost = max(1, divisor.bit_length() // 64)
        # Points on a coordinate plane can omit all terms that vanish on it.
        # Store each monomial only on the axes it uses.
        by_support: dict[int, list[tuple[int, tuple[tuple[int, int], ...]]]] = {}
        meter.step(len(terms) * (1 + len(program.scope)))
        for powers, residue in terms.items():
            occupied = tuple((axis, degree) for axis, degree in enumerate(powers) if degree)
            support = sum(1 << axis for axis, _ in occupied)
            by_support.setdefault(support, []).append((residue, occupied))
        factorials = [1]
        max_index = min(divisor - 1, max(max(powers, default=0) for powers in terms))
        for index in range(1, max_index + 1):
            meter.step(modulus_cost)
            residue = factorials[-1] * index % divisor
            if not residue:
                break
            factorials.append(residue)
        # Large boxes cover the small ones in their lower closure. Visiting the
        # larger ones first lets their boundary points do that work once.
        boxes = sorted(
            {tuple(min(degree + 1, len(factorials)) for degree in powers) for powers in terms},
            key=lambda box: (sum(box), box), reverse=True,
        )
        for stops in boxes:
            for point in _box(stops, factorials, divisor, meter):
                meter.step(1 + len(point))
                if point in checked:
                    continue
                if space is not None and len(checked) >= space:
                    return PolynomialCongruence("unresolved", len(checked))
                support = sum(1 << axis for axis, coordinate in enumerate(point) if coordinate)
                value = 0
                meter.step(len(by_support))
                for required, group in by_support.items():
                    if required & ~support:
                        continue
                    for residue, occupied in group:
                        meter.step(modulus_cost + len(occupied))
                        for axis, exponent in occupied:
                            meter.step(modulus_cost * exponent.bit_length())
                            residue = residue * pow(point[axis], exponent, divisor) % divisor
                        value = (value + residue) % divisor
                checked.add(point)
                if value:
                    witness = tuple(zip(program.scope, reversed(point), strict=True))
                    return PolynomialCongruence("refuted", len(checked), witness, value)
    except (OutOfFuel, FloorResourceLimit):
        return PolynomialCongruence("unresolved", len(checked))
    return PolynomialCongruence("proved", len(checked))
