"""Prove universal integer divisibility on the Floor's exact polynomial form."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from itertools import product
from math import gcd
from typing import Literal

from core.cognition.floor_classes import (
    OpenFloorProgram,
    commutative_floor_key,
    floor_input_dependencies,
    reorder_floor_inputs,
)
from core.cognition.floor_polynomial import Monomial, polynomial_floor_form
from core.cognition.the_floor_she_stands_on import Code, FloorResourceLimit, OutOfFuel, Stuck, _Meter, run


@dataclass(frozen=True, slots=True)
class PolynomialCongruence:
    status: Literal["proved", "refuted", "unresolved"]
    checked: int
    counterexample: tuple[tuple[str, int], ...] = ()
    remainder: int | None = None
    reused_factors: int = 0
    proof_method: str = "newton_grid"


@dataclass(frozen=True, slots=True)
class FixedPolynomialDivisor:
    divisor: int
    checked: int
    values: tuple[tuple[Monomial, int], ...] = field(repr=False)
    product: tuple[FixedPolynomialDivisor, FixedPolynomialDivisor, frozenset[int]] | None = field(
        default=None, repr=False,
    )
    reused_factors: int = 0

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


def _product_groups(code: Code, scope: tuple[str, ...], meter: _Meter) -> list[tuple[Code, frozenset[str]]]:
    """Collect connected factors even when the written product interleaves their axes."""
    groups: list[tuple[Code, frozenset[str]]] = []
    pending = [code]
    while pending:
        meter.step()
        term = pending.pop()
        if term.head == "times" and len(term.parts) == 2:
            pending.extend(reversed(term.parts))
            continue
        needed = floor_input_dependencies(term, scope, meter)
        separate = []
        for other, axes in groups:
            meter.step(1 + min(len(axes), len(needed)))
            if axes & needed:
                term = Code("times", (other, term))
                needed |= axes
            else:
                separate.append((other, axes))
        groups = [*separate, (term, needed)]
    return groups


def _independent_product_divisor(
    program: OpenFloorProgram, *, meter: _Meter, space: int | None,
    axis_counts: tuple[int | None, ...],
) -> FixedPolynomialDivisor | None:
    if program.code.head != "times" or len(program.code.parts) != 2 or len(program.scope) < 2:
        return None
    groups = _product_groups(program.code, program.scope, meter)
    if sum(bool(axes) for _, axes in groups) < 2:
        return None

    memo: dict[tuple, FixedPolynomialDivisor] = {}
    retained: FixedPolynomialDivisor | None = None
    for term, axes in groups:
        scope = tuple(name for name in program.scope if name in axes)
        narrowed = reorder_floor_inputs(OpenFloorProgram(term, program.scope), scope,
                                        meter=meter, omit_unused=True)
        counts = tuple(count for name, count in zip(program.scope, axis_counts, strict=True) if name in axes)
        shape = commutative_floor_key(narrowed.code, meter=meter)
        key = (shape, counts)
        proof = memo.get(key) if shape is not None else None
        reused = proof is not None
        if proof is None:
            remaining = None if space is None else space - (retained.checked if retained is not None else 0)
            proof = _divisor_on_grid(narrowed, meter=meter, space=remaining, counts=counts)
            if proof is None:
                return None
            if shape is not None:
                memo[key] = proof

        positions = [index for index, name in enumerate(reversed(program.scope)) if name in axes]
        points = []
        for point, value in proof.values:
            meter.step(len(program.scope))
            expanded = [0] * len(program.scope)
            for index, coordinate in zip(positions, point, strict=True):
                expanded[index] = coordinate
            points.append((tuple(expanded), value))
        factor = FixedPolynomialDivisor(proof.divisor, 0 if reused else proof.checked, tuple(points),
                                        reused_factors=int(reused))
        if retained is None:
            retained = factor
            continue

        # The product of the two Bézout combinations expresses the product of
        # their GCDs using actual points of the independent product domain.
        meter.step(1 + (retained.divisor.bit_length() + factor.divisor.bit_length()) // 64)
        divisor = meter.check_value(retained.divisor * factor.divisor)
        retained = FixedPolynomialDivisor(
            divisor, retained.checked + factor.checked, (), (retained, factor, frozenset(positions)),
            reused_factors=retained.reused_factors + factor.reused_factors,
        )
    return retained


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
        return _divisor_on_grid(program, meter=meter, space=space, counts=counts)
    except (FloorResourceLimit, OutOfFuel, Stuck):
        return None


def _divisor_on_grid(
    program: OpenFloorProgram, *, meter: _Meter, space: int | None, counts: tuple[int | None, ...],
) -> FixedPolynomialDivisor | None:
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
        # Keep most of the fuel for the modular grid if the exact factors
        # cannot be proved without expanding or evaluating large integers.
        if program.code.head == "times" and len(program.scope) > 1:
            probe = _Meter((meter.limit - meter.used) // 4, integer_bits=meter.integer_bits)
            try:
                fixed = _independent_product_divisor(
                    program, meter=probe, space=space, axis_counts=(None,) * len(program.scope),
                )
                if fixed is not None:
                    point = fixed.counterexample(divisor)
                    if point is None:
                        return PolynomialCongruence("proved", fixed.checked, reused_factors=fixed.reused_factors,
                                                    proof_method="independent_product")
                    remainder = run(program.code, point, meter=probe) % divisor
                    if remainder:
                        witness = tuple(zip(program.scope, reversed(point), strict=True))
                        return PolynomialCongruence("refuted", fixed.checked, witness, remainder, fixed.reused_factors,
                                                    "independent_product")
            except (OutOfFuel, FloorResourceLimit, Stuck):
                # The modular path can still check when full values exceed
                # the bounds of the integer evaluator.
                pass
            finally:
                meter.step(probe.used)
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
