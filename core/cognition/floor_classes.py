"""Exact, bounded evaluation of integer floor programs over product domains.

The floor requests a split only when evaluation reads an input that has several
possible values. Integer ranges retain their exact progression and can split at
computed comparison boundaries. If a class has an integer outcome, it applies
to every member of the product. A resource bound or an invalid operation leaves
the class unresolved. The proof concerns the supplied term and input encoding.
"""
from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from functools import reduce
from typing import Literal

from core.cognition.floor_polynomial import multiaffine_box_bounds, polynomial_floor_form
from core.cognition.the_floor_she_stands_on import (
    ARITHMETIC,
    ENOUGH_STEPS,
    Code,
    FloorResourceLimit,
    InputDemand,
    OutOfFuel,
    Stuck,
    UndeterminedInput,
    _FloorRead,
    _Meter,
    build,
    run,
)
from core.cognition.what_a_small_world_comes_to import OutcomeBound, WorkedByNumber
from core.cognition.what_could_still_be import WhatCouldStillBe
from core.cognition.integer_possibilities import (
    Domain as Domain,
    IntegerChoices as IntegerChoices,
    IntegerPossibilities,
    IntegerProgressions,
    _axis_work,
    _intersect,
    _intersect_axis,
    choices_size as _choices_size,
    integer_choices as integer_choices,
)


@dataclass(frozen=True, slots=True)
class OpenFloorProgram:
    """A term with its outer variable names in the order used by build()."""

    code: Code
    scope: tuple[str, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.code, Code) or type(self.scope) is not tuple or any(
            type(name) is not str or not name for name in self.scope
        ) or len(set(self.scope)) != len(self.scope):
            raise ValueError("an open floor program requires a term and distinct input names")

    @classmethod
    def from_expression(cls, expression: object, scope: tuple[str, ...]) -> OpenFloorProgram:
        return cls(build(expression, scope), scope)

    def matches_integer(self, expected: int) -> OpenFloorProgram:
        """Compute a predicate on this result without enumerating result values."""
        if type(expected) is not int:
            raise TypeError("a Floor integer comparison requires an integer target")
        return OpenFloorProgram(Code("same as", (self.code, Code("a number", value=expected))), self.scope)


def floor_input_dependencies(code: Code, scope: tuple[str, ...], meter: _Meter) -> frozenset[str]:
    """Find free reads in a term without renumbering it or inspecting quoted data."""
    needed: set[str] = set()
    pending = [(code, 0)]
    while pending:
        meter.step()
        term, depth = pending.pop()
        if term.head == "the one it was given":
            lexical_index = int(term.value or 0)
            if lexical_index < 0 or lexical_index >= depth + len(scope):
                raise Stuck("the program reads outside its scope")
            if lexical_index >= depth:
                needed.add(scope[depth - lexical_index - 1])
        elif term.head != "as it is written":
            deeper = depth + (term.head == "given a thing")
            pending.extend((child, deeper) for child in term.parts)
    return frozenset(needed)


def reorder_floor_inputs(
    program: OpenFloorProgram, scope: tuple[str, ...], *, meter: _Meter, omit_unused: bool = False,
) -> OpenFloorProgram:
    """Reorder named inputs, optionally dropping only inputs the program never reads."""
    if program.scope == scope:
        return program
    new_position = {name: index for index, name in enumerate(reversed(scope))}
    if (len(scope) != len(new_position) or new_position.keys() - set(program.scope)
            or not omit_unused and len(scope) != len(program.scope)):
        operation = "select from" if omit_unused else "permute"
        raise ValueError(f"the new scope must {operation} the program's declared inputs")
    positions = tuple(new_position.get(name) for name in reversed(program.scope))
    pending = [(program.code, 0, False)]
    transported: dict[tuple[int, int], Code] = {}
    while pending:
        term, depth, revisiting = pending.pop()
        key = id(term), depth
        if key in transported:
            continue
        if not revisiting:
            meter.step()
        if term.head == "the one it was given":
            if type(term.value) is not int or term.value < 0 or term.value >= depth + len(positions):
                raise ValueError("the program reads an undeclared input")
            rebound = term
            if term.value >= depth:
                position = positions[term.value - depth]
                if position is None:
                    raise ValueError("the new scope omits an input the program reads")
                rebound = Code(term.head, value=depth + position)
        elif not term.parts or term.head == "as it is written":
            rebound = term
        else:
            inside = depth + (term.head == "given a thing")
            if not revisiting:
                pending.append((term, depth, True))
                pending.extend((part, inside, False) for part in reversed(term.parts))
                continue
            rebound = Code(term.head, tuple(transported[id(part), inside] for part in term.parts), term.value)
        transported[key] = rebound
    return OpenFloorProgram(transported[id(program.code), 0], scope)


def commutative_floor_key(code: Code, *, meter: _Meter) -> tuple | None:
    """Name the same pure computation after exchanges of strict integer operands.

    Grouping, fixed input positions, partial operators, and unevaluated code
    stay intact. This proves equality of values and defined inputs, not equal
    cost or the identity of the original syntax.
    """
    def visit(term: Code, quoted: bool = False) -> tuple[tuple, int]:
        meter.step()
        if term.value is not None and type(term.value) is not int:
            raise TypeError("the Floor operand key requires integral values")
        children = [visit(part, quoted or term.head == "as it is written") for part in term.parts]
        if not quoted and term.head in ("plus", "times", "same as") and len(children) == 2:
            meter.step(min(children[0][1], children[1][1]))
            if children[1][0] < children[0][0]:
                children.reverse()
        key = (term.head, term.value is not None, term.value or 0, tuple(item for item, _ in children))
        return key, 1 + sum(size for _, size in children)

    try:
        return visit(code)[0]
    except (OutOfFuel, RecursionError, TypeError):
        return None


@dataclass(frozen=True, slots=True)
class FloorClass:
    domain: Domain
    outcome: int | None
    status: Literal["computed", "fuel", "integer_size", "cells", "stuck", "non_integer", "unobserved_input"]
    retained_size: int | None = None

    @property
    def size(self) -> int:
        if self.retained_size is not None:
            return self.retained_size
        return math.prod(_choices_size(values) for _, values in self.domain)


@dataclass(frozen=True, slots=True)
class FloorPartition:
    classes: tuple[FloorClass, ...]
    #: Charged evaluation, continuation and restriction work. Refused work is unspent.
    steps: int
    #: Signed products visited to establish whether a branch still has worlds.
    restriction_terms: int = 0

    @property
    def complete(self) -> bool:
        return all(cell.status == "computed" for cell in self.classes)

    @property
    def counts(self) -> tuple[tuple[int, int], ...]:
        """Exact outcome multiplicities for the computed part of the domain."""
        counts: dict[int, int] = {}
        for cell in self.classes:
            if cell.outcome is not None:
                counts[cell.outcome] = counts.get(cell.outcome, 0) + cell.size
        return tuple(sorted(counts.items()))


@dataclass(frozen=True, slots=True)
class _Affine:
    offset: int
    coefficients: tuple[tuple[int, int], ...] = ()


class _UnknownAbstraction(Exception):
    """The abstract execution cannot establish a unique value or branch."""


class _AffineBoundary(_UnknownAbstraction):
    """One-dimensional zero crossings where an exact integer domain can split."""

    def __init__(self, index: int, cuts: tuple[int, ...]) -> None:
        self.index = index
        self.cuts = cuts


class _ResidueBoundary(_UnknownAbstraction):
    """An affine remainder is determined by finitely many residue classes."""

    def __init__(self, periods: tuple[tuple[int, int], ...]) -> None:
        self.periods = periods


class _CoupledInputs(_UnknownAbstraction):
    """Inputs whose relationship blocked this abstract operation."""

    def __init__(self, indices: tuple[int, ...]) -> None:
        self.indices = indices


@dataclass(frozen=True, slots=True)
class _IntegerBounds:
    low: int
    high: int
    stride: int


@dataclass(frozen=True, slots=True)
class _IntegerInterval:
    low: int
    high: int
    zero_excluded: bool = False

    @property
    def may_be_zero(self) -> bool:
        return self.low <= 0 <= self.high and not self.zero_excluded


@dataclass(frozen=True, slots=True)
class _IntervalFloor:
    meter: _Meter

    @staticmethod
    def interval(value: object) -> _IntegerInterval:
        if type(value) is int:
            return _IntegerInterval(value, value)
        if isinstance(value, _IntegerInterval):
            return value
        raise _UnknownAbstraction

    def truth(self, value: object) -> bool:
        interval = self.interval(value)
        if interval.low == interval.high == 0:
            return False
        if not interval.may_be_zero:
            return True
        raise _UnknownAbstraction

    def compute(self, head: str, left: object, right: object) -> int | _IntegerInterval:
        if type(left) is int and type(right) is int:
            return ARITHMETIC[head](left, right)

        a, b = self.interval(left), self.interval(right)
        if head in {"over", "left over"} and b.may_be_zero:
            raise _UnknownAbstraction
        if head == "left over":
            # The remainder has the sign of the divisor and smaller magnitude.
            low, high = min(0, b.low + 1), max(0, b.high - 1)
        elif head == "same as":
            if a.high < b.low or b.high < a.low:
                return 0
            if a.low == a.high == b.low == b.high:
                return 1
            if (a.low == a.high == 0 and not b.may_be_zero) or (b.low == b.high == 0 and not a.may_be_zero):
                return 0
            low, high = 0, 1
        elif head in {"plus", "minus", "times", "over", "below"}:
            # These operations attain their extrema at the corners. For a
            # divisor whose domain crosses zero, check each sign separately.
            rhs = (b.low, -1, 1, b.high) if head == "over" and b.low < 0 < b.high else (b.low, b.high)
            compute = ARITHMETIC[head]
            self.meter.step(2 * len(rhs))
            corners = tuple(compute(left_end, right_end) for left_end in (a.low, a.high) for right_end in rhs)
            low, high = min(corners), max(corners)
        else:
            raise _UnknownAbstraction
        self.meter.check_value(low)
        self.meter.check_value(high)
        nonzero = head == "times" and not (a.may_be_zero or b.may_be_zero)
        return low if low == high else _IntegerInterval(low, high, zero_excluded=nonzero)


@dataclass(frozen=True, slots=True)
class _AffineFloor:
    meter: _Meter
    bounds: dict[int, _IntegerBounds] | None

    def form(self, value: object) -> _Affine:
        if type(value) is int:
            return _Affine(value)
        if isinstance(value, _Affine):
            return value
        raise _UnknownAbstraction

    def limits(self, form: _Affine) -> tuple[int, int] | None:
        if not form.coefficients:
            return form.offset, form.offset
        if self.bounds is None:
            return None
        self.meter.step(len(form.coefficients))
        if any(index not in self.bounds for index, _ in form.coefficients):
            return None
        low = high = form.offset
        for index, coefficient in form.coefficients:
            axis = self.bounds[index]
            ends = axis.low * coefficient, axis.high * coefficient
            low += min(ends)
            high += max(ends)
        return low, high

    def congruence(self, form: _Affine) -> tuple[int, int]:
        """An exact restriction on the affine form's residues."""
        self.meter.step(len(form.coefficients))
        origin, stride = form.offset, 0
        for index, coefficient in form.coefficients:
            axis = self.bounds.get(index) if self.bounds is not None else None
            if axis is not None:
                origin += coefficient * axis.low
            stride = math.gcd(stride, coefficient * (axis.stride if axis is not None else 1))
        return origin, stride

    def truth(self, value: object) -> bool:
        form = self.form(value)
        bounds = self.limits(form)
        if bounds is not None:
            low, high = bounds
            if low == high == 0:
                return False
            if low > 0 or high < 0:
                return True
        origin, stride = self.congruence(form)
        if stride and origin % stride:
            return True
        self.crossing(form, equality=True)
        raise _UnknownAbstraction

    @staticmethod
    def crossing(form: _Affine, *, equality: bool) -> None:
        if len(form.coefficients) > 1:
            raise _CoupledInputs(tuple(index for index, _ in form.coefficients))
        if not form.coefficients:
            return
        (index, coefficient), = form.coefficients
        if equality:
            root, remainder = divmod(-form.offset, coefficient)
            if remainder == 0:
                raise _AffineBoundary(index, (root, root + 1))
        else:
            cut = -(form.offset // coefficient) if coefficient > 0 else form.offset // -coefficient + 1
            raise _AffineBoundary(index, (cut,))

    def compute(self, head: str, left: object, right: object) -> int | _Affine:
        if type(left) is int and type(right) is int:
            return ARITHMETIC[head](left, right)
        a, b = self.form(left), self.form(right)
        if head == "left over" and not b.coefficients:
            if b.offset == 0:
                raise Stuck("nothing is left over from nothing")
            origin, stride = self.congruence(a)
            if stride % b.offset == 0:
                return self.meter.check_value(origin % b.offset)
            modulus = abs(b.offset)
            raise _ResidueBoundary(tuple(
                (index, modulus // math.gcd(coefficient, modulus)) for index, coefficient in a.coefficients
            ))
        if head == "times":
            if a.coefficients and b.coefficients:
                raise _CoupledInputs(tuple(sorted({index for index, _ in (*a.coefficients, *b.coefficients)})))
            if a.coefficients:
                a, b = b, a
            value = _Affine(a.offset * b.offset, tuple(
                (index, a.offset * coefficient) for index, coefficient in b.coefficients if a.offset
            ))
            self.meter.step(len(b.coefficients))
        elif head in {"plus", "minus", "below", "same as"}:
            sign = 1 if head == "plus" else -1
            self.meter.step(len(a.coefficients) + len(b.coefficients))
            terms = dict(a.coefficients)
            for index, coefficient in b.coefficients:
                terms[index] = terms.get(index, 0) + sign * coefficient
            value = _Affine(a.offset + sign * b.offset, tuple(
                (index, coefficient) for index, coefficient in terms.items() if coefficient
            ))
            if head in {"below", "same as"}:
                bounds = self.limits(value)
                if bounds is not None:
                    low, high = bounds
                    if head == "below":
                        if high < 0 or low >= 0:
                            return int(high < 0)
                    elif low == high == 0 or low > 0 or high < 0:
                        return int(low == high == 0)
                if head == "same as":
                    origin, stride = self.congruence(value)
                    if stride and origin % stride:
                        return 0
                self.crossing(value, equality=head == "same as")
                raise _UnknownAbstraction
        else:
            raise _UnknownAbstraction
        self.meter.check_value(value.offset)
        for _, coefficient in value.coefficients:
            self.meter.check_value(coefficient)
        bounds = self.limits(value)
        if bounds is not None:
            low, high = map(self.meter.check_value, bounds)
            if low == high:
                return low
        return value


def prove_floor_constant(
    program: OpenFloorProgram, *, fuel: int = ENOUGH_STEPS, integer_bits: int = 4096,
) -> int | None:
    """Prove a constant over mathematical integer inputs without a supplied domain.

    This proves the result, independent of concrete execution resource use.
    Unsupported operations, unknown branches and failed work abstain.
    """
    if any(type(value) is not int or value < 1 for value in (fuel, integer_bits)):
        raise ValueError("floor proof budgets must be positive integers")
    meter = _Meter(fuel, integer_bits=integer_bits)
    try:
        result = unbounded_affine_form(program, meter=meter)
        if result is not None:
            return result[0] if not result[1] else None
        terms = polynomial_floor_form(program.code, (None,) * len(program.scope), meter=meter)
    except OutOfFuel:
        return None
    constant = (0,) * len(program.scope)
    return terms.get(constant, 0) if terms is not None and not (terms.keys() - {constant}) else None


def unbounded_affine_form(
    program: OpenFloorProgram, *, meter: _Meter,
) -> tuple[int, dict[str, int]] | None:
    """Prove an affine expression on mathematical integer inputs."""
    algebra = _AffineFloor(meter, None)
    meter.algebra = algebra
    values = tuple(_Affine(0, ((index, 1),)) for index in range(len(program.scope)))
    try:
        result = algebra.form(run(program.code, values, meter=meter))
    except (_UnknownAbstraction, FloorResourceLimit, Stuck):
        return None
    finally:
        meter.algebra = None
    return result.offset, {program.scope[-1 - index]: coefficient for index, coefficient in result.coefficients}


def _affine_inputs(
    cell: Domain, meter: _Meter, scope: tuple[str, ...] | None = None,
) -> tuple[_AffineFloor, dict[int, int | _Affine]]:
    bounds = {}
    values = {}
    axes = dict(cell)
    names = scope if scope is not None else tuple(axes)
    for index, name in enumerate(reversed(names)):
        group = axes.get(name)
        if group is None:
            meter.step()
            values[index] = _Affine(0, ((index, 1),))
            continue
        size = _choices_size(group)
        if size == 1:
            values[index] = next(iter(group))
        elif isinstance(group, range):
            meter.step(2)
            bounds[index] = _IntegerBounds(meter.check_value(group.start), meter.check_value(group[-1]), group.step)
            values[index] = _Affine(0, ((index, 1),))
        elif isinstance(group, IntegerProgressions):
            meter.step(3 * len(group.pieces))
            low = meter.check_value(group.pieces[0][0])
            high = meter.check_value(group.pieces[-1][-1])
            stride = 0
            for part in group.pieces:
                stride = math.gcd(stride, part[0] - low, part.step if _choices_size(part) > 1 else 0)
            bounds[index] = _IntegerBounds(low, high, stride)
            values[index] = _Affine(0, ((index, 1),))
        else:
            meter.step(3 * size)
            low = meter.check_value(min(group))
            high = meter.check_value(max(group))
            stride = reduce(math.gcd, (value - low for value in group), 0)
            bounds[index] = _IntegerBounds(low, high, stride)
            values[index] = _Affine(0, ((index, 1),))
    return _AffineFloor(meter, bounds), values


def _prove_large_class(read: _FloorRead, cell: Domain, meter: _Meter, scope: tuple[str, ...]) -> int | None:
    meter.algebra, values = _affine_inputs(cell, meter, scope)
    try:
        result = read.with_values(values, meter)
    finally:
        meter.algebra = None
    return result if type(result) is int else None


def affine_extremizing_assignment(
    program: OpenFloorProgram, domains: Mapping[str, IntegerChoices], maximize: Mapping[str, bool], *, meter: _Meter,
) -> tuple[int, dict[str, int]] | None:
    """Prove a payoff affine across its product and return exact co-optimal endpoints."""
    cell = tuple((name, domains[name]) for name in program.scope)
    try:
        algebra, values = _affine_inputs(cell, meter)
        meter.algebra = algebra
        try:
            result = algebra.form(run(program.code, tuple(values[index] for index in range(len(cell))), meter=meter))
        finally:
            meter.algebra = None
    except (_UnknownAbstraction, FloorResourceLimit, Stuck):
        return None
    coefficients = dict(result.coefficients)
    bounds = algebra.bounds or {}
    assignment = {}
    for index, (name, choices) in enumerate(reversed(cell)):
        meter.step()
        coefficient = coefficients.get(index, 0)
        high = coefficient != 0 and (coefficient > 0) == maximize[name]
        if isinstance(choices, range):
            assignment[name] = choices[-1] if high else choices[0]
        elif index in bounds:
            bound = bounds[index]
            assignment[name] = bound.high if high else bound.low
        else:
            assignment[name] = next(iter(choices))
    expected = meter.check_value(result.offset + sum(coefficient * assignment[program.scope[-1 - index]]
                                                     for index, coefficient in result.coefficients))
    witnessed = run(program.code, tuple(assignment[name] for name in reversed(program.scope)), meter=meter)
    return (expected, assignment) if type(witnessed) is int and witnessed == expected else None


def bound_affine_floor_program(
    program: OpenFloorProgram, domains: Mapping[str, IntegerChoices], *, meter: _Meter,
) -> tuple[int, int] | None:
    """Establish a finite output envelope on the supplied integer product."""
    try:
        algebra, values = _affine_inputs(tuple((name, domains[name]) for name in program.scope), meter)
        meter.algebra = algebra
        result = run(program.code, tuple(values[index] for index in range(len(values))), meter=meter)
        return algebra.limits(algebra.form(result))
    except (_UnknownAbstraction, FloorResourceLimit, Stuck):
        return None
    finally:
        meter.algebra = None


def bound_integer_floor_program(
    program: OpenFloorProgram, domains: Mapping[str, IntegerChoices], *, meter: _Meter,
) -> tuple[int, int] | None:
    """Prove integer definedness and enclose the result on a declared product.

    Every reached arithmetic operation is checked in execution order. A
    possibly undefined operation, oversized intermediate, or uncertain branch
    leaves the proof open. The hull can include values absent from the product.
    """
    try:
        cell = tuple((name, domains[name]) for name in program.scope)
        if any(not group for _, group in cell):
            return None
        cell = tuple((name, group[::-1] if isinstance(group, range) and group.step < 0 else group)
                     for name, group in cell)
        axes, values = _affine_inputs(cell, meter)
        bounds = axes.bounds or {}
        env = []
        for index, (_, group) in enumerate(reversed(cell)):
            axis = bounds.get(index)
            if axis is None:
                env.append(meter.check_value(values[index]))
                continue
            meter.step(len(group.pieces).bit_length() if isinstance(group, IntegerProgressions) else 1)
            env.append(_IntegerInterval(axis.low, axis.high, zero_excluded=0 not in group))
        algebra = _IntervalFloor(meter)
        meter.algebra = algebra
        result = algebra.interval(run(program.code, env, meter=meter))
        return result.low, result.high
    except (_UnknownAbstraction, FloorResourceLimit, OutOfFuel, Stuck):
        return None
    finally:
        meter.algebra = None


def bound_multiaffine_floor_program(
    program: OpenFloorProgram, domains: Mapping[str, IntegerChoices], *, meter: _Meter,
) -> tuple[int, int] | None:
    """Bound a polynomial linear in each variable separately over its finite product."""
    cell = tuple((name, domains[name]) for name in program.scope)
    algebra, values = _affine_inputs(cell, meter)
    bounds = algebra.bounds or {}
    order = range(len(cell))
    form = polynomial_floor_form(program.code, tuple(None if index in bounds else values[index] for index in order),
                                 meter=meter)
    if form is None:
        return None
    return multiaffine_box_bounds(form, tuple((bounds[index].low, bounds[index].high) for index in order if index in bounds),
                                meter=meter)


def _prove_box_comparison(program: OpenFloorProgram, cell: Domain, meter: _Meter) -> int | None:
    """Prove a comparison on a whole class without splitting its finite axes."""
    operator = program.code.head
    if operator not in ("same as", "below") or len(program.code.parts) != 2 or len(program.scope) != len(cell):
        return None
    difference = OpenFloorProgram(Code("minus", program.code.parts), program.scope)
    probe = _Meter((meter.limit - meter.used) // 4, integer_bits=meter.integer_bits)
    try:
        domains = dict(cell)
        # Normalizing the difference can cancel an oversized intermediate in
        # the comparison operands. Check that the original execution is total.
        if bound_integer_floor_program(program, domains, meter=probe) is None:
            return None
        limits = bound_multiaffine_floor_program(difference, domains, meter=probe)
    except (OutOfFuel, FloorResourceLimit):
        return None
    finally:
        meter.step(probe.used)
    if limits is None:
        return None
    lower, upper = limits
    if operator == "below":
        if upper < 0:
            return 1
        return 0 if lower >= 0 else None
    if lower == upper == 0:
        return 1
    return 0 if upper < 0 or lower > 0 else None


def _cut_choices(choices: range, cuts: tuple[int, ...]) -> tuple[range, ...]:
    size = _choices_size(choices)
    indices = [0]
    for cut in cuts:
        index = (cut - choices.start + choices.step - 1) // choices.step
        if indices[-1] < index < size:
            indices.append(index)
    indices.append(size)
    return tuple(choices[left:right] for left, right in zip(indices[:-1], indices[1:], strict=True))


def _split_at_boundaries(choices: IntegerChoices, cuts: tuple[int, ...], meter: _Meter) -> tuple[IntegerChoices, ...]:
    if isinstance(choices, range):
        return _cut_choices(choices, cuts)
    if not isinstance(choices, IntegerProgressions):
        return ()
    low, end = choices.pieces[0][0], choices.pieces[-1][-1] + 1
    edges = (low, *sorted({cut for cut in cuts if low < cut < end}), end)
    meter.step(len(choices.pieces) * (len(edges) - 1))
    return tuple(overlap for start, stop in zip(edges, edges[1:])
                 if (overlap := _intersect_axis(choices, range(start, stop))))


def _residue_classes(
    values: IntegerChoices, period: int, *, limit: int, meter: _Meter,
) -> tuple[IntegerChoices, ...]:
    """Intersect one period with the domain, lifting each real residue to its full support."""
    if period <= 1 or limit < 2:
        return ()
    if isinstance(values, frozenset):
        if len(values) > meter.limit - meter.used:
            return ()
        groups: dict[int, set[int]] = {}
        for value in values:
            meter.step()
            groups.setdefault(value % period, set()).add(value)
            if len(groups) > limit:
                return ()
        return tuple(map(frozenset, groups.values()))
    components = values.pieces if isinstance(values, IntegerProgressions) else (values,)
    pieces: dict[int, list[range]] = {}
    for source in components:
        cycle = period // math.gcd(period, source.step)
        representatives = min(cycle, _choices_size(source))
        if representatives > limit or representatives + 1 > meter.limit - meter.used:
            return ()
        meter.step(representatives + 1)
        stride = source.step * cycle
        for index in range(representatives):
            representative = source[index]
            pieces.setdefault(representative % period, []).append(range(representative, source.stop, stride))
        if len(pieces) > limit:
            return ()
    return tuple(group[0] if len(group) == 1 else IntegerProgressions(tuple(group)) for group in pieces.values())


def classify_floor_program(
    program: OpenFloorProgram,
    inputs: Mapping[str, Iterable[int]] | IntegerPossibilities,
    *,
    fuel: int = ENOUGH_STEPS,
    max_cells: int = 1024,
    integer_bits: int = 4096,
    allow_unobserved: bool = False,
) -> FloorPartition:
    """Evaluate a term over a product or its exactly retained worlds.

    For retained worlds, the program may read a subset of the axes. Counts
    still measure full worlds, including axes the program does not read.
    When permitted, missing axes remain unbounded integers. A result can be
    certified only when its value follows without assuming a bound for them.
    Counts refer only to the supplied finite worlds.
    """
    if any(type(value) is not int or value < 1 for value in (fuel, max_cells, integer_bits)):
        raise ValueError("floor class budgets must be positive integers")
    restricted = inputs if isinstance(inputs, IntegerPossibilities) else None
    axes = inputs.unknowns if isinstance(inputs, IntegerPossibilities) else inputs
    if ((not allow_unobserved and not set(program.scope).issubset(axes))
            or (restricted is None and not axes.keys() <= set(program.scope))):
        raise ValueError("the finite domain must cover exactly the program's input names")
    domain = tuple((name, integer_choices(axes[name])) for name in program.scope if name in axes)
    finite_axes = dict(domain)
    positions = {name: index for index, (name, _) in enumerate(domain)}
    cell_indices = tuple(positions.get(name) for name in reversed(program.scope))
    meter = _Meter(fuel, integer_bits=integer_bits)
    restriction_terms = 0
    if restricted is not None and restricted.term_count > 1 and len(program.scope) > 1 and set(program.scope) <= axes.keys():
        from core.cognition.floor_affine_observation import prove_constant_affine_comparison

        uniform, spent = prove_constant_affine_comparison(program, restricted, fuel=fuel // 8, integer_bits=integer_bits)
        meter.step(spent)
        if uniform is not None:
            value, population = uniform
            return FloorPartition((FloorClass(domain, value, "computed", population),), meter.used,
                                  2 * restricted.term_count)

    def size_within(cell: Domain) -> int | None:
        nonlocal restriction_terms
        if restricted is None:
            return None
        population, work = restricted.count_product_within(cell, max_work=meter.limit - meter.used)
        meter.step(work)
        if population is None:
            raise OutOfFuel("the retained-world intersection exceeded the work budget")
        restriction_terms += restricted.term_count
        return population

    env = tuple(
        next(iter(values)) if values is not None and _choices_size(values) == 1 else UndeterminedInput(index)
        for index, name in enumerate(reversed(program.scope)) for values in (finite_axes.get(name),)
    )
    pending: list[tuple[Domain, _FloorRead | None, int | None, int | None]] = []
    classes: list[FloorClass] = []
    try:
        population = size_within(domain)
    except OutOfFuel:
        classes.append(FloorClass(domain, None, "fuel"))
    else:
        if population != 0:
            pending.append((domain, None, None, population))

    def mark_unresolved(cell: Domain, population: int | None) -> None:
        classes.append(FloorClass(cell, None, "fuel", population))
        classes.extend(
            FloorClass(unread, None, "fuel", retained) for unread, _, _, retained in reversed(pending)
        )

    def branches_for(
        cell: Domain, axis: int, choices: Iterable[IntegerChoices], read: _FloorRead, *, suspend: bool,
    ) -> list[tuple[Domain, _FloorRead, int | None, int | None]]:
        branches = []
        for values in choices:
            branch = (*cell[:axis], (cell[axis][0], values), *cell[axis + 1 :])
            retained = size_within(branch)
            if retained != 0:
                branches.append((branch, read, None if suspend else next(iter(values)), retained))
        return branches

    while pending:
        cell, continuation, chosen, population = pending.pop()
        try:
            if continuation is None:
                result = run(program.code, env, meter=meter)
            elif chosen is None:
                raise InputDemand(continuation)
            else:
                result = continuation.with_value(chosen, meter)
        except InputDemand as demand:
            read = demand.continuation
            at = cell_indices[read.index]
            values = cell[at][1] if at is not None else None
            remaining_cells = max_cells - len(classes) - len(pending)
            needs_abstraction = values is None or _choices_size(values) > remaining_cells
            if needs_abstraction or (isinstance(values, (range, IntegerProgressions)) and _choices_size(values) > 1):
                try:
                    outcome = _prove_large_class(read, cell, meter, program.scope)
                except _AffineBoundary as boundary:
                    split_at = cell_indices[boundary.index]
                    choices = cell[split_at][1] if split_at is not None else frozenset()
                    try:
                        pieces = _split_at_boundaries(choices, boundary.cuts, meter)
                    except OutOfFuel:
                        mark_unresolved(cell, population)
                        break
                    if split_at is not None and len(pieces) > 1:
                        try:
                            branches = branches_for(cell, split_at, reversed(pieces), read, suspend=True)
                        except OutOfFuel:
                            mark_unresolved(cell, population)
                            break
                        if len(branches) <= remaining_cells:
                            pending.extend(branches)
                            continue
                    outcome = None
                except _ResidueBoundary as boundary:
                    # Split on one actual axis, with exact arithmetic
                    # progressions for the full cycles and partial edges.
                    candidates = [(slot, period) for index, period in boundary.periods
                                  if period > 1 and (slot := cell_indices[index]) is not None]
                    candidates.sort(key=lambda item: min(item[1], _choices_size(cell[item[0]][1])))
                    residue_branches = []
                    try:
                        for split_at, period in candidates:
                            pieces = _residue_classes(cell[split_at][1], period, limit=remaining_cells, meter=meter)
                            if len(pieces) > 1:
                                residue_branches = branches_for(cell, split_at, reversed(pieces), read, suspend=True)
                                break
                    except OutOfFuel:
                        mark_unresolved(cell, population)
                        break
                    if residue_branches:
                        pending.extend(residue_branches)
                        continue
                    outcome = None
                except _CoupledInputs as coupling:
                    # Condition the exact proof on a finite operand it actually
                    # depends on. The initially demanded operand may be far
                    # larger than the other operand that resolves the branch.
                    affordable = [slot for index in coupling.indices if (slot := cell_indices[index]) is not None
                                  and 1 < _choices_size(cell[slot][1]) <= remaining_cells]
                    if affordable:
                        split_at = min(affordable, key=lambda index: (_choices_size(cell[index][1]), index))
                        choices = cell[split_at][1]
                        ordered = reversed(choices) if isinstance(choices, (range, IntegerProgressions)) else sorted(choices, reverse=True)
                        try:
                            pending.extend(branches_for(
                                cell, split_at, (frozenset({value}) for value in ordered), read, suspend=True,
                            ))
                        except OutOfFuel:
                            mark_unresolved(cell, population)
                            break
                        continue
                    outcome = None
                except (_UnknownAbstraction, FloorResourceLimit, Stuck):
                    outcome = None
                except OutOfFuel:
                    mark_unresolved(cell, population)
                    break
                if outcome is None and needs_abstraction:
                    outcome = _prove_box_comparison(program, cell, meter)
                if outcome is not None or needs_abstraction:
                    status = "unobserved_input" if values is None else "cells"
                    classes.append(FloorClass(cell, outcome, status if outcome is None else "computed", population))
                    continue
            assert values is not None and at is not None
            ordered = reversed(values) if isinstance(values, (range, IntegerProgressions)) else sorted(values, reverse=True)
            try:
                pending.extend(branches_for(cell, at, (frozenset({value}) for value in ordered), read, suspend=False))
            except OutOfFuel:
                mark_unresolved(cell, population)
                break
        except OutOfFuel:
            mark_unresolved(cell, population)
            break
        except FloorResourceLimit:
            classes.append(FloorClass(cell, None, "integer_size", population))
        except Stuck:
            classes.append(FloorClass(cell, None, "stuck", population))
        else:
            if type(result) is int:
                classes.append(FloorClass(cell, result, "computed", population))
            else:
                classes.append(FloorClass(cell, None, "non_integer", population))
    from core.verify.turn_receipt import record_floor_class_work

    record_floor_class_work(meter.used, Counter(cell.status for cell in classes if cell.status != "computed"))
    return FloorPartition(tuple(classes), meter.used, restriction_terms)


def _joint_congruences(
    partition: FloorPartition, meter: _Meter,
) -> tuple[dict[str, int], list[dict[str, int]]]:
    """Read which congruences every cell proves, preserving arbitrarily large steps."""
    periods: dict[str, int] | None = None
    origins = []
    for cell in partition.classes:
        meter.step(1 + len(cell.domain))
        own_periods = {}
        own_origins = {}
        for name, values in cell.domain:
            meter.step(_axis_work(values))
            first = next(iter(values))
            if isinstance(values, frozenset):
                stride = reduce(math.gcd, (value - first for value in values), 0)
            else:
                pieces = values.pieces if isinstance(values, IntegerProgressions) else (values,)
                stride = 0
                for piece in pieces:
                    stride = math.gcd(stride, piece.start - first, piece.step if _choices_size(piece) > 1 else 0)
            own_origins[name] = first
            own_periods[name] = stride
        origins.append(own_origins)
        periods = own_periods if periods is None else {
            name: period for name, left in periods.items() if name in own_periods
            and (period := math.gcd(left, own_periods[name])) != 1
        }
        if not periods:
            return {}, []
    return periods or {}, origins


def joint_floor_outcomes(
    left: FloorPartition, right: FloorPartition, worlds: IntegerPossibilities, *, fuel: int,
) -> tuple[Counter[tuple[int, int]] | None, int]:
    """Count joint outcomes of two complete classifications on the same worlds."""
    if not left.complete or not right.complete:
        return None, 0
    meter = _Meter(fuel)
    counts: Counter[tuple[int, int]] = Counter()
    right_by_value: dict[tuple[int, ...], list[FloorClass]] = {}
    shared_axes: tuple[tuple[str, int], ...] = ()
    left_origins: list[dict[str, int]] = []

    def key_for(origins: Mapping[str, int], shared: tuple[tuple[str, int], ...]) -> tuple[int, ...]:
        return tuple(origins[name] % period if period else origins[name] for name, period in shared)
    if len(left.classes) > 1 and len(right.classes) > 1:
        index_work = _Meter(fuel // 8)
        try:
            left_periods, left_origins = _joint_congruences(left, index_work)
            if left_periods:
                right_periods, right_origins = _joint_congruences(right, index_work)
                common = tuple((name, period) for name in sorted(left_periods.keys() & right_periods.keys())
                               if (period := math.gcd(left_periods[name], right_periods[name])) != 1)
                if common:
                    for cell, origins in zip(right.classes, right_origins, strict=True):
                        index_work.step(len(common) + 1)
                        right_by_value.setdefault(key_for(origins, common), []).append(cell)
                    shared_axes = common
        except OutOfFuel:
            pass
        meter.step(index_work.used)
    try:
        for row, first in enumerate(left.classes):
            if first.outcome is None:
                return None, meter.used
            first_names = {name for name, _ in first.domain}
            first_work = sum(_axis_work(values) for _, values in first.domain)
            if shared_axes:
                meter.step(len(shared_axes) + 1)
                key = key_for(left_origins[row], shared_axes)
                matching = right_by_value.get(key, ())
            else:
                matching = right.classes
            for second in matching:
                if second.outcome is None:
                    return None, meter.used
                second_work = sum(_axis_work(values) for _, values in second.domain)
                meter.step(1 + first_work + second_work)
                common = _intersect(first.domain, dict(second.domain))
                if common is None:
                    continue
                extra = tuple(axis for axis in second.domain if axis[0] not in first_names)
                count, work = worlds.count_product_within(common + extra, max_work=meter.limit - meter.used)
                meter.step(work)
                if count is None:
                    return None, meter.used
                if count:
                    counts[first.outcome, second.outcome] += count
    except OutOfFuel:
        return None, meter.used
    return counts, meter.used


def observe_floor_result(
    possibilities: WhatCouldStillBe | IntegerPossibilities,
    program: OpenFloorProgram,
    observed: int,
    *,
    because: str,
    fuel: int = ENOUGH_STEPS,
    max_cells: int = 1024,
) -> FloorPartition:
    """Apply a measured integer result to every class that the floor refutes."""
    if type(observed) is not int or not because:
        raise ValueError("the observed result and its evidence are required")
    inputs = possibilities if isinstance(possibilities, IntegerPossibilities) else possibilities.unknowns
    partition = classify_floor_program(program, inputs, fuel=fuel, max_cells=max_cells)
    # Preserve every axis of each proven class. An input introduced later
    # falls outside this proof until a fresh evaluation covers it.
    possibilities.exclude_products(
        (dict(cell.domain), f"{because}: the program yields {cell.outcome}, observed {observed}")
        for cell in partition.classes
        if cell.status == "computed" and cell.outcome != observed
    )
    return partition


def compare_floor_programs(
    left: OpenFloorProgram, right: OpenFloorProgram,
    inputs: Mapping[str, Iterable[int]] | IntegerPossibilities, **budgets: int,
) -> FloorPartition:
    """Check integer-output equivalence over every completed class."""
    if left.scope != right.scope:
        raise ValueError("the programs must share a named input scope")
    equality = OpenFloorProgram(Code("same as", (left.code, right.code)), left.scope)
    return classify_floor_program(equality, inputs, **budgets)


@dataclass(frozen=True, slots=True)
class NumberedWorldClass:
    entrance: FloorClass
    proof: OutcomeBound | None

    @property
    def forced(self) -> int | None:
        return self.proof.forced if self.proof is not None else None

    @property
    def turns(self) -> int | None:
        return self.proof.exact_turns if self.proof is not None else None


def classify_numbered_world(
    world: WorkedByNumber,
    entrance: OpenFloorProgram,
    inputs: Mapping[str, Iterable[int]] | IntegerPossibilities,
    **budgets: int,
) -> tuple[NumberedWorldClass, ...]:
    """Lift exact world outcomes through a computed entrance map.

    The map assigns each input class to a numbered situation. Its result
    covers every member that reaches that situation in this world contract.
    An incomplete world can establish a forced outcome and an upper bound
    without establishing its exact optimal length.
    """
    partition = classify_floor_program(entrance, inputs, **budgets)
    outcomes = []
    for cell in partition.classes:
        proof = world.proved_outcome(cell.outcome) if cell.outcome is not None else None
        outcomes.append(NumberedWorldClass(cell, proof))
    return tuple(outcomes)


def require_numbered_world_result(
    possibilities: WhatCouldStillBe | IntegerPossibilities,
    world: WorkedByNumber,
    entrance: OpenFloorProgram,
    required: tuple[int, int],
    *,
    because: str,
    **budgets: int,
) -> tuple[NumberedWorldClass, ...]:
    """Retain classes compatible with a required best-play result.

    The required pair concerns the game's forced outcome and optimal length.
    An individual playthrough cannot establish either quantity.
    """
    if not because or len(required) != 2 or any(type(value) is not int for value in required):
        raise ValueError("the required numbered-world outcome and its reason are required")
    inputs = possibilities if isinstance(possibilities, IntegerPossibilities) else possibilities.unknowns
    classes = classify_numbered_world(world, entrance, inputs, **budgets)
    exclusions = []
    for cell in classes:
        proof = cell.proof
        if proof is None or not proof.refutes(*required):
            continue
        description = (
            f"outcome {proof.forced} in {proof.exact_turns} turns" if proof.exact_turns is not None
            else f"forced outcome {proof.forced} within {proof.within_turns} turns"
        )
        exclusions.append((dict(cell.entrance.domain), f"{because}: situation {cell.entrance.outcome} proves {description}"))
    possibilities.exclude_products(exclusions)
    return classes
