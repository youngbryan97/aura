"""Exact, bounded evaluation of integer floor programs over product domains.

The floor requests a split only when evaluation reads an input that has several
possible values. Oversized splits can use affine identities and interval bounds. If it returns an integer, every remaining value in the product
would take the same evaluation steps and produce that integer. A resource bound
or an invalid operation leaves the class unresolved. The proof concerns the
supplied floor term and input encoding.
"""
from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Literal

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
from core.cognition.what_a_small_world_comes_to import WorkedByNumber
from core.cognition.what_could_still_be import WhatCouldStillBe

Domain = tuple[tuple[str, frozenset[int]], ...]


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


@dataclass(frozen=True, slots=True)
class FloorClass:
    domain: Domain
    outcome: int | None
    status: Literal["computed", "fuel", "integer_size", "cells", "stuck", "non_integer"]

    @property
    def size(self) -> int:
        return math.prod(len(values) for _, values in self.domain)


@dataclass(frozen=True, slots=True)
class FloorPartition:
    classes: tuple[FloorClass, ...]
    #: Charged evaluation and continuation work. Refused work is unspent.
    steps: int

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


@dataclass(frozen=True, slots=True)
class _AffineFloor:
    meter: _Meter
    bounds: dict[int, tuple[int, int]] | None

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
        low = high = form.offset
        for index, coefficient in form.coefficients:
            first, second = self.bounds[index]
            ends = first * coefficient, second * coefficient
            low += min(ends)
            high += max(ends)
        return low, high

    def truth(self, value: object) -> bool:
        bounds = self.limits(self.form(value))
        if bounds is not None:
            low, high = bounds
            if low == high == 0:
                return False
            if low > 0 or high < 0:
                return True
        raise _UnknownAbstraction

    def compute(self, head: str, left: object, right: object) -> int | _Affine:
        if type(left) is int and type(right) is int:
            return ARITHMETIC[head](left, right)
        a, b = self.form(left), self.form(right)
        if head == "times":
            if a.coefficients and b.coefficients:
                raise _UnknownAbstraction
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
    Unsupported nonlinear operations, unknown branches and failed work abstain.
    """
    if any(type(value) is not int or value < 1 for value in (fuel, integer_bits)):
        raise ValueError("floor proof budgets must be positive integers")
    meter = _Meter(fuel, integer_bits=integer_bits)
    meter.algebra = _AffineFloor(meter, None)
    values = tuple(_Affine(0, ((index, 1),)) for index in range(len(program.scope)))
    try:
        result = run(program.code, values, meter=meter)
    except (_UnknownAbstraction, OutOfFuel, FloorResourceLimit, Stuck):
        return None
    return result if type(result) is int else None


def _prove_large_class(read: _FloorRead, cell: Domain, meter: _Meter) -> int | None:
    bounds = {}
    values = {}
    for index, (_, group) in enumerate(reversed(cell)):
        if len(group) > 1:
            meter.step(2 * len(group))
            bounds[index] = (meter.check_value(min(group)), meter.check_value(max(group)))
            values[index] = _Affine(0, ((index, 1),))
    meter.algebra = _AffineFloor(meter, bounds)
    try:
        result = read.with_values(values, meter)
    finally:
        meter.algebra = None
    return result if type(result) is int else None


def classify_floor_program(
    program: OpenFloorProgram,
    inputs: Mapping[str, Iterable[int]],
    *,
    fuel: int = ENOUGH_STEPS,
    max_cells: int = 1024,
    integer_bits: int = 4096,
) -> FloorPartition:
    """Evaluate an open floor term built with the input names as its outer scope."""
    if any(type(value) is not int or value < 1 for value in (fuel, max_cells, integer_bits)):
        raise ValueError("floor class budgets must be positive integers")
    if inputs.keys() != set(program.scope):
        raise ValueError("the finite domain must cover exactly the program's input names")
    domain = tuple((name, frozenset(inputs[name])) for name in program.scope)
    if any(not values or any(type(v) is not int for v in values) for _, values in domain):
        raise ValueError("floor inputs need named, nonempty integer domains")

    env = tuple(
        next(iter(values)) if len(values) == 1 else UndeterminedInput(index)
        for index, (_, values) in enumerate(reversed(domain))
    )
    pending: list[tuple[Domain, _FloorRead | None, int]] = [(domain, None, 0)]
    classes: list[FloorClass] = []
    meter = _Meter(fuel, integer_bits=integer_bits)
    while pending:
        cell, continuation, chosen = pending.pop()
        try:
            result = (
                run(program.code, env, meter=meter)
                if continuation is None else continuation.with_value(chosen, meter)
            )
        except InputDemand as demand:
            read = demand.continuation
            at = len(cell) - 1 - read.index
            name, values = cell[at]
            if len(classes) + len(pending) + len(values) > max_cells:
                try:
                    outcome = _prove_large_class(read, cell, meter)
                except (_UnknownAbstraction, FloorResourceLimit, Stuck):
                    outcome = None
                except OutOfFuel:
                    classes.append(FloorClass(cell, None, "fuel"))
                    classes.extend(FloorClass(unread, None, "fuel") for unread, _, _ in reversed(pending))
                    break
                classes.append(FloorClass(cell, outcome, "cells" if outcome is None else "computed"))
            else:
                for value in sorted(values, reverse=True):
                    branch = (*cell[:at], (name, frozenset({value})), *cell[at + 1 :])
                    pending.append((branch, read, value))
        except OutOfFuel:
            classes.append(FloorClass(cell, None, "fuel"))
            classes.extend(FloorClass(unread, None, "fuel") for unread, _, _ in reversed(pending))
            break
        except FloorResourceLimit:
            classes.append(FloorClass(cell, None, "integer_size"))
        except Stuck:
            classes.append(FloorClass(cell, None, "stuck"))
        else:
            if type(result) is int:
                classes.append(FloorClass(cell, result, "computed"))
            else:
                classes.append(FloorClass(cell, None, "non_integer"))
    from core.verify.turn_receipt import record_floor_class_work

    record_floor_class_work(meter.used, Counter(cell.status for cell in classes if cell.status != "computed"))
    return FloorPartition(tuple(classes), meter.used)


def observe_floor_result(
    possibilities: WhatCouldStillBe,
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
    partition = classify_floor_program(program, possibilities.unknowns, fuel=fuel, max_cells=max_cells)
    # Preserve every axis of each proven class. An input introduced later
    # falls outside this proof until a fresh evaluation covers it.
    possibilities.exclude_products(
        (dict(cell.domain), f"{because}: the program yields {cell.outcome}, observed {observed}")
        for cell in partition.classes
        if cell.status == "computed" and cell.outcome != observed
    )
    return partition


def compare_floor_programs(
    left: OpenFloorProgram, right: OpenFloorProgram, inputs: Mapping[str, Iterable[int]], **budgets: int,
) -> FloorPartition:
    """Check integer-output equivalence over every completed class."""
    if left.scope != right.scope:
        raise ValueError("the programs must share a named input scope")
    equality = OpenFloorProgram(Code("same as", (left.code, right.code)), left.scope)
    return classify_floor_program(equality, inputs, **budgets)


@dataclass(frozen=True, slots=True)
class NumberedWorldClass:
    entrance: FloorClass
    forced: int | None
    turns: int | None


def classify_numbered_world(
    world: WorkedByNumber,
    entrance: OpenFloorProgram,
    inputs: Mapping[str, Iterable[int]],
    **budgets: int,
) -> tuple[NumberedWorldClass, ...]:
    """Lift exact world outcomes through a computed entrance map.

    The map assigns each input class to a numbered situation. Its result
    covers every member that reaches that situation in this world contract.
    An incomplete world or unlisted entrance leaves the class undecided.
    """
    partition = classify_floor_program(entrance, inputs, **budgets)
    outcomes = []
    for cell in partition.classes:
        outcome = (
            world.what_it_comes_to(cell.outcome)
            if world.complete and cell.outcome is not None else None
        )
        outcomes.append(NumberedWorldClass(cell, *(outcome or (None, None))))
    return tuple(outcomes)


def require_numbered_world_result(
    possibilities: WhatCouldStillBe,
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
    classes = classify_numbered_world(world, entrance, possibilities.unknowns, **budgets)
    possibilities.exclude_products(
        (dict(cell.entrance.domain), f"{because}: situation {cell.entrance.outcome} yields {(cell.forced, cell.turns)}")
        for cell in classes
        if cell.forced is not None and (cell.forced, cell.turns) != required
    )
    return classes
