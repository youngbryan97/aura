"""Derive finite state products from Floor guards and successor envelopes."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from core.cognition.floor_classes import (
    IntegerChoices,
    OpenFloorProgram,
    bound_affine_floor_program,
    unbounded_affine_form,
)
from core.cognition.floor_regime import FloorTransitionModel
from core.cognition.the_floor_she_stands_on import Code, FloorResourceLimit, OutOfFuel, _Meter


@dataclass(frozen=True, slots=True)
class _Bounds:
    low: int | None = None
    high: int | None = None


_Product = dict[str, _Bounds] | None  # None denotes an empty product.


def _intersection(left: _Product, right: _Product) -> _Product:
    if left is None or right is None:
        return None
    out = left.copy()
    for name, bounds in right.items():
        old = out.get(name, _Bounds())
        lower = max((value for value in (old.low, bounds.low) if value is not None), default=None)
        upper = min((value for value in (old.high, bounds.high) if value is not None), default=None)
        if lower is not None and upper is not None and lower > upper:
            return None
        out[name] = _Bounds(lower, upper)
    return out


def _hull(left: _Product, right: _Product) -> _Product:
    if left is None:
        return right
    if right is None:
        return left
    out = {}
    for name in left.keys() & right.keys():
        a, b = left[name], right[name]
        out[name] = _Bounds(
            min(a.low, b.low) if a.low is not None and b.low is not None else None,
            max(a.high, b.high) if a.high is not None and b.high is not None else None,
        )
    return out


def _guard_products(program: OpenFloorProgram, meter: _Meter) -> tuple[_Product, _Product]:
    """Overapproximate the true and false regions of a Floor predicate."""
    def visit(term: Code) -> tuple[_Product, _Product]:
        meter.step()
        if term.head == "if":
            condition, yes, no = term.parts
            c_yes, c_no = visit(condition)
            y_yes, y_no = visit(yes)
            n_yes, n_no = visit(no)
            return (
                _hull(_intersection(c_yes, y_yes), _intersection(c_no, n_yes)),
                _hull(_intersection(c_yes, y_no), _intersection(c_no, n_no)),
            )
        comparison = term.head in {"below", "same as"}
        difference = Code("minus", term.parts) if comparison else term
        form = unbounded_affine_form(OpenFloorProgram(difference, program.scope), meter=meter)
        if form is None:
            return {}, {}
        offset, coefficients = form
        if not coefficients:
            truth = offset < 0 if term.head == "below" else offset == 0 if comparison else offset != 0
            return ({}, None) if truth else (None, {})
        if len(coefficients) != 1:
            return {}, {}
        (name, coefficient), = coefficients.items()
        if term.head == "below":
            if coefficient > 0:
                upper = (-offset - 1) // coefficient
                return {name: _Bounds(high=upper)}, {name: _Bounds(low=upper + 1)}
            lower = offset // -coefficient + 1
            return {name: _Bounds(low=lower)}, {name: _Bounds(high=lower - 1)}
        root, remainder = divmod(-offset, coefficient)
        equal = {name: _Bounds(root, root)} if remainder == 0 else None
        return (equal, {}) if comparison else ({}, equal)

    return visit(program.code)


def _integer_product(bounds: _Product, names: tuple[str, ...]) -> dict[str, range] | None:
    if bounds is None:
        return None
    values = {}
    for name in names:
        interval = bounds.get(name, _Bounds())
        if interval.low is None or interval.high is None:
            return None
        values[name] = range(interval.low, interval.high + 1)
    return values


def _bound_successor(
    program: OpenFloorProgram, domains: Mapping[str, IntegerChoices], meter: _Meter,
) -> tuple[int, int] | None:
    """Bound each reachable result of a conditional transition."""
    bounds = bound_affine_floor_program(program, domains, meter=meter)
    if bounds is not None or program.code.head != "if":
        return bounds
    _, yes, no = program.code.parts
    left = _bound_successor(OpenFloorProgram(yes, program.scope), domains, meter)
    right = _bound_successor(OpenFloorProgram(no, program.scope), domains, meter)
    if left is None or right is None:
        return None
    return min(left[0], right[0]), max(left[1], right[1])


@dataclass(frozen=True, slots=True)
class FloorDomainDiscovery:
    state: tuple[tuple[str, range], ...] | None
    steps: int
    reason: str = ""


def discover_action_domain(model: FloorTransitionModel, *, fuel: int) -> tuple[range | None, int]:
    """Read a finite envelope for every legal action from the model's guard."""
    meter = _Meter(fuel)
    try:
        legal, _ = _guard_products(model.legal, meter)
        choices = _integer_product(legal, (model.action,))
    except (OutOfFuel, FloorResourceLimit):
        choices = None
    return (choices[model.action] if choices else None), meter.used


def discover_regime_domain(
    model: FloorTransitionModel,
    disturbances: Mapping[str, IntegerChoices],
    actions: IntegerChoices,
    *,
    fuel: int,
    integer_bits: int = 4096,
) -> FloorDomainDiscovery:
    """Enclose the entries and every successor of a safe, active legal state.

    Guard bounds accelerate closure of the abstract iteration. The entry
    envelope and successor inclusion discharge separate proof obligations.
    The discovered product is passed to the original invariant verifier.
    """
    if set(disturbances) != set(model.disturbance):
        raise ValueError("domain discovery requires a contract for every disturbance")
    meter = _Meter(fuel, integer_bits=integer_bits)

    def unresolved(reason: str) -> FloorDomainDiscovery:
        return FloorDomainDiscovery(None, meter.used, reason)

    try:
        entries, _ = _guard_products(model.entry, meter)
        if entries is None or _integer_product(entries, model.state) is None:
            return unresolved("the entry predicate has no established finite envelope")
        _, continuing = _guard_products(model.exit, meter)
        _, safe = _guard_products(model.bad, meter)
        legal, _ = _guard_products(model.legal, meter)
        active = _intersection(_intersection(continuing, safe), legal)
        # Widen directly to limits proved by the guards. Every extra state
        # must satisfy the same independent successor inclusion check.
        envelope = dict(entries)
        if active is not None:
            for name in model.state:
                entry = entries[name]
                guard = active.get(name, _Bounds())
                envelope[name] = _Bounds(
                    min(entry.low, guard.low) if guard.low is not None else entry.low,
                    max(entry.high, guard.high) if guard.high is not None else entry.high,
                )
        while True:
            meter.step(len(model.state))
            current = _intersection(envelope, active)
            if current is None:
                break
            inputs = _integer_product(current, model.state)
            if inputs is None:
                return unresolved("the active state envelope is not finite")
            domains = {**inputs, **disturbances, model.action: actions}
            outputs = {}
            for name, term in zip(model.state, model.successor, strict=True):
                output = _bound_successor(term, domains, meter)
                if output is None:
                    return unresolved(f"could not bound successor for {name}")
                outputs[name] = _Bounds(*map(meter.check_value, output))
            widened = _hull(envelope, outputs)
            if widened == envelope:
                break
            envelope = widened
    except (OutOfFuel, FloorResourceLimit) as exc:
        return unresolved(str(exc))
    assert envelope is not None
    closed = _integer_product(envelope, model.state)
    return FloorDomainDiscovery(tuple(closed.items()) if closed is not None else None, meter.used)
