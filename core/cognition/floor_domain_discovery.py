"""Derive finite state products from Floor guards and successor envelopes."""
from __future__ import annotations

import math
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from functools import reduce

from core.cognition.floor_classes import (
    IntegerChoices,
    OpenFloorProgram,
    bound_affine_floor_program,
    classify_floor_program,
    unbounded_affine_form,
)
from core.cognition.floor_polynomial import multiaffine_box_bounds, polynomial_floor_form
from core.cognition.integer_possibilities import IntegerProgressions, _intersect_axis, choices_size
from core.cognition.floor_regime import FloorTransitionModel
from core.cognition.the_floor_she_stands_on import Code, FloorResourceLimit, OutOfFuel, V, _Meter, build


@dataclass(frozen=True, slots=True)
class _Bounds:
    low: int | None = None
    high: int | None = None


_Product = dict[str, _Bounds] | None  # None denotes an empty product.
_AffineForm = tuple[int, dict[str, int]]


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


def _guard_products(
    program: OpenFloorProgram, meter: _Meter,
    *, known: Mapping[str, _Bounds] | None = None, project: str | None = None,
) -> tuple[_Product, _Product]:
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
        low = high = offset
        if len(coefficients) == 1:
            (name, coefficient), = coefficients.items()
        else:
            if known is None or project not in coefficients:
                return {}, {}
            name, coefficient = project, coefficients[project]
            for variable, weight in coefficients.items():
                if variable == name:
                    continue
                meter.step()
                bound = known.get(variable)
                if bound is None or bound.low is None or bound.high is None:
                    return {}, {}
                least, greatest = sorted((weight * bound.low, weight * bound.high))
                low = meter.check_value(low + least)
                high = meter.check_value(high + greatest)
        if term.head == "below":
            if coefficient > 0:
                return {name: _Bounds(high=(-low - 1) // coefficient)}, {
                    name: _Bounds(low=(-high - 1) // coefficient + 1),
                }
            return {name: _Bounds(low=low // -coefficient + 1)}, {name: _Bounds(high=high // -coefficient)}
        if coefficient < 0:
            low, high, coefficient = -high, -low, -coefficient
        first, last = -(high // coefficient), -low // coefficient
        equal = {name: _Bounds(first, last)} if first <= last else None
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


def _restrict_product(
    domains: Mapping[str, IntegerChoices], bounds: _Product, meter: _Meter,
) -> Mapping[str, IntegerChoices] | None:
    if bounds is None:
        return None
    restricted = dict(domains)
    for name, bound in bounds.items():
        choices = domains[name]
        if isinstance(choices, range):
            meter.step()
            first, last = choices[0], choices[-1]
        elif isinstance(choices, IntegerProgressions):
            meter.step(len(choices.pieces))
            first, last = choices.pieces[0][0], choices.pieces[-1][-1]
        else:
            meter.step(3 * len(choices))
            first, last = min(choices), max(choices)
        low = max(first, bound.low) if bound.low is not None else first
        high = min(last, bound.high) if bound.high is not None else last
        if (low, high) != (first, last):
            overlap = _intersect_axis(choices, range(low, high + 1))
            if not overlap:
                return None
            restricted[name] = overlap
    return restricted


def _bound_successor(
    program: OpenFloorProgram, domains: Mapping[str, IntegerChoices], meter: _Meter,
) -> tuple[int, int] | None:
    """Bound each reachable result of a conditional transition."""
    bounds = bound_affine_floor_program(program, domains, meter=meter)
    if bounds is not None:
        return bounds
    if program.code.head != "if":
        probe = _Meter((meter.limit - meter.used) // 4, integer_bits=meter.integer_bits)
        try:
            box = tuple(_choice_bounds(domains[name], probe) for name in reversed(program.scope))
            form = polynomial_floor_form(program.code, tuple(lo if lo == hi else None for lo, hi in box), meter=probe)
            if form is not None:
                return multiaffine_box_bounds(form, tuple(span for span in box if span[0] != span[1]), meter=probe)
        except (OutOfFuel, FloorResourceLimit):
            pass
        finally:
            meter.step(probe.used)
        return None
    condition, yes, no = program.code.parts
    guards = _guard_products(OpenFloorProgram(condition, program.scope), meter)
    reachable = []
    for term, guard in zip((yes, no), guards, strict=True):
        region = _restrict_product(domains, guard, meter)
        if region is None:
            continue
        branch = _bound_successor(OpenFloorProgram(term, program.scope), region, meter)
        if branch is None:
            return None
        reachable.append(branch)
    if not reachable:
        return None
    return min(low for low, _ in reachable), max(high for _, high in reachable)


@dataclass(frozen=True, slots=True)
class FloorDomainDiscovery:
    state: tuple[tuple[str, range], ...] | None
    steps: int
    reason: str = ""


def discover_action_domain(
    model: FloorTransitionModel, *, fuel: int, state: Mapping[str, IntegerChoices] | None = None,
) -> tuple[IntegerChoices | None, int]:
    """Project each accepting path onto the action axis, retaining gaps between paths."""
    meter = _Meter(fuel, integer_bits=4096)
    scope = model.legal.scope
    intervals = []
    try:
        _, safe = _guard_products(model.bad, meter)
        _, still_active = _guard_products(model.exit, meter)
        initial = _intersection(safe, still_active)
        if state is not None:
            initial = _intersection(initial, {name: _Bounds(*_choice_bounds(values, meter)) for name, values in state.items()})
        pending = [] if initial is None else [(model.legal.code, initial)]
        while pending:
            term, region = pending.pop()
            meter.step(1 + len(region))
            if term.head == "if":
                condition, yes, no = term.parts
                guards = _guard_products(OpenFloorProgram(condition, scope), meter, known=region, project=model.action)
                for branch, guard in zip((yes, no), guards, strict=True):
                    admitted = _intersection(region, guard)
                    if admitted is not None:
                        pending.append((branch, admitted))
                continue
            allowed, _ = _guard_products(OpenFloorProgram(term, scope), meter, known=region, project=model.action)
            legal = _intersection(region, allowed)
            if legal is None:
                continue
            action = legal.get(model.action, _Bounds())
            if action.low is None or action.high is None:
                return None, meter.used
            intervals.append((meter.check_value(action.low), meter.check_value(action.high)))
        meter.step(len(intervals) * max(1, len(intervals).bit_length()))
    except (OutOfFuel, FloorResourceLimit):
        return None, meter.used
    pieces: list[range] = []
    for low, high in sorted(intervals):
        if pieces and low <= pieces[-1].stop:
            pieces[-1] = range(pieces[-1].start, max(high + 1, pieces[-1].stop))
        else:
            pieces.append(range(low, high + 1))
    if not pieces:
        return None, meter.used
    return (pieces[0] if len(pieces) == 1 else IntegerProgressions(tuple(pieces))), meter.used


def _choice_bounds(choices: IntegerChoices, meter: _Meter) -> tuple[int, int]:
    if isinstance(choices, IntegerProgressions):
        meter.step(2)
        return choices.pieces[0][0], choices.pieces[-1][-1]
    if isinstance(choices, range):
        meter.step(2)
        return choices[0], choices[-1]
    meter.step(2 * len(choices))
    return min(choices), max(choices)


def _comparisons(program: OpenFloorProgram, meter: _Meter) -> Iterator[Code]:
    pending = [program.code]
    while pending:
        term = pending.pop()
        meter.step()
        if term.head in {"given a thing", "as it is written"}:
            continue
        pending.extend(reversed(term.parts))
        if term.head in {"same as", "below"}:
            yield term


def _affine_boundaries(program: OpenFloorProgram, meter: _Meter) -> Iterator[tuple[str, _AffineForm]]:
    for term in _comparisons(program, meter):
        difference = OpenFloorProgram(Code("minus", term.parts), program.scope)
        if (form := unbounded_affine_form(difference, meter=meter)) is not None:
            yield term.head, form


def _write_affine(state: tuple[str, ...], offset: int, coefficients: dict[str, int], meter: _Meter) -> Code:
    term = Code("a number", value=meter.check_value(offset))
    for name in state:
        if (weight := coefficients.get(name, 0)):
            meter.step()
            read = build(V(name), state)
            if weight != 1:
                read = Code("times", (read, Code("a number", value=meter.check_value(weight))))
            term = Code("plus", (term, read))
    return term


def _modular_witnesses(
    model: FloorTransitionModel, actions: IntegerChoices, meter: _Meter,
) -> Iterator[Code]:
    if isinstance(actions, range):
        pieces = (actions,)
    elif isinstance(actions, IntegerProgressions):
        pieces = actions.pieces
    else:
        return

    scope = model.legal.scope

    def number(value: int) -> Code:
        return Code("a number", value=meter.check_value(value))

    for check in _comparisons(model.legal, meter):
        if check.head != "same as":
            continue
        left, right = check.parts
        if right.head == "left over":
            left, right = right, left
        if left.head != "left over":
            continue
        dividend, modulus = left.parts
        reduced_modulus = unbounded_affine_form(OpenFloorProgram(modulus, scope), meter=meter)
        if reduced_modulus is None or reduced_modulus[1] or reduced_modulus[0] == 0:
            continue
        magnitude = abs(reduced_modulus[0])
        difference = OpenFloorProgram(Code("minus", (right, dividend)), scope)
        affine = unbounded_affine_form(difference, meter=meter)
        if affine is None:
            continue
        offset, coefficients = affine
        if not (factor := -coefficients.get(model.action, 0)):
            continue

        for piece in pieces:
            meter.step()
            # For action = start + step * k, solve the remaining
            # linear congruence for k modulo a reduced modulus.
            stride_factor = meter.check_value(factor * piece.step)
            divisor = math.gcd(stride_factor, magnitude)
            period = magnitude // divisor
            inverse = pow(stride_factor // divisor, -1, period)
            constant = meter.check_value(offset - factor * piece.start)
            needed = _write_affine(model.state, constant, coefficients, meter)
            quotient = needed if divisor == 1 else Code("over", (needed, number(divisor)))
            unwrapped = quotient if inverse == 1 else Code("times", (quotient, number(inverse)))
            first = Code("left over", (unwrapped, number(period)))
            limit = number(choices_size(piece) - 1)
            periods = Code("over", (Code("minus", (limit, first)), number(period)))
            last = Code("plus", (first, Code("times", (periods, number(period)))))
            for index in (first, last):
                meter.step()
                yield Code("plus", (number(piece.start), Code("times", (number(piece.step), index))))


def _successor_boundaries(
    model: FloorTransitionModel, inputs: Mapping[str, IntegerChoices], meter: _Meter,
) -> Iterator[tuple[str, _AffineForm]]:
    successors = {
        name: unbounded_affine_form(program, meter=meter)
        for name, program in zip(model.state, model.successor, strict=True)
    }
    for predicate in (model.bad, model.exit):
        for comparison, (offset, fields) in _affine_boundaries(predicate, meter):
            combined: dict[str, int] = {}
            for field, weight in fields.items():
                form = successors[field]
                if form is None:
                    break
                constant, coefficients = form
                offset = meter.check_value(offset + weight * constant)
                for name, coefficient in coefficients.items():
                    meter.step()
                    combined[name] = meter.check_value(combined.get(name, 0) + weight * coefficient)
            else:
                if combined.get(model.action):
                    yield comparison, (offset, combined)
    for field, form in successors.items():
        if form is not None and form[1].get(model.action):
            for endpoint in dict.fromkeys(_choice_bounds(inputs[field], meter)):
                yield "same as", (meter.check_value(form[0] - endpoint), form[1])


def discover_action_witnesses(
    model: FloorTransitionModel, actions: IntegerChoices | None, inputs: Mapping[str, IntegerChoices],
    *, fuel: int, max_candidates: int,
) -> tuple[tuple[OpenFloorProgram, ...], int]:
    """Invert supported legality and successor constraints into state-only witnesses."""
    meter = _Meter(fuel, integer_bits=4096)
    proposals: dict[Code, None] = {}

    def number(value: int) -> Code:
        return Code("a number", value=meter.check_value(value))

    def propose(comparison: str, offset: int, coefficients: dict[str, int]) -> None:
        factor = coefficients.get(model.action, 0)
        if not factor:
            return
        low = high = offset
        for name in model.disturbance:
            if (weight := coefficients.get(name, 0)):
                first, last = _choice_bounds(inputs[name], meter)
                lower, upper = sorted((weight * first, weight * last))
                low = meter.check_value(low + lower)
                high = meter.check_value(high + upper)

        for constant in dict.fromkeys((low, high)):
            other = _write_affine(model.state, constant, coefficients, meter)
            if comparison == "same as":
                numerator, denominator = Code("minus", (number(0), other)), factor
            elif factor > 0:
                numerator, denominator = Code("minus", (number(-1), other)), factor
            else:
                numerator, denominator = Code("plus", (other, number(-factor))), -factor
            boundary = numerator if denominator == 1 else Code("over", (numerator, number(denominator)))
            # For a strict comparison the truth value changes between adjacent integers.
            choices = (boundary,) if comparison == "same as" else (
                boundary, Code("plus", (boundary, number(1 if factor > 0 else -1))),
            )
            for value in choices:
                meter.step()
                proposals.setdefault(value, None)
                if len(proposals) >= max_candidates:
                    return

    def add_boundaries(boundaries: Iterator[tuple[str, _AffineForm]]) -> None:
        for comparison, (offset, coefficients) in boundaries:
            propose(comparison, offset, coefficients)
            if len(proposals) >= max_candidates:
                break

    try:
        add_boundaries(_affine_boundaries(model.legal, meter))
        if actions is not None and len(proposals) < max_candidates:
            for witness in _modular_witnesses(model, actions, meter):
                proposals.setdefault(witness, None)
                if len(proposals) >= max_candidates:
                    break
        if len(proposals) < max_candidates:
            add_boundaries(_successor_boundaries(model, inputs, meter))
        if actions is not None and len(proposals) < max_candidates:
            pieces = actions.pieces if isinstance(actions, IntegerProgressions) else (actions,)
            for piece in pieces:
                for value in _choice_bounds(piece, meter):
                    proposals.setdefault(number(value), None)
                    if len(proposals) >= max_candidates:
                        break
                if len(proposals) >= max_candidates:
                    break
    except (OutOfFuel, FloorResourceLimit):
        # Earlier candidates still require the original verifier.
        pass
    return tuple(OpenFloorProgram(code, model.state) for code in proposals), meter.used


@dataclass(frozen=True, slots=True)
class FloorChoiceDiscovery:
    choices: IntegerChoices | None
    steps: int
    reason: str = ""


def discover_decision_choices(
    guard: OpenFloorProgram, candidates: IntegerChoices | None, *, fuel: int, max_cells: int,
) -> FloorChoiceDiscovery:
    """Discover exactly the choices allowed by a single-decision predicate."""
    (name,) = guard.scope
    meter = _Meter(fuel, integer_bits=4096)
    try:
        if candidates is None:
            possible, _ = _guard_products(guard, meter)
            if possible is None:
                return FloorChoiceDiscovery(frozenset(), meter.used, "the decision predicate has no choices")
            envelope = _integer_product(possible, (name,))
            if envelope is None:
                return FloorChoiceDiscovery(None, meter.used, "the decision predicate has no proved finite envelope")
            candidates = envelope[name]
        if meter.used == meter.limit:
            return FloorChoiceDiscovery(None, meter.used, "the choice proof exhausted its work budget")
        truth = OpenFloorProgram(Code("if", (guard.code, Code("a number", value=1), Code("a number", value=0))), guard.scope)
        partition = classify_floor_program(truth, {name: candidates}, fuel=meter.limit - meter.used,
                                           max_cells=max_cells, integer_bits=4096)
        meter.step(partition.steps)
        if not partition.complete:
            return FloorChoiceDiscovery(None, meter.used, "the decision predicate was unresolved on part of its domain")
        count = dict(partition.counts).get(1, 0)
        if not count:
            return FloorChoiceDiscovery(frozenset(), meter.used, "the decision predicate has no choices")
        if count == choices_size(candidates):
            return FloorChoiceDiscovery(candidates, meter.used)
        cells = []
        for cell in partition.classes:
            if cell.outcome == 1:
                choices = cell.domain[0][1]
                cells.extend(choices.pieces if isinstance(choices, IntegerProgressions) else (choices,))
        low = high = None
        stride = 0
        for cell in cells:
            if isinstance(cell, range):
                meter.step(2)
                first, last, step = cell[0], cell[-1], cell.step if choices_size(cell) > 1 else 0
            else:
                meter.step(3 * len(cell))
                first, last = min(cell), max(cell)
                step = reduce(math.gcd, (item - first for item in cell), 0)
            if low is not None:
                stride = math.gcd(stride, first - low)
            stride = math.gcd(stride, step)
            low = first if low is None else min(low, first)
            high = last if high is None else max(high, last)
        assert low is not None and high is not None
        # Every accepted cell lies in this progression. Equal cardinality
        # proves that there are no gaps, including between the cells.
        progression = range(low, high + 1, stride or 1)
        if choices_size(progression) == count:
            return FloorChoiceDiscovery(progression, meter.used)
        if len(cells) <= max_cells:
            pieces = []
            for cell in cells:
                if isinstance(cell, range):
                    pieces.append(cell)
                elif len(cell) == 1:
                    value = next(iter(cell))
                    pieces.append(range(value, value + 1))
                else:
                    break
            if len(pieces) == len(cells):
                ordered = tuple(sorted(pieces, key=lambda part: part[0]))
                if all(a[-1] < b[0] for a, b in zip(ordered, ordered[1:])):
                    return FloorChoiceDiscovery(IntegerProgressions(ordered), meter.used)
        if count <= max_cells:
            meter.step(count)
            return FloorChoiceDiscovery(frozenset(value for cell in cells for value in cell), meter.used)
    except (OutOfFuel, FloorResourceLimit) as exc:
        return FloorChoiceDiscovery(None, meter.used, str(exc))
    return FloorChoiceDiscovery(None, meter.used, "the proved choice union exceeds its representation budget")


def discover_regime_domain(
    model: FloorTransitionModel,
    disturbances: Mapping[str, IntegerChoices],
    actions: IntegerChoices | None,
    *,
    fuel: int,
    integer_bits: int = 4096,
) -> FloorDomainDiscovery:
    """Find a candidate finite state product containing all entries.

    With a finite action envelope, widen using every possible successor.
    Otherwise derive a candidate from the state guards and let the invariant
    verifier decide successor closure under a particular policy.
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
        while actions is not None:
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
