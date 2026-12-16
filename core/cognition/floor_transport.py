"""Transport checked integer calculations between affine coordinate frames."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from core.cognition.floor_classes import OpenFloorProgram, bound_integer_floor_program, classify_floor_program, unbounded_affine_form
from core.cognition.floor_polynomial import polynomial_floor_form
from core.cognition.floor_regime import _call, _if, _membership
from core.cognition.floor_symmetry import payoff_counterexample
from core.cognition.integer_affine_count import count_affine_intervals
from core.cognition.integer_affine_frame import AffineExpression, AffineProofLimit, AffineWork
from core.cognition.integer_possibilities import IntegerChoices, IntegerPossibilities, IntegerProgressions
from core.cognition.the_floor_she_stands_on import Code, OutOfFuel, V, _Meter, build


def affine_arguments(
    coordinates: Mapping[str, AffineExpression], outputs: tuple[str, ...], inputs: tuple[str, ...], work: AffineWork,
) -> tuple[Code, ...]:
    arguments = []
    for name in outputs:
        expression = coordinates[name]
        work.charge(1)
        work.check(expression.offset)
        code = Code("a number", value=expression.offset)
        for axis, weight in expression.terms:
            work.charge(4)
            work.check(weight)
            term = build(V(axis), inputs)
            if weight != 1:
                term = Code("times", (Code("a number", value=weight), term))
            code = Code("plus", (code, term))
        arguments.append(code)
    return tuple(arguments)


def next_calibration_position(
    worlds: IntegerPossibilities, inputs: tuple[str, ...], directions: tuple[AffineExpression, ...], *,
    work: AffineWork, space: int,
) -> dict[str, int] | None:
    """Find a retained source position that increases calibration rank."""
    for index, direction in enumerate(directions):
        (expression,) = affine_arguments({"direction": direction}, ("direction",), inputs, work)
        equality = Code("same as", (expression, Code("a number", value=0)))
        share = work.remaining // (len(directions) - index)
        witness, steps = payoff_counterexample(equality, inputs, worlds, fuel=share // 4, integer_bits=work.max_bits)
        work.charge(steps)
        if witness is not None:
            return witness
        if share <= steps:
            continue
        checked = classify_floor_program(
            OpenFloorProgram(equality, inputs), worlds, fuel=share - steps, max_cells=space,
            integer_bits=work.max_bits,
        )
        work.charge(checked.steps)
        for cell in checked.classes:
            if cell.outcome == 0 and cell.size:
                witness, steps = worlds.witness_product_within(cell.domain, max_work=work.remaining)
                work.charge(steps)
                if witness is not None:
                    return witness
    return None


def prove_floor_transport(
    source: OpenFloorProgram, target: OpenFloorProgram, worlds: IntegerPossibilities,
    coordinates: Mapping[str, AffineExpression], target_space: Mapping[str, IntegerChoices],
    *, source_scale: int, expected: OpenFloorProgram | None, admit_within_target: bool = False,
    fuel: int, space: int, integer_bits: int,
) -> dict[str, Any]:
    """Show how to recover the target result from the source and a correction."""
    inputs, outputs = source.scope, target.scope
    if set(inputs) != worlds.unknowns.keys() or set(outputs) != coordinates.keys():
        raise ValueError("the programs and their affine map must cover the declared coordinates")
    if expected is not None and expected.scope != inputs:
        raise ValueError("the correction must read the source coordinates")
    if target_space.keys() - coordinates.keys() or any(
        axis not in worlds.unknowns for change in coordinates.values() for axis, _ in change.terms
    ):
        raise ValueError("target bounds and coordinate maps must refer to their declared frames")
    population, spent = worlds.count_within(fuel)
    if population is None or not population or spent == fuel:
        return {"status": "unresolved", "reason": "a nonempty retained source could not be established", "work": spent}
    work = AffineWork(fuel - spent, integer_bits)
    try:
        work.check(source_scale)
        arguments = affine_arguments(coordinates, outputs, inputs, work)
        admitted = Code("a number", value=1)
        for name, choices in sorted(target_space.items()):
            if isinstance(choices, IntegerProgressions):
                work.charge(len(choices.pieces))
            else:
                work.charge(len(choices) if isinstance(choices, frozenset) else 1)
            legal = _membership(build(V(name), outputs), choices)
            admitted = _if(legal, admitted, Code("a number", value=0))
    except AffineProofLimit as exc:
        return {"status": "unresolved", "reason": str(exc), "work": spent + work.spent}
    spent += work.spent
    result = {"population": population, "source_scale": source_scale}

    def verify(code: Code, available: int, reason: str) -> dict[str, Any]:
        if available <= 0:
            return {"status": "unresolved", "work": fuel, "reason": "the proof budget was exhausted"}
        witness, examined = payoff_counterexample(code, inputs, worlds, fuel=available // 16, integer_bits=integer_bits)
        work = fuel - available + examined
        if witness is not None:
            return {"status": "refuted", "reason": reason, "work": work, "counterexample": witness}
        checked = classify_floor_program(OpenFloorProgram(code, inputs), worlds,
                                         fuel=available - examined, max_cells=space, integer_bits=integer_bits)
        work += checked.steps
        failing = next((cell for cell in checked.classes if cell.outcome == 0 and cell.size), None)
        if failing is not None:
            witness, used = worlds.witness_product_within(failing.domain, max_work=fuel - work)
            return {"status": "refuted", "reason": reason, "work": work + used,
                    **({"counterexample": witness} if witness is not None else {})}
        if checked.complete:
            return {"status": "proved", "work": work}
        return {"status": "unresolved", "work": work, "reason": "some retained source positions remain unchecked"}

    guard = _call(OpenFloorProgram(admitted, outputs), arguments) if target_space else None
    needs_joint_guard = False
    if guard is not None and not admit_within_target:
        guarded = verify(guard, fuel - spent, "the coordinate map leaves the declared target space")
        if guarded["status"] != "proved":
            return {**result, **guarded}
        spent = guarded["work"]
    elif guard is not None:
        result["source_population"] = population
        kept = None
        if all(isinstance(choices, range) and choices.step == 1 for choices in target_space.values()):
            count_work = AffineWork((fuel - spent) // 4, integer_bits)
            intervals = tuple((coordinates[name], axis[0], axis[-1]) for name, axis in target_space.items())
            kept = count_affine_intervals(intervals, worlds, work=count_work)
            spent += count_work.spent
        if kept is None and spent < fuel:
            partition = classify_floor_program(OpenFloorProgram(guard, inputs), worlds, fuel=fuel - spent,
                                               max_cells=space, integer_bits=integer_bits)
            spent += partition.steps
            if partition.complete:
                kept = dict(partition.counts).get(1, 0)
                if 0 < kept < population:
                    restricted = worlds._retain_disjoint_products(
                        (cell.domain for cell in partition.classes if cell.outcome == 1), max_work=fuel - spent,
                    )
                    spent += restricted.work
                    if restricted.worlds is not None:
                        worlds = restricted.worlds
                    else:
                        needs_joint_guard = True
        else:
            needs_joint_guard = kept is not None and 0 < kept < population
        if kept is None:
            result.pop("population")
            return {**result, "status": "unresolved", "work": spent,
                    "reason": "the source support inside the target space could not be counted"}
        result["population"] = kept
        result["excluded_by_target"] = population - kept
        if kept == 0:
            return {**result, "status": "refuted", "work": spent,
                    "reason": "no retained source position maps inside the target space"}

    scaled = source.code if source_scale == 1 else Code("times", (Code("a number", value=source_scale), source.code))
    delta = Code("minus", (_call(target, arguments), scaled))
    if expected is not None:
        claim = Code("same as", (delta, expected.code))
        if needs_joint_guard:
            assert guard is not None
            claim = _if(guard, claim, Code("a number", value=1))
        checked = verify(claim, fuel - spent,
                         "the supplied correction differs on a retained source position")
        return {**result, **checked, "correction": "supplied" if checked["status"] == "proved" else None}
    program = OpenFloorProgram(delta, inputs)
    symbolic = _Meter((fuel - spent) // 3, integer_bits=integer_bits)
    form = None
    if bound_integer_floor_program(program, worlds.unknowns, meter=symbolic) is not None:
        affine_budget = _Meter((symbolic.limit - symbolic.used) // 3, integer_bits=integer_bits)
        try:
            affine = unbounded_affine_form(program, meter=affine_budget)
        except OutOfFuel:
            affine = None
        symbolic.step(affine_budget.used)
        try:
            if affine is None:
                form = polynomial_floor_form(delta, (None,) * len(inputs), meter=symbolic)
            else:
                offset, coefficients = affine
                form = {tuple(int(axis == name) for axis in reversed(inputs)): value
                        for name, value in coefficients.items()}
                form[(0,) * len(inputs)] = offset
            if form is not None:
                symbolic.step(len(form) * (1 + len(inputs) + len(form).bit_length()))
        except OutOfFuel:
            form = None
    spent += symbolic.used
    if form is not None:
        constant = form.pop((0,) * len(inputs), 0)
        terms = [
            {"coefficient": str(value), "powers": {name: power for name, power in zip(reversed(inputs), powers, strict=True) if power}}
            for powers, value in sorted(form.items())
        ]
        if not terms or len(json.dumps(terms, separators=(",", ":"))) <= 32_000:
            return {**result, "status": "proved", "work": spent, "correction": str(constant),
                    **({"correction_terms": terms} if terms else {})}
    if spent >= fuel:
        return {**result, "status": "unresolved", "work": spent, "reason": "the proof budget was exhausted"}
    # Pair each value with its admission bit. Both remain exact even when
    # the admitted support cannot be materialized as a union of products.
    if needs_joint_guard:
        assert guard is not None
        delta = _if(guard, Code("plus", (Code("times", (Code("a number", value=2), delta)),
                                         Code("a number", value=1))),
                    Code("a number", value=0))
    partition = classify_floor_program(OpenFloorProgram(delta, inputs), worlds, fuel=fuel - spent,
                                       max_cells=space, integer_bits=integer_bits)
    counts = partition.counts
    if needs_joint_guard:
        counts = tuple(((value - 1) // 2, count) for value, count in counts if value % 2)
    if not partition.complete or len(counts) != 1:
        return {**result, "status": "unresolved", "work": spent + partition.steps,
                "reason": "a single additive correction could not be established"}
    return {**result, "status": "proved", "work": spent + partition.steps, "correction": str(counts[0][0])}
