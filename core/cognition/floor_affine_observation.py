"""Exact joint evidence from affine threshold observations."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from core.cognition.floor_classes import OpenFloorProgram, bound_integer_floor_program, unbounded_affine_form
from core.cognition.floor_regime import _call
from core.cognition.integer_affine_count import count_affine_region
from core.cognition.integer_affine_frame import AffineExpression, AffineWork
from core.cognition.integer_possibilities import IntegerPossibilities
from core.cognition.the_floor_she_stands_on import Code, OutOfFuel, _Meter

_Bound = tuple[AffineExpression, int]


@dataclass(frozen=True, slots=True)
class AffineObservations:
    hypotheses: Counter[int]
    joints: dict[str, Counter[tuple[int, int]]]
    readings: tuple[tuple[str, int, int], ...]
    conflict: tuple[str, int] | None = None


def _comparison_difference(code: Code, meter: _Meter) -> Code | None:
    # This includes a comparison carried into a prior coordinate frame,
    # where Floor has applied one pure argument to each bound variable.
    arguments = []
    while code.head == "of":
        meter.step()
        code, argument = code.parts
        arguments.append(argument)
    for _ in arguments:
        meter.step()
        if code.head != "given a thing":
            return None
        code, = code.parts
    if code.head != "below":
        return None
    difference = Code("minus", code.parts)
    return _call(OpenFloorProgram(difference, tuple(map(str, range(len(arguments))))),
                 tuple(reversed(arguments))) if arguments else difference


def _threshold(program: OpenFloorProgram, worlds: IntegerPossibilities, meter: _Meter) -> _Bound | None:
    try:
        difference = _comparison_difference(program.code, meter)
        if difference is None or bound_integer_floor_program(program, worlds.unknowns, meter=meter) is None:
            return None
        # Below zero means at most minus one on integer inputs.
        form = unbounded_affine_form(OpenFloorProgram(difference, program.scope), meter=meter)
    except OutOfFuel:
        return None
    if form is None:
        return None
    offset, coefficients = form
    return AffineExpression(tuple(sorted(coefficients.items())), offset), -1


def _complement(bound: _Bound) -> _Bound:
    expression, limit = bound
    opposite = AffineExpression(tuple((axis, -weight) for axis, weight in expression.terms), -expression.offset)
    return opposite, -limit - 1


def count_affine_observations(
    hypothesis: OpenFloorProgram, probes: Mapping[str, OpenFloorProgram], worlds: IntegerPossibilities,
    readings: Sequence[tuple[str, int]], *, fuel: int, integer_bits: int,
) -> tuple[AffineObservations | None, int]:
    """Condition and count without splitting diagonal regions into smaller boxes."""
    if hypothesis.code.head not in {"below", "of"} or any(probe.code.head not in {"below", "of"} for probe in probes.values()):
        return None, 0
    meter = _Meter(fuel // 4, integer_bits=integer_bits)
    known = _threshold(hypothesis, worlds, meter)
    if known is None:
        return None, meter.used
    observed = {}
    for name, probe in probes.items():
        threshold = _threshold(probe, worlds, meter)
        if threshold is None:
            return None, meter.used
        observed[name] = threshold
    if all(len(expression.terms) < 2 for expression, _ in (known, *observed.values())):
        return None, meter.used
    work = AffineWork(fuel - meter.used, integer_bits)
    region: list[_Bound] = []
    prior: dict[str, int] = {}
    retained = []
    for name, value in readings:
        if value not in (0, 1) or (name in prior and prior[name] != value):
            return AffineObservations(Counter(), {}, tuple(retained), (name, value)), meter.used + work.spent
        if name in prior:
            continue
        bound = observed[name]
        region.append(bound if value else _complement(bound))
        population = count_affine_region(region, worlds, work=work)
        if population is None:
            return None, meter.used + work.spent
        if not population:
            return AffineObservations(Counter(), {}, tuple(retained), (name, value)), meter.used + work.spent
        prior[name] = value
        retained.append((name, value, population))

    population = count_affine_region(region, worlds, work=work)
    true = count_affine_region((*region, known), worlds, work=work)
    if population is None or true is None or not 0 <= true <= population:
        return None, meter.used + work.spent
    hypotheses = Counter({label: count for label, count in enumerate((population - true, true)) if count})
    joints = {}
    for name, bound in observed.items():
        if name in prior:
            continue
        positive = count_affine_region((*region, bound), worlds, work=work)
        both = count_affine_region((*region, known, bound), worlds, work=work)
        if positive is None or both is None:
            return None, meter.used + work.spent
        values = {(0, 0): population - true - positive + both, (0, 1): positive - both,
                  (1, 0): true - both, (1, 1): both}
        if min(values.values()) < 0:
            return None, meter.used + work.spent
        joints[name] = Counter({pair: count for pair, count in values.items() if count})
    return AffineObservations(hypotheses, joints, tuple(retained)), meter.used + work.spent
