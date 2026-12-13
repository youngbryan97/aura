"""Exact evidence from affine comparisons and modular observations."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from core.cognition.floor_classes import (
    OpenFloorProgram,
    bound_integer_floor_program,
    unbounded_affine_form,
)
from core.cognition.floor_regime import _call
from core.cognition.integer_affine_count import count_affine_region
from core.cognition.integer_affine_frame import AffineExpression, AffineProofLimit, AffineWork
from core.cognition.integer_possibilities import (
    IntegerPossibilities,
    IntegerProgressions,
    IntegerProjection,
    affine_congruence,
)
from core.cognition.the_floor_she_stands_on import Code, FloorResourceLimit, OutOfFuel, _Meter

_Bound = tuple[AffineExpression, int]
_Region = tuple[_Bound, ...]
_COMPARISONS = frozenset({"below", "same as"})


@dataclass(frozen=True, slots=True)
class _Comparison:
    expression: AffineExpression
    equal: bool

    def holds(self) -> _Region:
        if self.equal:
            return ((self.expression, 0), (self._opposite(), 0))
        return ((self.expression, -1),)

    def fails(self) -> tuple[_Region, ...]:
        if self.equal:
            return (((self.expression, -1),), ((self._opposite(), -1),))
        return (((self._opposite(), 0),),)

    def _opposite(self) -> AffineExpression:
        return AffineExpression(tuple((axis, -weight) for axis, weight in self.expression.terms), -self.expression.offset)


@dataclass(frozen=True, slots=True)
class AffineObservations:
    hypotheses: Counter[int]
    joints: dict[str, Counter[tuple[int, int]]]
    readings: tuple[tuple[str, int, int], ...]
    conflict: tuple[str, int] | None = None


def _body_in_input_frame(code: Code, meter: _Meter) -> tuple[Code, tuple[Code, ...]] | None:
    """Unwrap the pure coordinate arguments used by transported observations."""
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
    return code, tuple(reversed(arguments))


def _in_input_frame(code: Code, arguments: tuple[Code, ...]) -> Code:
    if not arguments:
        return code
    scope = tuple(map(str, range(len(arguments))))
    return _call(OpenFloorProgram(code, scope), arguments)


def _comparison_difference(code: Code, meter: _Meter) -> tuple[Code, bool] | None:
    frame = _body_in_input_frame(code, meter)
    if frame is None:
        return None
    body, arguments = frame
    if body.head not in _COMPARISONS:
        return None
    return _in_input_frame(Code("minus", body.parts), arguments), body.head == "same as"


def restrict_modular_reading(
    program: OpenFloorProgram, reading: int, worlds: IntegerPossibilities, *, fuel: int, integer_bits: int,
) -> tuple[IntegerProjection | None, int]:
    """Intersect a unary affine residue reading with the signed retained support."""
    if program.code.head not in {"of", "left over"}:
        return None, 0
    meter = _Meter(fuel // 8, integer_bits=integer_bits)
    try:
        frame = _body_in_input_frame(program.code, meter)
        if frame is None:
            return None, meter.used
        body, arguments = frame
        if body.head != "left over" or len(body.parts) != 2:
            return None, meter.used
        if bound_integer_floor_program(program, worlds.unknowns, meter=meter) is None:
            return None, meter.used
        dividend, divisor = (
            unbounded_affine_form(OpenFloorProgram(_in_input_frame(part, arguments), program.scope), meter=meter)
            for part in body.parts
        )
        if dividend is None or divisor is None or divisor[1] or not divisor[0] or len(dividend[1]) > 1:
            return None, meter.used

        offset, coefficients = dividend
        modulus = divisor[0]
        # A remainder has the divisor's sign, including for a negative divisor.
        if reading % modulus == reading:
            if not coefficients:
                if offset % modulus == reading:
                    return IntegerProjection(worlds, 0), meter.used
            else:
                (axis, factor), = coefficients.items()
                meter.step()
                residue = affine_congruence(factor, reading - offset, abs(modulus))
                if residue is not None:
                    first, period = residue
                    domain = worlds.unknowns[axis]
                    if isinstance(domain, frozenset):
                        meter.step(len(domain))
                        lower, upper = min(domain), max(domain)
                    else:
                        meter.step(2)
                        lower, upper = ((domain.pieces[0][0], domain.pieces[-1][-1])
                                        if isinstance(domain, IntegerProgressions) else (domain[0], domain[-1]))
                    start = lower + (first - lower) % period
                    if start <= upper:
                        restricted = worlds.restrict_product_within(
                            {axis: range(start, upper + 1, period)}, max_work=fuel - meter.used,
                        )
                        return restricted, meter.used
        return worlds._retain_disjoint_products((), max_work=fuel - meter.used), meter.used
    except (OutOfFuel, FloorResourceLimit):
        return None, meter.used


def _predicate(program: OpenFloorProgram, worlds: IntegerPossibilities, meter: _Meter) -> _Comparison | None:
    try:
        comparison = _comparison_difference(program.code, meter)
        if comparison is None or bound_integer_floor_program(program, worlds.unknowns, meter=meter) is None:
            return None
        difference, equal = comparison
        form = unbounded_affine_form(OpenFloorProgram(difference, program.scope), meter=meter)
    except OutOfFuel:
        return None
    if form is None:
        return None
    offset, coefficients = form
    return _Comparison(AffineExpression(tuple(sorted(coefficients.items())), offset), equal)


class _RegionCounts:
    def __init__(self, worlds: IntegerPossibilities, work: AffineWork) -> None:
        self.worlds = worlds
        self.work = work
        self.cache: dict[frozenset[_Bound], int] = {}

    def measure(self, region: _Region) -> int:
        self.work.charge(1 + len(region))
        key = frozenset(region)
        prior = self.cache.get(key)
        if prior is not None:
            return prior
        exact = count_affine_region(tuple(dict.fromkeys(region)), self.worlds, work=self.work)
        if exact is None:
            raise AffineProofLimit("an affine observation region could not be counted")
        self.cache[key] = exact
        return exact


def prove_constant_affine_comparison(
    program: OpenFloorProgram, worlds: IntegerPossibilities, *, fuel: int, integer_bits: int,
) -> tuple[tuple[int, int] | None, int]:
    """Return the Boolean value and exact population when all retained states agree."""
    if (program.code.head != "of" and program.code.head not in _COMPARISONS) or len(program.scope) < 2:
        return None, 0
    meter = _Meter(fuel // 3, integer_bits=integer_bits)
    comparison = _predicate(program, worlds, meter)
    if comparison is None or len(comparison.expression.terms) < 2:
        return None, meter.used
    population, spent = worlds.count_within(fuel - meter.used)
    used = meter.used + spent
    if not population:
        return None, used
    work = AffineWork(fuel - used, integer_bits)
    true = count_affine_region(comparison.holds(), worlds, work=work)
    value = (int(true == population), population) if true in (0, population) else None
    return value, used + work.spent


def count_affine_observations(
    hypothesis: OpenFloorProgram, probes: Mapping[str, OpenFloorProgram], worlds: IntegerPossibilities,
    readings: Sequence[tuple[str, int]], *, fuel: int, integer_bits: int,
) -> tuple[AffineObservations | None, int]:
    """Condition and count without splitting diagonal regions into smaller boxes."""
    if any(program.code.head != "of" and program.code.head not in _COMPARISONS
           for program in (hypothesis, *probes.values())):
        return None, 0
    meter = _Meter(fuel // 4, integer_bits=integer_bits)
    known = _predicate(hypothesis, worlds, meter)
    if known is None:
        return None, meter.used
    observed = {}
    for name, probe in probes.items():
        comparison = _predicate(probe, worlds, meter)
        if comparison is None:
            return None, meter.used
        observed[name] = comparison
    if all(len(comparison.expression.terms) < 2 for comparison in (known, *observed.values())):
        return None, meter.used
    work = AffineWork(fuel - meter.used, integer_bits)
    regions: list[_Region] = [()]
    counts = _RegionCounts(worlds, work)
    prior: dict[str, int] = {}
    retained = []
    try:
        for name, value in readings:
            if value not in (0, 1) or (name in prior and prior[name] != value):
                return AffineObservations(Counter(), {}, tuple(retained), (name, value)), meter.used + work.spent
            if name in prior:
                continue
            comparison = observed[name]
            alternatives = (comparison.holds(),) if value else comparison.fails()
            conditioned = []
            population = 0
            for region in regions:
                for alternative in alternatives:
                    candidate = (*region, *alternative)
                    if count := counts.measure(candidate):
                        conditioned.append(candidate)
                        population += count
            if not population:
                return AffineObservations(Counter(), {}, tuple(retained), (name, value)), meter.used + work.spent
            regions = conditioned
            prior[name] = value
            retained.append((name, value, population))

        population = retained[-1][2] if retained else counts.measure(())
        holds = known.holds()
        true = sum(counts.measure((*region, *holds)) for region in regions)
        if not 0 <= true <= population:
            return None, meter.used + work.spent
        hypotheses = Counter({label: count for label, count in enumerate((population - true, true)) if count})
        joints = {}
        for name, comparison in observed.items():
            if name in prior:
                continue
            measure = comparison.holds()
            positive = sum(counts.measure((*region, *measure)) for region in regions)
            both = sum(counts.measure((*region, *holds, *measure)) for region in regions)
            values = {(0, 0): population - true - positive + both, (0, 1): positive - both,
                      (1, 0): true - both, (1, 1): both}
            if min(values.values()) < 0:
                return None, meter.used + work.spent
            joints[name] = Counter({pair: count for pair, count in values.items() if count})
    except AffineProofLimit:
        return None, meter.used + work.spent
    return AffineObservations(hypotheses, joints, tuple(retained)), meter.used + work.spent
