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
from core.cognition.integer_residue_count import AffineResidue, count_integer_residues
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
class CountedObservations:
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


def _residue_form(program: OpenFloorProgram, worlds: IntegerPossibilities, meter: _Meter) -> AffineResidue | None:
    frame = _body_in_input_frame(program.code, meter)
    if frame is None:
        return None
    body, arguments = frame
    if body.head != "left over" or len(body.parts) != 2:
        return None
    if bound_integer_floor_program(program, worlds.unknowns, meter=meter) is None:
        return None
    dividend, divisor = (
        unbounded_affine_form(OpenFloorProgram(_in_input_frame(part, arguments), program.scope), meter=meter)
        for part in body.parts
    )
    if dividend is None or divisor is None or divisor[1] or not divisor[0]:
        return None
    offset, coefficients = dividend
    modulus = divisor[0]
    terms = tuple((axis, reduced) for axis, weight in sorted(coefficients.items()) if (reduced := weight % modulus))
    return AffineResidue(AffineExpression(terms, offset % modulus), modulus)


def restrict_modular_reading(
    program: OpenFloorProgram, reading: int, worlds: IntegerPossibilities, *, fuel: int, integer_bits: int,
) -> tuple[IntegerProjection | None, int]:
    """Intersect a unary affine residue reading with the signed retained support."""
    if program.code.head not in {"of", "left over"}:
        return None, 0
    meter = _Meter(fuel // 8, integer_bits=integer_bits)
    try:
        measure = _residue_form(program, worlds, meter)
        if measure is None or len(measure.expression.terms) > 1:
            return None, meter.used

        offset, terms = measure.expression.offset, measure.expression.terms
        modulus = measure.modulus
        # A remainder has the divisor's sign, including for a negative divisor.
        if reading % modulus == reading:
            if not terms:
                if offset % modulus == reading:
                    return IntegerProjection(worlds, 0), meter.used
            else:
                (axis, factor), = terms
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
    readings: Sequence[tuple[str, int]], *, fuel: int, integer_bits: int, retained_region: _Region = (),
) -> tuple[CountedObservations | None, int]:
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
    if not retained_region and all(len(comparison.expression.terms) < 2 for comparison in (known, *observed.values())):
        return None, meter.used
    work = AffineWork(fuel - meter.used, integer_bits)
    regions: list[_Region] = [retained_region]
    counts = _RegionCounts(worlds, work)
    prior: dict[str, int] = {}
    retained = []
    try:
        for name, value in readings:
            if value not in (0, 1) or (name in prior and prior[name] != value):
                return CountedObservations(Counter(), {}, tuple(retained), (name, value)), meter.used + work.spent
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
                return CountedObservations(Counter(), {}, tuple(retained), (name, value)), meter.used + work.spent
            regions = conditioned
            prior[name] = value
            retained.append((name, value, population))

        population = retained[-1][2] if retained else counts.measure(retained_region)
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
    return CountedObservations(hypotheses, joints, tuple(retained)), meter.used + work.spent


def count_modular_observations(
    hypothesis: OpenFloorProgram, probes: Mapping[str, OpenFloorProgram], worlds: IntegerPossibilities,
    readings: Sequence[tuple[str, int]], *, fuel: int, integer_bits: int,
) -> tuple[CountedObservations | None, int]:
    """Count coupled residues without separating their coordinates into state cells."""
    if any(program.code.head not in {"of", "left over"} for program in (hypothesis, *probes.values())):
        return None, 0
    meter = _Meter(fuel // 4, integer_bits=integer_bits)
    forms: dict[OpenFloorProgram, AffineResidue] = {}
    try:
        for program in dict.fromkeys((hypothesis, *probes.values())):
            measure = _residue_form(program, worlds, meter)
            if measure is None:
                return None, meter.used
            forms[program] = measure
    except (OutOfFuel, FloorResourceLimit):
        return None, meter.used
    if all(len(measure.expression.terms) < 2 for measure in forms.values()):
        return None, meter.used

    work = AffineWork(fuel - meter.used, integer_bits)
    observed = {name: forms[probe] for name, probe in probes.items()}
    known = forms[hypothesis]
    base = tuple(dict.fromkeys((known, *(observed[name] for name, _ in readings))))
    retained: list[tuple[str, int, int]] = []
    admitted: dict[AffineResidue, int] = {}
    read: set[str] = set()
    try:
        support = count_integer_residues(worlds, base, work=work)
        for name, value in readings:
            measure = observed[name]
            work.charge(1 + len(support))
            if measure not in admitted:
                position = base.index(measure)
                support = Counter({row: count for row, count in support.items() if row[position] == value})
            elif admitted[measure] != value:
                support.clear()
            if not support:
                return CountedObservations(Counter(), {}, tuple(retained), (name, value)), meter.used + work.spent
            admitted[measure] = value
            if name not in read:
                retained.append((name, value, sum(support.values())))
                read.add(name)

        hypotheses: Counter[int] = Counter()
        work.charge(len(support))
        for residues, count in support.items():
            hypotheses[residues[0]] += count
        by_measure: dict[AffineResidue, Counter[tuple[int, int]]] = {}
        for name, measure in observed.items():
            if name in read or measure in by_measure:
                continue
            joint: Counter[tuple[int, int]] = Counter()
            if measure in base:
                position = base.index(measure)
                work.charge(len(support))
                for row, count in support.items():
                    joint[row[0], row[position]] += count
            else:
                predicted = count_integer_residues(worlds, (*base, measure), work=work)
                work.charge(len(predicted) * (1 + len(admitted)))
                for row, count in predicted.items():
                    if row[:-1] in support:
                        joint[row[0], row[-1]] += count
            by_measure[measure] = joint
    except AffineProofLimit:
        return None, meter.used + work.spent
    joints = {name: by_measure[measure] for name, measure in observed.items() if name not in read}
    return CountedObservations(hypotheses, joints, tuple(retained)), meter.used + work.spent
