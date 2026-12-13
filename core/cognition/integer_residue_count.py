"""Exact distributions of affine measurements on finite integer products."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from math import gcd, lcm

from core.cognition.integer_affine_frame import AffineExpression, AffineWork
from core.cognition.integer_possibilities import IntegerChoices, IntegerPossibilities, IntegerProgressions, choices_size

_Residue = tuple[int, ...]


@dataclass(frozen=True, slots=True)
class AffineResidue:
    expression: AffineExpression
    modulus: int


def _axis_counts(
    values: IntegerChoices, weights: tuple[int, ...], moduli: tuple[int, ...], work: AffineWork,
) -> Counter[_Residue]:
    def residue(value: int) -> _Residue:
        return tuple((weight * (value % modulus)) % modulus for weight, modulus in zip(weights, moduli, strict=True))

    count: Counter[_Residue] = Counter()
    if isinstance(values, frozenset):
        work.charge(len(values) * (1 + len(weights)))
        count.update(map(residue, values))
        return count

    cycle = lcm(*(abs(modulus) // gcd(modulus, weight) for weight, modulus in zip(weights, moduli, strict=True)))
    work.check(cycle)
    pieces = values.pieces if isinstance(values, IntegerProgressions) else (values,)
    for piece in pieces:
        period = cycle // gcd(cycle, piece.step)
        length = choices_size(piece)
        copies, remaining = divmod(length, period)
        representatives = min(period, length)
        work.charge(1 + representatives * (1 + len(weights)))
        for index in range(representatives):
            count[residue(piece[index])] += copies + (index < remaining)
    return count


def _convolve_progression(
    counts: Counter[_Residue], pieces: Sequence[range], weights: tuple[int, ...], moduli: tuple[int, ...], work: AffineWork,
) -> Counter[_Residue]:
    """Sweep the intervals from disjoint pieces of one arithmetic progression."""
    base_piece = pieces[0]
    steps = tuple(weight * (base_piece.step % m) % m for weight, m in zip(weights, moduli, strict=True))
    offset = tuple(weight * (base_piece.start % m) % m for weight, m in zip(weights, moduli, strict=True))
    work.charge(len(moduli))
    period = 1
    coordinates = []
    for step, signed_modulus in zip(steps, moduli, strict=True):
        modulus = abs(signed_modulus)
        stride = step * period
        divisor = gcd(modulus, stride)
        phases = modulus // divisor
        inverse = pow(stride // divisor, -1, phases)
        coordinates.append((step, modulus, divisor, period, phases, inverse))
        period *= phases
        work.check(period)

    # Normalize one coordinate at a time. Only shifts by the period of the
    # preceding coordinates are allowed, so later coordinates preserve them.
    groups: dict[_Residue, Counter[int]] = {}
    work.charge(len(counts) * (1 + len(moduli)))
    for row, count in counts.items():
        shift = 0
        representative = []
        for value, (step, modulus, divisor, prior_period, phases, inverse) in zip(row, coordinates, strict=True):
            position = (value + step * shift) % modulus
            first = position % divisor
            shift += prior_period * (((first - position) // divisor * inverse) % phases)
            representative.append(first)
        groups.setdefault(tuple(representative), Counter())[-shift % period] += count

    complete_cycles = 0
    tails: Counter[tuple[int, int]] = Counter()
    work.charge(len(pieces))
    for piece in pieces:
        cycles, tail = divmod(choices_size(piece), period)
        complete_cycles += cycles
        if tail:
            offset_phase = ((piece.start - base_piece.start) // base_piece.step) % period
            tails[offset_phase, tail] += 1
    updated: Counter[_Residue] = Counter()
    for representative, counts_by_phase in groups.items():
        changes: Counter[int] = Counter({0: complete_cycles * sum(counts_by_phase.values()), period: 0})
        work.charge(len(counts_by_phase) * (1 + len(tails)))
        for (offset_phase, tail), frequency in tails.items():
            for phase, count in counts_by_phase.items():
                arc_start = (phase + offset_phase) % period
                added = count * frequency
                changes[arc_start] += added
                end = arc_start + tail
                if end >= period:
                    changes[0] += added
                    end -= period
                changes[end] -= added
        work.charge(len(changes) * (1 + len(changes).bit_length()))
        frame = tuple(a + b for a, b in zip(representative, offset, strict=True))
        level = start = 0
        for stop, difference in sorted(changes.items()):
            if level:
                work.check(level)
                work.charge((stop - start) * (1 + len(moduli)))
                for phase in range(start, stop):
                    row = tuple((base + step * phase) % m for base, step, m in zip(frame, steps, moduli, strict=True))
                    updated[row] = level
            level += difference
            start = stop
    return updated


def _convolve_integer_progressions(
    counts: Counter[_Residue], values: IntegerProgressions, weights: tuple[int, ...],
    moduli: tuple[int, ...], work: AffineWork,
) -> Counter[_Residue]:
    """Group disjoint intervals by the integer lattice that contains them."""
    groups: dict[tuple[int, int], list[range]] = defaultdict(list)
    work.charge(len(values.pieces))
    for piece in values.pieces:
        groups[piece.step, piece.start % piece.step].append(piece)
    result: Counter[_Residue] = Counter()
    for pieces in groups.values():
        contribution = _convolve_progression(counts, pieces, weights, moduli, work)
        work.charge(len(contribution))
        result.update(contribution)
    return result


def count_integer_residues(
    worlds: IntegerPossibilities, measurements: Sequence[AffineResidue], *, work: AffineWork,
) -> Counter[_Residue]:
    """Convolve exact residue histograms on each term of the signed support."""
    moduli = tuple(measurement.modulus for measurement in measurements)
    if not moduli or any(not modulus for modulus in moduli):
        raise ValueError("residue counting needs nonzero moduli")
    names = tuple(worlds.unknowns)
    work.charge(len(moduli) * (1 + len(names)))
    weights = {name: [0] * len(moduli) for name in names}
    for index, measurement in enumerate(measurements):
        work.charge(len(measurement.expression.terms))
        for name, weight in measurement.expression.terms:
            if name not in weights:
                raise ValueError("the measurement reads an undeclared input")
            weights[name][index] = (weights[name][index] + weight) % moduli[index]
    vectors = {name: tuple(components) for name, components in weights.items()}
    offset = tuple(row.expression.offset % row.modulus for row in measurements)
    local: dict[tuple[IntegerChoices, tuple[int, ...]], Counter[_Residue]] = {}
    total: Counter[_Residue] = Counter()
    _, terms = worlds.retained_worlds_key()
    for domain, coefficient in terms:
        work.charge(1 + len(domain))
        counts = Counter({offset: 1})
        scale = coefficient
        for name, values in domain:
            vector = vectors[name]
            if not any(vector):
                scale *= choices_size(values)
                work.check(scale)
                continue
            if isinstance(values, range) and len(counts) > 1 and choices_size(values) > 1:
                counts = _convolve_progression(counts, (values,), vector, moduli, work)
                continue
            if isinstance(values, IntegerProgressions) and len(counts) > 1:
                counts = _convolve_integer_progressions(counts, values, vector, moduli, work)
                continue
            key = values, vector
            if key not in local:
                local[key] = _axis_counts(values, vector, moduli, work)
            histogram = local[key]
            work.charge(len(counts) * len(histogram) * (1 + len(moduli)))
            updated: Counter[_Residue] = Counter()
            for before, count in counts.items():
                for effect, frequency in histogram.items():
                    result = tuple((a + b) % modulus for a, b, modulus in zip(before, effect, moduli, strict=True))
                    updated[result] += count * frequency
            counts = updated
        work.charge(len(counts))
        for residues, count in counts.items():
            total[residues] += scale * count
            work.check(total[residues])
    if any(count < 0 for count in total.values()):
        raise ArithmeticError("residue counting did not preserve exact support")
    return +total
