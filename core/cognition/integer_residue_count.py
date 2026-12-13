"""Exact distributions of affine measurements on finite integer products."""

from __future__ import annotations

from collections import Counter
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
) -> tuple[Counter[_Residue], bool]:
    def residue(value: int) -> _Residue:
        return tuple((weight * (value % modulus)) % modulus for weight, modulus in zip(weights, moduli, strict=True))

    count: Counter[_Residue] = Counter()
    if isinstance(values, frozenset):
        work.charge(len(values) * (1 + len(weights)))
        count.update(map(residue, values))
        return count, False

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
    return count, isinstance(values, range) and remaining == 0


def _convolve_full_cycle(
    counts: Counter[_Residue], cycle: Counter[_Residue], moduli: tuple[int, ...], work: AffineWork,
) -> Counter[_Residue]:
    """One sum per coset when an axis covers every member of its cycle equally."""
    offset, copies = next(iter(cycle.items()))
    work.charge(len(cycle) * (1 + len(moduli)))
    moves = tuple(tuple((a - b) % m for a, b, m in zip(row, offset, moduli, strict=True)) for row in cycle)
    representatives: dict[_Residue, _Residue] = {}
    sums: Counter[_Residue] = Counter()
    for row, count in counts.items():
        work.charge(1)
        representative = representatives.get(row)
        if representative is None:
            representative = row
            work.charge(len(moves) * (1 + len(moduli)))
            for move in moves:
                member = tuple((a + b) % m for a, b, m in zip(row, move, moduli, strict=True))
                representatives[member] = row
        sums[representative] += count
    work.charge(len(representatives) * (1 + len(moduli)))
    return Counter({
        tuple((a + b) % m for a, b, m in zip(row, offset, moduli, strict=True)): sums[representative] * copies
        for row, representative in representatives.items()
    })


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
    local: dict[tuple[IntegerChoices, tuple[int, ...]], tuple[Counter[_Residue], bool]] = {}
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
            key = values, vector
            if key not in local:
                local[key] = _axis_counts(values, vector, moduli, work)
            histogram, complete_cycle = local[key]
            if complete_cycle and len(counts) > 1 and len(histogram) > 1:
                counts = _convolve_full_cycle(counts, histogram, moduli, work)
                continue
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
