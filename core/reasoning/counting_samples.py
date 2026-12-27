"""Exact counts for stratified samples with per-category bounds."""

from fractions import Fraction
from math import comb


def count_samples(
    populations: tuple[int, ...], bounds: tuple[tuple[int, int], ...], draws: int, *, replacement: bool,
) -> tuple[int, int]:
    """Return favorable and total equally likely samples.

    Without replacement the sample may be treated as a set of distinct items.
    With replacement it is a sequence and each category must be assigned
    positions as well as choices at those positions.
    """
    if (not 1 <= draws <= 64 or not 2 <= len(populations) <= 16 or len(populations) != len(bounds)
            or any(not 1 <= count <= 100_000 for count in populations)
            or any(not 0 <= low <= high <= draws for low, high in bounds)):
        raise ValueError("The sampling dimensions are outside the bounded exact calculation.")
    population = sum(populations)
    if not replacement and draws > population:
        raise ValueError("The inventory is smaller than the sample.")
    counts = [1] + [0] * draws
    for size, (minimum, maximum) in zip(populations, bounds, strict=True):
        maximum = maximum if replacement else min(maximum, size)
        after = [0] * (draws + 1)
        for chosen in range(minimum, maximum + 1):
            ways = size ** chosen if replacement else comb(size, chosen)
            for before in range(draws - chosen + 1):
                together = before + chosen
                placements = comb(together, chosen) if replacement else 1
                after[together] += counts[before] * ways * placements
        counts = after
    total = population ** draws if replacement else comb(population, draws)
    favorable = counts[draws]
    if not 0 <= favorable <= total:
        raise ValueError("The category counts exceed the sample space.")
    return favorable, total


def probability_of_sample(
    populations: tuple[int, ...], bounds: tuple[tuple[int, int], ...], draws: int, *, replacement: bool,
) -> tuple[Fraction, int, int]:
    good, all_samples = count_samples(populations, bounds, draws, replacement=replacement)
    return Fraction(good, all_samples), good, all_samples
