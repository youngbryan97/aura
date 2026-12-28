"""Count ordered sample events by projecting onto the positions they mention."""
from fractions import Fraction
from functools import cache
from math import perm

# An event is a union of clauses. A clause restricts any number of positions
# to sets of admissible category indices. The positions are zero-based.
Clause = tuple[tuple[int, frozenset[int]], ...]


def position_probability(population: tuple[int, ...], draws: int, event: tuple[Clause, ...],
                         *, replacement: bool) -> Fraction:
    if (not 2 <= len(population) <= 16 or any(not 0 < n <= 100_000 for n in population)
            or not 1 <= draws <= 64 or not 1 <= len(event) <= 8):
        raise ValueError("Invalid sample dimensions.")
    total = sum(population)
    if not replacement and draws > total:
        raise ValueError("The inventory is smaller than the sample.")
    positions = sorted({position for clause in event for position, _ in clause})
    if not 1 <= len(positions) <= 8 or positions[0] < 0 or positions[-1] >= draws:
        raise ValueError("Position outside the sample or too many positions.")
    categories = frozenset(range(len(population)))
    permitted = []
    for clause in event:
        remaining = dict.fromkeys(positions, categories)
        for position, allowed in clause:
            if not allowed <= categories:
                raise ValueError("Unknown category.")
            remaining[position] &= allowed
        permitted.append(remaining)

    entries = 0

    @cache
    def count(step: int, inventory: tuple[int, ...], live: int) -> int:
        # A sample satisfying several clauses is counted once. Carry the
        # surviving clauses until all referenced coordinates have been seen.
        nonlocal entries
        entries += 1
        if entries > 50_000:
            raise ValueError("The exact sample calculation exceeded its state budget.")
        if step == len(positions):
            return int(bool(live))
        result = 0
        for category, size in enumerate(inventory):
            if not size:
                continue
            survivors = sum(1 << index for index, clause in enumerate(permitted)
                            if live & (1 << index) and category in clause[positions[step]])
            if survivors:
                left = inventory if replacement else (*inventory[:category], size - 1, *inventory[category + 1:])
                result += size * count(step + 1, left, survivors)
        return result

    # Under uniform sampling the marginal distribution at any k distinct
    # positions is the distribution of the first k draws.
    width = len(positions)
    space = total ** width if replacement else perm(total, width)
    return Fraction(count(0, population, (1 << len(event)) - 1), space)
