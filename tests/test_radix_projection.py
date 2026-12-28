"""Independent checks of exact symbol selection, cardinality and weighted prefix merging."""
from itertools import product

import pytest
import sympy as sp

from core.cognition.mathematics_asked import binds_to_its_words, read_mathematics, work_out_mathematics
from core.reasoning.integer_region import IntegerRegion
from core.reasoning.radix_projection import Occurrences, RadixCount, projected_totals


def _symbols(n, base):
    values = []
    n = abs(n)
    while n:
        n, r = divmod(n, base)
        values.append(r)
    return values or [0]


@pytest.mark.parametrize("base", (2, 3, 7, 10, 16))
def test_accepted_points_and_totals_against_enumeration(base):
    x = sp.Symbol("x")
    alphabet = frozenset(range(0, base, 2))
    for start, step, distinct, parity in product((-231, -12, 0, 23), (1, 3, 8), (True, False), (0, 1)):
        region = IntegerRegion(((start, step, 75),))
        stats = Occurrences(alphabet, distinct)
        query = (RadixCount(x, stats, 1, 3, base=base),
                 RadixCount(x, Occurrences(frozenset({0})), parity=parity, base=base))
        kept = []
        for i in range(75):
            n = start + i * step
            digits = _symbols(n, base)
            selected = [d for d in digits if d % 2 == 0]
            if 1 <= len(set(selected) if distinct else selected) <= 3 and digits.count(0) % 2 == parity:
                kept.append(n)
        assert projected_totals(region, query) == (len(kept), sum(kept))


def test_missing_or_incompatible_axes_never_counted():
    x, y = sp.symbols("x y")
    selected = Occurrences(frozenset({0, 1}))
    region = IntegerRegion(((0, 1, 200),))
    a = RadixCount(x, selected)
    assert projected_totals(region, ()) is None
    assert projected_totals(region, (a, RadixCount(y, selected))) is None
    assert projected_totals(region, (a, RadixCount(x, selected, base=3))) is None
    assert projected_totals(IntegerRegion(((0, 1, 2**520),)), (a,)) is None
    with pytest.raises(ValueError):
        RadixCount(x, selected, base=1)


@pytest.mark.usefixtures("grammars_loaded")
@pytest.mark.parametrize("text, expected", [
    ("How many positive integers less than 600 have exactly two distinct digits?",
     sum(len(set(str(n))) == 2 for n in range(1, 600))),
    ("What is the sum of the distinct digits of 522?", 7),
    ("What is the sum of the digits of 522?", 9),
    ("How many even digits does 1005 have?", 2),
    ("How many different digits does 411 have?", 2),
    ("How many integers from 11 to 68 have an even number of odd digits?",
     sum(sum(int(d) % 2 for d in str(n)) % 2 == 0 for n in range(11, 69))),
    ("How many positive integers less than 1000000000000 have exactly one distinct digit?", 9 * 12),
    ("What is the sum of all positive integers less than 800 that have exactly two distinct digits?",
     sum(n for n in range(1, 800) if len(set(str(n))) == 2)),
    ("How many positive integers less than 243 have at most two even digits?",
     sum(sum(int(d) % 2 == 0 for d in str(n)) <= 2 for n in range(1, 243))),
    ("How many positive integers less than 263 have exactly two different odd digits?",
     sum(len({d for d in str(n) if int(d) % 2}) == 2 for n in range(1, 263))),
    ("Let $z=113583$. What is the sum of the distinct odd digits of $z$?", 9),
    ("Let $z=113583$. How many distinct odd digits does $z$ have?", 3),
    ("Let $z=113583$. How many distinct odd digits does it have?", 3),
    ("Let $z=113583$. What is the sum of its distinct digits?", 17),
    ("Let $s$ be 80081. What is the sum of its distinct even digits?", 8),
])
def test_spoken_counts_keep_the_projection_through_transport(text, expected):
    packet = read_mathematics(text)
    assert packet and binds_to_its_words(packet)
    assert work_out_mathematics(packet)[1] == str(expected)
