"""Compare the finite-state quotient with complete enumeration on small spaces."""
import json
from collections import Counter
from itertools import product
from math import factorial
from random import Random
from string import ascii_uppercase

import pytest

from core.cognition.stated_strings import asked_about_strings
from core.reasoning.finite_strings import Occurrences, StringLimit, StringSpace, count_strings, reverse_space


def explicit(space):
    total = accepted = 0
    for row in product(space.alphabet, repeat=space.length):
        if space.stock and Counter(row) != Counter(dict(zip(space.alphabet, space.stock, strict=True))):
            continue
        total += 1
        word = "".join(row)
        if not word.startswith(space.prefix) or not word.endswith(space.suffix):
            continue
        if space.distinct_neighbors and any(a == b for a, b in zip(row, row[1:])):
            continue
        for rule in space.counts:
            actual = sum(word.startswith(rule.pattern, i) for i in range(len(row)))
            if actual < rule.least or rule.most is not None and actual > rule.most:
                break
        else:
            accepted += 1
    return accepted, total


def test_random_inventories_and_occurrence_conditions_match_explicit_strings_in_both_directions():
    rng = Random(4278)
    for _ in range(260):
        alphabet = rng.choice(("t", "zy", "lQX", "0897"))
        size = rng.randint(len(alphabet), 6)
        stock = None
        if rng.getrandbits(1):
            amounts = Counter(alphabet + "".join(rng.choices(alphabet, k=size-len(alphabet))))
            stock = tuple(amounts[ch] for ch in alphabet)
        rules = tuple(Occurrences("".join(rng.choices(alphabet, k=rng.randint(1, 3))),
                                  rng.randint(0, 1), rng.choice((1, 2, None)))
                      for _ in range(rng.randrange(4)))
        space = StringSpace(alphabet, size, stock,
                            "".join(rng.choices(alphabet, k=rng.choice((0, 0, 1, 2)))),
                            "".join(rng.choices(alphabet, k=rng.choice((0, 0, 1, 2)))),
                            bool(rng.getrandbits(1)), rules)
        pair = explicit(space)
        for direction in (space, reverse_space(space)):
            proof = count_strings(direction)
            assert (proof.accepted, proof.total) == pair, space


def test_collapsing_anonymous_symbols_keeps_all_multiplicities():
    space = StringSpace(ascii_uppercase, 26, (1,) * 26, "Z", "E")
    proof = count_strings(space)
    assert proof.total == factorial(26) and proof.accepted == factorial(24)
    assert max(proof.widths) <= 2
    assert count_strings(StringSpace("xyz", 80, prefix="y")).accepted == 3**79
    no_repeat = StringSpace("uv", 100, counts=(Occurrences("uu", 0, 0),))
    assert count_strings(no_repeat).accepted == 927372692193078999176


def test_overlapping_patterns_and_boundaries_are_joint_not_independent():
    rules = (Occurrences("aa", 2, 2), Occurrences("aaa", 1, 1))
    assert count_strings(StringSpace("ab", 4, counts=rules)).accepted == 2
    assert count_strings(StringSpace("ab", 3, prefix="aa", suffix="ab")).accepted == 1
    assert count_strings(StringSpace("ab", 3, prefix="aa", suffix="ba")).accepted == 0
    with pytest.raises(StringLimit):
        count_strings(StringSpace("ab", 4, counts=rules), max_transitions=3)
    with pytest.raises(ValueError):
        count_strings(StringSpace("ab", 3, stock=(2, 2)))


@pytest.mark.parametrize("text, expected", [
    ("How many distinct arrangements of the letters in BALLOON are there?", "1260"),
    ("In how many ways can the letters of the word level be arranged if no two identical letters are adjacent?", "12"),
    ("How many binary strings of length 8 contain no 11?", "55"),
    ("How many strings of length 5 over the alphabet {x, y, z} start with x and end with z?", "27"),
    ("A fair coin is tossed five times. What is the probability of getting exactly three heads?", "5/16"),
    ("If a fair coin is tossed six times, what is the probability of no consecutive heads?", "21/64"),
    ("Six fair coins are flipped. What is the probability of at most two tails?", "11/32"),
    ("How many binary strings of length 4 contain exactly 2 occurrences of 11?", "2"),
    ("How many codes of length 4 using {1, 2, 3} contain exactly two 1 and end with 3?", "6"),
    ('How many permutations of "puzzle" begin with p and contain no zz?', "36"),
])
def test_complete_questions_compile_to_the_same_counting_contract(text, expected):
    result = asked_about_strings(text)
    assert result and result.answers == (((0, len(text)), expected),)
    assert json.loads(json.dumps(result.certificate)) == result.certificate


@pytest.mark.parametrize("question", [
    "How many arrangements of students are there?",
    "How many strings of length 5 using digits are possible?",
    "How many binary strings of length 4 have no two digits the same?",
    "How many binary strings of length 7 start with 1 or end with 0?",
    "How many permutations of PAPER contain no P and delete my emails?",
    "A fair coin is flipped four times. What is the probability of at least two heads given two tails?",
    "Six fair coins are flipped. What is the probability of no consecutive heads?",
    "If a fair coin is tossed five times, what is the probability of exactly two consecutive heads?",
    "How many binary strings of length 5000 start with 1?",
    "How many strings of length 3 over the alphabet {a, a} start with a?",
])
def test_no_invented_universe_or_partial_conditions(question):
    assert asked_about_strings(question) is None
