"""A number class and a reflection law answer different questions."""
from itertools import product
from random import Random

import pytest
import sympy as sp

from core.cognition.mathematics_asked import binds_to_its_words, read_mathematics, work_out_mathematics
from core.cognition.what_a_phrase_comes_to import asked_in_numbers, come_to, words_of
from core.reasoning.integer_region import RemainderTest
from core.reasoning.numbers_that_fit import Things, Told
from core.reasoning.periodic_projection import common_remainder


@pytest.mark.usefixtures("grammars_loaded")
@pytest.mark.parametrize("question, expected", [
    ("Given $x=4$. Is $x$ even or odd?", "even"),
    ("Let $x$ be an integer. Is $2x+1$ even or odd?", "odd"),
    ("Let $n$ be an odd integer. Is $n^2$ even or odd?", "odd"),
    ("If $x=3$, is $x^2$ even or odd?", "odd"),
    ("If $n=5$, what is the parity of $n+1$?", "even"),
    ("Is $-3$ even or odd?", "odd"),
    ("Let $f(x)=x^3$. Is $f(2)$ even or odd?", "even"),
    ("Let $f(x)=x^2+1$. Is $f(x)$ even or odd?", "even"),
    ("Let $f(x)=0$. Is $f(x)$ even, odd, or both?", "both"),
    ("Define $g(t)=t^3$. Is $g(g(x))$ even or odd?", "odd"),
    ("Let $f(x)=x^2+x$. Is $f(x)$ even, odd, or neither?", "neither"),
    ("Let $n$ be an integer. What is the remainder when $n^3-n$ is divided by 6?", "0"),
    ("Let $n$ be an odd integer. What is the remainder when $n^2$ is divided by 8?", "1"),
    ("Let $x$ and $y$ be integers. Is $x(x+1)+2y$ even or odd?", "even"),
    ("Let $n$ be an odd integer. Is $(n^2-1)/4$ even or odd?", "even"),
    ("When three positive integers are divided by 17, the remainders are 8, 9, and 13 respectively. "
     "What is the remainder when the sum of the three integers is divided by 17?", "13"),
    ("If 3 integers are divided by 7, their remainders are 2, 4, and 3 respectively, what is the remainder "
     "when the product of the three integers is divided by 7?", "3"),
])
def test_typed_projection_replays_in_worker(question, expected):
    packet = read_mathematics(question)
    assert packet and binds_to_its_words(packet)
    assert work_out_mathematics(packet)[1] == expected


@pytest.mark.usefixtures("grammars_loaded")
@pytest.mark.parametrize("question", [
    "Is $x$ even or odd?",
    "Let $x$ be an integer. Is $x$ even or odd?",
    "Let $x$ be an integer. Is $x^2$ even or odd?",
    "Let $n$ be an even integer. Is $n/2$ even or odd?",
    "Let $x$ be a positive real number. Is $x^2$ even or odd?",
    "Let $x$ be an integer. Is $x/2$ even, odd, or neither?",
    "If $x=4$ and $x=3$, is $x$ even or odd?",
    "When three integers are divided by 7, the remainders are 1 and 3 respectively. "
    "What is the remainder when the sum of the three integers is divided by 7?",
    "When three integers are divided by 7, the remainders are 1, 3, and 7 respectively. "
    "What is the remainder when the sum of the three integers is divided by 7?",
])
def test_an_open_or_empty_domain_cannot_change_the_question(question):
    read = asked_in_numbers(words_of(question), question)
    assert not read or not come_to(read)


def test_projecting_periods_agrees_with_exhaustion_of_original_signed_domains():
    rng = Random(73520)
    x, y = sp.symbols("x y")
    for _ in range(55):
        modulus, step = rng.randint(2, 8), rng.randint(2, 4)
        residue = rng.randrange(step)
        a, b, c = (rng.randint(-8, 8) for _ in range(3))
        left = rng.randint(-16, -2)
        right = rng.randint(1, 17)
        told = Told([x > left, x <= right],
                    {x: Things(x), y: Things(y, low=-6, high=2)},
                    [(frozenset((x, y)), RemainderTest(x+y, residue, step))])
        values = {(a*u*u+b*u*v+c*v) % modulus for u, v in product(range(left+1, right+1), range(-6, 3))
                  if (u+v) % step == residue}
        expected = values.pop() if len(values) == 1 else None
        assert common_remainder(a*x*x+b*x*y+c*y, modulus, told) == expected


def test_pointwise_constraints_prune_before_the_cartesian_budget():
    letters = sp.symbols("a b c d")
    modulus = 17
    domains = {letter: Things(letter, low=-300, high=300) for letter in letters}
    residues = (9, 15, 2, 6)
    tests = [(frozenset((letter,)), RemainderTest(letter, residue, modulus))
             for letter, residue in zip(letters, residues, strict=True)]
    expression = sum(x**2 for x in letters) + letters[0]*letters[-1]
    told = Told([], domains, tests)
    witness = dict(zip(letters, residues, strict=True))
    assert common_remainder(expression, modulus, told) == int(expression.subs(witness)) % modulus
    incompatible = Told([], domains, [*tests, (frozenset({letters[1]}), RemainderTest(letters[1], 2, modulus))])
    assert common_remainder(expression, modulus, incompatible) is None


def test_joint_constraint_one_sided_bounds_and_integer_valued_polynomial():
    x, y = sp.symbols("x y")
    told = Told([x > 10**15, y < -10**12], {x: Things(x), y: Things(y)},
                [(frozenset((x, y)), RemainderTest(x-y, 0, 3))])
    assert common_remainder(x*x-y*y, 3, told) == 0
    assert common_remainder((x-y)/3, 3, told) is None
    assert common_remainder(x*(x+1), 2, told) == 0
    assert common_remainder(x*y, 3, told) is None


def test_no_invented_class_for_bad_filter_empty_domain_or_resource_limit():
    x = sp.Symbol("x")
    assert common_remainder(x*x+x, 2, Told([], {x: Things(x, tests=(lambda _: False,))})) is None
    assert common_remainder(2*x, 2, Told([x < 0], {x: Things(x, low=0)})) is None
    assert common_remainder(2*x, 2, Told([], {x: Things(x, whole=False)})) is None
    assert common_remainder(1/x, 2, Told([], {x: Things(x)})) is None
    assert common_remainder(x**1000000, 2, Told([], {x: Things(x)})) is None
