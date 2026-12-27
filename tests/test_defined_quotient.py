"""A quotient is an operation with a domain, even when cancellation is possible."""
from dataclasses import replace
from fractions import Fraction
from random import Random

import pytest

from core.cognition.stated_polynomials import asked_about_polynomials
from core.reasoning.defined_quotient import prove_quotient_value, verifies_quotient_value


@pytest.mark.parametrize(("statement", "value"), [
    ("x+y=6. x*y=5. What is (x^2+y^2)/(x+y)?", "13/3"),
    (r"If $x+y=6$ and $xy=5$, find $\frac{x^{2}+y^{2}}{xy}$.", "26/5"),
    ("x=7. y=3. Find x/y.", "7/3"),
    ("Width is 9. Length is twice width. What is the ratio of length to width?", "2"),
    ("Thread is 1/2 of rope. Rope is 10. What is the ratio of rope to thread?", "2"),
    ("x is either -2 or 2. What is x/x?", "1"),
    ("z=3. t=4. What is z/t?", "3/4"),
])
def test_rational_answers_have_two_separate_proofs(statement, value):
    read = asked_about_polynomials(statement)
    assert read and read.answers[0][1] == value
    assert read.certificate["defined"]["value"] == "0"
    assert read.certificate["quotient"]["value"] == value
    assert read.how.count("$$") == 4


@pytest.mark.parametrize("statement", [
    "x is either 0 or 2. What is x/x?",
    "x is either 0 or 2. What is 1/x?",
    "x+y=7. What is (x*y)/(x*y)?",
    "x^2=9. What is x^2/x?",
    "x=4. x=5. What is x/x?",
    "x=0. y=2. What is x^0+y?",
    "x=0. y=2. What is x^(0)+y?",
    "x=2. y=3. What is x+y/y?",
    "x=4. ? Find x.",
    r"x=2. y=3. What is $\frac{x}{y}+1$?",
    "x=2. y=3. What is x/y/2?",
])
def test_cancellation_must_not_erase_an_admissible_zero_or_a_second_answer(statement):
    assert asked_about_polynomials(statement) is None


def test_replay_binds_the_denominator_and_the_quotient_independently():
    base = ({(2,): 1, (0,): -9},)
    top, bottom = {(3,): 1}, {(1,): 1}
    proof = prove_quotient_value(base, top, bottom, 1)
    assert proof and proof.result.value == 9
    assert verifies_quotient_value(base, top, bottom, 1, proof)
    assert not verifies_quotient_value(base, top, {(1,): 2}, 1, proof)
    assert not verifies_quotient_value(base, top, bottom, 1, replace(proof, defined=proof.result))
    assert not verifies_quotient_value(base, top, bottom, 1, replace(proof, result=proof.defined))


def test_against_all_choices_in_small_generated_worlds():
    rng = Random(42771)
    for _ in range(48):
        a, b = rng.sample(range(-9, 10), 2)
        shift = rng.choice((a, b, 0, 10))
        k = rng.randint(-6, 6) or 1
        premises = ({p: v for p, v in [((2,), 1), ((1,), -a-b), ((0,), a*b)] if v},)
        denominator = {(1,): 1, **({(0,): -shift} if shift else {})}
        top = {p: v*k for p, v in denominator.items()}
        proof = prove_quotient_value(premises, top, denominator, 1)
        if shift in (a, b):
            assert proof is None
        else:
            assert proof and {proof.result.value} == {Fraction(k*(x-shift), x-shift) for x in (a, b)}
