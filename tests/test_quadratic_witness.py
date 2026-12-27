"""No sampled-root inference or vacuous proofs of a constant."""
from dataclasses import replace
from fractions import Fraction
from math import isqrt
from random import Random

import pytest

from core.cognition.stated_polynomials import asked_about_polynomials
from core.reasoning.polynomial_consequence import prove_polynomial_value, verifies_polynomial_value
from core.reasoning.quadratic_witness import Surd, evaluate_exact


@pytest.mark.parametrize("text, answer", [
    ("If $p+q=7$ and $pq=1$, what is $p^3+q^3$?", "322"),
    ("The sum of reed and rope is six. The product of reed and rope is two. "
     "What is the sum of the squares of reed and rope?", "32"),
    ("If $x^2=2$ and $xy=7$, what is $y^2$?", "49/2"),
    ("x^2=2. y^2=3. What is (x*y)^2?", "6"),
    ("x^2=2. y^2=3. What is x^2+y^2?", "5"),
    ("x^2=2. y^2=8. What is x^2+y^2?", "10"),
    ("If $2x^2=7$, what is $1/x^2$?", "2/7"),
])
def test_existential_witness_is_exact_even_when_no_rational_point_exists(text, answer):
    result = asked_about_polynomials(text)
    assert result and result.answers[0][1] == answer
    assert "√" in result.how
    certificate = result.certificate.get("quotient", result.certificate)
    assert any(d != 1 for _, _, d in certificate["coordinates"])


@pytest.mark.parametrize("text", [
    "x^2=2. What is x?",
    "x^2=2. y^2=3. What is x*y?",
    "x^2=2. y^2=-3. What is x^2?",
    "x^2=2. y^2=3. x=y. What is x^2?",
    "x^2=2. What is 1/x?",
    "If $x+y=1$ and $xy=1$, what is $x^2+y^2$?",
])
def test_multiple_answers_or_no_real_solution(text):
    assert asked_about_polynomials(text) is None


def test_substitution_rejects_a_changed_root_even_with_the_same_proved_identity():
    premises = ({(2,): 1, (0,): -2},)
    target = {(4,): 1}
    proof = prove_polynomial_value(premises, target, 1)
    assert proof and proof.value == 4 and verifies_polynomial_value(premises, target, proof)
    root, = proof.point
    assert type(root) is Surd and str(root) == "√(2)"
    for changed in [replace(root, radicand=d) for d in (0, 1, -2, 3, 4, True, 2.0, 2**900)] + [
        replace(root, base=Fraction(1, 2**300)), replace(root, scale=0.5), replace(root, scale=Fraction())]:
        assert not verifies_polynomial_value(premises, target, replace(proof, point=(changed,)))
    assert verifies_polynomial_value(premises, target, replace(proof, point=(replace(root, scale=-root.scale),)))
    assert evaluate_exact({(1, 1): 1}, (root, replace(root, radicand=3))) is None


def test_generated_symmetric_answers_against_an_independent_integer_recurrence():
    rng = Random(891)
    count = 0
    for _ in range(100):
        s, p = rng.randrange(3, 20), rng.randrange(1, 16)
        delta = s*s - 4*p
        if delta <= 0 or isqrt(delta)**2 == delta:
            continue
        k = rng.randrange(2, 6)
        previous, expected = 2, s
        for _ in range(1, k):
            previous, expected = expected, s*expected - p*previous
        equations = ({(1, 0): 1, (0, 1): 1, (0, 0): -s}, {(1, 1): 1, (0, 0): -p})
        target = {(k, 0): 1, (0, k): 1}
        proof = prove_polynomial_value(equations, target, 2)
        assert proof and proof.value == expected and verifies_polynomial_value(equations, target, proof)
        assert all(type(v) is Surd for v in proof.point)
        count += 1
    assert count >= 45
