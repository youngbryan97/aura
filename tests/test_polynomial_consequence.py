"""Fresh systems, independent counterfactuals and ordinary request dispatch."""
from dataclasses import replace
from fractions import Fraction
from itertools import product
from random import Random

import pytest

from core.cognition.stated_polynomials import asked_about_polynomials
from core.reasoning.polynomial_consequence import prove_polynomial_value, verifies_polynomial_value


@pytest.mark.parametrize(("text", "answer"), [
    ("The sum of copper and zinc is nine. The product of copper and zinc is fourteen. "
     "What is the sum of the cubes of copper and zinc?", "351"),
    ("Given x+y=7 and x*y=10, find x^3+y^3.", "133"),
    ("If $x+y=9$ and $xy=14$, what is $x^2+y^2$?", "53"),
    ("Suppose $u+v=4$ and $u v=4$, what is the value of $u^{3}+v^{3}$?", "16"),
    ("What is the product of west gauge and east gauge? West gauge is either -1 or 4. "
     "East gauge is either -1 or 4. West gauge plus east gauge is three.", "-4"),
    ("Valve A is either zero or one. Valve B is either zero or one. Valve A plus valve B is one. "
     "What is the product of valve A and valve B?", "0"),
    ("Wire is 1/2 of thread. Thread is 6. What is the product of wire and thread?", "18"),
    ("2x+2y=9. What is (x+y)^2?", "81/4"),
    ("R=4. r=9. What is R-r?", "-5"),
    ("x=7. y=2. What is x-y?", "5"),
    ("Heating plus cooling is 12. What is the square of (cooling plus heating)?", "144"),
    ("The product of steel and copper is four. What is the product of copper and steel?", "4"),
])
def test_same_program_contract_for_measurements_choices_and_notation(text, answer):
    read = asked_about_polynomials(text)
    assert read is not None
    (span, actual), = read.answers
    assert actual == answer and text[slice(*span)]
    proof = read.certificate
    assert len(proof["variables"]) == len(proof["point"])
    assert all(text[slice(*pair)] for pair in proof["premise_spans"])
    assert proof["multiples"] and Fraction(proof["value"]) / proof["divisor"] == Fraction(actual)


def test_a_named_witness_uses_the_source_variable_order():
    reading = asked_about_polynomials("x=2. y=7. Find x^2-y.")
    assert reading.answers[0][1] == "-3"
    assert reading.certificate["variables"] == ["x", "y"]
    assert reading.certificate["point"] == ["2", "7"]
    assert "x = 2, y = 7" in reading.how


@pytest.mark.parametrize("text", [
    "x+y=7. x*y=10. Find x.",
    "x+y=8. x+y=7. What is (x+y)^2?",
    "x^2=-1. What is x^2?",
    "x*y=7. Find x^2.",
    "x-y=3. Find z^2.",
    "x+y=3. The gauge broke. Find (x+y)^2.",
    "x+y=3. Find (x+y)^2. Also send the result.",
    "x+y=3. Find (x+y)^2. Find x.",
    "x+y=3. Would it be wrong to say $x+y=4$? Find (x+y)^2.",
    "x+y=3. Find (x+y)^2 # except on Thursdays.",
    "p is 4. q is 2. What is the square of p plus q?",
    "x=5. What is (x-x)/(x-x)?",
    "x=1. What is x^999999999?",
    "Copper plus iron is about nine. What is the square of (iron plus copper)?",
    'Aster wrote "x+y=3. Find (x+y)^2."',
])
def test_no_vacuous_premise_unread_clause_missing_scope_or_partial_proof(text):
    assert asked_about_polynomials(text) is None


def test_a_correct_number_needs_both_a_witness_and_the_exact_polynomial_identity():
    premises = ({(1, 0): 1, (0, 1): 1, (0, 0): -13}, {(1, 1): 1, (0, 0): -36})
    target = {(4, 0): 1, (0, 4): 1}
    proof = prove_polynomial_value(premises, target, 2)
    assert proof and proof.value == 4**4 + 9**4
    assert verifies_polynomial_value(premises, target, proof)
    assert not verifies_polynomial_value(premises[::-1], target, proof)
    assert not verifies_polynomial_value(premises, target, replace(proof, multiples=proof.multiples[1:]))
    assert not verifies_polynomial_value(premises, target, replace(proof, point=(Fraction(0), Fraction(0))))
    assert not verifies_polynomial_value(premises, target, replace(proof, value=proof.value + 1))
    assert not verifies_polynomial_value(premises, target, replace(proof, value=float(proof.value)))
    assert not verifies_polynomial_value(premises, target, replace(proof, multiples=((-1, (0, 1), Fraction(1)),)))


def test_repeated_root_needs_the_squared_residual_and_not_just_a_point():
    premises = ({(2,): 4, (1,): -12, (0,): 9},)
    target = {(1,): 1}
    proof = prove_polynomial_value(premises, target, 1)
    assert proof and proof.value == Fraction(3, 2) and proof.power == 2
    assert verifies_polynomial_value(premises, target, proof)
    assert not verifies_polynomial_value(premises, target, replace(proof, power=1))
    assert not verifies_polynomial_value(premises, target, replace(proof, power=0))
    assert asked_about_polynomials("(2x-3)^2=0. Find x.").answers[0][1] == "3/2"
    assert asked_about_polynomials("(2x-3)^2=1. Find x.") is None


def test_random_two_way_choices_against_independent_enumeration():
    rng = Random(853)
    for _ in range(60):
        a, b = rng.sample([n for n in range(-12, 16) if n], 2)
        n = rng.randint(1, 5)
        wanted = {x**n + y**n for x, y in product((a, b), repeat=2) if x+y == a+b}
        body = f"x is either {a} or {b}. y is either {a} or {b}. x+y={a+b}. "
        read = asked_about_polynomials(body + f"Find x^{n}+y^{n}.")
        assert read and {int(read.answers[0][1])} == wanted
        assert asked_about_polynomials(body + "Find x-y.") is None


@pytest.mark.usefixtures("grammars_loaded")
def test_the_ordinary_reader_uses_all_the_premises():
    from core.cognition.settled_from_the_words import asks_nothing_else, settled_parts

    text = "The sum of warp and weft is ten. The product of warp and weft is sixteen. What is the sum of the squares of warp and weft?"
    parts = settled_parts(text)
    assert len(parts) == 1 and parts[0].answer == "68"
    assert len(parts[0].premises) == 2 and asks_nothing_else(text, parts)
