"""Declarations must preserve the membership, order and joint constraints of a group."""
import pytest
import sympy as sp

from core.cognition.mathematics_asked import binds_to_its_words, read_mathematics, work_out_mathematics
from core.cognition.number_projections import introduce
from core.cognition.what_a_phrase_comes_to import asked_in_numbers, come_to, words_of
from core.cognition.words_of_numbers import Condition, State, with_this
from core.reasoning.numbers_that_fit import Things, _holds

pytestmark = pytest.mark.usefixtures("grammars_loaded")


@pytest.mark.parametrize("statement", [
    "Let $x$ and $y$ be real numbers whose sum is 15 and whose product is 44.",
    "Let $x,y$ be positive real numbers with product 44 and sum 15.",
    "Let $x,y$ be positive reals such that $x+y=15$ and $xy=44$.",
    "Suppose that $x$ and $y$ are real numbers and that their sum and product are 15 and 44, respectively.",
    "Let $x,y$ be real numbers whose product and sum are 44 and 15 respectively.",
    "Let $x,y$ be integers. Their sum is 15. Their product is 44.",
])
def test_rewording_does_not_change_the_owners(statement):
    question = f"{statement} What is the sum of their squares?"
    reading = asked_in_numbers(words_of(question), question)
    assert reading
    for way in reading.ways:
        assert set(way.things) == set(sp.symbols("x y"))
        assert set(way.things) == way.asked[1].free_symbols
        assert len(way.relations) == 2
        assert all(set(way.things) == premise.free_symbols for premise in way.relations)
    assert come_to(reading)[0] == "137"


@pytest.mark.parametrize("text, expected", [
    ("Let $p,q$ be consecutive odd integers with sum 16. What is their product?", "63"),
    ("Let $p$ be a positive number whose square is 36. Find its cube.", "216"),
    ("Let $m,n$ be positive real numbers whose mean is 4 and product is 15. Find $m^2+n^2$.", "34"),
    ("Let $u,v$ be real numbers whose sum and product are 19 and 90 respectively. What is the larger of the two?", "10"),
    ("Suppose that $a$, $b$, and $c$ are real numbers such that $a+b+c=9$, $ab+bc+ca=26$, and $abc=24$. Find $a^2+b^2+c^2$.", "29"),
])
def test_exact_solution_survives_transport(text, expected):
    packet = read_mathematics(text)
    assert packet and binds_to_its_words(packet)
    assert work_out_mathematics(packet)[1] == expected


@pytest.mark.parametrize("text", [
    "Let $p,q$ be consecutive odd integers with sum 18. What is their product?",
    "Let $m,n$ be distinct positive integers whose sum is 14 and whose product is 49. Find $m+n$.",
    "Let $x,y$ be real numbers such that $x+y=0$ and $xy=1$. What is their product?",
    "Let $p,q$ be three integers whose product is 6 and sum is 5. What is the smaller of the two?",
    "Let $p,q$ be positive reals with product 44 and sum 15. What is the smaller of the three?",
    "Let $x,y$ be real numbers with sum 14 and product 24. Find $x-y$.",
    "Let $x,y$ be real numbers whose sum and product are 13 and 40. What is the larger number?",
    "Let $x,y$ be real numbers whose sum is 13 and product is 40. Find their sum and message it to me.",
    "Let $p$ be an integer that is greater than 8. If $p^2=49$, what is $p$?",
])
def test_no_assignment_means_no_answer(text):
    reading = asked_in_numbers(words_of(text), text)
    assert not reading or not come_to(reading)


def test_every_local_predicate_moves_with_its_coordinate():
    t, a, b = sp.symbols("t a b")
    domain = with_this(Things(t), Condition((sp.Gt(t, 5),)))
    state = introduce(State(), (b, a), domain)
    assert state and state.spoken[-1][1] == (b, a)
    told = state.told()
    assert set(told.relations) == {sp.Gt(a, 5), sp.Gt(b, 5)}
    for x, y in [(3, 7), (9, 4), (9, 10)]:
        assert _holds(told, {a: sp.Integer(x), b: sp.Integer(y)}) is (min(x, y) > 5)
    assert introduce(state, (a,), Things(t)) is None
    assert introduce(State(), (a, a), domain) is None
