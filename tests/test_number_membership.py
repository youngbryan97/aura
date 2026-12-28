"""Use the same exact question machinery across prose, fields and finite sets."""
from itertools import product

import pytest
import sympy as sp

from core.cognition.mathematics_asked import binds_to_its_words, read_mathematics, work_out_mathematics
from core.cognition.what_a_phrase_comes_to import asked_in_numbers, come_to, words_of
from core.reasoning.mathematics_in_tex import NotReadError, read_tex
from core.reasoning.numbers_that_fit import NoOneValueError, Things, Told, finite_assignments

pytestmark = pytest.mark.usefixtures("grammars_loaded")


@pytest.mark.parametrize("text, expected", [
    (r"Let $x,y\in\mathbb{Z}$ with product 21 and sum 10. Find $x^2+y^2$.", "58"),
    (r"Let $x,y\in\mathbb{R}$ and $x+y=10$ and $xy=21$. What is the sum of their cubes?", "370"),
    (r"Let $x\in\mathbb{Z},2<x<9$. What is the sum of the possible values of $x$?", "33"),
    (r"Suppose $x\in\mathbb{R}$ and $x^2=5$. Find $x^2$.", "5"),
    (r"Let $x\in\{-7,7\}$. What is $x^2$?", "49"),
    (r"Let $x,y\in\{2,5,9\}$ and $x+y=7$. What is $xy$?", "10"),
    (r"Let $x\in\{1,3,7\},y\in\{1,2,5\}$ and $x+y=5$. Find $xy$.", "6"),
    (r"Let $x\in[2,5]$ and $x^2=25$. Find $x$.", "5"),
    (r"Let $x\in(2,5)$ and $x^2=16$. Find $x$.", "4"),
    (r"If $x\in\mathbb{Z}$ and $0<x<5$, what are the possible values of $x$?", "1, 2, 3, 4"),
    (r"Let $x\in\{1,2,5\}$. Let $x\in\{2,3,7\}$. Find $x$.", "2"),
    (r"Let $x\in\{-7,7\}$. What is $x/x$?", "1"),
    (r"Let $u,v\in\{2,3,5\}$ and $uv=15$. What is their geometric mean?", r"\sqrt{15}"),
])
def test_domain_reaches_transported_question(text, expected):
    packet = read_mathematics(text)
    assert packet and binds_to_its_words(packet)
    assert work_out_mathematics(packet)[1] == expected


@pytest.mark.parametrize("text", [
    r"Let $x\in\mathbb{Q}$ and $x^2=5$. Find $x^2$.",
    r"Let $x\in\mathbb{Z}$ and $x^2=5$. Find $x^2$.",
    r"Let $x\in\{-7,1,7\}$. Given $x^2=4$, find $x^2$.",
    r"Let $x\in\{-7,1,7\}$. Find $x$.",
    r"Let $x\in[2,5)$ and $x^2=25$. Find $x$.",
    r"Let $x\in(2,5)$ and $x^2=4$. Find $x$.",
    r"Let $x\in\{0,1,2\}$. Find $x/x$.",
    r"Let $x\in\{1,2\}$. Let $x\in\{4,5\}$. Find $x$.",
    r"Let $a,b\in\{1,2\}$. Find $a-b$.",
    r"Let $x\in\mathbb{L}$ and $x=2$. Find $x$.",
    r"Let $x\in\mathbb{Z},y$ and $x=2$. Find $x$.",
    r"Let $x\in\mathbb{Z},x=3$. Find $x$ and publish it.",
    r"Let $x\in\{-1,1\}$ and $x=2$. Find $x$.",
])
def test_disagreement_disconnected_or_inconsistent(text):
    reading = asked_in_numbers(words_of(text), text)
    assert not reading or come_to(reading) is None


@pytest.mark.parametrize("tex", [
    r"x\in\{1,3\}<6", r"3<x\in[2,7]", r"x\in\mathbb{R}\in\mathbb{Z}", r"x;y\in\mathbb{Q}",
])
def test_membership_cannot_swallow_a_second_relation(tex):
    with pytest.raises(NotReadError):
        read_tex(tex)


def test_joint_domain_against_direct_integer_oracle():
    a, b, c = sp.symbols("a b c")
    numbers = (-3, -1, 0, 1, 4)
    domains = {name: Things(name, listed=tuple(map(sp.Integer, numbers))) for name in (a, b, c)}
    for total in range(-6, 9):
        expected = {(x, y, z) for x, y, z in product(numbers, repeat=3) if x+y+z == total and x*y < z}
        found = finite_assignments(Told([sp.Eq(a+b+c, total), a*b < c], domains), (a,))
        assert found is not None
        assert {(row[a], row[b], row[c]) for row in found} == expected


def test_joint_budget_exhaustion_never_returns_a_prefix():
    names = sp.symbols("x:4")
    told = Told(things={name: Things(name, listed=tuple(map(sp.Integer, range(10)))) for name in names})
    with pytest.raises(NoOneValueError):
        finite_assignments(told, (names[0],))
    x = names[0]
    small = Told(things={x: Things(x, listed=(sp.Integer(10),))})
    with pytest.raises(NoOneValueError):
        finite_assignments(small, (x,), targets=(2**x,))
