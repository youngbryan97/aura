"""Uniform probability from exact affine geometry and the normal reply path."""
from fractions import Fraction
from random import Random

import pytest
import sympy as sp

from core.reasoning.uniform_affine_events import uniform_affine_probability

x, y = sp.symbols("x y")
UNIT = ((0, 1), (0, 1))


def test_affine_partitions_agree_with_integrating_the_height():
    rng = Random(81424)
    for _ in range(25):
        rise = Fraction(rng.randrange(0, 12), 20)
        start = Fraction(rng.randrange(0, 8), 20)
        # The line stays inside the unit box. Integrate 1 - start - rise*x.
        assert uniform_affine_probability((x, y), UNIT, y > rise*x + start) == 1 - start - rise/2


def test_boolean_overlap_and_conditional_measure():
    assert uniform_affine_probability((x, y), UNIT, sp.Or(2*x < 1, 2*y < 1)) == Fraction(3, 4)
    assert uniform_affine_probability((x, y), UNIT, sp.Not(sp.Or(2*x < 1, 2*y < 1))) == Fraction(1, 4)
    assert uniform_affine_probability((x, y), UNIT, y > x, given=2*x < 1) == Fraction(3, 4)
    assert uniform_affine_probability((x, y), UNIT, sp.Eq(x, y)) == 0
    assert uniform_affine_probability((x, y), UNIT, sp.Ne(x, y)) == 1
    with pytest.raises(ValueError):
        uniform_affine_probability((x, y), UNIT, y > x, given=sp.Eq(x, y))
    with pytest.raises(ValueError):
        uniform_affine_probability((x, y), UNIT, x*y < sp.Rational(1, 2))


@pytest.mark.usefixtures("grammars_loaded")
@pytest.mark.parametrize("question,wanted", [
    ("Let $x$ and $y$ be chosen independently and uniformly between 0 and 1. What is the probability that $y>x$ and $y<2x$?", "1/4."),
    ("Let $u$ and $v$ be independently and uniformly distributed from 0 to 1. What is the chance that $u+v<1$?", "1/2."),
    ("Let $a$ be uniformly distributed between 0 and 4. Let $b$ be independently sampled uniformly between 0 and 2. Find the probability that $a>b$.", "3/4."),
    ("Let $x$ and $y$ be independently uniform on $[0,1]$. What is the probability that $y>x$ given that $x<1/2$?", "3/4."),
    ("Let $a$ be uniform between 0 and 6. Compute the probability that $a$ is greater than 2.", "2/3."),
    ("Let $x$ and $y$ be independently uniform on $[0,1]$. What is the probability that $x<1/2$ or $y<1/2$?", "3/4."),
    ("Let $u$ be uniform on $(0,1)$. What is the probability that $u=1/2$?", "0."),
])
def test_normal_reply_route_preserves_the_measure_and_the_question(question, wanted):
    from core.cognition.settled_from_the_words import settled_parts

    parts = settled_parts(question)
    assert len(parts) == 1 and parts[0].answer == wanted


@pytest.mark.usefixtures("grammars_loaded")
@pytest.mark.parametrize("question", [
    "Let $x$ and $y$ be chosen uniformly between 0 and 1. What is the probability that $x+y>1$?",
    "Let $x$ and $y$ be chosen independently and uniformly between 0 and 1. What is the probability that $xy<1/2$?",
    "Let $x$ and $y$ be independently uniform on $[0,1]$. What is the probability that $x>y$ given that $x=y$?",
    "Let $x$ be uniform between 0 and 6. What is the probability that $x>z$?",
    "Let $x$ be uniform between 0 and 6. What is the probability that $x>3$ and send it?",
])
def test_missing_measure_or_unread_event_never_becomes_a_guess(question):
    from core.cognition.drawn_at_random import asked_of_a_draw

    assert asked_of_a_draw(question) is None
