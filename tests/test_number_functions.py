"""Function declarations and calls retain arity, scope and definition domains."""
from random import Random

import pytest

from core.cognition.mathematics_asked import binds_to_its_words, read_mathematics, work_out_mathematics
from core.cognition.what_a_phrase_comes_to import asked_in_numbers, come_to, words_of

pytestmark = pytest.mark.usefixtures("grammars_loaded")


@pytest.mark.parametrize("question,expected", [
    ("Let $f$ be the function given by $f(x)=x^2-1$. What is $f(4)$?", "15"),
    ("Let $g$ be a function such that $g(x)=x^2-1$. What is $g(4)$?", "15"),
    ("Let $q$ be the function that maps $t$ to $t^2+3$. What is $q(5)$?", "28"),
    ("Let $r$ be a map sending $a$ and $b$ to $a-b$. What is $r(12,4)$?", "8"),
    ("Let $r$ be the function defined by $r(a,b)=a-b$, find $r(13,3)$.", "10"),
    ("Let $k$ be a mapping taking $x$ to $x^2$. What is $k(7)$?", "49"),
    ("Let $f$ be the function with $f(t)=t^2-3$. Find $f(4)$.", "13"),
    ("Let $f$ be the function defined by $f(x)=x^2+1$. Let $g$ be the function that maps $x$ to $f(x+2)$. Find $g(5)$.", "50"),
    ("Let $h$ be the function that maps $p$ to $p/p$. Given $a=3$, what is $h(a)$?", "1"),
    ("Let $h$ be the function that maps $p$ to $p$ divided by $p$. What is $h(3)$?", "1"),
    ("Let $h$ be the function that maps $p$ to $p/p$. Let $g$ be the function defined by $g(x)=h(x)-h(x)$. What is $g(3)$?", "0"),
    ("Let $h$ be the function that maps $p$ to $p/p$. What is $h(3)-h(3)$?", "0"),
])
def test_native_function_binding_can_be_replayed(question, expected):
    packet = read_mathematics(question)
    assert packet and binds_to_its_words(packet)
    assert work_out_mathematics(packet)[1] == expected


def test_parameter_binding_matches_independent_ordered_substitution():
    rng = Random(8101)
    for name in "fhkmnqt":
        a, b, c, d = rng.sample(range(1, 31), 4)
        question = f"Let ${name}$ be the map that sends $u$ and $v$ to ${a}u-{b}v$. What is ${name}({c},{d})$?"
        read = asked_in_numbers(words_of(question), question)
        assert read and come_to(read)[0] == str(a*c - b*d)


@pytest.mark.parametrize("question", [
    ("Let $g$ be a function defined by $f(t)=t^2$. What is $g(5)$?"),
    ("Let $h$ be the function that maps $p$ to $p/p$. What is $h(0)$?"),
    ("Let $h$ be the function that maps $p$ to $p/p$. What is $h(0)-h(0)$?"),
    ("Let $h$ be the function that maps $p$ to $p/p$. What is $h(0)$ minus $h(0)$?"),
    ("Let $h$ be the function that maps $p$ to $p$ divided by $p$. Given $a=0$, what is $h(a)$?"),
    ("Let $h$ be the function that maps $p$ to $p/p$. Let $g$ be the function defined by $g(x)=h(x)-h(x)$. What is $g(0)$?"),
    ("Let $k$ be a function mapping $x$ and $x$ to $x^2$. What is $k(1,2)$?"),
    ("Let $k$ be a function mapping $x$ and $y$ to $x^2-y$. What is $k(1)$?"),
    ("Let $f$ be the function where $f(x)=x+1$. Find $f(7)$ and send it."),
])
def test_incomplete_binding_or_undefined_call_does_not_produce_an_answer(question):
    read = asked_in_numbers(words_of(question), question)
    assert not read or not come_to(read)
