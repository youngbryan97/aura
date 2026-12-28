"""Read the same mathematical statements across changes of notation."""

import itertools

import pytest

from core.cognition.mathematics_asked import binds_to_its_words, read_mathematics, work_out_mathematics
from core.cognition.words_of_numbers import _tex_spans

pytestmark = pytest.mark.usefixtures("grammars_loaded")


def value(text: str) -> str | None:
    given = read_mathematics(text)
    if given is None:
        return None
    assert binds_to_its_words(given)
    try:
        return work_out_mathematics(given)[1]
    except ValueError:
        return None


def test_notation_does_not_change_the_same_system_or_its_projection():
    for marks in itertools.product((False, True), repeat=3):
        expressions = ("p+q=11", "p*q=24", "p^2+q^2")
        left, right, target = (rf"\({part}\)" if marked else part
                               for marked, part in zip(marks, expressions, strict=True))
        assert value(f"Suppose {left} and {right}. What is {target}?") == "73"


@pytest.mark.parametrize("text, result", [
    ("Given $x=4$, what is x squared?", "16"),
    ("Suppose x+y=13 and $xy=40$. What is x^2+y^2?", "89"),
    ("If x is a positive integer such that $x^2=25$, what is x?", "5"),
    ("If z is a negative integer such that $z^2=49$, what is z?", "-7"),
    ("If $z$ is a negative integer such that $z^2=49$, what is $z$?", "-7"),
    (r"Given \(r=2\), what is 3*r + 5?", "11"),
    (r"If 3w - 4 = 17, what is \[w+6\]?", "13"),
    ("If $f(v)=v^2$, what is f(6)?", "36"),
    ("Let $n=3$. What is n squared? And n cubed?", "1. 9\n2. 27"),
])
def test_equations_and_references_keep_their_meaning(text, result):
    assert value(text) == result


@pytest.mark.parametrize("text", [
    "If u is an integer such that $u^2=16$, find u.",
    "If t is a positive integer such that $t=-2$, find t.",
    "If y is an odd integer such that $y^2=36$, what is y?",
    "If $k=0$, what is k/k?",
    "If k=0, what is $k/k$?",
    "If $x=6$, what is x / (x - 6)?",
    "If $v=2$, what is v + 1 and open my mail?",
])
def test_mixed_notation_still_requires_a_defined_unique_answer_to_every_part(text):
    assert value(text) is None


def test_english_and_tex_command_letters_do_not_name_coordinates():
    text = r"If $a=\sqrt{m}$, I need a number. What is m? What is r? What is a?"
    assert [text[low:high] for low, high, _ in _tex_spans(text)] == [r"$a=\sqrt{m}$", "m", "a"]


@pytest.mark.parametrize("formula", ["v**2", "v+1,000", "v+2 *", "v / (v + 1", "v+2^", "v!"])
def test_no_fragment_of_an_unsupported_expression_is_replaced(formula):
    text = f"Given $v=3$, what is {formula}?"
    assert [part for _, _, part in _tex_spans(text)] == ["v=3"]
    assert value(text) is None
