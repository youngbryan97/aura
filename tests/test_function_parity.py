"""Test parity as a compositional law, with the user's category choices."""
import pytest

from core.cognition.mathematics_asked import binds_to_its_words, read_mathematics, work_out_mathematics
from core.cognition.what_a_phrase_comes_to import asked_in_numbers, come_to, words_of

pytestmark = pytest.mark.usefixtures("grammars_loaded")


@pytest.mark.parametrize("question, expected", [
    ("Let $f(x)$ be an odd function. Is $f(f(x))$ even, odd, or neither?", "odd"),
    ("Let $p$ be an even function. Let $q$ be an odd function. Is $p(q(x))$ even or odd?", "even"),
    ("Let $p$ be an even function. Let $q$ be an odd function. What is the parity of $p(x)q(x)$?", "odd"),
    ("Assume $r$ is an odd function. Is $r(r(x))$ even or odd?", "odd"),
    ("Let $f$ be odd function. Is $f(x)^2$ even or odd?", "even"),
    ("Is $x^2+x$ even, odd, or neither?", "neither"),
    ("Is $x^3$ even or odd?", "odd"),
    ("Is $h(x)=x^5+2x$ an even function, an odd function, or neither?", "odd"),
    ("Is the function p(t) = t^4 - 6 even, odd, or neither?", "even"),
    ("Is $g(x)=x^3+1$ an odd function, an even function, or neither?", "neither"),
    ('Let $f$ be an odd function. Is $f(f(x))$ even, odd, or neither? Enter "Odd", "Even", or "Neither".', "Odd"),
    ('Is $x^2$ even or odd? Write only "Even" or "Odd".', "Even"),
])
def test_a_complete_proof_and_its_requested_output_survive_replay(question, expected):
    packet = read_mathematics(question)
    assert packet and binds_to_its_words(packet)
    assert work_out_mathematics(packet)[1] == expected


@pytest.mark.parametrize("question", [
    "Let $f$ be an odd function. Is $f(x)+1$ even, odd, or neither?",
    "Let $f$ be an even function. Is $f(f(x))+x$ even, odd, or neither?",
    "Let $f$ be an odd function. Is $f(x)$ even, odd, or neither? Also upload it.",
    "Is $x^2$ even odd neither?",
    "Is $f(x,y)=xy$ an even function, an odd function, or neither?",
    "Is $h(x)=x^3$ an even number, an odd number, or neither?",
    "Let $f$ be an odd function. Is $f(x)=x^2$ even, odd, or neither?",
    ('Is $x^2+x$ even, odd, or neither? Enter "even" or "odd".'),
    ('Is $x^2$ even or odd? Enter "odd" or "even" in a spreadsheet.'),
    "Let $f$ be an odd function. Let $f(x)=x^2$. Is $f(x)$ odd or even?",
])
def test_unknown_reflection_or_extra_work_cannot_return_a_classification(question):
    read = asked_in_numbers(words_of(question), question)
    assert not read or not come_to(read)
