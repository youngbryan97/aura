"""Operations, functions and names a text has just defined are worked with exactly, and what could be read two ways is left."""
from __future__ import annotations

import asyncio
from fractions import Fraction

import pytest

from core.cognition.settled_from_the_words import BY_DEFINITION, settled_parts
from core.reasoning.defined_operations import Defined, UnreadError


def _answers(request):
    return [part.answer for part in settled_parts(request, [BY_DEFINITION])]


def _one(written, then, when=""):
    cases = [{"when": when, "then": then[0]}, {"when": "", "then": then[1]}] if when else [{"when": "", "then": then}]
    return {"written": written, "cases": cases}


@pytest.mark.parametrize(("request_", "answer"), [
    (r"If $a \star b = a^2 + ab - b^2$, what is $3 \star 2$?", r"3 \star 2 = 11."),
    ("Let $f(x) = 2x + 3$. What is $f(f(2))$?", "f(f(2)) = 17."),
    (r"Define $x \otimes y = \frac{x + y}{xy}$. Compute $2 \otimes 3$.", r"2 \otimes 3 = 5/6."),
    ("Consider the following new operation: $a # b$ equals $a - b$ if $a > b$; otherwise, it equals $b * b$.\nLet A = (2 # five) + 1\n"
     "Compute A # 6. Your final answer must be a number.", "A # 6 = 20."),
    ("$m @ n$ equals $m + n$ if either $m$ or $n$ is prime and $m * n$ otherwise. Find $(4 @ 6) @ 7$.", "(4 @ 6) @ 7 = 31."),
])
def test_a_value_is_worked_out_from_what_the_text_defines(request_, answer):
    assert _answers(request_) == [answer]


def test_two_operations_written_together_mean_what_the_text_says_they_do():
    text = "We use $a <p><q> b$ to denote $(a p b) q b$. {}$a # b$ equals $2 * a - b$. Compute $3 #+ 4$."
    assert _answers(text.format("For example, $5 +* 2$ means $(5 + 2) * 2$. ")) == ["3 #+ 4 = 6."]
    # An example that does not come out as it is given was misread, or is wrong.
    assert _answers(text.format("For example, $5 +* 2$ means $5 + 2 * 2$. ")) == []


@pytest.mark.parametrize("request_", [
    "Let $a # b = a * b + 1$. All sums here are taken modulo $7$. What is $3 # 4$?",
    "Let $a # b = a * b + 1$. What is $3 # 4 + 2$?",
    "Let $a # b = a * b + 1$. What is $3 # c$?",
    "Let $a # b = a * b + 1$. What is 5 more than $3 # 4$?",
    "Let $a # b = a * b + 1$. The operation is applied from the right. What is $3 # 4$?",
])
def test_what_is_not_read_whole_is_left(request_):
    assert _answers(request_) == []


def test_which_of_two_is_done_first_is_not_guessed():
    defined = Defined([_one("a # b", "a - b")])
    assert defined.value("(9 # 4) # 2") == 3
    with pytest.raises(UnreadError):
        defined.value("9 # 4 # 2")


def test_a_definition_that_goes_round_in_a_circle_ends():
    with pytest.raises((UnreadError, RecursionError)):
        Defined([_one("f(x)", "f(x + 1)")]).value("f(1)")
    counts = Defined([_one("f(n)", ("1", "n * f(n - 1)"), when="n = 0")])
    assert counts.value("f(20)") == 2432902008176640000


def test_primes_are_told_exactly_when_they_are_large():
    defined = Defined([_one("a # b", ("1", "0"), when="prime(a)")])
    assert defined.value("(2^61 - 1) # 0") == 1 and defined.value("((2^19 - 1) * (2^31 - 1)) # 0") == 0
    assert defined.value("561 # 0") == 0 and defined.value("41 # 0") == 1 and defined.value("(1/2) # 0") == 0


def test_every_number_is_exact():
    assert Defined([_one("f(x)", "x / 3 + 1 / 7")]).value("f(f(1))") == Fraction(1, 9) + Fraction(1, 21) + Fraction(1, 7)


def test_a_line_a_value_was_worked_out_from_asks_for_nothing_itself():
    from core.cognition.settled_from_the_words import asks_nothing_else

    request = "Let $a # b = a * b + 1$. What is $3 # 4$?"
    assert asks_nothing_else(request, BY_DEFINITION.parts(request))
    more = f"{request} Write me a poem about the sea."
    assert not asks_nothing_else(more, BY_DEFINITION.parts(more) or BY_DEFINITION.parts(request))


def test_a_task_of_hers_reaches_it_by_its_registered_way():
    from core.cognition.invoking_herself import Concern, available_ways
    from core.cognition.native_problem import work_out_native_directive

    goal = "Let $a # b = a * b + 1$. What is $3 # 4$?"
    ready, _ = available_ways(Concern(goal, "something to work out", task="laying out the workshop"))
    assert BY_DEFINITION.producer in {way.name for way in ready}
    came_to = asyncio.run(work_out_native_directive(goal, within_s=20.0))
    assert came_to.complete and came_to.receipt["answer"] == "13" and came_to.receipt["way"] == BY_DEFINITION.producer
