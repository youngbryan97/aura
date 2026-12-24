"""Expressions of truth values and unclosed brackets are worked out however they are asked for (core/cognition/what_marks_come_to.py), and
left alone where something else is wanted of them."""
from __future__ import annotations

import ast
import random

import pytest

from core.cognition.what_marks_come_to import asked_of_brackets, asked_of_truth_values

pytestmark = pytest.mark.usefixtures("grammars_loaded")

ASKED = ["{} is", "{} =", "{}?", "What is {}?", "What's the value of {}?", "Evaluate {}.", "Please evaluate the following boolean expression: {}",
         "What does {} evaluate to?", "What does `{}` come to?", "Find the truth value of {}", "Work out {}", "Tell me the result of \"{}\".",
         "Is the following expression true or false? {}", "Tell me whether {} is true or false."]


def expression(rng: random.Random, depth: int) -> str:
    if depth == 0:
        return rng.choice(["True", "False"])
    inner = expression(rng, depth - 1)
    return rng.choice([f"not {inner}", f"( {inner} )", f"({inner} and {expression(rng, depth - 1)})", f"{inner} or {expression(rng, depth - 1)}",
                       f"{inner} and not ( {expression(rng, depth - 1)} )"])


def worth(written: str) -> bool:
    """What it comes to, by Python's own reading of which word binds tighter."""
    def of(node: ast.expr) -> bool:
        if isinstance(node, ast.BoolOp):
            each = [of(one) for one in node.values]
            return all(each) if isinstance(node.op, ast.And) else any(each)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            return not of(node.operand)
        assert isinstance(node, ast.Constant) and isinstance(node.value, bool), written
        return node.value

    return of(ast.parse(written.strip(), mode="eval").body)


@pytest.mark.parametrize("asked", ASKED)
def test_an_expression_is_worth_what_python_makes_of_it(asked):
    rng = random.Random(asked)
    for _ in range(25):
        # Two bare values with a word between them are how English offers a choice.
        written = f"not ( {expression(rng, rng.randint(1, 4))} )"
        read = asked_of_truth_values(asked.format(written))
        assert read is not None and read.answers[0][1] == f"{worth(written)}.", written
        steps = read.how.split(" = ")
        assert len(steps) > 1 and {worth(one) for one in steps} == {worth(written)}, read.how


@pytest.mark.parametrize("words", [
    "True and False", "What is the negation of not True?", "Negate not True.", "Explain not True or False.", "Are these statements true or false?",
    "True or false: the sky is green.", "What is true or false?", "Is it true or false?", "Write not True and False in Python.",
    "Evaluate not True or False and then add 3.", "Which is right: true and false or false and true?", "I said true and false.",
    "What is the opposite of not True and False?", "If not True is False, what is True and False?", "Evaluate p and not True.",
    "How many operators are in not True and False?", "What is not True and not False, and why?", "Don't evaluate not True.", "Evaluate not True or",
])
def test_an_expression_nobody_asks_the_value_of_is_left_alone(words):
    assert asked_of_truth_values(words) is None


CLOSED = ["Close the brackets in {}", "Complete the brackets: {}", "What brackets are missing from {}?", "Finish this sequence so that all brackets are closed: {}",
          "Balance the parentheses in {}", "Add the missing brackets to {}", "Which brackets close {}"]
PAIRS = {"(": ")", "[": "]", "{": "}", "<": ">"}


@pytest.mark.parametrize("asked", CLOSED)
def test_what_is_added_closes_every_bracket_and_nothing_else(asked):
    rng = random.Random(asked)
    for _ in range(25):
        written, still_open = [], []
        while len(written) < rng.randint(2, 24) or not still_open:
            if still_open and rng.random() < .45:
                written.append(PAIRS[still_open.pop()])
            else:
                still_open.append(rng.choice(list(PAIRS)))
                written.append(still_open[-1])
        read = asked_of_brackets(asked.format(rng.choice([" ", ""]).join(written)))
        assert read is not None and read.answers[0][1] == " ".join(PAIRS[one] for one in reversed(still_open)), written


@pytest.mark.parametrize(("words", "expected"), [
    ("Is ( [ ) ] balanced?", "No."), ("Are the brackets in ( [ ] ) balanced?", "Yes."), ("Is ( ( ) a balanced sequence?", "No."),
    ("Tell me whether { [ ] } is balanced", "Yes."), ("Are the brackets in ( ] matched?", "No."),
])
def test_whether_brackets_are_closed_is_told(words, expected):
    assert asked_of_brackets(words).answers[0][1] == expected


@pytest.mark.parametrize("words", [
    "Is ( [ ) ] long?", "How many brackets are open in ( ( ( )?", "Complete the pattern ( ) ( ) (", "List every way of closing ( [", "Remove the last bracket from ( ( )",
    "Don't close the brackets in ( [", "Complete the sentence: I like (", "What does () mean?", "Close the window (", "Is ( ) a palindrome?",
    "Close half of the brackets in ( ( [ [", "Close the brackets in ( ] [", "Close the brackets in ( [ and then in { <",
])
def test_brackets_nobody_asks_to_have_closed_are_left_alone(words):
    assert asked_of_brackets(words) is None
