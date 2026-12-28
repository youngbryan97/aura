"""Alternatives in mathematical prose retain the operation and the scope of each branch."""
import pytest

from core.cognition.mathematics_asked import read_mathematics, work_out_mathematics

pytestmark = pytest.mark.usefixtures("grammars_loaded")


def answer(text):
    request = read_mathematics(text)
    assert request
    asked, result, _ = work_out_mathematics(request)
    assert asked == text
    return result


@pytest.mark.parametrize("predicate, expected", [
    ("are divisible by either 2 or 3", 20),
    ("are divisible by 2 or by 3", 20),
    ("are either divisible by 2 or 3", 20),
    ("are divisible by both 2 and 3", 5),
    ("are divisible by neither 2 nor 3", 10),
    ("are not divisible by either 2 or 3", 10),
    ("are not divisible by both 2 and 3", 25),
    ("are either not divisible by 2 or not divisible by 3", 25),
    ("are divisible by 2, 3, or 5", 22),
    ("are divisible by 2, 3, and 5", 1),
    ("can be divided evenly by either 2 or 3", 20),
    ("cannot be divided evenly by either 2 or 3", 10),
    ("divide either 12 or 18", 8),
    ("do not divide either 12 or 18", 22),
    ("are either divisible by both 2 and 3 or divisible by 5", 10),
    ("are divisible by either 2 or 3 but not divisible by 5", 16),
    ("are not divisible by either 2 or 3 and greater than 8", 7),
    ("are either between 4 and 10 or between 8 and 13", 8),
    ("are either less than 7 or divisible by 5", 11),
    ("are not either less than 7 or divisible by 5", 19),
])
def test_count_each_member_of_the_union_once(predicate, expected):
    assert answer(f"How many positive integers less than 31 {predicate}?") == str(expected)


@pytest.mark.parametrize("text, expected", [
    ("How many positive integers divide either 12 or 18?", "8"),
    ("How many positive integers $x$ less than 15 satisfy either $x<4$ or $x>10$?", "7"),
    ("If $x>0$ and either $x=-3$ or $x=3$, what is $x$?", "3"),
    ("If $x=5$ and $y=2$ and either $x$ is divisible by 3 or $y$ is divisible by 2, what is $x+y$?", "7"),
    ("Solve for $x$ such that $x$ is not either less than 3 or greater than 8.", "[3,8]"),
    ("If $x=6$ and $x$ is divisible by either 2 or 3, what is $x$? "
     "If $x=7$ and $x$ is not divisible by either 2 or 3, what is $x$?", "1. 6\n2. 7"),
])
def test_conditions_keep_their_symbols_bounds_and_question(text, expected):
    assert answer(text) == expected


@pytest.mark.parametrize("text", [
    "How many positive integers less than 20 are divisible by either 2 and 3?",
    "How many positive integers less than 20 can be divided evenly by either 2?",
    "How many positive integers less than 20 are divisible by both 2 or 3?",
    "How many positive integers less than 20 divide neither 12 or 18?",
    "How many positive integers $x$ less than 20 satisfy either $x<5$ and $x>12$?",
    "If either $x=6$ and $x=6$, what is $x$?",
    "How many positive integers less than 20 are divisible by either 3 or something else?",
])
def test_incomplete_or_mismatched_coordination_is_unread(text):
    assert read_mathematics(text) is None


@pytest.mark.parametrize("text", [
    "How many positive integers less than 20 are divisible by 1 or $y$?",
    "How many positive integers less than 20 are divisible by $y$ or 1?",
    "If $x=5$ and $y=3$ and either $x$ is divisible by 3 or $y$ is divisible by 2, what is $x+y$?",
    "If $x=6$ and $x$ is not divisible by either 2 or 3, what is $x$?",
    "Solve for $x$ such that $x>0$ and $x$ is divisible by either 2 or 3.",
])
def test_no_partial_answer_when_a_test_is_unresolved_or_contradicted(text):
    with pytest.raises(ValueError, match="no one answer"):
        answer(text)
