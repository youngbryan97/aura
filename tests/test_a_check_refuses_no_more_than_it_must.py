"""Each check that keeps a wrong number from going out lets the right ones through. The questions are made up here."""
import pytest

from core.cognition.what_a_phrase_comes_to import asked_in_numbers, come_to, words_of

pytestmark = pytest.mark.usefixtures("grammars_loaded")


def _said(text: str) -> str | None:
    read = asked_in_numbers(words_of(text), text)
    came = come_to(read) if read is not None else None
    return came[0] if came else None


@pytest.mark.parametrize(("asked", "said"), [
    # A divisor that still stands under its line was never cancelled.
    (r"If $x^2 + \frac{1}{x^2} = 7$ and $x > 0$, what is the value of $x + \frac{1}{x}$?", "3"),
    (r"What is the range of the function $g(t) = \frac{3}{t^4}$?", r"(0,\infty)"),
    (r"For real numbers $t > 4,$ find the minimum value of \[\frac{t + 5}{\sqrt{t - 4}}.\]", "6"),
    # One that was cancelled still has to be shown to be something.
    (r"If $x^2 = x$, what is the value of $\frac{x^2}{x}$?", None),
])
def test_only_a_divisor_that_was_cancelled_has_to_be_proven(asked, said):
    assert _said(asked) == said


@pytest.mark.parametrize(("asked", "said"), [
    ("What is the least three-digit whole number that is both a perfect square and a perfect cube?", "729"),
    ("What is the greatest two-digit number that is both odd and a perfect square?", "81"),
    ("What is the least positive integer that is both a multiple of 9 and a multiple of 15?", "45"),
])
def test_both_of_two_things_can_be_said_of_a_number(asked, said):
    assert _said(asked) == said


@pytest.mark.parametrize(("asked", "said"), [
    ("How many integer values of $k$ satisfy $-30 < k^3 < 30$?", "7"),
    ("How many values of $k$ satisfy $k^2 = 11$?", "2"),
    ("Find all possible values of $k - 5$ if $k^2 = 9$.", "-8, -2"),
    ("Find the sum of all possible values of $k^3$ if $k^2 - 3k + 2 = 0$.", "9"),
    ("Let $p$ and $q$ be real numbers such that $p - q = 4$. Find the sum of all possible values of $3p - 3q$.", "12"),
    ("Find all values of $k$ such that $k^2 - 9k + 20 = 0$. Enter all the solutions, separated by commas.", "4, 5"),
])
def test_the_values_of_a_letter_or_of_what_is_written_with_it(asked, said):
    assert _said(asked) == said


def test_the_two_spoken_of_are_the_two_spoken_of():
    assert _said("The sum of the squares of two positive integers is 53. The product of the two integers is 14. What is the sum of the two integers?") == "9"


def test_letters_left_open_can_still_settle_what_is_asked():
    assert _said(r"Let $p,$ $q,$ $r,$ $s$ be real numbers such that \[\frac{(p - q)(r - s)}{(q - r)(s - p)} = \frac{1}{3}.\]Find the sum of all possible values of "
                 r"\[\frac{(p - r)(q - s)}{(p - q)(r - s)}.\]") == "-2"


def test_numbers_that_cannot_be_settle_nothing():
    assert _said("The product of two positive integers is 7. The sum of the two integers is 3. What is the sum of the squares of the two integers?") is None
