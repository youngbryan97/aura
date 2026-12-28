"""A speed is not answered with a time, nor a pyramid's face with a rectangle's formula. The questions are made up here."""
import pytest

from core.cognition.what_a_phrase_comes_to import asked_in_numbers, come_to, words_of
from core.cognition.worked_out_in_time import answer_in_time
from core.reasoning.worked_by_a_formula import (
    _is_of_such,
    reviewed_relations,
    worked_by_a_formula,
)

pytestmark = pytest.mark.usefixtures("grammars_loaded")


def _said(text: str) -> str | None:
    read = asked_in_numbers(words_of(text), text)
    came = come_to(read) if read is not None else None
    return came[0] if came else None


@pytest.mark.parametrize(("asked", "said"), [
    ("Mia walked at an average speed of 4 miles per hour for two and a half hours. At what average speed would Jo have to walk for 2 hours to go as far?", None),
    ("A bus goes 30 kph for 20 minutes and 50 kph for 40 minutes. What is the average speed of the bus, in kph?", None),
    ("Three painters need 2 hours for 1 wall. How long do they need for 4 walls?", None),
    ("It takes 20 minutes to print 5 posters. How long does it take to print 15 posters?", "1, 0, 0"),
])
def test_a_time_is_given_only_where_a_time_is_asked_for(asked, said):
    assert answer_in_time(asked) == said


@pytest.mark.parametrize(("figures", "holds"), [(set(), True), ({"rectangle"}, True), ({"square"}, True), ({"pyramid"}, False), ({"triangle"}, False)])
def test_a_formula_for_one_figure_is_not_put_to_another(figures, holds):
    area = next(one for one in reviewed_relations() if one.supposes == ("planar rectangle",))
    assert _is_of_such(figures, area) is holds


@pytest.mark.parametrize(("asked", "said"), [
    (r"Find the value of $\cot(\cot^{-1} 5)$.", "5"),
    (r"Find the value of $\cot(\cot^{-1} 2 + \cot^{-1} 3)$.", "1"),
    (r"Given that $\sin A + \sin B = 1$ and $\cos A + \cos B = 1$, what is the value of $\cos(A-B)$?", "0"),
])
def test_an_inverse_function_is_the_inverse(asked, said):
    assert _said(asked) == said


@pytest.mark.parametrize(("asked", "said"), [
    ("One face of a pyramid has an area of 40 square meters. If its slant height is 20 meters, what is the length of its base?", None),
    ("A rug has an area of 40 square meters and a height of 20 meters. What is the width of the rug?", 2.0),
    ("Ann drove at 12 meters per second for two and a half hours. Bo drives for 3 hours. At what speed does Bo drive?", None),
    ("Ann drove at 12 meters per second for 30 seconds. What speed is that?", None),
])
def test_a_formula_takes_in_every_quantity_and_gives_the_one_named(asked, said):
    came = worked_by_a_formula(asked, lambda _asked, statements: [0.99] * len(statements))
    assert (came and came.value) == said
