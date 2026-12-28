"""Check physically admissible measurements across shared figure rules."""
from itertools import permutations

import pytest
import sympy as sp

from core.cognition.mathematics_asked import binds_to_its_words, read_mathematics, work_out_mathematics
from core.cognition.what_a_phrase_comes_to import asked_in_numbers, come_to, words_of
from core.reasoning.figures_measured import figure_of, worked_through
from core.reasoning.numbers_that_fit import NoOneValueError


def test_every_side_must_fit_closed_polygon_in_any_order():
    for kind, lengths in (("triangle", (3, 4, 5)), ("quadrilateral", (2, 3, 4, 6)),
                          ("pentagon", (4, 4, 5, 6, 7))):
        figure = figure_of(kind, "shape")
        perimeter, = figure.named("perimeter")
        candidates = (lengths, (*lengths[:-1], sum(lengths[:-1])), (*lengths[:-1], sum(lengths[:-1])+1))
        for measurements in candidates:
            for ordered in set(permutations(measurements)):
                observations = tuple(sp.Eq(side, length, evaluate=False)
                                     for side, length in zip(figure.named("side"), ordered, strict=True))
                if 2 * max(ordered) < sum(ordered):
                    assert worked_through((*figure.relations, *observations), perimeter) == sum(ordered)
                else:
                    with pytest.raises(NoOneValueError):
                        worked_through((*figure.relations, *observations), perimeter)


@pytest.mark.usefixtures("grammars_loaded")
@pytest.mark.parametrize("text, expected", [
    ("A pentagon has sides of length 4, 4, 5, 6 and 7. What is its perimeter?", "26"),
    ("A quadrilateral has sides of length 2, 3, 4 and 6. What is its perimeter?", "15"),
    ("What is the perimeter of a pentagon with sides of length 4, 4, 5, 6 and 7?", "26"),
    ("A regular triangle has side length 6. What is its perimeter?", "18"),
])
def test_geometry_reaches_the_normal_reader(text, expected):
    packet = read_mathematics(text)
    assert packet and binds_to_its_words(packet)
    assert work_out_mathematics(packet)[1] == expected


@pytest.mark.usefixtures("grammars_loaded")
@pytest.mark.parametrize("text", [
    "A triangle has sides of length 1, 2 and 9. What is its perimeter?",
    "A pentagon has sides of length 1, 1, 1, 1 and 4. What is its perimeter?",
    "A square has a side of 4 and a perimeter of 20. What is its area?",
    "A right triangle has legs 3 and 4 and a hypotenuse of 9. What is its area?",
])
def test_inconsistent_descriptions_have_no_geometric_answer(text):
    reading = asked_in_numbers(words_of(text), text)
    assert not reading or come_to(reading) is None
