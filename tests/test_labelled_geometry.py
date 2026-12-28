"""Polygon boundary names identify the same segment through proof and ordinary language."""
import pytest

from core.cognition.figure_labels import boundary_key
from core.cognition.mathematics_asked import binds_to_its_words, read_mathematics, work_out_mathematics
from core.cognition.what_a_phrase_comes_to import asked_in_numbers, come_to, words_of

pytestmark = pytest.mark.usefixtures("grammars_loaded")


def test_cyclic_boundary_is_not_an_unordered_set():
    assert boundary_key("ABCDE") == boundary_key("CDEAB") == boundary_key("EDCBA")
    assert boundary_key("ABCDE") != boundary_key("ADBCE")


@pytest.mark.parametrize("text, expected", [
    ("In triangle $ABC$, $AB=3$, $BC=4$, and $CA=5$. What is the perimeter?", "12"),
    ("In triangle $ABC$, $AB=3$, $BC=4$, and $CA=5$. What is the area of triangle $CBA$?", "6"),
    ("Triangle $ABC$ has $AB=3$, $BC=4$, and $AC=5$. What is $BA$?", "3"),
    ("In triangle $ABC$, $AB=4$, $BC=3$, and $AC=5$. In triangle $BAD$, $BD=6$ and $AD=8$. "
     "What is the perimeter of triangle $BAD$?", "18"),
    ("In pentagon $ABCDE$, $AB=4$, $BC=4$, $CD=5$, $DE=6$, and $EA=7$. What is its perimeter?", "26"),
    ("Triangle $ABC$ has sides of length 3, 4 and 5. What is the perimeter of triangle $BAC$?", "12"),
    (r"In $\triangle ABC$, $AB=3$, $BC=4$, and $CA=5$. What is the area of $\triangle CBA$?", "6"),
    (r"$AB=3$, $BC=4$, and $AC=5$. What is the perimeter of $\triangle ABC$?", "12"),
    (r"What is the area of $\odot O$ with radius 5?", r"25 \pi"),
])
def test_boundary_values_through_normal_reader(text, expected):
    packet = read_mathematics(text)
    assert packet and binds_to_its_words(packet)
    assert work_out_mathematics(packet)[1] == expected


@pytest.mark.parametrize("text", [
    "Triangle $ABC$ has sides of length 3, 4 and 5. Find $AB$.",
    "Quadrilateral $ABCD$ has sides of length 2, 3, 4 and 6. Find $AC$.",
    "In triangle $ABC$, $AB=3$, $BC=4$, $CA=5$, and $BA=7$. What is the area?",
    "In triangle $ABC$, $AB=3$, $BC=4$, and $CA=9$. What is its perimeter?",
    r"What is the area of $\triangle AAA$ with sides of length 3, 4 and 5?",
])
def test_no_certified_answer_for_ambiguous_or_inconsistent_segments(text):
    reading = asked_in_numbers(words_of(text), text)
    assert not reading or come_to(reading) is None
