"""Renaming a free coordinate preserves the interpretation of the clause."""
import string

import pytest

from core.cognition.mathematics_asked import binds_to_its_words, read_mathematics, work_out_mathematics
from core.cognition.words_of_numbers import _tex_spans
from core.reasoning.mathematics_in_tex import read_tex

pytestmark = pytest.mark.usefixtures("grammars_loaded")


def answer(text):
    packet = read_mathematics(text)
    if not packet:
        return None
    assert packet["text"] == text and binds_to_its_words(packet)
    try:
        return work_out_mathematics(packet)[1]
    except ValueError:
        return None


def test_all_free_letter_names_can_travel_between_an_utterance_and_a_formula():
    for name in string.ascii_letters:
        term, = read_tex(name).statements
        if not term.is_Symbol:
            # The notation grammar reserves constants, even if used as names.
            assert answer(f"Let {name} be 5. What is {name} cubed?") is None
            continue
        assert answer(f"Let {name} be 5. What is {name} cubed?") == "125", name
        assert answer(f"Given ${name}=4$, what is {name} squared?") == "16", name


@pytest.mark.parametrize("source,wanted", [
    ("If a is 4 and b is 3, what is the sum of a and b?", "7"),
    ("What is the sum of M and N if M is 2 and N is 5?", "7"),
    ("If the sum of u and v is 15 and their difference is 3, what is u?", "9"),
    ("If $x=3$ and r is 4, what is the product of x and r?", "12"),
    ("If P:Q:R = 3:2:5 and R=20, what is Q?", "8"),
    ("Given $a=7$, what is the sum of a and a?", "14"),
    ("If x is 4 and X is 5, what is the product of x and X?", "20"),
    ("Let w be a positive integer. Given $w^2=36$, find w.", "6"),
    ("If P is 3 and P is 4, what is P?", None),
    ("If z is 2, what is Z?", None),
    ("Given $a=3$, what is a squared and open my calendar?", None),
    ("Given $a=3$, what is a number?", None),
    ("What is the sum of J and Q?", None),
    ("Given $a=4$, what is a!?", None),
    ("Given $v=3$, what is v!?", None),
])
def test_each_mention_needs_a_licensed_role_in_a_complete_reading(source, wanted):
    assert answer(source) == wanted


def test_spaced_units_do_not_establish_coordinates():
    assert not list(_tex_spans("What is 3 m plus 40 cm times 2 in m?"))
    assert [tex for _, _, tex in _tex_spans("Given $T=10$ s, what is T in s?")] == ["T=10", "T"]


def test_one_edited_name_breaks_the_frame():
    record = read_mathematics("If $A=3$, what is A?")
    assert record
    assert not binds_to_its_words({**record, "text": "If $A=3$, what is a?"})
    record = read_mathematics("Given $a=2$,   what is a squared?")
    assert record
    word, = [w for row in record["sentences"] for w in row if w["can_name"]]
    word["can_name"] = False
    assert not binds_to_its_words(record)
