"""One typed declaration is enough to bind later references to the same figure."""
from random import Random

import pytest

from core.cognition.mathematics_asked import binds_to_its_words, read_mathematics, work_out_mathematics
from core.cognition.what_a_phrase_comes_to import asked_in_numbers, come_to, words_of

pytestmark = pytest.mark.usefixtures("grammars_loaded")


@pytest.mark.parametrize("question,expected", [
    ("Let $ABC$ be a triangle with sides of length 3, 4 and 5. What is the perimeter of $BCA$?", "12"),
    ("Let $PQRS$ be a rectangle with length 5 and width 3. Find the area of $PQRS$.", "15"),
    ("Let $Q$ be a circle with radius 5. Find the diameter of $Q$.", "10"),
    ("Let $PQR$ be a triangle with $PQ=3$, $QR=4$ and $PR=5$. What is the perimeter of $RQP$?", "12"),
    ("Let $MNO$ be a triangle with sides 7, 8 and 9, find its perimeter.", "24"),
    ("Let $X$ be a square with side 4. Let $Y$ be a square with side 8. What is the perimeter of $X$?", "16"),
    ("Let $N$ be a circle with radius 3. Let $M$ be a circle with radius 8. What is the diameter of $N$?", "6"),
    ("Let $q$ be a real number. Let $q=5$. What is its square?", "25"),
])
def test_canonical_figure_identity_is_replayed(question, expected):
    packet = read_mathematics(question)
    assert packet and binds_to_its_words(packet)
    assert work_out_mathematics(packet)[1] == expected


def test_rotating_names_keeps_distinct_shapes_separate():
    rng = Random(5337)
    for _ in range(8):
        a, b, c, d, e, f = rng.sample("ABCDEFGHIJKLMNOPQRSTUV", 6)
        first, second = rng.sample(range(1, 15), 2)
        question = (f"Let ${a}{b}{c}$ be an equilateral triangle with side {first}. "
                    f"Let ${d}{e}{f}$ be an equilateral triangle with side {second}. "
                    f"Find the perimeter of ${c}{a}{b}$.")
        reading = asked_in_numbers(words_of(question), question)
        assert reading and come_to(reading)[0] == str(3*first)


@pytest.mark.parametrize("question", [
    "Let $O$ be a circle with radius 3. What is the diameter of $P$?",
    "Let $ABC$ be a triangle DEF with sides 3, 4 and 5. What is the perimeter of $ABC$?",
    "Let $PQRS$ be a rectangle with length 5 and width 3. Find the area of $PRQS$.",
    "Let $ABC$ be a triangle with sides 1, 2 and 8. What is its perimeter?",
    "Let $Q$ be a circle with radius 5. Let $Q$ be a square with side 2. What is the area of $Q$?",
    "Let $AB$ be a rectangle with length 5 and width 3. Find the area of $AB$.",
    "Let $T$ be a circle with radius 4. Find the diameter of $T$ and send it.",
])
def test_invalid_shape_or_binding_cannot_supply_measurements(question):
    reading = asked_in_numbers(words_of(question), question)
    assert not reading or not come_to(reading)
