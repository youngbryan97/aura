"""Every word of a question about a table is held against its rows and columns, or the question is left alone. The tables are made up here."""
from __future__ import annotations

import pytest

from core.cognition.what_a_table_says import asked_of_a_table

SHOPS = "| Shop | Rent ($) | Staff | Opened |\n| North | 1200 | 4 | 2011 |\n| South | 900 | 7 | 2015 |\n| East | 1500 | 5 | 2009 |\n\n"
ANIMALS = "Animal, Weight (kg), Lifespan, Speed\nFox, 6, 4, 50\nBear, 300, 25, 56\nHare, 4, 9, 80\nTortoise, 150, 120, 1\n\n"
PEOPLE = "| Employee | Department | Salary | Years |\n| Uma | Sales | 48000 | 3 |\n| Vic | Legal | 72000 | 8 |\n| Wyn | Sales | 51000 | 5 |\n| Xia | Design | 60000 | 2 |\n\n"

ASKED = [
    (SHOPS, "Which shop pays the most rent?", "East"),
    (SHOPS, "How many staff work at South?", "7"),
    (SHOPS, "What is the total rent of all the shops?", "3600"),
    (SHOPS, "How much more rent does East pay than North?", "300"),
    (SHOPS, "Which shop with more than 4 staff pays the least rent?", "South"),
    (SHOPS, "How many shops have more than 4 staff?", "2"),
    (SHOPS, "Which shops do not have 7 staff?", "North and East"),
    (ANIMALS, "Which animal is the heaviest?", "Bear"),
    (ANIMALS, "How much heavier is the bear than the tortoise?", "150"),
    (ANIMALS, "Which is faster, the fox or the bear?", "Bear"),
    (ANIMALS, "What is the lifespan of the slowest animal?", "120"),
    (PEOPLE, "Who earns the most?", "Vic"),
    (PEOPLE, "What is the average salary in Sales?", "49500"),
    (PEOPLE, "How many people work in Sales?", "2"),
    (PEOPLE, "Who in Sales has the higher salary?", "Wyn"),
    (PEOPLE, "How much do Uma and Xia earn together?", "108000"),
]
NOT_IN_IT = [
    (SHOPS, "How many customers does East have?"),
    (ANIMALS, "Which animal eats the most?"),
    (PEOPLE, "Who is the friendliest?"),
]


@pytest.mark.parametrize(("table", "question", "says"), ASKED)
def test_a_question_is_answered_from_the_cells(table: str, question: str, says: str) -> None:
    found = asked_of_a_table(table + question)
    assert found is not None
    assert says in found.answers[0][1].replace(",", "")


@pytest.mark.parametrize(("table", "question"), NOT_IN_IT)
def test_a_word_nothing_in_the_table_is_leaves_the_question_open(table: str, question: str) -> None:
    assert asked_of_a_table(table + question) is None


def test_the_answer_follows_the_cells() -> None:
    changed = SHOPS.replace("1500", "150")
    assert "North" in asked_of_a_table(changed + "Which shop pays the most rent?").answers[0][1]
