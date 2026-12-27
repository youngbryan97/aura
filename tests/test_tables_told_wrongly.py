"""A table that was written down wrongly is put right before anything is read from it. The tables are made up here."""
from __future__ import annotations

import pytest

from core.cognition.a_damaged_table import asked_of_a_damaged_table
from core.cognition.a_table_and_its_mistakes import asked_of_a_table_told_wrongly
from core.cognition.what_a_table_says import asked_of_a_table

PARCELS = "Here is my table of parcels:\n\nday,parcels,boxes\nMonday,4,20\nTuesday,6,30\nWednesday,8,43\nThursday,9,50\n\n"


@pytest.mark.parametrize(("told", "said"), [
    ("The values in the boxes column were moved down by one step. How many boxes does Monday have?", "30."),
    ("I swapped the parcels and boxes columns by mistake. What is the total of the parcels?", "143."),
    ("Every value in the parcels column is 2 too high. What is the average of the parcels?", "4.75."),
    ("Every value in the boxes column was doubled. What is the sum of the boxes?", "71.5."),
    ("The cells of the Tuesday row were moved left by 2 places. What is the total of the parcels?", "51."),
    ("Each number in the boxes column was 5 too low. How many boxes does Tuesday have?", "35."),
    ("Rows two and three were swapped by accident. How many parcels does Thursday have?", "9."),
])
def test_a_mistake_told_in_ordinary_words_is_undone(told, said):
    assert asked_of_a_table_told_wrongly(PARCELS + told).answers[0][1] == said


@pytest.mark.parametrize("told", [
    "The last two rows were swapped, and nobody knows why. What is the total of the boxes?",
    "My brother says every value is not too high. What is the sum of the boxes?",
    "Every value in the parcels column is a bit too high. What is the average of the parcels?",
    "What is the total of the boxes?",
])
def test_what_is_not_followed_or_not_a_mistake_is_left_to_others(told):
    assert asked_of_a_table_told_wrongly(PARCELS + told) is None


def test_a_cell_is_asked_for_by_the_name_of_its_row():
    assert asked_of_a_table(PARCELS + "How many boxes does Wednesday have?").answers[0][1] == "43."


def test_each_column_moved_by_its_own_number_is_moved_back():
    text = ("Here is a table with 4 rows (including the header) and 2 columns:\n| cups | plates |\n| 3 | 2 |\n| 1 | 9 |\n| 2 | 5 |\n"
            "However, the table is buggy: the values in the i-th column were moved down i times (except for the header). "
            "Compute the absolute difference between the maximum of cups and the minimum of plates.")
    assert asked_of_a_damaged_table(text).answers[0][1] == "1"
