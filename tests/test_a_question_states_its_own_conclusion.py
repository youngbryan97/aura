"""A question may say itself what is to follow from what was told, and what stands behind another in a row is no argument."""
from __future__ import annotations

import pytest

from core.cognition.what_plain_statements_come_to import what_is_put, worked_out


def _came_to(text):
    said = what_is_put(text)
    return None if said is None or not said.asked else worked_out(said.problem(text))


@pytest.mark.parametrize(("text", "came_to"), [
    ("All cats are animals. Tom is a cat. Does it follow that Tom is an animal?", ["yes"]),
    ("All cats are animals. Tom is an animal. Does it follow that Tom is a cat?", ["no"]),
    ("If Tom is a cat, then Tom is an animal. Tom is a cat. Does it follow that Tom is an animal?", ["yes"]),
    ("All robins are birds. Pip is a robin. Can we conclude that Pip is a bird?", ["yes"]),
    ("All robins are birds. Pip is a robin. Does that mean Pip is a bird?", ["yes"]),
    ("No fish are mammals. Bo is a fish. Can it be concluded that Bo is a mammal?", ["no"]),
    ("Some birds sing. Pip is a bird. Does it follow that Pip sings?", ["no"]),
])
def test_what_the_question_says_is_what_has_to_follow(text, came_to):
    assert _came_to(text) == came_to


@pytest.mark.parametrize("asked", ["Does that follow?", "Does it follow from the statements?", "Does it follow logically?"])
@pytest.mark.parametrize("told_to", ["", " Please think it through first, and end with your answer."])
def test_a_question_that_says_none_asks_about_the_last_statement(asked, told_to):
    assert _came_to(f"All robins are birds. Pip is a robin. So Pip is a bird. {asked}{told_to}") == ["yes"]
    assert _came_to(f"All robins are birds. Pip is a bird. So Pip is a robin. {asked}{told_to}") == ["no"]


def test_why_it_follows_is_not_whether_it_does():
    assert _came_to("All robins are birds. Pip is a robin. Why does it follow that Pip is a bird?") is None


def test_a_row_where_one_thing_follows_another_is_no_argument():
    row = ("A total of 90 flags (red, blue, and green) are set in a row. The first two are red, followed by three blue, followed by one green, "
           "followed by two red, followed by three blue, followed by one green,.... If this pattern goes on, what is the color of the 47th flag "
           "in this row?\n\nPlease think step by step, and write your final answer in a box.")
    assert _came_to(row) is None
