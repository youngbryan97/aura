"""A map that is walked, a collection that changes, shapes in a drawing and statements to be weighed. The questions are made up here."""
from __future__ import annotations

import pytest

from core.cognition.what_became_of_a_collection import what_became_of_them
from core.cognition.what_was_met_there import asked_what_is_there
from core.cognition.which_one_is_true import asked_which_is_true, truth_of
from core.cognition.which_shapes_are_there import asked_which_shapes

FOUR = "I had a collection. I had a small red vase, a large blue lamp, a small blue drum, and a large red cup. "


@pytest.mark.parametrize(("then", "said"), [
    ("Then I lost one of the small items in my collection. How many large items do I have in my collection?", "2"),
    ('Then I sold any item whose name ended in "p". How many items are in my collection?', "2"),
    ("Then for any item of size large in my collection, my aunt gave me another one of the same item, but with a green color. How many green items are in my collection?", "2"),
])
def test_a_collection_is_followed_through_what_happens_to_it(then, said):
    assert what_became_of_them(FOUR + then).answers[0][1] == said


def test_what_a_loss_leaves_open_stays_open():
    # Either small thing may be the one that was lost, and only one of them is red.
    assert what_became_of_them(FOUR + "Then I lost one of the small items in my collection. How many red items do I have in my collection?") is None


GRID = "Imagine a square 3 by 3 grid. You begin at a corner, where you find a lamp. You go right and find a drum. You go right again and find a kite. You go down and find a boot. You go left{} What do you find?"


def test_a_place_that_was_met_before_is_known_again():
    assert "drum" in asked_what_is_there(GRID.format(". You go up.")).answers[0][1]


def test_a_place_nobody_told_of_is_not_made_up():
    assert asked_what_is_there(GRID.format(".")) is None


@pytest.mark.parametrize(("said", "true"), [
    ("7 * 6 is greater than 40", True), ("not not (2 > 5)", False), ("The capital of France is Paris", True), ("The capital of France is Lyon", False),
    ("The capital of Norway is Oslo or 2 > 3", True), ("The capital of Spain is Madrid and 2 > 3", False),
])
def test_a_statement_is_true_false_or_not_known(said, true):
    assert truth_of(said) is true


def test_a_statement_nothing_here_can_weigh_leaves_the_question_alone():
    assert asked_which_is_true("Which of these is true?\n(A) 5 - 9 is greater than 0\n(B) The soup is nicer than the bread") is None


def test_the_true_one_is_picked():
    asked = "Which of these is true?\n(A) not (3 * 4 > 10) and 2 + 2 is equal to 4\n(B) The capital of France is Paris or 7 < 3\n(C) 5 - 9 is greater than 0"
    assert asked_which_is_true(asked).answers[0][1] == "(B)"
    assert asked_which_is_true(asked.replace("7 < 3", "7 < 9").replace("5 - 9", "9 - 5")) is None  # two are true


SQUARE_AND_TRIANGLE = "M 0 0 L 4 0 L 4 4 L 0 4 L 0 0 M 4 4 L 7 4 L 4 9 L 4 4"


def test_the_shapes_in_a_drawing_are_found_by_their_corners():
    asked = f"Here is a path: {SQUARE_AND_TRIANGLE}\nIt can hold these shapes:\n1. right triangle\n2. square\n3. regular hexagon\n4. pentagon that is not convex\nWhich of them can you see in it?"
    said = asked_which_shapes(asked).answers[0][1]
    assert "1" in said and "2" in said and "3" not in said and "4" not in said


def test_a_shape_nobody_can_name_leaves_the_drawing_alone():
    assert asked_which_shapes(f"Here is a path: {SQUARE_AND_TRIANGLE}\nIt can hold these shapes:\n1. happy triangle\n2. frobbish\nWhich of them can you see in it?") is None


def test_a_map_of_three_sided_tiles_is_walked_corner_by_corner():
    told = ("You have a tile map in the shape of an equilateral triangle made of rows of triangle-shaped tiles. You move along the edges of the tiles and see an "
            "object at each place where corners meet. You start at the top corner, where you see a lamp. You move down-left for one step and see a kettle. You move right for one step and "
            "see a drum. You move up-left for one step. What do you find?")
    found = asked_what_is_there(told)
    assert found is not None and "lamp" in found.answers[0][1]
