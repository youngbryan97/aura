"""One reader for every order: tall and short, left and right, first and last (core/cognition/in_a_line.py), and questions about a whole kind."""
from __future__ import annotations

import pytest

from core.cognition.in_a_line import asked_of_a_line
from core.cognition.what_plain_statements_come_to import what_is_put, worked_out


@pytest.mark.parametrize(("told", "answer"), [
    ("Olga is taller than Pia. Rui is shorter than Pia. Who is the tallest?", "Olga."),
    ("Olga is taller than Pia, who is taller than Rui. Who is in the middle?", "Pia."),
    ("Olga is not as old as Pia. Rui is not as old as Olga. Who is the oldest?", "Pia."),
    ("Four mugs stand in a row. The red mug is to the left of the blue mug. The green mug is to the right of the blue mug. The white mug is between "
     "the blue mug and the green mug. Which mug is second from the right?", "The white mug."),
    ("In a race, Olga finished ahead of Pia. Pia finished ahead of Rui. Who came second?", "Pia."),
    ("Pia finished right after Olga. Rui finished third. Who came last?", "Rui."),
    ("Olga, Pia and Rui ran a race. Olga came second and Rui came last. Who came first?", "Pia."),
    ("The lamp costs more than the vase. The bowl costs less than the vase. Which item is the cheapest?", "The bowl."),
    ("The calf weighs more than the goat but less than the ox. Which animal is the lightest?", "The goat."),
    ("Rui sits behind Olga and in front of Pia. What is the order from back to front?", "Pia, Rui and Olga."),
    ("Olga is older than Pia. Rui is younger than Pia. List them in order from oldest to youngest.", "Olga, Pia and Rui."),
    ("If Olga is older than Pia and Pia is older than Rui, is Rui older than Olga?", "No."),
    ("Olga is taller than Pia. Pia is taller than Rui. How many people are taller than Rui?", "2."),
    ("Olga is older than Pia. Pia is older than Rui. Who is older, Rui or Olga?", "Olga."),
])
def test_one_who_stands_there_in_every_order_that_fits(told, answer):
    assert asked_of_a_line(told).answers[0][1] == answer


@pytest.mark.parametrize("told", [
    "Olga is taller than Pia. Olga is taller than Rui. Who is the shortest?",
    # Two are not heard of again, and either may stand there.
    "Five people stand in line. Olga is first. Pia is right behind Olga. Rui is last. Who is in the middle?",
    "Olga is taller than Pia. Pia is older than Rui. Who is the oldest?",
    # Whoever is not taller may be as tall.
    "Olga is taller than Pia. Rui is not taller than Pia. Who is the shortest?",
    "Olga might be taller than Pia. Pia is taller than Rui. Who is the tallest?",
    "Olga is taller than Pia. Rui scored more points than Olga. Who is the tallest?",
    # Rui ran too, and nobody says where he came in.
    "Olga, Pia and Rui ran a race. Olga came second. Who came first?",
    "Olga, Pia and their cousin ran a race. Olga came second. Who came first?",
])
def test_what_is_left_open_stays_open(told):
    assert asked_of_a_line(told) is None


@pytest.mark.parametrize(("told", "answer"), [
    ("All wugs are daxes. All daxes are feps. Are all wugs feps?", "yes"),
    ("All tulips are plants. All plants need light. Do tulips need light?", "yes"),
    ("No fish have feathers. Trout are fish. Do trout have feathers?", None),
    ("No reptiles have feathers. Lizards are reptiles. Do lizards have feathers?", "no"),
    ("All tulips are flowers. Some flowers wilt quickly. Do all tulips wilt quickly?", "open"),
    ("If all wugs are daxes and all daxes are feps, are all wugs feps?", "yes"),
    ("Pia always tells the truth. Rui says Pia lies. Olga says Rui lies. Does Olga tell the truth?", "yes"),
])
def test_a_question_about_a_whole_kind(told, answer):
    put = what_is_put(told)
    assert (None if put is None else worked_out(put.problem(told))[0]) == answer
