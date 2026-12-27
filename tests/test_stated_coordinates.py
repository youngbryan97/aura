"""Exercise the same point constraints across layouts, ranging and constructions."""
from fractions import Fraction
from itertools import permutations
from random import Random

import pytest

from core.cognition.stated_coordinates import asked_about_coordinates


@pytest.mark.parametrize(("words", "wanted"), [
    ("What is the distance between (1,2) and (4,6)?", "5"),
    ("What is the distance between (-3, 2) and (-2, 1)?", "√(2)"),
    ("What is the distance between (0,0) and (0,0)?", "0"),
    ("What is the midpoint of (2,3) and (5,6)?", "(7/2, 9/2)"),
    ("Find the area of a triangle with vertices (1, 2), (3, 2), and (3, 9).", "7"),
    (r"Given $A(0,0), B(2,0)$ and $C(0,5)$, find the area of triangle $ABC$.", "5"),
    ("If A = (1,2), B = (4,6), what is the length of AB?", "5"),
    ("A=(2,6). M=(4,5). M is the midpoint of AB. Find the coordinates of B.", "(6, 4)"),
    ("R is equidistant from (0,0) and (6,0). What is the x-coordinate of R?", "3"),
    ("R is the reflection of (5,1) across the line through (0,0) and (1,1). What are the coordinates of R?", "(1, 5)"),
    ("R is the projection of (5,1) onto the line through (0,0) and (1,1). What are the coordinates of R?", "(3, 3)"),
    ("Anchor is at (2,5). Sensor is (7, -4) relative to Anchor. "
     "What is the squared distance between Sensor and Anchor?", "65"),
    ("P is equidistant from (0,0) and (6,0). P is equidistant from (0,0) and (0,4). Find the coordinates of P.", "(3, 2)"),
    ("A = (-1,1). B = (0,2). C = (4,6). G is the centroid of triangle ABC. Find the coordinates of G.", "(1, 3)"),
    ("The distance between A and B is 7. A=(1,2). What is the squared distance between A and B?", "49"),
    ("A=(2,1,3). B=(6,5,9). What is the midpoint of A and B?", "(4, 3, 6)"),
    ("Beacon=(3,6,2). Station=(8,9,-4) relative to Beacon. What is the z-coordinate of Station?", "-2"),
    ("A=(2,1,4). M=(4,5,3). M is the midpoint of AB. Find the coordinates of B.", "(6, 9, 2)"),
    ("Find the area of a triangle with vertices (0,0,0), (3,0,0), and (0,0,2).", "3"),
    ("Find the area of a triangle with vertices (0,0,0), (1,0,1), and (0,1,1).", "√(3/4)"),
    ("What is the squared distance between (0,0,0,0) and (1,2,3,4)?", "30"),
])
def test_equivalent_placements_are_enough_to_certify_the_requested_measure(words, wanted):
    reading = asked_about_coordinates(words)
    assert reading and reading.answers[0][1] == wanted
    span = reading.answers[0][0]
    assert words[slice(*span)].lower().startswith(("what ", "find "))
    assert all(words[slice(*row["source"])] for row in reading.certificate["premises"])
    for row in reading.certificate["proofs"]:
        assert row["point"]
        if wanted == "0":
            # Subtracting a point from itself is zero without using any premise.
            assert row["multiples"] == [] and row["value"] == "0"
        else:
            assert row["multiples"]


def test_witness_coordinates_follow_the_names_above_them():
    reading = asked_about_coordinates("A=(2,6). M=(4,5). M is the midpoint of AB. Find the coordinates of B.")
    assert reading.certificate["proofs"][0]["point"] == ["2", "6", "4", "5", "6", "4"]
    assert "A = (2, 6), M = (4, 5), B = (6, 4)" in reading.how


@pytest.mark.parametrize("words", [
    "Find the area of triangle ABC. A=(1,2). B=(2,4). C=(3,6).",
    "R is equidistant from (0,0) and (6,0). What are the coordinates of R?",
    "A=(1,2). A=(2,1). Find the coordinates of A.",
    "M is the midpoint of AB. M=(4,5). What are the coordinates of B?",
    "A=(1,2). What are the coordinates of a?",
    "A=(1,2). What are the coordinates of B?",
    "The distance between A and B is 7. A=(1,2). What is the x-coordinate of B?",
    "A=(1,2). Find the coordinates of A. And then save the file.",
    "Find the distance between (1,2) and (4,6)? What is the length of AB?",
    "R is the projection of (5,1) onto the line through (0,0) and (0,0). What are the coordinates of R?",
    "What is the distance between (3,-2) and (1/0,0)?",
    "A=(1,2) or (0,1). What is the x-coordinate of A?",
    "A=(1,2). B=(1,2,3). What is the distance between A and B?",
    "A=(1,2). What is the z-coordinate of A?",
    'Mira said "What is the midpoint of (2,3) and (5,6)?"',
])
def test_unbound_coordinates_inconsistent_observations_and_unsupported_clauses_are_not_assumptions(words):
    assert asked_about_coordinates(words) is None


def test_midpoint_can_be_observed_instead_of_an_endpoint_in_any_clause_order():
    rows = ("Dock is at (1/2, 4).", "Gate is the midpoint between Dock and Hut.", "Gate is at (2.5, 9).")
    for order in permutations(rows):
        words = " ".join(order) + " What is the position of Hut?"
        assert asked_about_coordinates(words).answers[0][1] == "(9/2, 14)"


def test_generated_reflections_and_projections_agree_with_independent_vector_formula():
    rng = Random(8141)
    for _ in range(18):
        x, y, a, b, c, d = rng.sample(range(-15, 19), 6)
        u, v = c - a, d - b
        t = Fraction((x - a)*u + (y - b)*v, u*u + v*v)
        f, g = a + t*u, b + t*v
        for relation, expected in [("projection of", (f, g)), ("reflection of", (2*f-x, 2*g-y))]:
            prep = "onto" if relation.startswith("projection") else "across"
            text = (f"Image is the {relation} ({x},{y}) {prep} the line through ({a},{b}) and ({c},{d}). "
                    "What is the position of Image?")
            proof = asked_about_coordinates(text)
            assert proof and proof.answers[0][1] == f"({expected[0]}, {expected[1]})"
            assert proof.certificate["line_checks"] and len(proof.certificate["proofs"]) == 3
