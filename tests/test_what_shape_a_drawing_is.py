"""The shape a drawing makes is worked out from its numbers, and a request for anything else about it is left open."""
from __future__ import annotations

import pytest

from core.cognition.what_shape_is_drawn import asked_what_shape
from core.language.drawings_in_text import drawing_in
from core.reasoning.plane_figures import figure_drawn

pytestmark = pytest.mark.usefixtures("grammars_loaded")


def _said(text: str) -> str | None:
    found = asked_what_shape(text)
    return None if found is None else found.answers[0][1]


@pytest.mark.parametrize(("text", "came"), [
    ("What shape is this? M 0 0 L 4 0 L 4 3 L 0 3 Z", "A rectangle."),
    ('What shape does <path d="M10,10 h20 v20 h-20 z"/> draw?', "A square."),
    ("What shape has corners at (0,0), (4,3), (4,0) and (0,3)?", "A rectangle."),
    ("What shape do the points (0,0), (2,1), (4,0) and (2,-1) make?", "A rhombus."),
    ('Name the shape: <svg viewBox="0 0 9 9"><circle cx="4" cy="4" r="3"/></svg>', "A circle."),
    ('What figure does <ellipse cx="4" cy="4" rx="3" ry="1"/> draw?', "An ellipse."),
    ("Which polygon is drawn by M 0 0 L 2 0 L 3 1 L 3 3 L 2 4 L 0 4 L -1 3 L -1 1 Z?", "An octagon."),
    ("Identify the shape drawn by this path: M 0,0 A 5,5 0 0 1 10,0 Z", "A semicircle."),
    ("What type of triangle has vertices (0,0), (3,0) and (0,4)?", "A right scalene triangle."),
    ("What is the name of the shape with corners A(0,0), B(5,0), C(6,2) and D(1,2)?", "A parallelogram."),
    ("M 0 0 L 4 0 L 4 3 L 0 3 Z draws a\nOptions:\n(A) circle\n(B) parallelogram\n(C) kite", "(B) parallelogram."),
    ('This SVG path element <path d="M 5.00,5.00 A 3.00,3.00 0.00 1,0 11.00,5.00 A 3.00,3.00 0.00 1,0 5.00,5.00"/> draws a\nOptions:\n(A) circle\n(B) ellipse\n(C) line', "(A) circle."),
])
def test_what_the_numbers_draw(text, came):
    assert _said(text) == came


@pytest.mark.parametrize("text", [
    "What is the perimeter of the triangle (0,0), (3,0), (0,4)?",
    "What is the area of the shape with corners at (0,0), (4,0), (4,3) and (0,3)?",
    "What shape do you get if you rotate (0,0), (4,0), (4,3), (0,3) by 45 degrees?",
    "What shape is this? M 0 0 L 4 0 L 4 3 L 0 3 Z And what is its area?",
    "What shape is this and why? M 0 0 L 4 0 L 4 3 Z",
    "What shape is not drawn by M 0 0 L 4 0 L 4 3 Z?",
    "How many sides does the shape M 0 0 L 4 0 L 4 3 Z have?",
    'What colour is <path d="M0,0 L4,0 L4,3 Z" fill="red"/>?',
    "Change M 0 0 L 4 0 L 4 3 Z so that it draws a square.",
    'What shape does <path d="M0,0 C1,1 2,2 3,0"/> draw?',
    "What shape is this? M 0 0 L 4 0 L 4 4 L 0 4 Z\nOptions:\n(A) rhombus\n(B) rectangle",
    "What shape is this? M 0 0 L 4 0 L 4 3 L 0 3 Z\nOptions:\n(A) blob\n(B) rectangle",
    "What letter does M 0 0 L 0 4 L 2 4 draw?",
    "What shape is the earth?",
])
def test_anything_else_is_left_open(text):
    assert asked_what_shape(text) is None


@pytest.mark.parametrize(("path", "nearest"), [
    ("M 0,0 L 4,0 M 4,0 L 4,3 M 0,0 L 0,3 L 4,3", "rectangle"),
    ("M 0,0 L 2,0 L 4,0 L 4,3 L 0,3 Z", "rectangle"),
    ("M 41.00,42.00 L 37.00,34.00 L 41.00,30.00 L 45.00,34.00 L 41.00,42.00", "kite"),
    ("M 0,0 L 6,0 L 5,2 L 1,2 Z", "trapezoid"),
    ("M 0,0 L 6,0 L 5,2 L 1,3 Z", "quadrilateral"),
    ("M 0,0 L 5,0 A 5,5 0 0 1 0,5 Z", "sector"),
    ("M 5,0 A 5,5 0 0 1 0,5 Z", "segment"),
    ("M 0,0 L 3,4", "line"),
])
def test_a_figure_has_the_name_that_says_most(path, nearest):
    assert figure_drawn(drawing_in(path)).nearest() == nearest


@pytest.mark.parametrize("path", [
    "M 0,0 L 4,0 L 4,3",
    "M 0,0 L 1,0 M 5,5 L 6,6",
    "M 0,0 L 4,0 L 4,3 Z M 4,0 L 9,9",
    "M 0,0 L 5,0 A 9,9 0 0 1 0,5 Z",
])
def test_what_is_no_one_figure_is_not_named(path):
    assert figure_drawn(drawing_in(path)) is None


def test_a_figure_too_small_for_its_rounding_gets_no_finer_name():
    figure = figure_drawn(drawing_in("M 0.0,0.0 L 0.2,0.0 L 0.2,0.1 L 0.0,0.1 Z"))
    assert figure.names == {"quadrilateral"}
