"""A pair that a question only names is no request to compare its two sides."""
from __future__ import annotations

import pytest

from core.conversation.response_reliability import _compound_request_coverage_reasons
from core.language.relational_request import compared_subjects


@pytest.mark.parametrize(("asked", "answer"), [
    ('On which month and year did Ada Lund agree with the harbor plan based on "quiet versus trade"?', "March 1981"),
    ("On which month and year did Ada Lund agree with the harbor plan based on \u201cquiet versus trade\u201d?", "March 1981"),
    ("On which day was the Bergen vs. Oslo match played?", "3 March 1981"),
    ("Who refereed the Bergen vs. Oslo match?", "Per Berg"),
    ('Name the town whose motto was "work versus rest".', "Lillevik"),
])
def test_the_answer_need_not_name_either_side(asked, answer):
    assert compared_subjects(asked) is None
    assert _compound_request_coverage_reasons(asked, answer) == []


@pytest.mark.parametrize(("asked", "left", "right"), [
    ("Ferries versus bridges for a small harbor town.", "ferries", "bridges"),
    ('"Ferries versus bridges"', "ferries", "bridges"),
    ('What is the difference between "quiet" and "silent"?', "quiet", "silent"),
    ('Compare the motto "work versus rest" with the motto "trade first".', "work", "trade"),
])
def test_a_comparison_asked_for_still_needs_both_sides(asked, left, right):
    subjects = compared_subjects(asked)
    assert subjects is not None
    assert left in subjects[0]
    assert right in subjects[1]


def test_half_a_comparison_is_still_sent_back():
    asked = "What is the difference between a ferry and a bridge for a small harbor town?"
    assert _compound_request_coverage_reasons(asked, "A ferry is cheap to start.") == ["unanswered_question_part"]
    assert _compound_request_coverage_reasons(asked, "A ferry is cheap to start; a bridge is always open.") == []
