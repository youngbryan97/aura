"""A question that counts something is about files only where it says so.

26 December 2026. Every step that may put a record in place of a finished reply was tried on 5,700 practice questions. One question
about a stack of logs was answered with the number of files in her log directory. "How many characters are in the word banana?" was
answered "There is no directory at .../word". In both, her finished answer was gone.
"""
from __future__ import annotations

import pytest

from core.conversation.filesystem_check import (
    contradicted_filesystem_claims,
    requested_filesystem_counts,
)
from interface.routes.chat import _serve_measured_filesystem_count

FINISHED = "I went through it twice.\n\nThe answer is: 7"


@pytest.mark.parametrize("question", [
    "How many characters are in the word banana?", "How many lines in the poem rhyme?", "Count the lines in the triangle.",
    "How many tests are in the box?", "How many docs are left on the desk?", "How many tools does a carpenter need?",
    "How many tests do you need to run to be 95% sure, if each one fails with chance 0.2?",
    "You have 12 tests and lose 5. How many tests do you have left?", "You have 12 tests and lose 5. How many tests do you have?",
    "A school orders 4 tests a week. How many tests are there?", "A course has 3 modules in year one. How many modules are in year two?",
    "A disk holds 40 files in folders. How many files are in each folder?", "Which file in the cabinet is the largest?",
    "The docs has 54 files. How long does it take to read them at 2 minutes each?",
])
def test_a_problem_that_counts_things_keeps_its_answer(question: str) -> None:
    assert requested_filesystem_counts(question) == []
    assert contradicted_filesystem_claims(question) == []
    assert _serve_measured_filesystem_count(question, FINISHED) == FINISHED


@pytest.mark.parametrize("question", [
    "How many tests do you have?", "How many tests have you got now?", "How many tests are there?", "Count the test files",
    "I keep losing track. How many tests do you have?", "How many python files are in tests?", "How many files are in the tests folder?",
    "How many tests do you have, and how many docs? I only want the numbers.", "How many files are in core/agency?", "I looked at it today. How many python files are in your tests directory?",
])
def test_her_own_files_are_still_counted(question: str) -> None:
    counted = requested_filesystem_counts(question)
    assert counted and counted[0].exists and counted[0].count > 0


def test_both_halves_of_one_question_are_counted() -> None:
    both = requested_filesystem_counts("How many tests do you have, and how many docs? I only want the numbers.")
    assert [one.path.rsplit("/", 1)[-1] for one in both] == ["tests", "docs"]


def test_a_path_that_is_not_there_is_said_to_be_missing() -> None:
    assert [one.exists for one in requested_filesystem_counts("How many files are in core/not_here_at_all?")] == [False]
