"""A question that speaks of a letter or a sign told of before is not worked out by itself. The questions are made up here."""
from __future__ import annotations

import pytest

from core.language.what_a_question_rests_on import speaks_of_what_is_told
from interface.routes.chat_supporting_evidence import _named_specialist_inputs, _written_subproblems


@pytest.mark.parametrize(("told", "question"), [
    ("Let $p$ and $P$ be the least and the greatest value of $t^2 - 4t$ on that stretch.", "Find the product $pP$."),
    ("In triangle $QRS$, the angle at $R$ is a right angle.", r"What is $\tan S$?"),
    ("The sign $[x]$ stands for the greatest whole number that is not above $x$.", "Calculate $[-2.7]$."),
    ("Suppose y is negative.", "Solve y^2 = 9."),
])
def test_a_letter_or_sign_told_of_ties_a_question_to_the_telling(told: str, question: str) -> None:
    assert speaks_of_what_is_told(question, [told])
    written = _written_subproblems(f"{told} {question}", ())
    assert not _named_specialist_inputs(f"{told} {question}")
    assert not written.arithmetic and not any("told" in one.source or one.source in question for one in written.formal)


@pytest.mark.parametrize(("told", "question"), [
    ("Thanks for the help yesterday.", "Solve y^2 = 9."),
    ("I have a test on Friday.", "What is 12 + 5?"),
    ("Let $n$ be the number of players.", "What is $12 + 5$?"),
])
def test_a_question_nothing_is_told_of_stands_by_itself(told: str, question: str) -> None:
    assert not speaks_of_what_is_told(question, [told])
    written = _written_subproblems(f"{told} {question}", ())
    assert written.arithmetic or written.formal


@pytest.mark.parametrize(("asked", "says"), [
    ("A pump fills one tank in 40 minutes. How many minutes does it need for 3 tanks?", True),
    ("A 2-mile long convoy goes by in 5 minutes. How many miles long is the bridge?", False),
    ("One lap takes 5 minutes. How fast is the runner on lap 3?", False),
])
def test_a_time_is_no_answer_to_how_far_or_how_fast(asked: str, says: bool) -> None:
    from core.cognition.worked_out_in_time import answer_in_time

    assert (answer_in_time(asked) is not None) is says
