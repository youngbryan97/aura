"""A question inside a passage somebody quotes is part of the passage. Only what stands outside it is asked of her."""
from __future__ import annotations

import pytest

from core.conversation.request_coverage import unanswered_question_parts
from core.runtime.structured_input import _without_quoted_passages, analyze_prompt_shape

ARGUMENT = ('"Is Ines the aunt of Omar? Family ties are hard to follow. First: every aunt of Omar is a cousin of Lena. Second: Ines is no '
            'cousin of Lena. It follows that Ines is not the aunt of Omar."\nIs the argument deductively valid or invalid?')


@pytest.mark.parametrize(("said", "asks"), [
    (ARGUMENT, 1),
    ('He wrote: "I am tired. Will you come? Bring milk." What does he want?', 1),
    ('"Can you help me? My car broke."', 1),
    ("What is the capital of Peru? Who wrote Emma?", 2),
])
def test_what_is_asked_stands_outside_the_passage(said, asks) -> None:
    assert len(analyze_prompt_shape(said).question_segments) == asks


def test_a_verdict_on_the_argument_leaves_nothing_out() -> None:
    reply = "By the first premise an aunt of Omar would be a cousin of Lena, and the second rules that out. The argument is valid."
    assert unanswered_question_parts(reply, analyze_prompt_shape(ARGUMENT)) == []


def test_questions_quoted_by_themselves_are_no_passage() -> None:
    said = 'Answer both of these: "What is the capital of Peru? Who wrote Emma?"'
    assert _without_quoted_passages(said) == said
