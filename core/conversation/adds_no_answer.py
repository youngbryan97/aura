"""Whether a reply made of the question's own words fails to answer it.

``closed_answer`` counts the words that are new. "Vienna" to "Was it signed in Paris or Vienna?" has none and is the answer, so where nothing is
new the request is read for what it offers.
"""
from __future__ import annotations

from typing import Any

from core.conversation.closed_answer import adds_nothing_to_the_question
from core.language.picks_an_answer import picks_an_answer

__all__ = ["gives_no_answer_of_its_own"]


def gives_no_answer_of_its_own(user_message: Any, reply_text: Any) -> bool:
    """Whether every word of the reply was in the question, and none of them is an answer the question offers."""
    return adds_nothing_to_the_question(user_message, reply_text) and not picks_an_answer(str(user_message or ""), str(reply_text or ""))
