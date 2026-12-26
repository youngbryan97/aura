"""Whether a reply made of the question's own words fails to answer it.

``closed_answer`` counts the words that are new. "Vienna" to "Was it signed in Paris or Vienna?" has none and is the answer, so where nothing is
new the request is read for what it offers, and an answer she gave a second time is taken at her word.
"""
from __future__ import annotations

import contextvars
import re
from typing import Any

from core.conversation.closed_answer import adds_nothing_to_the_question
from core.conversation.how_a_reply_ended import her_model_ended_it
from core.language.picks_an_answer import is_the_copy_asked_for, names_a_part_of, picks_an_answer

__all__ = ["ends_where_it_was_told_to", "gives_no_answer_of_its_own", "stand_by"]

#: The request and the reply she gave to it a second time, in this turn.
_STOOD_BY: contextvars.ContextVar[tuple[tuple[str, ...], ...]] = contextvars.ContextVar("aura_answer_stood_by", default=())


def _words(text: Any) -> tuple[str, ...]:
    return tuple(word.lower() for word in re.findall(r"[A-Za-z0-9]+(?:['’][A-Za-z]+)?", str(text or "")))


def stand_by(user_message: Any, refused: Any, again: Any) -> None:
    """Hold that she gave the same answer again after it was refused as adding nothing to the question.

    The check doubts that a reply in the request's own words answers it. Asked again and told so, she named the same part of
    it, and that settles the doubt. LIVE 23 December 2026, 22:03: the same six characters were refused twice, and a smaller
    model's words were sent. A question handed back twice is still no answer."""
    said = _words(again)
    if said and said == _words(refused) and names_a_part_of(str(user_message or ""), str(again)):
        _STOOD_BY.set((_words(user_message), said))


def gives_no_answer_of_its_own(user_message: Any, reply_text: Any) -> bool:
    """Whether every word of the reply was in the question, none is an answer the question offers, and she has not stood by it."""
    return (adds_nothing_to_the_question(user_message, reply_text) and _STOOD_BY.get() != (_words(user_message), _words(reply_text))
            and not picks_an_answer(str(user_message or ""), str(reply_text or "")))


def ends_where_it_was_told_to(user_message: Any, reply_text: Any, stop_reason: Any) -> bool:
    """Whether the reply is a copy she was asked for and ended herself. Where the copied words stop in the middle of a sentence, so does it."""
    return her_model_ended_it(stop_reason) and is_the_copy_asked_for(str(user_message or ""), str(reply_text or ""))
