"""She puts another party right only where a sentence of her own source says otherwise."""
from __future__ import annotations

import asyncio

import pytest

from core.epistemics.what_a_reply_gets_wrong import factcheck_reply


def _holding(*texts: str):
    return lambda _claim, _most: [{"text": text, "source": f"wiki:{at}"} for at, text in enumerate(texts)]


def test_the_sentence_that_says_otherwise_is_held_against_it():
    ((one),) = factcheck_reply("It is a landmark. The Eiffel Tower was completed in 1912.",
                               corpus_search=_holding("Paris has many towers. The Eiffel Tower was completed in 1889."))

    assert one.interlocutor_claim == "The Eiffel Tower was completed in 1912."
    assert one.counter_evidence == "The Eiffel Tower was completed in 1889."
    assert one.source == "wiki:0"


@pytest.mark.parametrize("said,text", [
    # Another year beside the same words says nothing against it: this was held against it by the years alone.
    ("The Golden Gate Bridge opened in 1937.", "The Golden Gate Bridge appears in a guide printed in 1954."),
    ("The Eiffel Tower was completed in 1889.", "The Eiffel Tower was completed in 1889."),
    ("The Eiffel Tower was completed in 1912.", ""),
    ("I think the Eiffel Tower is the finest of them.", "The Eiffel Tower was completed in 1889."),
    ("When was the Eiffel Tower completed?", "The Eiffel Tower was completed in 1889."),
])
def test_where_no_sentence_says_otherwise_nothing_is_held_against_it(said, text):
    assert factcheck_reply(said, corpus_search=_holding(text)) == []


def test_sources_that_disagree_settle_nothing():
    corpus = _holding("The Eiffel Tower was completed in 1889.", "The Eiffel Tower was completed in 1912.")

    assert factcheck_reply("The Eiffel Tower was completed in 1912.", corpus_search=corpus) == []


@pytest.mark.parametrize("said,right", [("17 * 23 = 401.", ["17 * 23 = 391."]), ("17 * 23 = 391.", [])])
def test_a_sum_is_worked_out_and_not_looked_up(said, right):
    def never(_claim, _most):
        raise AssertionError("a sum was looked up")

    assert [one.counter_evidence for one in factcheck_reply(said, corpus_search=never)] == right


def test_what_is_not_read_in_time_is_left_unread():
    assert factcheck_reply("The Eiffel Tower was completed in 1912.", within_s=0.0,
                           corpus_search=_holding("The Eiffel Tower was completed in 1889.")) == []


def test_what_her_records_hold_against_it_is_read_and_kept_with_its_source():
    from core.capabilities.web_interlocutor import WebInterlocutorSession

    ctx: dict = {"corpus_search": _holding("The Eiffel Tower was completed in 1889.")}
    against = asyncio.run(WebInterlocutorSession(browser=object())._what_her_records_hold_against(
        "The Eiffel Tower was completed in 1912.", ctx))

    assert against == [("The Eiffel Tower was completed in 1912.", "The Eiffel Tower was completed in 1889.")]
    assert ctx["_challenges_issued"][0]["source"] == "wiki:0"
    assert ctx["_challenges_issued"][0]["grounding_source"] == "injected"


def test_nothing_is_held_against_it_where_her_records_are_silent():
    from core.capabilities.web_interlocutor import WebInterlocutorSession

    ctx: dict = {"corpus_search": _holding()}
    session = WebInterlocutorSession(browser=object())

    assert asyncio.run(session._what_her_records_hold_against("The Eiffel Tower was completed in 1912.", ctx)) == []
    assert not ctx.get("_challenges_issued")
