"""The rows of a table and the blanks in them are what a question is about. A rewrite ends when the asker's wait does.

LIVE 27 December 2026: one blank of twelve was asked for, five of the others were held to be parts she had left out, and the
rewriting outlived the 2,400 seconds she was given. The answer she had after 15 minutes was never sent.
"""
from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace

import pytest

from core.brain import llm_health_router_waiting as waiting
from core.conversation.response_reliability import _compound_request_coverage_reasons
from core.runtime import response_policy
from core.runtime.structured_input import analyze_prompt_shape

BLANKS = ("Here are some words of a made-up language.\n\nSingular | Plural | Meaning\nmolo | molora | boat\nkes | (1) | lamp\n"
          "(2) | tinora | river\nsuv | (3) | (the letter) s\n\nWhat belongs in the blank marked (2), if (1), (2) and (3) are blanks?")
SENTENCES = ("Here are some sentences and what they mean:\n\n1. ku sala? | Who sings?\n2. mi tosa | I walk.\n3. ku tosa? | Who walks?\n"
             "4. ti sala? | Do you sing?\n\nTranslate into the language:\nI sing.")


def test_a_numbered_blank_is_not_asked_for() -> None:
    assert analyze_prompt_shape(BLANKS).question_segments == ("What belongs in the blank marked (2), if (1), (2) and (3) are blanks?",)
    assert _compound_request_coverage_reasons(BLANKS, "The plural ends in -ra, so the singular is tino.") == []


def test_a_question_quoted_in_a_row_is_not_put_to_her() -> None:
    assert not any("Who" in one or "Do you" in one for one in analyze_prompt_shape(SENTENCES).question_segments)
    assert _compound_request_coverage_reasons(SENTENCES, "mi sala") == []


@pytest.mark.parametrize(("text", "parts"), [
    ("Please (1) explain what a mortgage is, (2) give one example, and (3) say when it is a bad idea.", 3),
    ("Name | Age\nAna | 9\nBo | 11\n\nWho is older? And by how much?", 2),
    ("Is a | b the same as b | a in Python? Explain why.", 2),
    ("What is a mortgage?\nWhen is it a bad idea?", 2),
])
def test_what_is_asked_outside_a_table_still_counts(text: str, parts: int) -> None:
    assert len(analyze_prompt_shape(text).question_segments) == parts


def test_a_part_left_out_beside_a_table_is_still_missed() -> None:
    asked = "Name | Age\nAna | 9\nBo | 11\n\nWho is older? And which of the planets has the most moons?"
    assert _compound_request_coverage_reasons(asked, "Bo is older than Ana.") == ["unanswered_question_part"]


@pytest.mark.asyncio
@pytest.mark.parametrize("a_draft_stands", [True, False])
async def test_a_rewrite_ends_when_the_wait_they_named_ends(a_draft_stands: bool, monkeypatch) -> None:
    from core.runtime import turn_outcome
    from core.runtime.turn_progress import TurnProgress

    monkeypatch.setattr(turn_outcome, "current_turn", lambda: SimpleNamespace(progress=TurnProgress()))
    response_policy.the_asker_will_wait(0.2)
    ended = []

    async def writes_on() -> str:
        try:
            await asyncio.sleep(1.0)
            return "the rewrite"
        finally:
            ended.append(time.monotonic())

    began = time.monotonic()
    call = waiting._await_while_it_is_working(writes_on(), budget_s=0.05, user_facing=True, person_is_waiting=True, a_draft_stands=a_draft_stands)
    try:
        if a_draft_stands:
            with pytest.raises(TimeoutError):
                await call
            assert time.monotonic() - began < 0.8 and ended, "the rewrite was stopped, and not left running"
        else:
            assert await call == "the rewrite", "with nothing to give them instead, it is waited for as before"
    finally:
        response_policy.the_asker_will_wait(None)
