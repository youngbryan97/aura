"""A question a screen asks is answered from what she can work out and what her sources say, and her model's answer is
typed only where a source of hers bears it out (core/skills/screen_pursuit_as_it_happens.py _an_answer_she_has).

Her model answered every such question alone until 2 December 2026, and what it said was typed.
"""
from __future__ import annotations

import asyncio

import pytest

from core.cognition import asking_her_sources as sources
from core.skills import screen_pursuit_as_it_happens as play

pytestmark = pytest.mark.unit


def test_a_sum_written_in_a_question_is_worked_out():
    assert play._worked_out("What is 12 x 7?") == "84"
    assert play._worked_out("Quick! (3 + 4) × 2 = ?") == "14"
    assert play._worked_out("What is 2^10?") == "1024" and play._worked_out("Divide 1,000 ÷ 8") == "125"
    assert play._worked_out("Riddle me this: what has keys but no locks?") == ""
    assert play._worked_out("LEVEL 3") == ""


def test_arithmetic_keeps_full_expressions_and_exact_numbers():
    assert play._worked_out("What is 9,007,199,254,740,993 + 2?") == "9007199254740995"
    assert play._worked_out("What is −(3 + 4) × (2 + 1)?") == "-21"
    assert play._worked_out("Compute 0.1 + 0.2") == "3/10"
    assert play._worked_out("Which is larger, 17 + 44 or 1 + 1?") == ""
    assert play._worked_out("(2 + 3 * 4") == ""


def _her_sources(monkeypatch, answer: str, verdict: str, asked: list[str]):
    async def asking(question, **_how):
        asked.append(question)
        return [sources.Told(question, sources.WEB, "a page", "A piano has keys but no locks.", 0.0)]

    async def consulting(question, *, told=(), knowing=""):
        return answer, verdict

    monkeypatch.setattr(sources, "asked", asking)
    monkeypatch.setattr(sources, "consulted", consulting)


def test_her_models_answer_is_typed_only_where_a_source_of_hers_bears_it_out(monkeypatch):
    from core.cognition.a_guide_to_a_place import THE_GUIDE, Guide

    asked: list[str] = []
    _her_sources(monkeypatch, "It is a piano.", sources.CHECKED, asked)
    assert asyncio.run(play._an_answer_she_has("What has keys but no locks?")) == "a piano"
    guide = Guide(place="a riddle game")
    token = THE_GUIDE.set(guide)
    try:
        _her_sources(monkeypatch, "A keyboard.", sources.UNCHECKED, asked)
        assert asyncio.run(play._an_answer_she_has("What has keys but no locks?")) is None
        assert guide.unchecked == ["What has keys but no locks? A keyboard"]       # what she thinks, not typed
        _her_sources(monkeypatch, "", sources.THROWN_OUT, asked)
        assert asyncio.run(play._an_answer_she_has("What has keys but no locks?")) is None
    finally:
        THE_GUIDE.reset(token)


def test_a_sum_is_not_put_to_her_sources_or_her_model(monkeypatch):
    asked: list[str] = []
    _her_sources(monkeypatch, "85", sources.CHECKED, asked)
    assert asyncio.run(play._an_answer_she_has("What is 12 x 7?")) == "84" and not asked
