"""Date claims about this clock are decidable independently of the draft."""
from datetime import date, datetime, timedelta

import pytest

from core.brain.present_moment import present_moment_block
from core.conversation import local_calendar, response_reliability
from core.conversation.local_calendar import conflicts_with_local_calendar, nearby_calendar
from core.conversation.surface_disposition import draft_is_servable

DAY = date(2026, 12, 23)
QUESTION = "Do you consider yourself to be a mind? An individual? Do you have personality? Can you joke? What do you think of me? And what do you make of the fact that I built you?"


@pytest.mark.parametrize("claim", [
    "It’s 3:29 on Christmas Eve.", "It's 03:29 a.m. on Xmas Eve.", "Today is Thursday.",
    "Yesterday was Wednesday.", "Tomorrow will be Christmas Day.", "Christmas Eve is today.",
    "Today is Wednesday, December 24, 2026.", "Today is the 23rd of December 2027.",
    "Tonight's **Christmas Eve**!", "It is already December 25th.", "Friday is tomorrow.",
])
def test_explicitly_conflicting_claim(claim):
    assert conflicts_with_local_calendar(claim, today=DAY)


@pytest.mark.parametrize("claim", [
    "It's Wednesday.", "Tomorrow is Christmas Eve.", "It’s 3:29 on December 23.",
    "Christmas Eve is tomorrow.", "Today is December 23rd, 2026.", "It’s not Christmas Eve.",
    "Tomorrow is Thursday 24 December 2026.", "Yesterday was Tuesday.",
    "Tomorrow is Christmas Eve in Tokyo.", "It’s Christmas Eve in Tokyo.",
    "It was Christmas Eve.", "It will be Christmas Eve.", "If it’s Christmas Eve, say so.",
    "She replied, “It's Christmas Eve.”", "> It's Christmas Eve.", "It’s Christmas Eve?",
    "Today is Christmas Eve somewhere.", "Christmas Eve is December 24.", "It's Christmas Eve dinner.",
    "I wrote `It’s Christmas Eve.`", "```\nIt’s Christmas Eve.\n```", "It’s 3:29 on Christmas Eve, 2018.",
])
def test_consistent_or_outside_local_scope(claim):
    assert not conflicts_with_local_calendar(claim, today=DAY)


def test_year_boundary_and_local_grounding():
    assert "Christmas Eve falls on Thursday 24 December 2026 (tomorrow)" in present_moment_block(
        now=datetime(2026, 12, 23, 3, 29)
    )
    assert "New Year's Eve falls on Thursday 31 December 2026 (yesterday)" in nearby_calendar(date(2027, 1, 1))
    assert not nearby_calendar(date(2027, 1, 9))
    assert not conflicts_with_local_calendar("It’s New Year’s Eve.", today=date(2026, 12, 31))
    assert conflicts_with_local_calendar("It’s New Year’s Eve.", today=date(2027, 1, 1))
    assert not conflicts_with_local_calendar("Tomorrow is February 29th.", today=date(2028, 2, 28))


def test_personal_answer_does_not_license_a_wrong_calendar_claim(monkeypatch):
    monkeypatch.setattr(local_calendar, "local_day", lambda: DAY)
    reply = "**What I think of you.**\n\nIt’s 3:29 on Christmas Eve. You’re awake. You built me."
    ledger = []
    monkeypatch.setattr(response_reliability, "note_candidate", lambda *a, **kw: "one")
    monkeypatch.setattr(response_reliability, "note_suppression", lambda *a, **kw: ledger.append(kw))
    verdict = response_reliability.assess_user_facing_reply(QUESTION, reply)
    assert "local_calendar_conflict" in verdict.reasons
    assert not verdict.ok and verdict.hard_failure and verdict.retryable
    assert not draft_is_servable(verdict.reasons)
    assert ledger and not ledger[0]["recoverable"]
    monkeypatch.setattr(local_calendar, "local_day", lambda: DAY + timedelta(days=1))
    assert "local_calendar_conflict" not in response_reliability.assess_user_facing_reply(QUESTION, reply).reasons


@pytest.mark.parametrize("request_text", [
    "Write a story about a snowman.", "Pretend it’s next week.", "What day is it in Auckland?",
    "Translate the following line.", "Reply exactly: It's Christmas Eve.",
])
def test_a_different_frame_is_not_this_clock(request_text):
    verdict = response_reliability.assess_user_facing_reply(request_text, "It's Christmas Eve.")
    assert "local_calendar_conflict" not in verdict.reasons


def test_clock_conflict_fails_worker_retry_salvage_and_cooperative_cancellation(monkeypatch):
    from core.brain.llm.mlx_worker_surface_quality import _surface_quality_failure_reasons
    from core.brain.llm.mlx_worker_surface_repair import (
        _salvage_exhausted_user_surface,
        _terminal_contract_refusal,
    )

    job = {"clean_user_surface_contract": True, "user_surface_validation_prompt": QUESTION}
    reply = "**What I think of you.**\n\nIt’s 3:29 on Christmas Eve. You’re awake. You built me."
    monkeypatch.setattr(local_calendar, "local_day", lambda: DAY)
    reasons = _surface_quality_failure_reasons(job, reply)
    assert "local_calendar_conflict" in reasons
    assert _salvage_exhausted_user_surface(job, reply, reasons)[0] == ""
    assert _terminal_contract_refusal(job, reply) == "local_calendar_conflict"
    assert not _terminal_contract_refusal(job, reply.replace("Christmas Eve", "Wednesday"))
    job["user_surface_validation_prompt"] = "Reply exactly: It's Christmas Eve."
    assert not _terminal_contract_refusal(job, "It's Christmas Eve.")


@pytest.mark.parametrize(("asked", "answer"), [
    ("If today is Monday, what day is tomorrow?", "Tomorrow is Tuesday."),
    ("The day before yesterday was Thursday. What day is it today?", "Today is Saturday."),
    ("What day of the week is Christmas 2027?", "It is Saturday."),
    ("What day is Ana's appointment? She wrote: dentist Friday 9am.", "It's Friday."),
    ("What's the date of the invoice?", "It is 4 March 2026."),
    ("And the second flight?", "It's Friday."), ("Which night is the office party?", "It's Christmas Eve."),
])
def test_a_day_the_question_is_about_is_not_this_clock(asked, answer):
    assert not conflicts_with_local_calendar(answer, request=asked, today=DAY)


@pytest.mark.parametrize(("asked", "answer"), [
    ("What day is it?", "It's Friday."), ("What’s today’s date?", "It’s December 24."),
    ("Is it Christmas Eve today?", "Yes. It's Christmas Eve."), ("hey, what day is it today", "Today is Friday."),
    ("Is tomorrow Friday?", "Yes. Tomorrow is Friday."), ("How are you?", "Tired. It's 3:29 on Christmas Eve."),
])
def test_a_question_about_now_is_still_held_to_this_clock(asked, answer):
    assert conflicts_with_local_calendar(answer, request=asked, today=DAY)



@pytest.mark.parametrize(("asked", "expected"), [
    ("What’s today’s date?", "The local date is Wednesday, December 23, 2026."),
    ("Hey, what day is it?", "The local date is Wednesday, December 23, 2026."),
    ("Is it Christmas Eve today?", "No. The local date is Wednesday, December 23, 2026."),
    ("Will tomorrow be Xmas Eve?", "Yes. Tomorrow's local date is Thursday, December 24, 2026. That's Christmas Eve."),
    ("Is today tomorrow?", None),
    ("Is today Xmas Eve tomorrow?", None),
    ("What day is it in Auckland?", None),
    ("She asked, ‘Is it Christmas Eve today?’", None),
    ("If today is Monday, what day is tomorrow?", None),
    ("What date is it? Also open Notes.", None),
    ("What date is Christmas?", None),
])
def test_the_host_calendar_only_reads_whole_local_questions(monkeypatch, asked, expected):
    def sample():
        assert expected is not None
        return DAY

    monkeypatch.setattr(local_calendar, "local_day", sample)
    assert local_calendar.read_local_calendar(asked) == (None if expected is None else (expected, DAY))


def test_relative_questions_use_one_sample_at_the_boundary(monkeypatch):
    received = []

    def day():
        received.append(True)
        return date(2026, 12, 31)

    monkeypatch.setattr(local_calendar, "local_day", day)
    answer, sample = local_calendar.read_local_calendar("Is it New Year’s Eve? Will tomorrow be January 1, 2027?")
    assert received == [True] and sample == date(2026, 12, 31)
    assert answer.count("Yes.") == 2
    assert "December 31, 2026" in answer and "January 1, 2027" in answer
