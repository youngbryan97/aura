"""A pastime of reading reads as her own time does, through her inquiries, and goes on where it left off.

Until 8 December 2026 a reading pastime asked for a search the orchestrator never had, and all 1,123 such sessions on her
record found nothing. It now reads through her own time (core/agency/what_she_could_do.py, reading_into).
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from core.agency.her_inquiries import (
    ANSWERED,
    AnswerEvidence,
    Inquiry,
    InquiryResource,
    Page,
    Question,
    Reading,
)
from core.agency.what_she_does_next import CameOf
from core.container import ServiceContainer


class _Affect:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict]] = []

    async def react(self, trigger: str, context: dict | None = None):
        self.calls.append((trigger, dict(context or {})))
        return {}


@pytest.fixture
def affect():
    ServiceContainer.clear()
    engine = _Affect()
    ServiceContainer.register_instance("affect_engine", engine)
    yield engine
    ServiceContainer.clear()


@pytest.fixture
def hobbies(tmp_path, monkeypatch):
    from skills import hobbies as module

    monkeypatch.setattr(module.HobbyEngine, "PERSIST_PATH", tmp_path / "hobby_state.json")
    monkeypatch.setattr(module.HobbyEngine, "ENTERTAINMENT_LOG", tmp_path / "entertainment_log.json")
    return module


def _her_own_time(came: CameOf, read: list[tuple[str, str, str]], inquiries: dict | None = None):
    asked: list[tuple[str, str]] = []

    async def looks_into(of: str, about: str):
        asked.append((of, about))
        return came, read

    hers = SimpleNamespace(inquiries=dict(inquiries or {}), looks_into=looks_into)
    ServiceContainer.register_instance("her_own_time", hers)
    return asked


def test_without_her_own_time_a_pastime_is_put_down_and_nothing_is_learned_of_it(hobbies, affect):
    engine = hobbies.HobbyEngine(orchestrator=None)

    session = asyncio.run(engine.run_session("philosophy"))

    profile = engine._profiles["philosophy"]
    assert "could not be looked into now" in session.output
    assert profile.outcomes == [] and profile.sessions_completed == 0
    assert session.joy_signals == [] and affect.calls == []


def test_a_pastime_reads_through_her_own_time_under_a_key_of_its_own(hobbies, affect):
    seeds = hobbies.HOBBY_CATALOG["philosophy"]["search_seeds"]
    asked = _her_own_time(CameOf(advanced=True, what="read two pages"), [("https://a.example/mind", "Mind", "What the page says.")])
    engine = hobbies.HobbyEngine(orchestrator=None)

    session = asyncio.run(engine.run_session("philosophy"))

    assert asked == [("pastime:philosophy", seeds[0])]
    assert "What the page says." in session.output
    (item,) = engine._entertainment_queue[-1:]
    assert item.url == "https://a.example/mind" and item.summary == "What the page says."
    read_something = engine._profiles["philosophy"].outcomes[-1]

    ServiceContainer.clear()
    ServiceContainer.register_instance("affect_engine", _Affect())
    _her_own_time(CameOf(what="nothing new"), [])
    engine._profiles["philosophy"].outcomes.clear()
    asyncio.run(engine.run_session("philosophy"))
    # Reading something with no answer checked yet is worth nothing either way; reading nothing at all is a loss.
    assert read_something > engine._profiles["philosophy"].outcomes[-1]


def test_she_goes_on_with_what_she_is_still_looking_into_and_then_what_she_has_not_read(hobbies, affect):
    seeds = hobbies.HOBBY_CATALOG["philosophy"]["search_seeds"]
    engine = hobbies.HobbyEngine(orchestrator=None)
    profile = engine._profiles["philosophy"]
    profile.recent_topics = [seeds[2], seeds[0]]
    open_one = Inquiry(seeds[2], [Question(seeds[2], seeds[2])])
    _her_own_time(CameOf(), [], {"pastime:philosophy": open_one})

    assert engine._next_to_read("philosophy", seeds, "pastime:philosophy") == seeds[2]

    page = Page("https://a.example/time", "Time", "An answer.")
    answered = Question(seeds[2], seeds[2], stands=ANSWERED,
                        evidence=AnswerEvidence(seeds[2], "An answer.", (Reading(page.url, "digest", page.text),)))
    open_one.questions[:] = [answered]
    assert engine._next_to_read("philosophy", seeds, "pastime:philosophy") == seeds[1]

    profile.recent_topics = [seeds[1], seeds[0], seeds[2], seeds[3], seeds[1]]
    assert engine._next_to_read("philosophy", seeds, "pastime:philosophy") == seeds[0]


@pytest.mark.asyncio
async def test_what_is_read_for_it_is_each_page_newly_read_and_the_part_that_answers(tmp_path, monkeypatch):
    from core.agency import what_she_could_do
    from core.agency.her_inquiries import investigate_one
    from core.agency.her_own_time import HerOwnTime
    from core.agency.what_she_does_next import WhatSheDoesNext
    from core.cognition import asking_her_sources
    from core.rebuilding import her_build_writes

    def write(operation, path, *args, **_context):
        if operation == "write_text":
            path.write_text(args[0], encoding="utf-8")

    monkeypatch.setattr(her_build_writes, "governed", write)
    monkeypatch.setattr(asking_her_sources, "the_part_that_answers", lambda question, text, about="": text.split(". ")[-1])
    chooser = WhatSheDoesNext(tmp_path / "chooser.json")
    monkeypatch.setattr(chooser, "keep", lambda: None)
    hers = HerOwnTime(chooser, tmp_path / "own-time.json")
    about = "limpets"
    first = Page("https://a.example/limpets", "Limpets", "A limpet is a snail. It goes back to its own scar.")

    async def unresolved(_question):
        return None

    def source(name, page):
        async def read(_question):
            return (page,)
        return InquiryResource(name, read, 1.0)

    resources = [source("one", first), source("another", first)]

    async def looks(inquiry, seen):
        return await investigate_one(inquiry, resolve=unresolved, resources=resources, seen=seen)

    came, read = await what_she_could_do.reading_into(hers, looks, "pastime:shore", about)
    assert came.advanced and came.got == 0.0
    assert read == [(first.url, "Limpets", "It goes back to its own scar.")]

    # The same page from another source is not read for it again.
    came, read = await what_she_could_do.reading_into(hers, looks, "pastime:shore", about)
    assert read == []
