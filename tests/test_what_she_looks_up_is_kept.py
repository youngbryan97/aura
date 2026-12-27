"""A search she runs keeps what it read unless keeping it was ruled out.

LIVE 2026-10-03: "What's the latest Miami Heat news this week?" was
searched with retain=False because the person had not asked to save
anything, so nothing she looked up was learned.

A question is searched by the chat route itself. "Look it up and save it" is a
piece of work, and since 11 December the form of her search reads what it asks.
"""

from __future__ import annotations

import asyncio

from core.cognition.reading_a_request import reading_of
from core.skills.web_search import WebSearchInput
from interface.routes import chat_desktop_evidence
from tests.test_reading_a_request import pointing


def _params_for(message: str, monkeypatch) -> dict:
    seen: dict = {}

    async def fake_skill(name, params, *, objective, extra_context):
        seen.update(params)
        return {"ok": True, "results": [], "result": {"ok": True, "results": []}}

    monkeypatch.setattr(chat_desktop_evidence._chat_capability_inventory, "_execute_governed_live_skill", fake_skill)
    asyncio.run(chat_desktop_evidence._collect_desktop_required_search_evidence(message, session_id="kept"))
    return seen


def test_an_unrequested_search_leaves_keeping_to_the_research_pipeline(monkeypatch) -> None:
    params = _params_for("What is the latest Miami Heat news this week?", monkeypatch)
    assert params and params["retain"] is None


def _asked_of_the_web(said: str, wants_it_kept: float) -> dict:
    form = WebSearchInput
    read = reading_of(said, {"web_search": form}, points=pointing({
        form.wanted[""].sentence: (said, 10.0),
        form.asked_for["query"]: ("the latest Miami Heat news", 8.0),
        form.one_of["retain"][True]: (said, wants_it_kept)}))
    assert read is not None
    return read.given


def test_a_search_asked_to_be_saved_is_kept() -> None:
    assert _asked_of_the_web("Look up the latest Miami Heat news and save what you find.", 9.0).get("retain") is True
    assert _asked_of_the_web("Look up the latest Miami Heat news.", -9.0).get("retain") is None
