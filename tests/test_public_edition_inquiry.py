"""The current edition needs a dated article, with a trace through delivery."""

import json
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from unittest.mock import AsyncMock

import pytest

from core.language.stated_window import public_edition
from core.runtime.turn_outcome import TurnOutcome, bind_turn
from core.search.inquiry_evidence import observed_inquiry_entries
from core.search.research_pipeline import ResearchSearchPipeline, SearchArtifactStore, SearchHit, SearchPage
from core.skills.web_search import EnhancedWebSearchSkill
from tests.test_chat_binding_clarification import _registration, _registry
from tests.test_chat_observed_procedure import scoped_turn


@pytest.mark.parametrize(("words", "topic", "days"), [
    ("Any news today?", "news today", 1),
    ("What are today’s science headlines?", "today’s science headlines", 1),
    ("What's in the news today?", "the news today", 1),
    ("Latest world news?", "Latest world news", 7),
])
def test_an_edition_is_a_scoped_read_of_one_whole_subject(words, topic, days):
    from core.cognition.registered_inquiries import inquiry_publication_days, read_registered_inquiries

    skill = _registration(EnhancedWebSearchSkill)
    catalog = {skill.name: skill}
    assert not read_registered_inquiries(words, catalog)
    with scoped_turn("owner", "news"):
        assert not read_registered_inquiries(words, catalog, include_default_source=False)
        [reading] = read_registered_inquiries(words, catalog)
        assert reading[2:] == ("public_web", {"query": topic}, "")
        assert topic in words and inquiry_publication_days(skill, reading[2], reading[3]) == days


@pytest.mark.parametrize("text", [
    "Any news today about our plan?", "Any news today? Then post the answer.",
    "“Any news today?”", "If I asked for today's news?", "She said any news today?",
    "News today.", "Any news?", "My news today?", "What do you think about the news today?",
    "Any news today on the project?", "Is there any good news about me today?",
])
def test_private_references_and_discussion_cannot_supply_an_implicit_public_read(text):
    assert public_edition(text, question=True) is None


def page(name, when=None, *, collection=False):
    url = "https://publisher.example/" + name
    return SearchPage(url, "Survey " + name, "Harbour survey reports the number of nesting birds. " * 9,
                      resolved_url=url, publisher_date=when.isoformat() if when else "", publication_collection=collection)


def test_today_means_the_local_date_even_when_yesterday_was_minutes_ago():
    now = datetime(2025, 4, 17, 0, 3).astimezone().astimezone(UTC)
    pages = [page("early", now - timedelta(minutes=4)), page("latest", now), page("future", now + timedelta(minutes=1)),
             page("section", now, collection=True), page("missing"), page("unlocated", now.replace(tzinfo=None))]
    result = {"observed_documents": [p.inquiry_document() for p in pages]}
    assert [entry.title for entry in observed_inquiry_entries(
        result, "public_web", 5, publication_days=1, observed_at=now,
    )] == ["Survey latest"]


@pytest.mark.asyncio
async def test_a_single_requested_article_does_not_stop_at_an_old_or_undated_page(tmp_path, monkeypatch):
    pipeline = ResearchSearchPipeline(SearchArtifactStore(tmp_path / "research.jsonl"))
    now = datetime.now(UTC)
    rows = [page("index"), page("old", now - timedelta(days=10)), page("new", now), page("spare", now)]
    hits = [SearchHit(p.title, p.url) for p in rows]
    opened = []

    async def fetch(group, **kwargs):
        opened.extend(group)
        return [rows[hits.index(hit)] for hit in group]

    monkeypatch.setattr(pipeline, "_search_candidates", AsyncMock(return_value=hits))
    monkeypatch.setattr(pipeline, "_rerank_hits", lambda _, items: items)
    monkeypatch.setattr(pipeline, "_fetch_pages", fetch)
    result = await pipeline.search("latest harbour survey", num_results=1, deep=True, retain=False,
                                   context={"recent_days": 7, "evidence_only": True, "read_result_pages": True})
    assert opened == hits[:3]
    [entry] = observed_inquiry_entries(result, "public_web", 1, publication_days=7)
    assert entry.title == "Survey new" and entry.digest == sha256(rows[2].text.encode()).hexdigest()


@pytest.mark.asyncio
@pytest.mark.parametrize("dated", [False, True])
async def test_the_actual_binding_route_replays_only_the_exact_delivered_observation(monkeypatch, dated):
    from core.utils.injected_blocks import stamp_runtime_payload
    from interface.routes import chat_capability_inventory, chat_memory_state, chat_preflight, chat_registered_binding

    _registry(monkeypatch, _registration(EnhancedWebSearchSkill))
    saved = []

    async def log(said, text, **kwargs):
        saved.append(stamp_runtime_payload({
            "session_id": "news", "exchange_id": "edition", "delivery_turn_id": "proof", "aura": text, "user": said,
            "delivered_response_sha256": sha256(text.encode()).hexdigest(), **kwargs["exchange_metadata"],
        }))

    async def execute(name, arguments, *, objective, extra_context):
        assert name == "web_search" and arguments == {"query": "news today"}
        assert objective == "Any news today?"
        assert extra_context["read_result_pages"] and extra_context["recent_days"] == 1
        today = datetime.now(UTC)
        articles = [page("home", today, collection=True), page("unknown"), page("yesterday", today - timedelta(days=2))]
        if dated:
            articles.append(page("report", today))
        return {"ok": True, "observed_documents": [article.inquiry_document() for article in articles]}

    dispatch = AsyncMock(side_effect=execute)
    monkeypatch.setattr(chat_capability_inventory, "_execute_governed_live_skill", dispatch)
    monkeypatch.setattr(chat_preflight, "_log_exchange", log)
    monkeypatch.setattr(chat_memory_state, "_recent_completed_conversation_exchanges", AsyncMock(return_value=saved))

    async def ask(text):
        with scoped_turn("owner", "news"), bind_turn(TurnOutcome()):
            response = await chat_registered_binding.run_registered_binding(text)
        assert response is not None
        payload = json.loads(response.body)
        assert not payload["live_turn_contract"]["model_generation_used"]
        return payload

    original = await ask("Any news today?")
    assert original["status"] == ("bound_inquiry_observed" if dated else "bound_inquiry_partial")
    assert ("https://publisher.example/report" in original["response"]) is dated
    assert not any(word in original["response"] for word in ("/home", "/unknown", "/yesterday"))
    again = await ask("What did you find?")
    assert again["status"] == "bound_inquiry_delivery_replayed" and again["response"] == original["response"]
    dispatch.assert_awaited_once()
