"""A turn about the world as it is now searches this week's pages (core/search/recent_pages.py).

LIVE 17 November 2026, 10:45, on 3a0ab997e: asked "What do you make of the current Israel/Palestine situation and
America's role in it? ... what do you think of America's role in the conflict with Iran?", she looked it up and read
an explainer and an opinion piece from earlier in the year. Bryan wanted her informed of the situation as it is now.
"""
from __future__ import annotations

import pytest

from core.search import research_pipeline
from core.search.recent_pages import ddg_within, ddgs_timelimit, recency_key

pytestmark = pytest.mark.unit


def test_the_engines_filter_covers_the_days_asked_for():
    assert ddg_within(0) == ""
    assert ddg_within(1) == "&df=d"
    assert ddg_within(7) == "&df=w"
    assert ddg_within(30) == "&df=m"
    assert ddgs_timelimit(7) == {"timelimit": "w"} and ddgs_timelimit(0) == {}


def test_a_recent_search_is_cached_apart_from_the_same_words_unfiltered():
    assert recency_key("israel gaza", 7) != recency_key("israel gaza", 0)


def test_the_html_lane_asks_duckduckgo_for_this_weeks_pages(monkeypatch):
    asked = []

    class _Gateway:
        def request(self, method, url, **_kwargs):
            asked.append(url)
            return {"ok": False, "error": "offline in a test"}

    monkeypatch.setattr(research_pipeline, "get_network_gateway", lambda: _Gateway())
    pipeline = research_pipeline.ResearchSearchPipeline()
    pipeline._legacy_html_search("israel gaza ceasefire", 5, 7)
    ddg = [url for url in asked if "duckduckgo" in url]
    assert ddg and ddg == asked and all(url.endswith("&df=w") for url in ddg)
    asked.clear()
    pipeline._legacy_html_search("how photosynthesis works", 5)
    assert not any("&df=" in url for url in asked)


@pytest.mark.asyncio
async def test_the_search_hands_the_turns_recency_to_the_candidate_search(monkeypatch):
    seen = {}
    pipeline = research_pipeline.ResearchSearchPipeline()

    async def candidates(queries, *, num_results, recent_days=0, allow_cached=True):
        seen["recent_days"] = recent_days
        return []

    monkeypatch.setattr(pipeline, "_search_candidates", candidates)
    await pipeline.search("what is happening in gaza now", context={"recent_days": 7, "evidence_only": True},
                          force_refresh=True)
    assert seen["recent_days"] == 7


@pytest.mark.asyncio
@pytest.mark.parametrize("asked, recent", [("Who won the election yesterday?", 7), ("How does photosynthesis work?", 0)])
async def test_the_turns_reading_of_the_world_asks_for_this_weeks_pages_when_it_is_about_now(monkeypatch, asked, recent):
    from interface.routes import chat_capability_inventory, chat_desktop_evidence
    from core.conversation import what_the_world_says

    sent = []

    async def skill(name, params, *, objective, extra_context=None, **_kwargs):
        sent.append(dict(extra_context or {}))
        return {"ok": True, "results": []}

    async def gather(request, *, search=None, **_kwargs):
        if search is not None:
            await search(request)
        return what_the_world_says.WorldEvidence()

    monkeypatch.setattr(chat_capability_inventory, "_execute_governed_live_skill", skill)
    monkeypatch.setattr(what_the_world_says, "gather_world_evidence", gather)
    monkeypatch.setattr(chat_desktop_evidence, "_about_the_world_now", lambda message, seeks: recent > 0)
    await chat_desktop_evidence._what_the_world_says_for_the_turn(asked, asked, session_id="")
    assert sent and sent[0]["recent_days"] == recent


@pytest.mark.asyncio
async def test_nothing_that_reads_by_meaning_runs_on_her_event_loop(monkeypatch):
    """LIVE 22 December 2026: one of these waited 32 seconds for her encoder on the loop, and her helpers were taken for dead."""
    import threading

    from core.conversation import asks_about_the_world, what_the_world_says
    from core.language import her_view
    from interface.routes import chat_desktop_evidence as route

    ran = {}

    def reads(name, says):
        return lambda *_args, **_kwargs: ran.setdefault(name, threading.current_thread()) and says

    async def gather(*_args, **_kwargs):
        return what_the_world_says.WorldEvidence()

    monkeypatch.setattr(route, "_should_collect_desktop_required_search_evidence", reads("search", (True, "", None)))
    monkeypatch.setattr(asks_about_the_world, "wants_outside_evidence", reads("outside", True))
    monkeypatch.setattr(her_view, "asks_for_her_view", reads("view", False))
    monkeypatch.setattr(route, "_about_the_world_now", reads("now", False))
    monkeypatch.setattr(what_the_world_says, "gather_world_evidence", gather)
    asked = "Who founded Tesla?"
    await route._what_the_world_says_for_the_turn(asked, asked, session_id="")
    assert ran.keys() == {"search", "outside", "view", "now"} and threading.current_thread() not in ran.values()


@pytest.mark.asyncio
async def test_timed_out_web_work_preserves_the_completed_local_read(monkeypatch):
    from core.conversation import what_the_world_says as world
    from core.conversation.turn_evidence_custody import bind_turn_evidence_custody, turn_world_sources
    from interface.routes import chat_desktop_evidence as route

    async def gather(*args, progress, **kwargs):
        progress.sources.append(world.WorldSource("offline library", "Saffron", "local:1", "A local passage."))
        raise TimeoutError

    monkeypatch.setattr(world, "gather_world_evidence", gather)
    monkeypatch.setattr(route, "_should_collect_desktop_required_search_evidence", lambda _: (False, "", None))
    question = "How do saffron plants grow?"
    with bind_turn_evidence_custody(session_id="scope", turn_id="local-evidence"):
        await route._what_the_world_says_for_the_turn(question, question, session_id="scope")
        assert [source["location"] for source in turn_world_sources()] == ["local:1"]


@pytest.mark.asyncio
async def test_a_failed_search_contract_still_delivers_available_local_evidence(monkeypatch):
    from core.conversation import what_the_world_says as world
    from core.conversation.turn_evidence_custody import bind_turn_evidence_custody, turn_world_sources
    from interface.routes import chat_desktop_evidence as route

    question = "What is known about how saffron plants grow?"
    calls = []

    async def broken(*args, **kwargs):
        calls.append("search")
        raise OSError("network down")

    async def gather(*args, search, progress, **kwargs):
        assert search is None
        progress.sources.append(world.WorldSource("offline library", "Saffron", "local:1", "A local passage."))
        return progress

    monkeypatch.setattr(route, "_should_collect_desktop_required_search_evidence", lambda _: (True, question, {}))
    monkeypatch.setattr(route, "_collect_desktop_required_search_evidence", broken)
    monkeypatch.setattr(world, "gather_world_evidence", gather)
    with bind_turn_evidence_custody(session_id="scope", turn_id="offline-data"):
        await route._what_the_world_says_for_the_turn(question, question, session_id="scope")
        assert [source["location"] for source in turn_world_sources()] == ["local:1"]
    assert calls == ["search"]


@pytest.mark.asyncio
@pytest.mark.parametrize("asked", [
    "Check my unread mail and show the latest four.",
    "What is on our customer schedule?",
    "Open that report and compare it with last month.",
    "On the web, search for how seagrass stores carbon.",
])
async def test_unbound_actions_and_owned_questions_keep_local_evidence_without_outbound_fallback(monkeypatch, asked):
    from core.conversation import what_the_world_says as world
    from core.conversation.turn_evidence_custody import bind_turn_evidence_custody, turn_world_sources
    from interface.routes import chat_capability_inventory, chat_desktop_evidence as route

    async def forbidden(*args, **kwargs):
        pytest.fail("The unbound or owned request reached an external search")

    async def gather(*args, search, progress, **kwargs):
        assert search is None
        progress.sources.append(world.WorldSource("user records", "Schedule", "local:1", "A local reading."))
        return progress

    monkeypatch.setattr(route, "_should_collect_desktop_required_search_evidence", lambda _: (True, asked, None))
    monkeypatch.setattr(chat_capability_inventory, "_execute_governed_live_skill", forbidden)
    monkeypatch.setattr(world, "gather_world_evidence", gather)
    with bind_turn_evidence_custody(session_id="scope", turn_id="egress-scope"):
        await route._what_the_world_says_for_the_turn(asked, asked, session_id="scope")
        assert [source["location"] for source in turn_world_sources()] == ["local:1"]


@pytest.mark.asyncio
@pytest.mark.parametrize("first_read_ok", [True, False])
async def test_desktop_evidence_does_not_read_the_same_named_address_twice(monkeypatch, first_read_ok):
    from core.conversation import what_the_world_says as world
    from interface.routes import chat_desktop_evidence as route

    first = "https://example.org/schedule"
    second = "https://example.net/calendar"
    received = {"ok": first_read_ok, "url": first, "text": "An observed schedule."}
    addresses = []

    async def read(name, arguments, *, objective, extra_context):
        assert name == "http_request" and arguments["method"] == "GET"
        assert extra_context["effect_scope"] == "read_only"
        addresses.append(arguments["url"])
        return {"ok": True, "result": {"text": "An observed calendar."}}

    async def gather(*args, fetch, **kwargs):
        assert await fetch(first) == (received if first_read_ok else None)
        assert (await fetch(second))["url"] == second
        assert (await fetch(second))["url"] == second
        return world.WorldEvidence()

    monkeypatch.setattr(world, "gather_world_evidence", gather)
    monkeypatch.setattr(route._chat_capability_inventory, "_execute_governed_live_skill", read)
    monkeypatch.setattr(route, "_should_collect_desktop_required_search_evidence", lambda _: (False, "", None))
    question = f"Compare the dates given by {first} and {second}."
    await route._what_the_world_says_for_the_turn(question, question, session_id="scope", named_url_evidence=received)
    assert addresses == [second]


@pytest.mark.asyncio
@pytest.mark.parametrize(("original", "latest"), [
    ("What's happening in the world today?", "What's happening in the world today?"),
    ("What's happening in the world today?", "What did you find"),
    ("Any news today?", "Any news today?"),
    ("Any news today?", "What did you find"),
    ("What is on my calendar today?", "What did you find"),
])
async def test_fresh_question_and_its_scoped_followup_reach_source_execution(monkeypatch, original, latest):
    from core.conversation import what_the_world_says as world
    from interface.routes import chat_capability_inventory, chat_desktop_evidence as route, chat_memory_state

    sent = []

    async def skill(name, params, *, extra_context, **_kwargs):
        sent.append((name, params["query"], extra_context["recent_days"]))
        return {"ok": True, "results": []}

    async def gather(message, *, search=None, outside_wanted, now_wanted, progress, **_kwargs):
        if search and outside_wanted and now_wanted:
            query = message.rstrip("?")
            progress.searched.append(query)
            await search(query)
        return progress

    async def recent(**kwargs):
        assert kwargs["allow_cross_session"] is False
        return [{"user": original, "aura": "I haven't found sources."}]

    monkeypatch.setattr(route, "_about_the_world_now", lambda *_: False)
    monkeypatch.setattr(route, "_should_collect_desktop_required_search_evidence", lambda *_: (False, "", None))
    monkeypatch.setattr(chat_memory_state, "_recent_completed_conversation_exchanges", recent)
    monkeypatch.setattr(chat_capability_inventory, "_execute_governed_live_skill", skill)
    monkeypatch.setattr(world, "gather_world_evidence", gather)
    from core.conversation.supporting_evidence import source_findings_for_delivery
    from core.conversation.turn_evidence_custody import bind_turn_evidence_custody
    from core.runtime.turn_outcome import TurnOutcome, bind_turn

    with bind_turn(TurnOutcome()) as turn, bind_turn_evidence_custody(session_id="followup", turn_id=turn.turn_id):
        await route._what_the_world_says_for_the_turn(latest, latest, session_id="followup")
        status, _ = source_findings_for_delivery(latest, "")
        assert status == ("" if "my calendar" in original else "The web search returned no usable sources.")
        assert source_findings_for_delivery("What was yesterday's weather?", "") == ("", False)
    assert sent == ([] if "my calendar" in original else [("web_search", original.rstrip("?"), 7)])


@pytest.mark.asyncio
@pytest.mark.parametrize(("intervening", "expected"), [
    (["What did you find?"], ["Any news today"]),
    (["Thanks for checking the logs."], []),
    (["What did you find?", "What did you find?"], ["Any news today"]),
])
async def test_repeated_findings_question_continues_only_the_uninterrupted_lookup(monkeypatch, intervening, expected):
    from core.conversation import what_the_world_says as world
    from interface.routes import chat_capability_inventory, chat_desktop_evidence as route, chat_memory_state

    followup = "What did you find?"
    sent = []

    async def recent(**options):
        assert options["session_id"] == "original-conversation"
        assert options["allow_cross_session"] is False and options["limit"] >= 3
        return [{"user": said, "aura": "The result is still open."} for said in ["Any news today?", *intervening]]

    async def search_skill(name, params, **_):
        assert name == "web_search"
        sent.append(params["query"])
        return {"ok": True, "sources": []}

    async def gather(message, *, search=None, progress, **_):
        if search is not None:
            await search(message)
        return progress

    monkeypatch.setattr(route, "_about_the_world_now", lambda *_: False)
    monkeypatch.setattr(route, "_should_collect_desktop_required_search_evidence", lambda *_: (False, "", None))
    monkeypatch.setattr(chat_memory_state, "_recent_completed_conversation_exchanges", recent)
    monkeypatch.setattr(chat_capability_inventory, "_execute_governed_live_skill", search_skill)
    monkeypatch.setattr(world, "gather_world_evidence", gather)
    await route._what_the_world_says_for_the_turn(followup, followup, session_id="original-conversation")
    assert sent == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("redirect", [False, True])
async def test_read_sources_reach_the_same_conversation_when_no_draft_answer_survives(monkeypatch, redirect):
    import json
    import time
    from hashlib import sha256

    from core.conversation import what_the_world_says as world
    from core.conversation.turn_evidence_custody import bind_turn_evidence_custody
    from core.runtime.turn_outcome import TurnOutcome, bind_turn
    from interface.routes import chat_capability_inventory, chat_desktop_evidence as route, chat_no_reply, chat_preflight

    question = "Any news today?"
    page = {
        "url": "https://example.org/news/today",
        "title": "Today's public bulletin",
        "text": "The public bulletin was released this morning.",
        "evidence_kind": "article_body",
        "fetched": True,
        "fetched_at": time.time(),
    }
    page["document_sha256"] = page["material_digest"] = sha256(page["text"].encode()).hexdigest()
    if redirect:
        page.update(url="https://example.org/latest", resolved_url=page["url"], canonical_url="https://example.org/unread")
    delivered = []

    async def skill(name, params, *, extra_context, **_kwargs):
        assert name == "web_search" and params["query"] == question.rstrip("?")
        assert extra_context["recent_days"] == 7
        return {"ok": True, "chunks" if redirect else "sources": [page]}

    async def gather(message, *, search, progress, **_kwargs):
        query = message.rstrip("?")
        progress.searched.append(query)
        found, = await search(query)
        source = world.world_source_from_retrieval(found)
        progress.sources.append(source)
        progress.read.append(source.location)
        return progress

    async def deliver(exchange, request, reply, **_kwargs):
        delivered.append((exchange, request, reply))

    async def receipt(*_args, **_kwargs):
        pass

    monkeypatch.setattr(chat_capability_inventory, "_execute_governed_live_skill", skill)
    monkeypatch.setattr(world, "gather_world_evidence", gather)
    monkeypatch.setattr(chat_preflight, "_complete_logged_exchange", deliver)
    monkeypatch.setattr("interface.routes.chat._emit_chat_output_receipt", receipt)
    monkeypatch.setattr(route, "_should_collect_desktop_required_search_evidence", lambda _: (redirect, question, None))
    if redirect:
        from types import SimpleNamespace

        from core.cognition import evidence_relevance

        monkeypatch.setattr("core.language.search_request.read_search_request", lambda *_: SimpleNamespace(
            decided_by="", query="", about_the_world=True))
        monkeypatch.setattr(evidence_relevance, "assess_evidence_alignments", lambda *_: [
            SimpleNamespace(relevant=True, measured=True, score=1.0, reason="match"),
        ])
    with bind_turn(TurnOutcome()) as turn, bind_turn_evidence_custody(session_id="owner", turn_id=turn.turn_id):
        await route._what_the_world_says_for_the_turn(question, question, session_id="owner")
        options = dict(lane="test", failed_status="no_reply", exchange_id="exchange")
        assert await chat_no_reply.recover_runtime_answer(question, session_id="other", **options) is None
        assert await chat_no_reply.recover_runtime_answer("What did the mayor say?", session_id="owner", **options) is None
        recovered = await chat_no_reply.recover_runtime_answer(question, session_id="owner", **options)
    body = json.loads(recovered.body)
    assert body["status"] == "supporting_evidence_delivered"
    assert "[Today's public bulletin](https://example.org/news/today)" in body["response"]
    assert "/latest" not in body["response"] and "/unread" not in body["response"]
    assert delivered == [("exchange", question, body["response"])]


@pytest.mark.asyncio
@pytest.mark.parametrize(("web_result", "expected"), [
    ({"ok": True, "results": [{"title": "On rings", "snippet": "Algebraic structures."}]}, "addressed your question"),
    ({"ok": False, "status": "network_error"}, "web search failed"),
])
async def test_a_completed_search_can_exclude_every_result(monkeypatch, web_result, expected):
    from types import SimpleNamespace

    from core.cognition import evidence_relevance
    from core.conversation import what_the_world_says as world
    from core.conversation.supporting_evidence import public_search_gap, public_search_readings
    from core.conversation.turn_evidence_custody import bind_turn_evidence_custody
    from core.runtime.turn_outcome import TurnOutcome, bind_turn
    from interface.routes import chat_capability_inventory, chat_desktop_evidence as route

    question = "Who won the city election yesterday?"

    async def skill(*args, **kwargs):
        return web_result

    async def gather(*args, progress, **kwargs):
        return progress

    monkeypatch.setattr(chat_capability_inventory, "_execute_governed_live_skill", skill)
    monkeypatch.setattr(world, "gather_world_evidence", gather)
    monkeypatch.setattr(route, "_about_the_world_now", lambda *_: True)
    monkeypatch.setattr(route, "_should_collect_desktop_required_search_evidence", lambda _: (True, question, None))
    monkeypatch.setattr("core.language.search_request.read_search_request", lambda *_: SimpleNamespace(
        decided_by="", query="", about_the_world=True))
    monkeypatch.setattr(evidence_relevance, "assess_evidence_alignments", lambda *_: [
        SimpleNamespace(relevant=False, measured=True, score=0.01, reason="mismatch"),
    ])
    with bind_turn(TurnOutcome()) as turn, bind_turn_evidence_custody(session_id="empty", turn_id=turn.turn_id):
        result, _ = await route._what_the_world_says_for_the_turn(question, question, session_id="empty")
        assert result and result["ok"] is False
        assert expected in public_search_gap(question)
        assert not public_search_readings(question)


@pytest.mark.asyncio
async def test_renewed_owner_search_delivers_only_the_current_read_without_generation(monkeypatch):
    import json
    import time
    from hashlib import sha256
    from types import SimpleNamespace

    from chat_lane_support import patch_chat_lane

    from core.conversation import what_the_world_says as world
    from interface.routes import chat, chat_capability_inventory, chat_desktop_evidence as route, chat_memory_state

    followup = "What did you find?"
    page = {
        "url": "https://example.org/news/bulletin",
        "title": "The public bulletin",
        "text": "The source was read by the retrieval instrument.",
        "evidence_kind": "article_body", "fetched": True, "fetched_at": time.time(),
        "publisher_date": "2026-12-21T14:00:00+00:00",
    }
    page["document_sha256"] = page["material_digest"] = sha256(page["text"].encode()).hexdigest()

    async def recent(**options):
        assert options["allow_cross_session"] is False
        return [{"user": "Any news today?", "aura": "I only had a snippet from https://example.net/index."}]

    async def skill(name, params, **_kwargs):
        assert name == "web_search" and params["query"] == "Any news today"
        assert params["require_uncached"] is True
        return {"ok": True, "sources": [page]}

    async def gather(message, *, search, progress, **_kwargs):
        progress.searched.append(message)
        found, = await search(message)
        source = world.world_source_from_retrieval(found)
        progress.sources.append(source)
        progress.read.append(source.location)
        return progress

    async def should_not_generate(*args, **kwargs):
        pytest.fail("The checked lookup was handed back to a model")

    monkeypatch.setattr(chat_capability_inventory, "_execute_governed_live_skill", skill)
    monkeypatch.setattr(chat_memory_state, "_recent_completed_conversation_exchanges", recent)
    monkeypatch.setattr(world, "gather_world_evidence", gather)
    monkeypatch.setattr(route, "_should_collect_desktop_required_search_evidence", lambda _: (False, "", None))
    patch_chat_lane(monkeypatch, "_run_cognitive_engine_chat_turn", should_not_generate)
    patch_chat_lane(monkeypatch, "_answer_from_fallback_ladder", should_not_generate)
    request = SimpleNamespace(client=SimpleNamespace(host="test"), headers={
        "X-Aura-Surface": "desktop-ui", "X-Aura-Require-CognitiveEngine": "true",
    })
    body = chat.ChatRequest(message=followup, session_id="news-followup-native-read")
    payload = json.loads((await chat.api_chat(body, request, None, None)).body)

    assert payload["status"] == "supporting_evidence_delivered"
    assert payload["live_turn_contract"]["model_generation_used"] is False
    assert payload["live_turn_contract"]["semantic_completion_satisfied"] is False
    assert "[The public bulletin](https://example.org/news/bulletin) · 2026-12-21" in payload["response"]
    assert "example.net" not in payload["response"]


@pytest.mark.asyncio
@pytest.mark.parametrize(("kind", "linked", "age_days", "expected_retry"), [
    ("search_snippet", True, 0, True),
    ("publication_collection", True, 0, True),
    ("article_body", False, 0, True),
    ("article_body", True, None, True),
    ("article_body", True, 30, True),
    ("article_body", True, -2, True),
    ("article_body", True, 0, False),
])
async def test_followup_needs_a_delivered_link_to_a_recent_observed_article(monkeypatch, kind, linked, age_days, expected_retry):
    from datetime import UTC, datetime, timedelta
    from types import SimpleNamespace

    from core.conversation import what_the_world_says as world
    from core.conversation.supporting_evidence import supporting_reading_status
    from core.conversation.turn_evidence_custody import bind_turn_evidence_custody
    from core.runtime.turn_outcome import TurnOutcome, bind_turn
    from interface.routes import chat, chat_capability_inventory, chat_desktop_evidence as route, chat_memory_state

    assert chat  # opened before the conversation is replaced, or the module keeps the stand-in for the tests after this one
    asked = "Any news today?"
    followup = "What did you find?"
    calls = []
    reading = {"evidence_kind": kind, "material_digest": "a" * 64 if kind != "search_snippet" else "",
               "origin": "web", "title": "Today's bulletin", "location": "https://example.org/",
               "passage": "First bulletin of the day."}
    if age_days is not None:
        reading["publisher_date"] = (datetime.now(UTC) - timedelta(days=age_days)).isoformat()
    unrelated = "https://example.net/other"

    async def recent(**_):
        site = reading["location"] if linked else unrelated
        return [{"user": asked, "aura": f"The earlier search came back thin. [Page]({site})"}]

    async def search_skill(name, params, **_):
        assert name == "web_search"
        calls.append(params["query"])
        if kind == "publication_collection":
            from time import time

            return {"ok": True, "chunks": [{
                **reading, "url": reading["location"], "text": reading["passage"], "evidence_kind": "article_body",
                "fetched": True, "fetched_at": time(), "document_sha256": "a" * 64, "publication_collection": True,
            }]}
        sources = [reading | {"url": reading["location"], "snippet": reading["passage"]}] if kind == "search_snippet" else []
        return {"ok": True, "sources": sources}

    async def gather(message, *, search=None, progress, **_):
        if search is not None:
            progress.searched.append(message)
            progress.sources.extend(world.world_source_from_retrieval(row) for row in await search(message))
        return progress

    monkeypatch.setattr("core.conversation.answer_provenance.select_prior_delivered_answer", lambda *_args, **_kwargs: SimpleNamespace(
        world_readings=(reading,),
    ))
    monkeypatch.setattr(route, "_about_the_world_now", lambda *_: False)
    monkeypatch.setattr(route, "_should_collect_desktop_required_search_evidence", lambda *_: (False, "", None))
    monkeypatch.setattr(chat_memory_state, "_recent_completed_conversation_exchanges", recent)
    monkeypatch.setattr(chat_capability_inventory, "_execute_governed_live_skill", search_skill)
    monkeypatch.setattr(world, "gather_world_evidence", gather)
    with bind_turn(TurnOutcome()) as turn, bind_turn_evidence_custody(session_id="followup", turn_id=turn.turn_id):
        await route._what_the_world_says_for_the_turn(followup, followup, session_id="followup")
        if expected_retry:
            assert calls == [asked.rstrip("?")]
            expected = {
                "search_snippet": "No article text was confirmed",
                "publication_collection": "No article body was confirmed",
                "article_body": "The web search returned no usable sources",
            }[kind]
            assert expected in supporting_reading_status(followup)
        else:
            assert not calls
            assert not supporting_reading_status(followup)


@pytest.mark.asyncio
@pytest.mark.parametrize(("asked", "decided_by", "ends"), [
    ("Who won the election yesterday?", "", True),  # it hangs on a day, and memory cannot know it
    ("Who runs Nintendo now, with sources?", "", True),
    ("Who is the current CEO of Nintendo?", "", False),
    ("What's the schedule for the Tour de France?", "learned", False),
])
async def test_an_empty_search_ends_the_turn_only_where_a_page_alone_could_answer(monkeypatch, asked, decided_by, ends):
    from types import SimpleNamespace

    from core.conversation import what_the_world_says as world
    from core.conversation.supporting_evidence import (
        ends_with_its_search,
        public_search_gap,
        source_findings_for_delivery,
    )
    from core.conversation.turn_evidence_custody import bind_turn_evidence_custody
    from core.runtime.turn_outcome import TurnOutcome, bind_turn
    from interface.routes import chat_capability_inventory
    from interface.routes import chat_desktop_evidence as route

    async def nothing_found(*_args, **_kwargs):
        return {"ok": True, "sources": []}

    async def gather(message, *, search=None, progress, **_):
        if search is not None:
            await search(message)
        return progress

    monkeypatch.setattr("core.language.search_request.read_search_request", lambda *_: SimpleNamespace(
        decided_by=decided_by, about_the_world=True, query=asked, explicit_web_source=False))
    monkeypatch.setattr(route, "_about_the_world_now", lambda *_: True)
    monkeypatch.setattr(route, "_should_collect_desktop_required_search_evidence", lambda *_: (False, "", None))
    monkeypatch.setattr(chat_capability_inventory, "_execute_governed_live_skill", nothing_found)
    monkeypatch.setattr("core.agency.look_ups_asked_for.look_ups_asked_for", lambda *_: ())
    monkeypatch.setattr(world, "gather_world_evidence", gather)
    with bind_turn(TurnOutcome()) as turn, bind_turn_evidence_custody(session_id="empty", turn_id=turn.turn_id):
        await route._what_the_world_says_for_the_turn(asked, asked, session_id="empty")
        assert (gap := public_search_gap(asked))
        assert ends_with_its_search(asked) is ends
        told, _ = source_findings_for_delivery(asked, "It is Ada Marlow.")
        assert gap in told and "It is Ada Marlow." in told, "what the search did not find is told beside the answer"
