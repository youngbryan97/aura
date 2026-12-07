"""A qualified read stays under the source named in the request."""

from types import SimpleNamespace

import pytest

from core.cognition.invoking_herself import bind_observed_read_arguments
from core.conversation.our_shared_past import SharedPastScope, bind_shared_past_scope
from core.knowledge.local_corpus import LocalCorpusStore
from core.skills.local_reference import LocalReferenceInput, LocalReferenceSearchSkill


def _registration():
    return SimpleNamespace(name=LocalReferenceSearchSkill.name, enabled=True, effect_scope="read_only",
                           skill_class=LocalReferenceSearchSkill, input_model=LocalReferenceInput,
                           schema_def=LocalReferenceInput.model_json_schema())


@pytest.mark.asyncio
@pytest.mark.parametrize("required_skill", ["", "search_web"])
async def test_lookup_registrations_with_the_same_open_input_surface_its_question(monkeypatch, required_skill):
    import hashlib

    from core.brain.inference_gate import InferenceGate
    from core.conversation.runtime_notice import is_the_runtimes_notice
    from core.runtime.turn_outcome import TurnOutcome, bind_turn
    from core.skills.web_search import WebSearchInput
    from core.skills.web_search_skill import SearchInput

    registrations = {
        name: SimpleNamespace(name=name, enabled=True, schema_def=form.model_json_schema())
        for name, form in (("web_search", WebSearchInput), ("search_web", SearchInput))
    }
    monkeypatch.setattr("core.cognition.invoking_herself.discoverable_skills", lambda **_: registrations)

    def no_tool_or_scoring(*_args, **_kwargs):
        pytest.fail("scope clarification reached tool preparation or inferred effect authority")

    monkeypatch.setattr("core.brain.llm.runtime_wiring.build_agentic_tool_map", no_tool_or_scoring)
    monkeypatch.setattr("core.phases.response_contract.requested_effect_ceiling", no_tool_or_scoring)
    asked = "Find information about the history of the bicycle on the internet"
    with bind_turn(TurnOutcome()) as turn:
        dispatched = await InferenceGate.dispatch_foreground_capability(
            None, visible=asked, timeout_s=15, required_skill=required_skill,
        )
        receipt = turn.receipts()[-1]["payload"]

    assert dispatched.calls == () and is_the_runtimes_notice(dispatched.notice)
    assert dispatched.notice == "Does ‘on the internet’ name the source to search, or is it part of the topic?"
    assert receipt["reason"] == "unresolved_inquiry_scope"
    assert receipt["candidates"] == ([required_skill] if required_skill else sorted(registrations))
    scope = receipt["inquiry_scope"]
    assert scope["utterance_digest"] == hashlib.sha256(asked.encode()).hexdigest()
    assert asked[slice(*scope["qualifier_span"])] == "on the internet"
    assert asked[slice(*scope["topic_with_qualifier"])] == "the history of the bicycle on the internet"
    assert asked[slice(*scope["topic_without_qualifier"])] == "the history of the bicycle"


@pytest.mark.parametrize(("asked", "expected"), [
    ("What does the Watershed Atlas say about glaciers?", {"query": "glaciers", "collection": "Watershed Atlas"}),
    ("Find 3 entries in your library on glaciers", {"query": "glaciers", "limit": 3, "collection": ""}),
    ("In the Watershed Atlas, look up glaciers", {"query": "glaciers", "collection": "Watershed Atlas"}),
    ("In the Watershed Atlas, look up aquifer recharge.", {"query": "aquifer recharge", "collection": "Watershed Atlas"}),
    ("In the Watershed Atlas, do not look up aquifer recharge.", None),
    ("Look up the history of glaciers in the Watershed Atlas.", None),
    ("Look up organizations in Finland", None),
    ("In the Watershed Atlas, remove glaciers", None),
    ("What does the Other Atlas say about glaciers?", None),
    ("Find entries in your photo library on glaciers", None),
    ("What does the Watershed Atlas say about glaciers? Read it aloud.", None),
])
def test_required_source_binds_under_authenticated_custody(asked, expected, tmp_path, monkeypatch):
    store = LocalCorpusStore(tmp_path / "library.sqlite3")
    store.add_documents([("Glaciers", "Glaciers contain compacted ice.", "Watershed Atlas")])
    store.set_meta("sources", "Watershed Atlas")
    monkeypatch.setattr("core.knowledge.local_corpus.get_local_corpus_store", lambda: store)
    custody = SimpleNamespace(session_id="turn-work", admits_current_execution=lambda: True)
    monkeypatch.setattr("core.cognition.inquiry_sources.current_turn_evidence_custody", lambda: custody)
    with bind_shared_past_scope(SharedPastScope("turn-work", "person", "owner")):
        bound, detail = bind_observed_read_arguments(_registration(), asked)
    if expected is None:
        assert bound is None
    else:
        assert not detail
        assert bound == {"limit": 5, **expected}


@pytest.mark.asyncio
async def test_named_collection_reads_only_its_current_source_and_needs_turn_scope(tmp_path, monkeypatch):
    store = LocalCorpusStore(tmp_path / "library.sqlite3")
    store.add_documents([("Glaciers A", "Glaciers contain compacted ice.", "Watershed Atlas"),
                         ("Glaciers B", "Glaciers can flow downhill.", "Other Atlas")])
    store.set_meta("sources", "Watershed Atlas")
    monkeypatch.setattr("core.knowledge.local_corpus.get_local_corpus_store", lambda: store)
    custody = SimpleNamespace(session_id="turn-work", admits_current_execution=lambda: True)
    monkeypatch.setattr("core.cognition.inquiry_sources.current_turn_evidence_custody", lambda: custody)
    asked = "What does the Watershed Atlas say about glaciers?"
    with bind_shared_past_scope(SharedPastScope("other-turn", "person", "owner")):
        bound, detail = bind_observed_read_arguments(_registration(), asked)
    assert bound is None and "authenticated" in detail
    with bind_shared_past_scope(SharedPastScope("turn-work", "person", "owner")):
        bound, _ = bind_observed_read_arguments(_registration(), asked)
    result = await LocalReferenceSearchSkill().execute(bound, {})
    assert result["success"] is True
    assert [row["title"] for row in result["results"]] == ["Glaciers A"]


@pytest.mark.asyncio
@pytest.mark.parametrize(("source", "asked", "query"), [
    ("Reference Books", "In your reference books, look up the melting point of gold", "the melting point of gold"),
    ("Reference Books", "Find the melting point of gold in your reference books.", "the melting point of gold"),
    ("Local Encyclopaedia", "What does your local encyclopaedia say about Ada Lovelace?", "Ada Lovelace"),
    ("Observatory Records", "In your observatory records, find Titan", "Titan"),
])
async def test_a_registered_import_can_be_addressed_by_its_owned_name(tmp_path, monkeypatch, source, asked, query):
    path = tmp_path / "library.sqlite3"
    store = LocalCorpusStore(path)
    store.add_documents([(f"{source} entry", query, source), ("Other shelf entry", query, "Other Shelf")])
    store.add_documents([("", query, "Uncommitted Shelf")])
    store.add_retained_document("Retained external result", query, artifact_id="external")
    reopened = LocalCorpusStore(path)
    assert reopened.inquiry_catalog() == (True, tuple(sorted((source, "Other Shelf"))))
    monkeypatch.setattr("core.knowledge.local_corpus.get_local_corpus_store", lambda: reopened)
    custody = SimpleNamespace(session_id="turn-work", admits_current_execution=lambda: True)
    monkeypatch.setattr("core.cognition.inquiry_sources.current_turn_evidence_custody", lambda: custody)
    with bind_shared_past_scope(SharedPastScope("turn-work", "person", "owner")):
        bound, detail = bind_observed_read_arguments(_registration(), asked)
    assert bound == {"collection": source, "query": query, "limit": 5} and not detail
    result = await LocalReferenceSearchSkill().execute(bound, {})
    assert result["success"] is True
    assert [row["source"] for row in result["results"]] == [source]


@pytest.mark.asyncio
@pytest.mark.parametrize("populated", [True, False])
@pytest.mark.parametrize("asked", [
    "Find 3 entries in your library on glaciers",
    "In your reference books, look up the melting point of gold",
    "Find the melting point of gold in your reference books.",
    "What does your local encyclopaedia say about Ada Lovelace?",
])
async def test_an_owned_source_request_never_spills_into_web_prefetch(tmp_path, monkeypatch, populated, asked):
    from interface.routes import chat_desktop_evidence as desktop

    store = LocalCorpusStore(tmp_path / "library.sqlite3")
    if populated:
        store.add_documents([("Glaciers", "A glacier is a long-lived body of ice.", "Atlas")])
    monkeypatch.setattr("core.knowledge.local_corpus.get_local_corpus_store", lambda: store)
    registration = _registration()
    monkeypatch.setattr("core.cognition.invoking_herself.discoverable_skills", lambda: {registration.name: registration})
    monkeypatch.setattr("core.cognition.inquiry_sources.current_turn_evidence_custody", lambda: SimpleNamespace(
        session_id="turn-work", admits_current_execution=lambda: True,
    ))
    monkeypatch.setattr(desktop, "is_done_and_not_said", lambda _: False)
    monkeypatch.setattr(desktop._chat_desktop_objective, "_a_page_she_read_awaits_her_answer", lambda: False)
    monkeypatch.setattr(desktop, "_should_collect_desktop_required_search_evidence",
                        lambda _: pytest.fail("a source-scoped request reached web-intent classification"))

    async def no_governed_search(*_args, **_kwargs):
        pytest.fail("a source-scoped request reached web search")

    monkeypatch.setattr(desktop._chat_capability_inventory, "_execute_governed_live_skill", no_governed_search)
    with bind_shared_past_scope(SharedPastScope("turn-work", "person", "owner")):
        result = await desktop._what_the_world_says_for_the_turn(asked, asked, session_id="turn-work")
    assert result == (None, asked)


@pytest.mark.asyncio
async def test_an_open_web_attachment_reaches_the_binding_gap_before_prefetch(monkeypatch):
    import asyncio

    from core.brain.inference_gate_living_context import _foreground_capabilities
    from core.skills.web_search import WebSearchInput
    from interface.routes import chat_desktop_evidence as desktop

    registration = SimpleNamespace(name="web_search", enabled=True, schema_def=WebSearchInput.model_json_schema())
    monkeypatch.setattr("core.cognition.invoking_herself.discoverable_skills", lambda: {registration.name: registration})
    monkeypatch.setattr(desktop._chat_desktop_objective, "_a_page_she_read_awaits_her_answer", lambda: False)
    monkeypatch.setattr(desktop, "is_done_and_not_said", lambda _: False)
    monkeypatch.setattr(desktop, "_should_collect_desktop_required_search_evidence",
                        lambda _: pytest.fail("an unresolved source attachment reached web intent"))

    asked = "Find information about the history of the bicycle on the internet"
    names, bindings = await asyncio.to_thread(_foreground_capabilities, asked)
    assert names == ["web_search"] and len(bindings) == 1
    assert bindings[0].arguments is None
    assert "‘on the internet’" in bindings[0].detail
    result = await desktop._what_the_world_says_for_the_turn(asked, asked, session_id="turn-work")
    assert result == (None, asked)


@pytest.mark.asyncio
async def test_an_unresolved_search_referent_does_not_send_the_instruction(monkeypatch):
    from unittest.mock import AsyncMock

    from interface.routes import chat_desktop_evidence as desktop

    monkeypatch.setattr(desktop._chat_desktop_objective, "_a_page_she_read_awaits_her_answer", lambda: False)
    monkeypatch.setattr(desktop, "is_done_and_not_said", lambda _: False)
    monkeypatch.setattr(desktop._chat_memory_state, "_recent_completed_conversation_exchanges", AsyncMock(return_value=[]))
    execute = AsyncMock(side_effect=AssertionError("unresolved request reached a search adapter"))
    monkeypatch.setattr(desktop._chat_capability_inventory, "_execute_governed_live_skill", execute)
    said = "Search that"
    assert await desktop._what_the_world_says_for_the_turn(said, said, session_id="turn-work") == (None, said)
    execute.assert_not_awaited()


@pytest.mark.parametrize("topic", ["the history of the bicycle", "the history of the bicycle on the internet"])
def test_an_explicit_public_source_and_quoted_topic_bind_without_assignment_scores(monkeypatch, topic):
    from core.skills.web_search import EnhancedWebSearchSkill, WebSearchInput
    from core.skills.web_search_skill import SearchInput, WebSearchSkill

    canonical = SimpleNamespace(name="web_search", effect_scope="read_only", enabled=True,
                                skill_class=EnhancedWebSearchSkill, input_model=WebSearchInput,
                                schema_def=WebSearchInput.model_json_schema())
    alias = SimpleNamespace(name="search_web", effect_scope="read_only", enabled=True,
                            skill_class=WebSearchSkill, input_model=SearchInput, schema_def=SearchInput.model_json_schema())
    custody = SimpleNamespace(session_id="turn-work", admits_current_execution=lambda: True)
    monkeypatch.setattr("core.cognition.inquiry_sources.current_turn_evidence_custody", lambda: custody)
    with bind_shared_past_scope(SharedPastScope("turn-work", "person", "owner")):
        said = f"On the internet, search `{topic}`"
        bound, detail = bind_observed_read_arguments(canonical, said)
        assert bound is not None, detail
        assert bound["query"] == topic and not detail
        assert bind_observed_read_arguments(alias, said) == (None, "")
