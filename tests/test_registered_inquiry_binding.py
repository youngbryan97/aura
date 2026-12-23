"""A qualified read stays under the source named in the request."""

from types import SimpleNamespace

import pytest

from core.cognition.invoking_herself import bind_observed_read_arguments
from core.conversation.our_shared_past import SharedPastScope, bind_shared_past_scope
from core.knowledge.local_corpus import LocalCorpusStore
from core.language.english_grammar import prewarm_english_grammar
from core.skills.local_reference import LocalReferenceInput, LocalReferenceSearchSkill

pytestmark = pytest.mark.usefixtures("grammars_loaded")


@pytest.fixture(scope="module", autouse=True)
def _warm_the_parser():
    assert prewarm_english_grammar()


def _registration():
    return SimpleNamespace(name=LocalReferenceSearchSkill.name, enabled=True, effect_scope="read_only",
                           skill_class=LocalReferenceSearchSkill, input_model=LocalReferenceInput,
                           schema_def=LocalReferenceInput.model_json_schema())


def test_inquiry_mode_belongs_to_the_action_and_composes_with_a_result_count():
    from core.cognition.inquiry_sources import bind_registered_inquiry_arguments
    from core.skills.web_search import EnhancedWebSearchSkill, WebSearchInput

    scope = SharedPastScope("reading", "person", "owner")
    bound, problem = bind_registered_inquiry_arguments(
        EnhancedWebSearchSkill, WebSearchInput,
        "Do a deep web search on wetlands restoration and give me 6 results.", scope=scope,
    )
    assert not problem and bound == {"query": "wetlands restoration", "deep": True, "num_results": 6}
    bound, problem = bind_registered_inquiry_arguments(
        EnhancedWebSearchSkill, WebSearchInput, "Search the web for deep ocean currents.", scope=scope,
    )
    assert not problem and bound == {"query": "deep ocean currents"}


def test_embedded_question_keeps_its_scope_when_it_displaces_the_instruction():
    from core.cognition.inquiry_sources import bind_registered_inquiry_arguments
    from core.skills.web_search import EnhancedWebSearchSkill, WebSearchInput

    scope = SharedPastScope("reading", "person", "owner")
    query = "how stained glass windows are leaded"
    bound, problem = bind_registered_inquiry_arguments(
        EnhancedWebSearchSkill, WebSearchInput, f"Search the web for {query}.", scope=scope,
    )
    assert not problem and bound == {"query": query}
    for text in (f"Do not search the web for {query}.",
                 f"Search the web for {query} but send a report.",
                 f"Search the web for {query} through a proxy."):
        assert bind_registered_inquiry_arguments(EnhancedWebSearchSkill, WebSearchInput, text, scope=scope)[0] is None


def test_nested_locator_preserves_both_topic_readings_until_the_user_chooses():
    from core.cognition.inquiry_sources import bind_registered_inquiry_arguments
    from core.cognition.what_each_input_is import InquiryScopeGap
    from core.skills.web_search import EnhancedWebSearchSkill, WebSearchInput

    scope = SharedPastScope("reading", "person", "owner")
    subject = "the average lifespan of bristlecone pines"
    bound, gap = bind_registered_inquiry_arguments(
        EnhancedWebSearchSkill, WebSearchInput, f"Look up {subject} on the internet", scope=scope,
    )
    assert bound is None and isinstance(gap, InquiryScopeGap) and gap.restatements is not None
    for restatement, expected in zip(gap.restatements, (subject, f"{subject} on the internet"), strict=True):
        bound, problem = bind_registered_inquiry_arguments(EnhancedWebSearchSkill, WebSearchInput, restatement, scope=scope)
        assert not problem and bound == {"query": expected}


def test_one_result_contract_keeps_source_topic_quantity_and_condition(tmp_path, monkeypatch):
    from core.cognition.inquiry_sources import bind_registered_inquiry_arguments
    from core.cognition.what_each_input_is import InquiryScopeGap
    from core.skills.web_search import EnhancedWebSearchSkill, WebSearchInput

    scope = SharedPastScope("reading", "person", "owner")
    store = LocalCorpusStore(tmp_path / "reference.sqlite3")
    store.add_documents([("Moraines", "Glaciers carry debris.", "Geomorphology")])
    monkeypatch.setattr("core.knowledge.local_corpus.get_local_corpus_store", lambda: store)
    bound, problem = bind_registered_inquiry_arguments(
        LocalReferenceSearchSkill, LocalReferenceInput,
        "From your local library, give me 2 entries on saline lakes.", scope=scope,
    )
    assert not problem and bound == {"query": "saline lakes", "limit": 2}
    for request, expected in (
        ("From your local library, give", {}),
        ("Find it in the Geomorphology collection, please.", {"collection": "Geomorphology"}),
        ("Find that in the Geomorphology collection.", {"collection": "Geomorphology"}),
        ("Could you look for that in the Geomorphology collection?", {"collection": "Geomorphology"}),
    ):
        bound, pending = bind_registered_inquiry_arguments(
            LocalReferenceSearchSkill, LocalReferenceInput, request, scope=scope,
        )
        assert bound is None and pending.missing == {"query"} and pending.observed == expected
    bound, problem = bind_registered_inquiry_arguments(
        EnhancedWebSearchSkill, WebSearchInput,
        "From the web, return 3 fresh results for brine channels.", scope=scope,
    )
    assert not problem and bound == {"query": "brine channels", "num_results": 3, "require_uncached": True}
    bound, problem = bind_registered_inquiry_arguments(
        EnhancedWebSearchSkill, WebSearchInput,
        "Find two fresh results on the web about ‘renewal notices at public libraries’.", scope=scope,
    )
    assert not problem and bound == {
        "query": "renewal notices at public libraries", "num_results": 2, "require_uncached": True,
    }
    bound, problem = bind_registered_inquiry_arguments(
        EnhancedWebSearchSkill, WebSearchInput,
        "Give me two recent results from the web about ‘revised ferry timetables’.", scope=scope,
    )
    assert bound is None and "registered source" in problem
    for question in ("Could you look that up on the web?", "Look that up on the web, please."):
        bound, problem = bind_registered_inquiry_arguments(
            EnhancedWebSearchSkill, WebSearchInput, question, scope=scope,
        )
        assert bound is None and problem.missing == {"query"}
    bound, problem = bind_registered_inquiry_arguments(
        LocalReferenceSearchSkill, LocalReferenceInput,
        "Find one entry in the Geomorphology collection on ‘glaciers carrying debris’.", scope=scope,
    )
    assert not problem and bound == {"query": "glaciers carrying debris", "collection": "Geomorphology", "limit": 1}
    for request in (
        "From your local library, give me 2 fresh entries on saline lakes.",
        "From your local library, give me 2 entries on saline lakes and email them.",
        "From your local library, give Alice 2 entries on saline lakes.",
    ):
        bound, _ = bind_registered_inquiry_arguments(LocalReferenceSearchSkill, LocalReferenceInput, request, scope=scope)
        assert bound is None
    bound, problem = bind_registered_inquiry_arguments(
        LocalReferenceSearchSkill, LocalReferenceInput,
        "Give me 2 entries on loans from your local library.", scope=scope,
    )
    assert bound is None and isinstance(problem, InquiryScopeGap)
    assert "part of the topic" in problem.question
    assert dict(problem.retained_settings) == {"limit": 2}


@pytest.mark.parametrize(("said", "topic"), [
    ("Look up online how long an oak takes to grow.", "how long an oak takes to grow"),
    ("Look online for when the spring bulbs bloom.", "when the spring bulbs bloom"),
])
def test_inquiry_medium_can_govern_an_embedded_question(said, topic):
    from core.cognition.inquiry_sources import bind_registered_inquiry_arguments
    from core.skills.web_search import EnhancedWebSearchSkill, WebSearchInput

    bound, problem = bind_registered_inquiry_arguments(
        EnhancedWebSearchSkill, WebSearchInput, said, scope=SharedPastScope("reading", "person", "owner"),
    )
    assert not problem and bound == {"query": topic}


def test_direct_source_object_can_keep_a_collection_even_when_the_topic_is_missing(tmp_path, monkeypatch):
    from core.cognition.invoking_herself import observe_read_arguments
    from core.runtime.pending_arguments import PendingArguments
    from interface.routes.chat_inquiry_clarification import _bound_inquiries

    store = LocalCorpusStore(tmp_path / "reference.sqlite3")
    store.add_documents([("Meadow", "Sedges grow beside ponds.", "Botany Survey")])
    monkeypatch.setattr("core.knowledge.local_corpus.get_local_corpus_store", lambda: store)
    monkeypatch.setattr(
        "core.cognition.inquiry_sources.current_turn_evidence_custody",
        lambda: SimpleNamespace(session_id="reading", admits_current_execution=lambda: True),
    )
    registration = _registration()
    monkeypatch.setattr("interface.routes.chat_inquiry_clarification.discoverable_skills",
                        lambda: {registration.name: registration})
    with bind_shared_past_scope(SharedPastScope("reading", "person", "owner")):
        request = 'Could you search the Botany Survey for “sedges near ponds”?'
        [bound] = _bound_inquiries(request)
        assert bound[0] == registration.name
        assert bound[3:] == ({"collection": "Botany Survey", "query": "sedges near ponds"}, "")
        [counted] = _bound_inquiries(request + " Return two entries.")
        assert counted[3:] == ({"collection": "Botany Survey", "query": "sedges near ponds", "limit": 2}, "")
        [qualified] = _bound_inquiries("In the Botany Survey, find sedges near ponds. Return two entries.")
        assert qualified[3:] == counted[3:]
        arguments, pending = observe_read_arguments(registration, "Could you search the Botany Survey?")
        assert arguments is None and isinstance(pending, PendingArguments)
        assert pending.operation == "search" and pending.missing == {"query"}
        assert pending.observed == {"collection": "Botany Survey"}
        arguments, pending = observe_read_arguments(registration, "Search the Botany Survey. Return two entries.")
        assert arguments is None and isinstance(pending, PendingArguments)
        assert pending.observed == {"collection": "Botany Survey", "limit": 2}
        assert pending.missing == {"query"}
        arguments, pending = observe_read_arguments(
            registration, "Could you search the Botany Survey for me? The topic is still undecided.",
        )
        assert arguments is None and isinstance(pending, PendingArguments)
        assert pending.observed == {"collection": "Botany Survey"}
        forbidden, detail = observe_read_arguments(registration, "Did you search the Botany Survey for sedges?")
        assert forbidden is None and not detail
        arguments, detail = observe_read_arguments(registration, request + " Then read the results aloud.")
        assert arguments is None and detail
        for tail in ("Return two articles.", "Return two entries from the web.",
                     "Return 25 entries.", "Return two entries. Return three entries."):
            arguments, _ = observe_read_arguments(registration, request + " " + tail)
            assert arguments is None


def test_catalog_properties_and_possession_keep_queries_on_the_observed_source(tmp_path, monkeypatch):
    from core.conversation.turn_evidence_custody import bind_turn_evidence_custody
    from core.runtime.pending_arguments import PendingArguments
    from core.skills.web_search import EnhancedWebSearchSkill
    from interface.routes.chat_inquiry_clarification import _bound_inquiries

    store = LocalCorpusStore(tmp_path / "reference.sqlite3")
    store.add_documents([("Tidal marshes", "Cordgrass grows at the edge of estuaries.", "Coastal Records")])
    monkeypatch.setattr("core.knowledge.local_corpus.get_local_corpus_store", lambda: store)
    local = _registration()
    skill = EnhancedWebSearchSkill
    web = SimpleNamespace(name=skill.name, enabled=True, effect_scope="read_only",
                          skill_class=skill, input_model=skill.input_model, schema_def=skill.input_model.model_json_schema())
    catalog = {local.name: local, web.name: web}
    with bind_shared_past_scope(SharedPastScope("reading", "person", "owner")), bind_turn_evidence_custody(
        session_id="reading", turn_id="source-ownership",
    ):
        for question, topic in (
            ("Check my offline reference corpus for coastal peat.", "coastal peat"),
            ("Look in my local reference library for anything on eelgrass.", "eelgrass"),
        ):
            [bound] = _bound_inquiries(question, catalog=catalog)
            assert bound[0] == local.name and bound[3:] == ({"query": topic}, "")
        [bound] = _bound_inquiries("Search my offline references for that.", catalog=catalog)
        assert bound[0] == local.name and bound[3] is None
        pending = bound[4]
        assert isinstance(pending, PendingArguments)
        assert pending.operation == "search" and pending.missing == {"query"} and pending.observed == {}
        [blocked] = _bound_inquiries("Search my encrypted reference library for tidal records.", catalog=catalog)
        assert blocked[0] == local.name and blocked[3] is None
        assert "restriction" in blocked[4]
        [counted] = _bound_inquiries(
            "Find up to 3 local reference entries about eelgrass in the Coastal Records collection.", catalog=catalog,
        )
        assert counted[0] == local.name
        assert counted[3:] == ({"query": "eelgrass", "limit": 3, "collection": "Coastal Records"}, "")
        [unsupported] = _bound_inquiries(
            "Find at least 3 local reference entries about eelgrass in the Coastal Records collection.", catalog=catalog,
        )
        assert unsupported[0] == local.name and unsupported[3] is None


@pytest.mark.parametrize(("said", "topic", "count"), [
    ("Look in your local references for lees stirring and show 2 results", "lees stirring", 2),
    ("Look in your local references for bearing seating and show 3 results", "bearing seating", 3),
    ("Search your library for seed soaking and return 4 entries.", "seed soaking", 4),
    ('Look in your local references for "lees stirring and show 2 results"', "lees stirring and show 2 results", None),
])
def test_result_delivery_binds_outside_the_complete_topic(tmp_path, monkeypatch, said, topic, count):
    from core.cognition.inquiry_sources import bind_registered_inquiry_arguments

    store = LocalCorpusStore(tmp_path / "reference.sqlite3")
    store.add_documents([("Lab Notes", "Retrieved observations and measurements.", "Experiments")])
    monkeypatch.setattr("core.knowledge.local_corpus.get_local_corpus_store", lambda: store)
    expected = {"query": topic}
    if count is not None:
        expected["limit"] = count
    args, gap = bind_registered_inquiry_arguments(
        LocalReferenceSearchSkill, LocalReferenceInput, said, scope=SharedPastScope("reading", "person", "owner"),
    )
    assert args == expected and not gap


def test_topic_recovery_preserves_the_named_source_and_the_whole_request(tmp_path, monkeypatch):
    from core.cognition.registered_inquiries import read_registered_inquiries
    from core.skills.web_search import EnhancedWebSearchSkill, WebSearchInput

    store = LocalCorpusStore(tmp_path / "reference.sqlite3")
    store.add_documents([("Paper", "A reference on preparing rag paper.", "Papermaking")])
    monkeypatch.setattr("core.knowledge.local_corpus.get_local_corpus_store", lambda: store)
    local = _registration()
    web = SimpleNamespace(name=EnhancedWebSearchSkill.name, enabled=True, effect_scope="read_only",
                          skill_class=EnhancedWebSearchSkill, input_model=WebSearchInput,
                          schema_def=WebSearchInput.model_json_schema())
    catalog = {local.name: local, web.name: web}
    monkeypatch.setattr("core.cognition.invoking_herself.discoverable_skills", lambda: catalog)
    scope = SharedPastScope("reading", "person", "owner")

    for said, registration, arguments in (
        ("On the web, look up the oldest intact codex binding in Europe",
         web, {"query": "the oldest intact codex binding in Europe"}),
        ("Check your local library, not the web, for linen thread waxing",
         local, {"query": "linen thread waxing"}),
        ("Check your local library, not the web, for hairspring breathing",
         local, {"query": "hairspring breathing"}),
        ("Look in your local references for rag deckle couching and show 3 results",
         local, {"query": "rag deckle couching", "limit": 3}),
        ("Look in your local references for maple neck arching and show 2 results",
         local, {"query": "maple neck arching", "limit": 2}),
    ):
        [reading] = read_registered_inquiries(said, catalog, scope=scope)
        assert reading[1] is registration and reading[3:] == (arguments, "")

    for said in (
        "On the web, look up the oldest intact codex binding in Europe if I ask again",
        "On the web, look up the oldest intact codex binding in my inbox",
        "On the web, look up the oldest intact codex binding in the Papermaking collection",
        "Check your local library, not the local library, for linen thread waxing",
        "Check your local library, not the local library, for hairspring breathing",
        "Check your local library, not the web, for hairspring breathing and email the results",
        "Look in your local references for rag deckle couching and email 3 results",
        "Look in your local references for maple neck arching if the files exist and show 2 results",
        "Look in your local references for maple neck arching and send 2 results to Alice",
        "Look in your local references for bearing seating if the press fails",
    ):
        assert all(reading[3] is None for reading in read_registered_inquiries(said, catalog, scope=scope)), said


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
    assert receipt["candidates"] == sorted(registrations)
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
    ("In the Watershed Atlas, search for sediment transport.", {"query": "sediment transport", "collection": "Watershed Atlas"}),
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


def test_the_same_source_reference_is_parsed_once_for_the_entire_catalog(monkeypatch):
    from core.cognition import inquiry_sources
    from core.runtime.inquiry_source_contract import InquirySource

    parsed = []
    parse = inquiry_sources.parse

    def observe(text, *how):
        parsed.append(text)
        return parse(text, *how)

    monkeypatch.setattr(inquiry_sources, "parse", observe)
    catalog = [InquirySource("local_corpus", f"Shelf {index}", "local_corpus:collection_metadata",
                             (("collection", f"Shelf {index}"),)) for index in range(512)]
    wanted = InquirySource("local_corpus", "Watershed Atlas", "local_corpus:collection_metadata",
                           (("collection", "Watershed Atlas"),))
    competing = InquirySource("local_corpus", "Watershed Atlas collection", "local_corpus:documents", available=False)
    catalog.extend((wanted, competing))

    assert inquiry_sources._matching_sources("Watershed Atlas collection", catalog) == {wanted, competing}
    # Each text is parsed once, however many sources the catalog holds: as many parses as for the two that match.
    assert parsed and len(parsed) == len(set(parsed))
    with_the_catalog, parsed[:] = list(parsed), []
    assert inquiry_sources._matching_sources("Watershed Atlas collection", [wanted, competing]) == {wanted, competing}
    assert len(with_the_catalog) == len(parsed)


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
    "Look up sediment transport in the local reference library. Don't search the web.",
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


@pytest.mark.asyncio
async def test_unresolved_addressed_http_method_never_uses_web_prefetch(monkeypatch):
    from interface.routes import chat_desktop_evidence as desktop

    monkeypatch.setattr(desktop._chat_desktop_objective, "_a_page_she_read_awaits_her_answer", lambda: False)
    monkeypatch.setattr(desktop, "is_done_and_not_said", lambda _: False)
    monkeypatch.setattr(desktop, "_should_collect_desktop_required_search_evidence",
                        lambda _: pytest.fail("an explicit HTTP operation reached web prefetch"))
    said = "Issue a HEAD request to https://example.org/observations with the settings I mentioned."
    assert await desktop._what_the_world_says_for_the_turn(said, said, session_id="turn-work") == (None, said)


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
        named, detail = bind_observed_read_arguments(canonical, f"Run a web search for `{topic}`.")
        assert named is not None and named["query"] == topic and not detail
        counted, detail = bind_observed_read_arguments(
            canonical, f"Find three articles on the web about `{topic}`.",
        )
        assert counted is not None and counted["query"] == topic and counted["num_results"] == 3 and not detail


@pytest.mark.parametrize(("said", "query", "require_uncached"), [
    ("Search the internet for alpine soil profiles, fresh results, not cached", "alpine soil profiles", True),
    ("Search the web for thermal insulation. Return fresh results, not cached results.", "thermal insulation", True),
    ("Search the web for ice lenses and return fresh results", "ice lenses", True),
    ("Search the web for fresh herbs", "fresh herbs", False),
    ("Search the web for cached maps", "cached maps", False),
])
def test_result_acquisition_conditions_are_outside_the_inquiry_topic(said, query, require_uncached):
    from core.cognition.inquiry_sources import bind_registered_inquiry_arguments
    from core.skills.web_search import EnhancedWebSearchSkill, WebSearchInput

    arguments, problem = bind_registered_inquiry_arguments(
        EnhancedWebSearchSkill, WebSearchInput, said, scope=SharedPastScope("reading", "person", "owner"),
    )
    assert not problem and arguments is not None
    assert arguments == {"query": query, **({"require_uncached": True} if require_uncached else {})}


def test_counted_inquiry_keeps_the_full_predicate_complement():
    from core.cognition.inquiry_sources import bind_registered_inquiry_arguments
    from core.skills.web_search import EnhancedWebSearchSkill, WebSearchInput

    scope = SharedPastScope("reading", "person", "owner")
    bound, problem = bind_registered_inquiry_arguments(
        EnhancedWebSearchSkill, WebSearchInput,
        "Find 5 web results on why salt crystals grow large", scope=scope,
    )
    assert not problem and bound == {"query": "why salt crystals grow large", "num_results": 5}
    bound, _ = bind_registered_inquiry_arguments(
        EnhancedWebSearchSkill, WebSearchInput,
        "Find 5 web results on why salt crystals grow large and then email them", scope=scope,
    )
    assert bound is None


def test_a_source_exclusion_cannot_change_or_widen_the_catalog(tmp_path, monkeypatch):
    from core.cognition.inquiry_sources import bind_registered_inquiry_arguments
    from core.skills.web_search import EnhancedWebSearchSkill, WebSearchInput

    store = LocalCorpusStore(tmp_path / "reference.sqlite3")
    store.add_documents([("Shale", "Shale is a sedimentary rock.", "Geology Survey")])
    monkeypatch.setattr("core.knowledge.local_corpus.get_local_corpus_store", lambda: store)
    web = SimpleNamespace(name=EnhancedWebSearchSkill.name, enabled=True, skill_class=EnhancedWebSearchSkill,
                          input_model=WebSearchInput)
    local = _registration()
    monkeypatch.setattr("core.cognition.invoking_herself.discoverable_skills",
                        lambda: {web.name: web, local.name: local})
    scope = SharedPastScope("reading", "person", "owner")
    for alternative in ("the internet", "the local library", "the archive"):
        request = f"Check your local library, not {alternative}, for sedimentary strata."
        bound, detail = bind_registered_inquiry_arguments(LocalReferenceSearchSkill, LocalReferenceInput,
                                                          request, scope=scope)
        if alternative == "the internet":
            assert not detail and bound == {"query": "sedimentary strata"}
        else:
            assert bound is None and detail
        assert bind_registered_inquiry_arguments(EnhancedWebSearchSkill, WebSearchInput, request, scope=scope)[0] is None


def test_interrogative_reattachment_keeps_the_count_source_and_question_span():
    from core.cognition.inquiry_sources import bind_registered_inquiry_arguments
    from core.skills.web_search import EnhancedWebSearchSkill, WebSearchInput

    scope = SharedPastScope("reading", "person", "owner")
    topic = "why bioluminescent plankton glow at night"
    arguments, detail = bind_registered_inquiry_arguments(
        EnhancedWebSearchSkill, WebSearchInput, f"Find 6 web results on {topic}", scope=scope,
    )
    assert not detail and arguments == {"query": topic, "num_results": 6}
    arguments, _ = bind_registered_inquiry_arguments(
        EnhancedWebSearchSkill, WebSearchInput, f"Find 6 web results on {topic} and then email them", scope=scope,
    )
    assert arguments is None


def test_delivering_results_with_source_links_uses_the_registered_output_contract():
    from core.cognition.inquiry_sources import bind_registered_inquiry_arguments
    from core.skills.web_search import EnhancedWebSearchSkill, WebSearchInput

    scope = SharedPastScope("reading", "person", "owner")
    requests = [
        ("Search the web for the latest NASA science news and tell me one result with its source link.",
         "the latest NASA science news", 1),
        ("Search the web for satellite mapping and give me two articles with their links.",
         "satellite mapping", 2),
    ]
    for request, topic, count in requests:
        result, problem = bind_registered_inquiry_arguments(EnhancedWebSearchSkill, WebSearchInput, request, scope=scope)
        assert not problem
        assert result == {"query": topic, "num_results": count}

    for change in ("tell them", "send me", "tell me one result with my link", "tell me one result with its price"):
        request = requests[0][0].split(" and ")[0] + " and " + (
            change if "one result" in change else change + " one result with its source link"
        )
        result, _ = bind_registered_inquiry_arguments(EnhancedWebSearchSkill, WebSearchInput, request, scope=scope)
        assert result is None


@pytest.mark.asyncio
async def test_inquiry_followup_repeats_the_delivered_observation_without_a_new_search(monkeypatch):
    import json
    from hashlib import sha256

    from core.conversation.turn_evidence_custody import bind_turn_evidence_custody
    from core.runtime.turn_outcome import TurnOutcome, bind_turn
    from core.utils.injected_blocks import stamp_runtime_payload
    from interface.routes import chat_inquiry_clarification as route, chat_memory_state, chat_preflight

    answer = "From the web\n\n[Waterfowl survey](https://example.org/survey)"
    digest = sha256(answer.encode()).hexdigest()
    prior = stamp_runtime_payload({
        "session_id": "inquiry-replay", "exchange_id": "earlier-exchange", "delivery_turn_id": "earlier-turn",
        "aura": answer, "delivered_response_sha256": digest,
        "inquiry_binding": {"capability": "web_search", "binding": {},
                            "observation_delivery": {"status": "bound_inquiry_observed", "answer_sha256": digest}},
    })
    seen = []

    async def read_history(**kwargs):
        assert kwargs["session_id"] == "inquiry-replay" and kwargs["allow_cross_session"] is False
        return [prior]

    async def never_rerun(*args, **kwargs):
        pytest.fail("A findings follow-up cannot dispatch another web search")

    async def log(said, text, **kwargs):
        seen.append((said, text, kwargs["exchange_metadata"]))

    monkeypatch.setattr(chat_memory_state, "_recent_completed_conversation_exchanges", read_history)
    monkeypatch.setattr(chat_preflight, "_log_exchange", log)
    monkeypatch.setattr(route, "execute_bound_inquiry", never_rerun)
    scope = SharedPastScope("inquiry-replay", "reader", "owner")
    with bind_shared_past_scope(scope), bind_turn(TurnOutcome()) as turn, bind_turn_evidence_custody(
        session_id=scope.session_id, turn_id=turn.turn_id,
    ):
        response = await route.run_bound_inquiry("What did you find?", bound=[])
        body = json.loads(response.body)
        assert body["status"] == "bound_inquiry_delivery_replayed"
        assert body["response"] == answer
        assert any(row["kind"] == "inquiry_delivery_replayed" for row in turn.receipts())
    assert seen == [("What did you find?", answer, {"inquiry_binding": prior["inquiry_binding"]})]

    assert route._previous_inquiry_delivery(prior, "different-session") is None
    assert route._previous_inquiry_delivery({**prior, "aura": "Different response"}, "inquiry-replay") is None
    assert route._previous_inquiry_delivery({**prior, "delivery_turn_id": ""}, "inquiry-replay") is None
    absent = {key: value for key, value in prior.items() if key != "inquiry_binding"}
    assert route._previous_inquiry_delivery(absent, "inquiry-replay") is None

@pytest.mark.parametrize(("query", "dated"), [
    ("the latest NASA science news", True), ("recent botanical reports", True),
    ("the most recent articles on peat", True), ("newest bulletins from the port", True),
    ("news about recent trials", False), ("reports on the latest bearings", False),
    ("the latest version of a report", True), ("news about static pressure", False),
])
def test_publication_order_belongs_to_the_requested_object(query, dated):
    from core.language.stated_window import requests_recent_subject

    assert requests_recent_subject(query) is dated


@pytest.mark.parametrize(("words", "topic", "fresh"), [
    ("Find one fresh result on the web about ‘Voyager 1 mission status’.", "Voyager 1 mission status", True),
    ("Find one result on the web about Mars exploration.", "Mars exploration", False),
    ("Find one article from the internet on tidal energy.", "tidal energy", False),
    ("Find an article on the web about the internet.", "the internet", False),
    ("Find one result on the web about ‘messages from the archive’.", "messages from the archive", False),
    ("Find one article on the web about the history of amber in Europe.", "the history of amber in Europe", False),
])
def test_topic_attached_to_collection_needs_one_complete_assignment(words, topic, fresh):
    from core.cognition.inquiry_sources import bind_registered_inquiry_arguments
    from core.skills.web_search import EnhancedWebSearchSkill, WebSearchInput

    scope = SharedPastScope("reading", "person", "owner")
    bound, gap = bind_registered_inquiry_arguments(
        EnhancedWebSearchSkill, WebSearchInput, words, scope=scope, allow_default_source=False,
    )
    expected = {"query": topic, "num_results": 1}
    if fresh:
        expected["require_uncached"] = True
    assert not gap and bound == expected


@pytest.mark.parametrize("words", [
    "Find one result on the private web about mining.",
    "Find one result on the web about lunar eclipses if I ask again.",
    "Find one result on the web about sand in my local library.",
    "Find one article on the web about stone carving from the museum.",
    "Find one result on the web about ‘water’ and ‘soil’.",
    "Find one result on the web about sediment and email it to someone.",
    "Do not find one result on the web about ‘rainwater’.",
])
def test_topic_attachment_cannot_hide_another_constraint(words):
    from core.cognition.inquiry_sources import bind_registered_inquiry_arguments
    from core.skills.web_search import EnhancedWebSearchSkill, WebSearchInput

    scope = SharedPastScope("reading", "person", "owner")
    bound, _ = bind_registered_inquiry_arguments(EnhancedWebSearchSkill, WebSearchInput, words, scope=scope)
    assert bound is None
