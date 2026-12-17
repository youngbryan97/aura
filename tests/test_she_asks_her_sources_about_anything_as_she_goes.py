"""Whatever she does not understand she may ask her sources about as she goes; what they say informs, and her whole mind
decides (core/cognition/asking_her_sources.py).

Bryan, 29 November 2026: "she should be able to ping all for general understandings of things and descriptions and
rules and strategies etc. even as she's in the middle of a task"; "i think we can do better than key-word matching";
"her model and web search dont decide ... they only inform ... The combined MIND decides".
"""
from __future__ import annotations

import asyncio
import sqlite3
import time

import pytest

import core.cognition.a_decision_asked_of_her_mind as mind
import core.cognition.asking_her_sources as sources
from core.cognition.a_decision_asked_of_her_mind import Asked, ask_her_mind
from core.cognition.asking_her_sources import LIBRARY, MEMORY, MODEL, WEB, Told, asked, told_about, wonder

pytestmark = pytest.mark.unit


@pytest.fixture
def her_sources(monkeypatch):
    """Evidence sources that record each lookup."""
    heard: list[tuple[str, str]] = []

    def source(name: str, says: str):
        async def answer(question, about):
            heard.append((name, question))
            return [Told(question, name, f"{name}'s answer", says, time.time())]
        return answer

    monkeypatch.setattr(sources, "_ASKS", {LIBRARY: source(LIBRARY, "An encyclopedia says this."),
                                           MEMORY: source(MEMORY, "She remembers this."),
                                           MODEL: source(MODEL, "Her model says this."),
                                           WEB: source(WEB, "A page says this.")})
    return heard


def test_a_question_collects_evidence_in_source_order_and_keeps_provenance(her_sources) -> None:
    told = asyncio.run(asked("What is a fork in a board game?"))
    assert [t.source for t in told] == [WEB, LIBRARY, MEMORY]
    assert [name for name, _q in her_sources] == [WEB, LIBRARY, MEMORY]
    assert [t.words for t in told_about("What is a fork in a board game?")] == [t.words for t in told]
    # Asked again, it is what she was told before: no source is asked a second time.
    asyncio.run(asked("What is a fork in a board game?"))
    assert len(her_sources) == 3


def test_a_source_that_does_not_answer_in_its_time_or_breaks_holds_nothing_up(her_sources, monkeypatch) -> None:
    async def slow(question, about):
        await asyncio.sleep(5)
        return []

    async def broken(question, about):
        raise RuntimeError("the lane is away")

    monkeypatch.setitem(sources._ASKS, WEB, slow)
    monkeypatch.setitem(sources._ASKS, LIBRARY, broken)
    monkeypatch.setitem(sources.WITHIN_S, WEB, 0.05)
    told = asyncio.run(asked("What does en passant mean?"))
    assert [t.source for t in told] == [MEMORY]


def test_a_narrower_cached_lookup_cannot_satisfy_a_broader_one(her_sources) -> None:
    question = "Why does the sky look red at sunset?"
    assert [t.source for t in asyncio.run(asked(question, sources=(LIBRARY,)))] == [LIBRARY]
    assert [t.source for t in asyncio.run(asked(question))] == [WEB, LIBRARY, MEMORY]
    assert [name for name, _q in her_sources] == [LIBRARY, WEB, LIBRARY, MEMORY]
    assert [t.source for t in asyncio.run(asked(question, sources=(MEMORY, MODEL)))] == [MEMORY]
    assert [name for name, _q in her_sources] == [LIBRARY, WEB, LIBRARY, MEMORY]


def test_historical_model_words_are_excluded_from_retrieval(her_sources) -> None:
    question = "What causes a tide?"
    sources._kept(lambda record: {**record, "questions": [{
        "question": question, "sources": [MODEL],
        "told": [{"question": question, "source": MODEL, "where": "model", "words": "A draft", "at": 0.0}],
    }]})
    assert told_about(question) == []
    assert [t.source for t in asyncio.run(asked(question))] == [WEB, LIBRARY, MEMORY]


def test_unscoped_historical_memory_is_refreshed_through_shared_recall(her_sources, monkeypatch) -> None:
    from core.container import ServiceContainer
    from types import SimpleNamespace

    question = "What grows in a salt marsh?"
    sources._kept(lambda record: {**record, "questions": [{
        "question": question, "sources": [MEMORY],
        "told": [{"question": question, "source": MEMORY, "where": "memory", "words": "Private", "at": 0.0}],
    }]})
    assert told_about(question, sources=(MEMORY,)) == []

    async def search(query, *, limit, shared_only):
        assert query == question and limit == sources.OF_EACH and shared_only is True
        return [{"id": "marsh", "content": "Salt marshes can support cordgrass."}]

    monkeypatch.delitem(sources._ASKS, MEMORY)
    monkeypatch.setattr(ServiceContainer, "get", classmethod(
        lambda cls, name, default=None: SimpleNamespace(search=search) if name == "memory_facade" else default,
    ))
    evidence = asyncio.run(asked(question, sources=(MEMORY,)))
    assert [row.where for row in evidence] == ["marsh"]
    assert told_about(question, sources=(MEMORY,)) == evidence


def test_a_question_asked_in_other_words_is_found_by_meaning_or_not_at_all(monkeypatch) -> None:
    """Found again by her encoder's nearest kept question where it stands out from the rest, never by shared words."""
    import numpy as np

    import core.cognition.evidence_relevance as relevance

    kept = [f"question {i}" for i in range(12)]
    sources._kept(lambda record: {**record, "questions": [
        {"question": q, "schema": sources._SOURCE_SCHEMA,
         "told": [{"question": q, "source": WEB, "where": "w", "words": f"answer {i}", "at": 0.0}]}
        for i, q in enumerate(kept)]})
    rng = np.random.default_rng(0)
    base = rng.standard_normal((12, 16))

    def vectors(texts):
        if texts[0] == "the same as question 3, said otherwise":
            return [base[3] + 0.01 * rng.standard_normal(16), *base]
        return [rng.standard_normal(16), *base]

    monkeypatch.setattr(relevance, "vectors_if_ready", vectors)
    assert [t.words for t in told_about("the same as question 3, said otherwise")] == ["answer 3"]
    assert told_about("something nobody asked") == []


def test_she_wonders_only_inside_her_running_mind_and_one_question_at_a_time(her_sources, monkeypatch) -> None:
    from core.container import ServiceContainer

    assert wonder("What is a pin?") is False  # off her loop

    async def without_her_workspace() -> bool:
        return wonder("What is a pin?")

    monkeypatch.setattr(ServiceContainer, "get", classmethod(lambda cls, name, default=None: default))
    assert asyncio.run(without_her_workspace()) is False

    monkeypatch.setattr(ServiceContainer, "get",
                        classmethod(lambda cls, name, default=None: object() if name == "global_workspace" else default))

    async def in_her_mind() -> tuple[bool, bool, list[Told]]:
        finished = asyncio.Event()
        original = sources._publish

        def publish(kind, payload):
            original(kind, payload)
            if kind == "asked" and payload.get("question") == "What is a pin?":
                finished.set()

        monkeypatch.setattr(sources, "_publish", publish)
        first = wonder("What is a pin?")
        second = wonder("What is a skewer?")  # another is out: it comes again if it still matters
        await asyncio.wait_for(finished.wait(), timeout=5)
        return first, second, told_about("What is a pin?")

    first, second, told = asyncio.run(in_her_mind())
    assert first is True and second is False and [t.source for t in told] == [WEB, LIBRARY, MEMORY]


def test_an_open_decision_gets_local_context_without_a_model_vote(her_sources, monkeypatch) -> None:
    async def unexpected_model(*args, **kwargs):
        pytest.fail("Option evaluation must never ask the language model")

    monkeypatch.setattr("core.rebuilding.her_model.ask_her_model", unexpected_model)
    monkeypatch.setattr(mind, "_ANSWERERS", {})
    kind = "which control leads on"
    decision = Asked(kind, ("Cancel", "Continue"), key="demo|proceed", situation={"document": "Private budget"})
    identity = sources._identity(decision)
    sources._kept(lambda record: {**record, "choices": {identity: {"does": "Cancel", "does_not": ["Continue"]}}})
    published = []
    monkeypatch.setattr(sources, "_publish", lambda name, payload: published.append((name, payload)))
    pending = []

    def schedule(identity, run, label):
        pending.append(run)
        return True

    monkeypatch.setattr(sources, "_set_going", schedule)
    first = asyncio.run(ask_her_mind(decision))
    assert first.chosen is None and len(pending) == 1
    asyncio.run(pending.pop()())
    assert her_sources == [(LIBRARY, "document Private budget"), (MEMORY, "document Private budget")]
    name, payload = published.pop()
    assert name == "decision context" and payload["decision_id"] == decision.id
    assert [answer["source"] for answer in payload["found"]] == [LIBRARY, MEMORY]
    assert [item["status"] for item in payload["attempts"]] == ["complete", "complete"]
    second = asyncio.run(ask_her_mind(decision))
    assert second.chosen is None and not second.answers and not pending
    assert [read.source for read in second.asked.source_reads] == [LIBRARY, MEMORY]

    @mind.answers("observed control effects", kinds=(kind,))
    def observed(asked):
        assert [read.source for read in asked.source_reads if read.told] == [LIBRARY, MEMORY]
        return mind.Answer("observed control effects", {"Continue": 0.4})

    assert asyncio.run(ask_her_mind(decision)).chosen == "Continue"


def test_an_explicit_public_question_is_the_only_part_sent_outside(her_sources, monkeypatch) -> None:
    decision = Asked("which explanation fits", ("A", "B"), situation={"private": "Account details"},
                     public_context_question="How does invoice numbering work?")
    local, public = sources._choice_questions(decision)
    asyncio.run(sources._collect_choice_context(decision, local, public))
    assert her_sources == [(WEB, decision.public_context_question),
                           (LIBRARY, "private Account details"), (MEMORY, "private Account details")]


def test_decision_context_retry_keeps_completed_reads_and_their_original_scope(her_sources, monkeypatch):
    decision = Asked("which procedure fits", ("A", "B"), situation={"private": "reference X"},
                     public_context_question="How do numbered references work?")
    online = sources._ASKS[WEB]

    async def offline(*_):
        raise OSError("connection unavailable")

    monkeypatch.setitem(sources._ASKS, WEB, offline)
    local, public = sources._choice_questions(decision)
    asyncio.run(sources._collect_choice_context(decision, local, public))
    first = sources._decision_context(sources._identity(decision), local, public)
    assert not first["complete"]

    monkeypatch.setitem(sources._ASKS, WEB, online)
    asyncio.run(sources._collect_choice_context(decision, local, public))
    second = sources._decision_context(sources._identity(decision), local, public)
    assert second["complete"]
    assert second["found"][1:] == first["found"]
    assert her_sources == [(LIBRARY, "private reference X"), (MEMORY, "private reference X"), (WEB, public)]


def test_reconsidering_a_decision_does_not_inherit_other_queries_or_caller_receipts(her_sources):
    from dataclasses import replace

    decision = Asked("which procedure fits", ("A", "B"), key="same work",
                     situation={"private": "reference X"})
    asyncio.run(sources._collect_choice_context(decision, *sources._choice_questions(decision)))
    retained = asyncio.run(ask_her_mind(decision)).asked.source_reads
    assert [read.source for read in retained] == [LIBRARY, MEMORY]

    changed = replace(decision, situation={"private": "reference Y"}, source_reads=retained)
    assert asyncio.run(ask_her_mind(changed)).asked.source_reads == ()
    unscoped = replace(decision, asks_her_sources=False, source_reads=retained)
    assert asyncio.run(ask_her_mind(unscoped)).asked.source_reads == ()


def test_decision_context_distinguishes_alternatives_and_preserves_previous_receipts(her_sources):
    from dataclasses import replace

    decision = Asked("which source explains it", ("A", "B"), key="same work",
                     local_context_question="Which deadline did the note name?",
                     situation={"private": "Other context"})
    asyncio.run(sources._collect_choice_context(decision, *sources._choice_questions(decision)))
    original = sources.decision_source_reads(decision)
    assert [told.question for read in original for told in read.told] == [decision.local_context_question] * 2
    reordered = replace(decision, options=("B", "A"))
    assert sources.decision_source_reads(reordered) == original

    changed = replace(decision, options=("A", "C"))
    assert sources.decision_source_reads(changed) == ()
    asyncio.run(sources._collect_choice_context(changed, *sources._choice_questions(changed)))
    assert sources.decision_source_reads(changed)
    assert sources.decision_source_reads(decision) == original


def test_a_source_cannot_attach_a_passage_to_a_different_question(her_sources, monkeypatch):
    async def wrong_question(question, _about):
        return [Told("Another question", LIBRARY, "somewhere", "some words", 42.0)]

    monkeypatch.setitem(sources._ASKS, LIBRARY, wrong_question)
    assert asyncio.run(asked("The current question", sources=(LIBRARY,))) == []
    (row,) = sources._recalled()["questions"]
    assert row["sources"] == [] and row["readings"][0]["status"] == "unavailable"


def test_local_sources_can_finish_while_the_web_is_waiting(her_sources, monkeypatch):
    original = sources._ASKS[WEB]

    async def run():
        local_has_run = asyncio.Event()
        library = sources._ASKS[LIBRARY]

        async def web(*args):
            await asyncio.wait_for(local_has_run.wait(), timeout=1)
            return await original(*args)

        async def local(*args):
            result = await library(*args)
            local_has_run.set()
            return result

        monkeypatch.setitem(sources._ASKS, WEB, web)
        monkeypatch.setitem(sources._ASKS, LIBRARY, local)
        return await asked("Which paths are publicly accessible?")

    assert [piece.source for piece in asyncio.run(run())] == [WEB, LIBRARY, MEMORY]


def test_an_empty_source_lookup_retries_after_the_cooldown(her_sources, monkeypatch) -> None:
    decision = Asked("which meaning fits", ("A", "B"), situation={"topic": "botany"})
    now = [1000.0]
    monkeypatch.setattr(sources.time, "time", lambda: now[0])
    monkeypatch.setattr(sources, "_set_going", lambda *_: True)

    async def unavailable(*_):
        return []

    monkeypatch.setitem(sources._ASKS, MEMORY, unavailable)
    monkeypatch.setitem(sources._ASKS, LIBRARY, unavailable)
    asyncio.run(sources._collect_choice_context(decision, *sources._choice_questions(decision)))
    assert not sources.wonder_about_a_choice(decision)
    now[0] += sources._EMPTY_RETRY_S
    assert sources.wonder_about_a_choice(decision)


@pytest.mark.parametrize(("failed_source", "failure"), [(WEB, OSError), (LIBRARY, sqlite3.OperationalError)])
def test_only_failed_sources_are_retried_on_an_identical_lookup(her_sources, monkeypatch, failed_source, failure):
    ready = False
    original = sources._ASKS[failed_source]

    async def sometimes_unavailable(question, about):
        if not ready:
            raise failure("temporarily unavailable")
        return await original(question, about)

    monkeypatch.setitem(sources._ASKS, failed_source, sometimes_unavailable)
    question = "How does longshore drift form?"
    other_sources = [source for source in (WEB, LIBRARY, MEMORY) if source != failed_source]
    first = asyncio.run(asked(question))
    assert [piece.source for piece in first] == other_sources
    assert told_about(question, require_coverage=True) == []
    ready = True
    second = asyncio.run(asked(question))
    assert [piece.source for piece in second] == [WEB, LIBRARY, MEMORY]
    assert [name for name, _ in her_sources] == [*other_sources, failed_source]
    assert told_about(question, require_coverage=True) == second


def test_unavailable_browser_and_corpus_are_retried_through_their_adapters(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from core.epistemics.what_she_has_verified import source_text_digest
    from core.knowledge.local_corpus import LocalCorpusStore
    from core.search.research_pipeline import ResearchSearchPipeline, SearchArtifactStore

    question = "photosynthesis"
    store = LocalCorpusStore(tmp_path / "library.db")
    monkeypatch.setattr("core.knowledge.local_corpus.get_local_corpus_store", lambda: store)
    web_rows = []
    web_calls = []

    async def search(queries, **kwargs):
        web_calls.extend(queries)
        return {question: web_rows}

    material = "Plants capture energy through photosynthesis. " * 8
    page_status = 503
    fetched = []
    address = "https://example.org/biology"
    resolved = "https://example.org/plants"
    mirror = "https://example.com/mirror"
    canonical = "https://example.net/original-publication"

    def get(method, url, **kwargs):
        assert method == "GET" and kwargs["public_network_only"] and kwargs["read_only"]
        fetched.append(url)
        return {"ok": page_status == 200, "status_code": page_status, "url": resolved if url == address else url,
                "content": (f'<html><head><link rel="canonical" href="{canonical}#part"></head>'
                            f"<body><p>{material}</p></body></html>").encode()}

    pipeline_class = ResearchSearchPipeline
    monkeypatch.setattr("core.search.research_pipeline.ResearchSearchPipeline",
                        lambda: pipeline_class(SearchArtifactStore(tmp_path / "web.jsonl")))
    monkeypatch.setattr("core.search.research_pipeline.get_network_gateway", lambda: SimpleNamespace(request=get))
    monkeypatch.setattr("core.search.engines_in_her_browser.search_in_her_browser", search)
    sources._kept(lambda record: {**record, "questions": [{
        "schema": "aura.source_lookup.v3", "question": question, "query_scope": sources._query_scope(""),
        "requested_sources": [WEB, LIBRARY], "sources": [WEB, LIBRARY], "told": [],
        "readings": [{"source": name, "status": "empty", "at": 0.0} for name in (WEB, LIBRARY)],
    }]})
    assert asyncio.run(asked(question, sources=(WEB, LIBRARY))) == []
    receipt = sources._recalled()["questions"][-1]
    assert receipt["sources"] == []
    assert [read["status"] for read in receipt["readings"]] == ["unavailable", "unavailable"]

    web_rows.append((address, "Plant energy", "This claim appears on the search page only."))
    store.add_documents([("Plant energy", "Plants capture energy through photosynthesis.", "wikipedia")])
    assert [item.source for item in asyncio.run(asked(question, sources=(WEB, LIBRARY)))] == [LIBRARY]
    assert told_about(question, require_coverage=True, sources=(WEB, LIBRARY)) == []

    page_status = 200
    web_rows.append((mirror, "Plant energy copy", "A different search snippet."))
    web, library = asyncio.run(asked(question, sources=(WEB, LIBRARY)))
    assert (web.source, library.source) == (WEB, LIBRARY)
    assert web.address == resolved
    assert web.canonical_url == canonical
    assert web.related_urls == (address, mirror)
    assert "Plants capture energy" in web.words and "search page only" not in web.words
    assert web.material_digest == source_text_digest(material)
    assert library.address.startswith("library:document/")
    assert library.material_digest == source_text_digest("Plants capture energy through photosynthesis.")
    assert told_about(question, require_coverage=True, sources=(WEB, LIBRARY)) == [web, library]
    assert web_calls == [question, question, question]
    assert fetched[0] == address and sorted(fetched[1:]) == sorted([address, mirror])


@pytest.mark.asyncio
async def test_a_relevant_quotation_remains_display_evidence_without_becoming_an_assertion(monkeypatch):
    from types import SimpleNamespace

    from core.epistemics.checked_answer import checked_passage_answer

    claim = "Subtraction is an addition."
    text = f'The error was “\n{claim}\nRepeated in several editions.”\nSubtraction is an operation.'
    now = time.time()
    pages = [
        SimpleNamespace(text=text, title="History", url="https://www.nasa.gov/teaching", resolved_url="", fetched_at=now),
        SimpleNamespace(text=text + " Exercises follow.", title="Textbook", url="https://www.britannica.com/topic/math",
                        resolved_url="", fetched_at=now),
    ]

    async def read(_results):
        return pages

    def embedding(items):
        return [[1.0, 0.0], *([1.0, 0.0] if item == claim else [0.0, 1.0] for item in items[1:])]

    monkeypatch.setattr("core.search.pages_read_whole.pages_from_browser_results", read)
    monkeypatch.setattr("core.language.learned_matcher.embed_sentences", embedding)
    observed = await sources._read_web_pages(claim, "", [(page.url, page.title, "") for page in pages])
    assert len(observed) == 2
    assert all(row.words.startswith(claim) for row in observed)
    readings = [await sources._publication_of(row) for row in observed]
    assert all(row is not None and row.excerpt.startswith("Subtraction is an operation.") for row in readings)
    assert checked_passage_answer(claim, readings) is None


def test_a_corpus_hit_without_readable_material_is_retried(tmp_path, monkeypatch):
    from core.knowledge.local_corpus import LocalCorpusStore

    store = LocalCorpusStore(tmp_path / "library.db")
    question = "When does common ragwort flower?"
    store.add_documents([("Common ragwort", "Common ragwort flowers in summer.", "wikipedia")])
    monkeypatch.setattr("core.knowledge.local_corpus.get_local_corpus_store", lambda: store)
    read = store.body
    monkeypatch.setattr(store, "body", lambda *_args, **_kwargs: "")
    assert asyncio.run(asked(question, sources=(LIBRARY,))) == []
    monkeypatch.setattr(store, "body", read)
    result, = asyncio.run(asked(question, sources=(LIBRARY,)))
    assert "ragwort flowers" in result.words and result.material_digest


def test_historical_web_snippets_are_refetched_while_independent_local_reads_are_reused(her_sources):
    question = "Where do puffins nest?"
    original = [Told(question, WEB, "search page", "A search snippet.", 1.0),
                Told(question, LIBRARY, "encyclopedia", "A retained passage.", 1.0)]
    sources._kept(lambda record: {**record, "questions": [{
        "schema": "aura.source_lookup.v4", "question": question, "query_scope": sources._query_scope(""),
        "requested_sources": [WEB, LIBRARY], "sources": [WEB, LIBRARY],
        "told": [vars(item) for item in original],
        "readings": [{"source": name, "status": "complete", "at": 1.0} for name in (WEB, LIBRARY)],
    }]})
    assert told_about(question, sources=(WEB, LIBRARY)) == original[1:]
    assert told_about(question, sources=(WEB, LIBRARY), require_coverage=True) == []
    refreshed = asyncio.run(asked(question, sources=(WEB, LIBRARY)))
    assert [item.source for item in refreshed] == [WEB, LIBRARY]
    assert refreshed[1] == original[1] and her_sources == [(WEB, question)]


def test_same_question_in_a_different_context_does_not_reuse_a_lookup(her_sources):
    question = "What pressure should it hold?"
    asyncio.run(asked(question, about="a bicycle tire", sources=(LIBRARY,)))
    asyncio.run(asked(question, about="a boiler rating", sources=(LIBRARY,)))
    assert her_sources == [(LIBRARY, question), (LIBRARY, question)]
    assert told_about(question, sources=(LIBRARY,), exact=True) == []


def test_simultaneous_requests_share_one_source_read_even_after_a_waiter_leaves(her_sources, monkeypatch):
    original = sources._ASKS[LIBRARY]
    entered: list[str] = []

    async def run():
        release = asyncio.Event()
        began = asyncio.Event()

        async def slow(question, about):
            entered.append(question)
            began.set()
            await release.wait()
            return await original(question, about)

        monkeypatch.setitem(sources._ASKS, LIBRARY, slow)
        question = "What do lysozymes do?"
        first = asyncio.create_task(asked(question, sources=(LIBRARY,)))
        await began.wait()
        second = asyncio.create_task(asked(question, sources=(LIBRARY,)))
        first.cancel()
        await asyncio.gather(first, return_exceptions=True)
        release.set()
        return await second

    assert len(asyncio.run(run())) == 1
    assert entered == ["What do lysozymes do?"]
