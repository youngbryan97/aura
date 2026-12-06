"""A kept web search is titled by the pages it read, never by the words it was asked (U07, attribution).

LIVE 19 November 2026, typed into her window after a restart: asked "What is the locker code for the Brimvaltor
depot?", she answered 6182, which she had been told before the restart, and gave a game guide on polygon.com as its
source. Earlier that evening a search had run on "Please remember this for later: the locker code for the Brimvaltor
depot is 6182", and her research pipeline kept it in her corpus titled by that query, beside the pages it read. Read
back, the person's own words stood as the title of a page. Nine kept searches were titled that way, all from requests to
remember. A kept search is now read back titled by the pages it cites, without its query, and kept that way from now on.
"""
from __future__ import annotations

import asyncio
import time

import pytest

from core.conversation.what_the_world_says import _from_corpus, what_a_kept_search_read
from core.knowledge import local_corpus
from core.knowledge.local_corpus import RETAINED_SOURCE, LocalCorpusStore

pytestmark = pytest.mark.unit

ASKED = "Please remember this for later: the locker code for the Brimvaltor depot is 6182"
PAGE = {"title": "Modern Warfare 4 DMZ keys and locations", "url": "https://www.polygon.com/mw4-dmz-keys/"}
NOTE = (f"[WebLearning 2026-11-19 17:12:21] Query: {ASKED}\n"
        "Answer: DMZ keys open locked rooms across the map.\n"
        "Facts:\n- The Brimvaltor area has no keyed lockers in the game.\n"
        f"Sources:\n- {PAGE['title']}: {PAGE['url']}")


@pytest.fixture
def corpus(tmp_path):
    store = LocalCorpusStore(tmp_path / "corpus.db")
    store.add_documents([("Depot", "A depot is a place where goods are stored.", "wikipedia")])
    return store


def _kept_source(store):
    found = _from_corpus(["Brimvaltor depot locker code"], ["brimvaltor", "locker"], store=store)
    kept = [source for source in found if source.origin.startswith("kept from a web search")]
    assert len(kept) == 1, found
    return kept[0]


def test_a_note_kept_under_its_query_is_read_back_titled_by_its_pages(corpus):
    corpus.add_retained_document(ASKED.lower(), NOTE, artifact_id="before-the-fix")
    kept = _kept_source(corpus)
    assert kept.title == PAGE["title"] and kept.location == PAGE["url"]
    assert "6182" not in kept.title + kept.text + kept.full_text, "the person's words are not the page's"


def test_a_note_with_no_page_cited_is_not_titled_by_what_it_asked():
    title, read = what_a_kept_search_read(f"[WebLearning 2026-11-19 17:12:21] Query: {ASKED}\nAnswer: none\nSources:\n"
                                          "- No citations recorded")
    assert "6182" not in title + read


def test_a_search_kept_from_now_on_is_titled_by_what_it_read(corpus, monkeypatch):
    from hashlib import sha256

    from core.search.research_pipeline import ResearchSearchPipeline, SearchArtifact, SearchArtifactStore

    monkeypatch.setattr(local_corpus, "get_local_corpus_store", lambda *_args, **_kwargs: corpus)
    pipeline = ResearchSearchPipeline.__new__(ResearchSearchPipeline)
    pipeline.artifact_store = SearchArtifactStore(corpus.db_path.parent / "search.jsonl")
    now = time.time()
    observed = "DMZ keys open locked rooms across the map."
    passage = {**PAGE, "text": observed, "evidence_kind": "article_body", "fetched": True, "fetched_at": now,
               "document_sha256": sha256(observed.encode()).hexdigest()}
    other = {"title": "Transport report", "url": "https://example.org/report"}
    other_text = "Cargo moved by train during the winter."
    second = {**other, "text": other_text, "evidence_kind": "article_body", "fetched": True, "fetched_at": now,
              "document_sha256": sha256(other_text.encode()).hexdigest()}
    artifact = SearchArtifact(
        artifact_id="kept-after", query=ASKED, normalized_query=ASKED.lower(),
        answer="The code is 6182.", summary="", facts=["The code is 6182."],
        citations=[PAGE, other], evidence=[passage, second],
        created_at=now, updated_at=now, freshness_seconds=3600, confidence=0.6, current=False, source="web_search")
    from dataclasses import replace

    blind = replace(artifact, artifact_id="snippet-only",
                    evidence=[{**passage, "evidence_kind": "search_snippet", "fetched": False}])
    assert asyncio.run(pipeline._retain_artifact(blind, {})) == (True, "prior_search_only")
    asyncio.run(pipeline._retain_artifact(artifact, {"memory_facade": None, "semantic_memory": object()}))
    titles = [title for (title,) in corpus._connect_ro().execute(
        "SELECT title FROM docs WHERE source = ?", (RETAINED_SOURCE,))]
    assert sorted(titles) == sorted([PAGE["title"], other["title"]])
    kept, = _from_corpus(["DMZ keys open locked rooms"], ["keys", "rooms"], store=corpus)
    assert observed in kept.full_text and kept.location == PAGE["url"]
    assert "6182" not in kept.full_text and other_text not in kept.full_text
    cargo, = _from_corpus(["Cargo moved by train"], ["cargo", "train"], store=corpus)
    assert other_text in cargo.full_text and cargo.location == other["url"]
