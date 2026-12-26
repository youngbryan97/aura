"""Pages already fetched are not thrown away when the summary runs long.

LIVE, 2026-08-22. Asked to look up a company, the runtime searched, fetched
five pages, and then had its synthesis step run past the caller's 35-second
budget. `asyncio.wait_for` cancels the task it is waiting on, so the five pages
went with it. The header read REPLY PATH BLOCKED and the reply was "I couldn't
get to an answer I'd stand behind" — while five usable sources had been in
memory a moment earlier.

Gathering and summarising are different work with different failure modes.
"""

from __future__ import annotations

import asyncio

import pytest

from core.search.gathered_sources import (
    clear_gathered,
    gathering_sources,
    record_gathered,
    take_gathered,
)


def setup_function() -> None:
    clear_gathered()


def test_nothing_gathered_means_nothing_to_recover():
    assert take_gathered() is None


def test_pages_are_kept_the_moment_they_exist():
    kept = record_gathered(
        "hugging face",
        [
            {"title": "About", "url": "https://example.invalid/a", "text": "one"},
            {"title": "Docs", "url": "https://example.invalid/b", "snippet": "two"},
        ],
    )
    assert kept == 2
    held = take_gathered()
    assert held is not None
    assert held.query == "hugging face"
    assert [item.url for item in held.sources] == [
        "https://example.invalid/a",
        "https://example.invalid/b",
    ]


def test_an_entry_with_nothing_in_it_is_not_a_source():
    assert record_gathered("q", [{"title": "", "url": "", "text": ""}]) == 0
    assert take_gathered() is None


def test_objects_work_as_well_as_dicts():
    class Hit:
        title = "T"
        url = "https://example.invalid/c"
        snippet = "s"

    assert record_gathered("q", [Hit()]) == 1
    held = take_gathered()
    assert held is not None and held.sources[0].url == "https://example.invalid/c"


def test_a_stale_gather_belongs_to_a_previous_question():
    record_gathered("old", [{"url": "https://example.invalid/d", "text": "x"}])
    assert take_gathered(max_age_s=-1.0) is None


def test_a_timed_out_search_answers_from_what_it_fetched():
    from core.search.research_pipeline import SearchPage
    from interface.routes.chat import _recovered_search_result

    record_gathered(
        "who runs hugging face",
        [
            SearchPage("https://example.invalid/a", "About", "Founded in 2016."),
            SearchPage("https://example.invalid/b", "Team", "Led by the founders."),
        ],
    )
    recovered = _recovered_search_result("who runs hugging face", TimeoutError())
    assert recovered["ok"] is True
    assert recovered["partial"] is True
    assert recovered["count"] == 2
    assert len(recovered["citations"]) == 2
    assert "Founded in 2016." in recovered["content"]
    assert "ran out of time" in recovered["note"]


def test_a_search_that_fetched_nothing_still_reports_failure():
    """Recovery must not invent success out of an empty hand."""
    from interface.routes.chat import _recovered_search_result

    clear_gathered()
    recovered = _recovered_search_result("q", TimeoutError())
    assert recovered["ok"] is False
    assert recovered["status"] == "required_search_failed"


def test_pages_gathered_in_a_child_task_reach_the_timer():
    """LIVE, 2026-08-22, twice in one afternoon.

    The search runs beneath the caller that is timing it. A ContextVar set
    inside a child does not propagate back — asyncio gives children a copy of
    the context — so the first version of this module lost the five pages on
    the very turn it was written to save. The deferral registry had the
    identical bug an hour earlier.
    """
    async def main() -> object:
        clear_gathered()

        async def beneath() -> None:
            record_gathered(
                "hugging face",
                [{"title": "About", "url": "https://example.invalid/a", "text": "Founded 2016."}],
            )

        await asyncio.wait_for(asyncio.create_task(beneath()), timeout=5)
        return take_gathered()

    held = asyncio.run(main())
    assert held is not None
    assert [item.url for item in held.sources] == ["https://example.invalid/a"]


@pytest.mark.asyncio
async def test_same_query_simultaneous_attempts_never_borrow_each_others_results():
    from interface.routes.chat import _recovered_search_result

    barrier = asyncio.Barrier(2)

    async def attempt(label):
        with gathering_sources():
            assert take_gathered() is None
            await asyncio.to_thread(record_gathered, "same", [{"url": "https://example.invalid", "snippet": label}])
            await barrier.wait()
            assert not _recovered_search_result("different", TimeoutError())["ok"]
            result = _recovered_search_result("same", TimeoutError())
            assert result["citations"] == [] and not result["results"][0]["fetched"]
            return result["results"][0]["snippet"]

    assert await asyncio.gather(attempt("first"), attempt("second")) == ["first", "second"]
    assert take_gathered() is None


@pytest.mark.asyncio
async def test_cancellation_keeps_completed_pages_before_the_batch_finishes(monkeypatch):
    from core.search.research_pipeline import ResearchSearchPipeline, SearchHit, SearchPage

    pipeline = ResearchSearchPipeline()
    hit = SearchHit("Map", "https://example.org/map")
    opened = asyncio.Event()

    async def candidates(*args, **kwargs):
        return [hit]

    async def fetch(group, *, completed, **kwargs):
        completed[hit.url] = SearchPage(hit.url, hit.title, "A completed observation.")
        opened.set()
        await asyncio.Future()

    monkeypatch.setattr(pipeline, "_search_candidates", candidates)
    monkeypatch.setattr(pipeline, "_fetch_pages", fetch)
    with gathering_sources():
        task = asyncio.create_task(pipeline.search("map", force_refresh=True, retain=False))
        await asyncio.wait_for(opened.wait(), timeout=5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        from hashlib import sha256

        from interface.routes.chat_desktop_evidence import (
            _pages_from_search,
            _recovered_search_result,
        )

        result = _recovered_search_result("map", TimeoutError())
        page, = _pages_from_search(result)
        assert page["text"] == "A completed observation." and page["evidence_kind"] == "article_body"
        assert result["chunks"][0]["document_sha256"] == sha256(page["text"].encode()).hexdigest()
        assert result["chunks"][0]["fetched_at"] > 0


@pytest.mark.asyncio
async def test_cancellation_keeps_confirmed_publications_from_a_listed_batch(monkeypatch):
    from datetime import UTC, datetime, timedelta

    from core.search.research_pipeline import ResearchSearchPipeline, SearchHit, SearchPage
    from core.search.what_a_page_says_of_itself import DatedPublication
    from interface.routes.chat_desktop_evidence import _recovered_search_result

    pipeline = ResearchSearchPipeline()
    root = "https://example.org/"
    index = SearchHit("Field reports", root)
    date = datetime.now(UTC) - timedelta(hours=4)
    publications = (
        DatedPublication("Recent field report", root + "field", date),
        DatedPublication("Recent field notes", root + "notes", date),
    )
    opened = asyncio.Event()

    async def candidates(*args, **kwargs):
        return [index]

    async def fetch(group, *, completed, **kwargs):
        if group == [index]:
            return [SearchPage(root, index.title, "The latest field reports.",
                               resolved_url=root, publications=publications)]
        assert {hit.url for hit in group} == {root + "field", root + "notes"}
        completed[root + "field"] = SearchPage(root + "field", "Field report", "The sediment was measured at six sites.",
                                             resolved_url=root + "field")
        completed[root + "notes"] = SearchPage(root + "notes", "Notes", "Unrelated redirected material.",
                                             resolved_url=root + "other")
        opened.set()
        await asyncio.Future()

    monkeypatch.setattr(pipeline, "_search_candidates", candidates)
    monkeypatch.setattr(pipeline, "_fetch_pages", fetch)
    with gathering_sources():
        task = asyncio.create_task(pipeline.search(
            "field sediment", num_results=3, force_refresh=True, retain=False,
            context={"recent_days": 7, "evidence_only": True, "read_result_pages": True},
        ))
        await asyncio.wait_for(opened.wait(), timeout=5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        recovered = _recovered_search_result("field sediment", TimeoutError())
        pages = recovered["chunks"]
        assert [page["url"] for page in pages] == [root + "field", root]
        assert pages[0]["publisher_date"] == date.isoformat() and pages[0]["listed_on"] == root
        assert pages[0]["text"] == "The sediment was measured at six sites."
