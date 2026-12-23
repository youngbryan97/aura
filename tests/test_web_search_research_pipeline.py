import asyncio
import json
import threading
import time
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from core.autonomy.research_cycle import ResearchCycle
from core.search.research_pipeline import (
    ResearchSearchPipeline,
    SearchArtifact,
    SearchArtifactStore,
    SearchHit,
    SearchPage,
)

#: A person's own folder, wherever this runs: what they name is in it.
HOME = str(Path.home())


@pytest.mark.parametrize(
    "query",
    (
        f"file://{HOME}/game%20board.html?seed=1",
        "inspect (/private/work/build.json) and compare versions",
        "compare https://docs.python.org/3/ with http://127.0.0.1:8000/notes",
        "check https://intranet.local/notes",
    ),
)
@pytest.mark.asyncio
async def test_private_address_is_refused_before_discovery_or_browser_start(tmp_path, query):
    from core.search.engines_in_her_browser import search_in_her_browser
    from core.security.search_query_privacy import LOCAL_ADDRESS_ERROR
    from core.skills.web_search import EnhancedWebSearchSkill

    class Browser:
        async def ensure_ready(self):
            pytest.fail("a private query should never reach the browser")

    pipeline = ResearchSearchPipeline(SearchArtifactStore(tmp_path / "unused.jsonl"))
    skill = EnhancedWebSearchSkill()
    skill.pipeline = pipeline
    refused = {"ok": False, "error": LOCAL_ADDRESS_ERROR}
    assert await skill.execute({"query": query, "deep": True}, {}) == refused
    assert await pipeline.discover_sources(query, num_results=1) == refused
    assert await pipeline.search(query) == refused
    assert await search_in_her_browser([query], browser=Browser()) == {query: []}


@pytest.mark.asyncio
async def test_candidate_admission_checks_each_query_before_any_provider(tmp_path, monkeypatch):
    pipeline = ResearchSearchPipeline(SearchArtifactStore(tmp_path / "unused.jsonl"))
    passed = []
    permitted = "read https://docs.python.org/3/ about context variables"
    blocked = "learn from file:///var/example/work/observations.txt"
    hit = SearchHit("Context variables", "https://docs.python.org/3/library/contextvars.html", "", "test", 1)

    def cached(key, *, limit):
        passed.append(key)
        return [hit]

    monkeypatch.setattr(pipeline, "_load_cached_search_hits", cached)
    assert await pipeline._search_candidates([blocked, permitted], num_results=1) == [hit]
    assert passed == [(permitted, 0)]


@pytest.mark.asyncio
async def test_search_pipeline_reuses_fresh_retained_artifact(tmp_path: Path, monkeypatch):
    store = SearchArtifactStore(tmp_path / "web_artifacts.jsonl")
    pipeline = ResearchSearchPipeline(store)
    now = time.time()
    artifact = SearchArtifact(
        artifact_id="artifact123",
        query="rayleigh scattering",
        normalized_query="rayleigh scattering",
        answer="Rayleigh scattering makes the sky appear blue.",
        summary="Rayleigh scattering makes blue wavelengths scatter more strongly.",
        facts=["Shorter wavelengths scatter more strongly in the atmosphere."],
        citations=[{"title": "Example", "url": "https://example.com/rayleigh"}],
        evidence=[
            {
                "title": "Example",
                "url": "https://example.com/rayleigh",
                "text": "Rayleigh scattering explains why the sky looks blue during the day.",
                "score": 0.91,
            }
        ],
        created_at=now,
        updated_at=now,
        freshness_seconds=24 * 60 * 60,
        confidence=0.82,
        current=False,
        source="https://example.com/rayleigh",
    )
    store.keep(artifact)

    search_calls = []

    async def _unexpected_search(*args, **kwargs):
        search_calls.append((args, kwargs))
        raise AssertionError("live search should not run when a fresh retained artifact exists")

    monkeypatch.setattr(pipeline, "_search_candidates", _unexpected_search)

    result = await pipeline.search("rayleigh scattering", context={})

    assert result["ok"] is True
    assert result["cached"] is True
    assert "sky appear blue" in result["answer"]


@pytest.mark.asyncio
async def test_search_pipeline_cached_artifact_reports_retained_when_requested(tmp_path: Path):
    store = SearchArtifactStore(tmp_path / "web_artifacts.jsonl")
    pipeline = ResearchSearchPipeline(store)
    now = time.time()
    artifact = SearchArtifact(
        artifact_id="artifact-retained",
        query="python 3.12 release notes",
        normalized_query="python 3.12 release notes",
        answer="Python 3.12 adds type parameter syntax and performance improvements.",
        summary="Python 3.12 adds type parameter syntax and performance improvements.",
        facts=["Python 3.12 introduces PEP 695 style type parameter syntax."],
        citations=[{"title": "Release Notes", "url": "https://docs.python.org/3/whatsnew/3.12.html"}],
        evidence=[
            {
                "title": "Release Notes",
                "url": "https://docs.python.org/3/whatsnew/3.12.html",
                "text": "Python 3.12 introduces new syntax for type parameters and other improvements.",
                "score": 0.95,
            }
        ],
        created_at=now,
        updated_at=now,
        freshness_seconds=24 * 60 * 60,
        confidence=0.91,
        current=True,
        source="https://docs.python.org/3/whatsnew/3.12.html",
    )
    store.keep(artifact)

    result = await pipeline.search("python 3.12 release notes", retain=True, context={})

    assert result["ok"] is True
    assert result["cached"] is True
    assert result["retained"] is True
    assert result["artifact_id"] == "artifact-retained"


@pytest.mark.asyncio
@pytest.mark.parametrize("context", [{"evidence_only": True}, {"recent_days": 1}])
async def test_an_evidence_scope_change_cannot_reuse_an_answer_draft(tmp_path, monkeypatch, context):
    store = SearchArtifactStore(tmp_path / "web_artifacts.jsonl")
    pipeline = ResearchSearchPipeline(store)
    query = "where does the sediment settle"
    store.keep(pipeline._result_to_artifact({
        "query": query, "answer": "This answer has no observed source.",
        "facts": ["sediment settles in the atmosphere"], "confidence": 1.0,
    }, freshness_seconds=3600))
    searched = []

    async def search(queries, **_):
        searched.extend(queries)
        return []

    monkeypatch.setattr(pipeline, "_search_candidates", search)
    result = await pipeline.search(query, context=context)

    assert searched == [query]
    assert not result["ok"]
    assert "answer" not in result
    assert store.find_best(query).answer == "This answer has no observed source."


def test_a_related_earlier_search_is_not_an_exact_replay(tmp_path):
    store = SearchArtifactStore(tmp_path / "web_artifacts.jsonl")
    pipeline = ResearchSearchPipeline(store)
    asked = "where is the battery made"
    artifact = pipeline._result_to_artifact({
        "query": asked, "answer": "The battery is made in Germany.",
        "facts": ["made in Germany"], "confidence": 1.0,
    }, freshness_seconds=3600)
    store.keep(artifact)

    assert store.find_best(asked) == artifact
    assert store.find_best("where was the battery made before moving to germany") is None
    assert store.find_best(f'"{asked}"') is None


def test_concurrent_replays_keep_the_newest_and_write_failure_preserves_the_previous_set(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from dataclasses import replace

    from core.runtime.file_write_gateway import get_file_write_gateway

    store = SearchArtifactStore(tmp_path / "web_artifacts.jsonl")
    monkeypatch.setattr(SearchArtifactStore, "MAX_RECORDS", 4)
    pipeline = ResearchSearchPipeline(store)
    rows = [
        pipeline._result_to_artifact({"query": f"question {index}", "answer": "recorded"}, freshness_seconds=3600)
        for index in range(12)
    ]
    with ThreadPoolExecutor(max_workers=4) as workers:
        list(workers.map(store.keep, reversed(rows)))

    committed = store.path.read_bytes()
    assert len(committed.splitlines()) == 4
    assert {row.artifact_id for row in store._read_all()} == {row.artifact_id for row in rows[-4:]}

    def disk_full(*_args, **_kwargs):
        raise OSError("no space left for this search")

    monkeypatch.setattr(get_file_write_gateway(), "write_text", disk_full)
    changed = replace(rows[-1], answer="unsaved", updated_at=time.time())
    assert not store.keep(changed)
    assert store.path.read_bytes() == committed
    assert store.find_best(rows[-1].query).answer == "recorded"


class _FakeSemanticMemory:
    def __init__(self):
        self.entries = []

    async def remember(self, content, metadata=None):
        self.entries.append((content, metadata or {}))


@pytest.mark.asyncio
async def test_search_pipeline_retains_successful_search(tmp_path: Path):
    store = SearchArtifactStore(tmp_path / "web_artifacts.jsonl")
    pipeline = ResearchSearchPipeline(store)
    semantic_memory = _FakeSemanticMemory()

    text = (
        "Rayleigh scattering causes shorter wavelengths of visible light to scatter more strongly "
        "than longer wavelengths in the atmosphere. This is why the daytime sky often appears blue. "
        "At sunrise and sunset the light travels through more atmosphere, so red and orange wavelengths "
        "become more prominent."
    )

    async def _search_candidates(queries, *, num_results, recent_days=0, allow_cached=True):
        return [
            SearchHit(
                title="Rayleigh scattering",
                url="https://example.com/rayleigh",
                snippet="Why the sky appears blue.",
                source_engine="test",
                position=1,
            )
        ]

    async def _fetch_pages(hits, *, deep, current=False, completed=None):
        return [
            SearchPage(
                url="https://example.com/rayleigh",
                title="Rayleigh scattering",
                text=text,
                snippet="Why the sky appears blue.",
                source_engine="test",
                position=1,
            )
        ]

    pipeline._search_candidates = _search_candidates  # type: ignore[method-assign]
    pipeline._fetch_pages = _fetch_pages  # type: ignore[method-assign]

    result = await pipeline.search(
        "rayleigh scattering",
        deep=True,
        retain=True,
        context={"semantic_memory": semantic_memory, "origin": "research_cycle"},
    )

    retained = store.find_best("rayleigh scattering", freshness_seconds=24 * 60 * 60)

    assert result["ok"] is True
    assert result["retained"] is True
    assert result["chunks"][0]["evidence_kind"] == "article_body"
    assert result["chunks"][0]["fetched"] is True
    assert len(result["chunks"][0]["document_sha256"]) == 64
    assert retained is not None
    assert semantic_memory.entries
    note, metadata = semantic_memory.entries[0]
    assert "Rayleigh scattering" in note
    assert metadata["source"] == "web_search"


@pytest.mark.asyncio
async def test_search_pipeline_skips_ddgs_when_runtime_disables_it(tmp_path: Path, monkeypatch):
    store = SearchArtifactStore(tmp_path / "web_artifacts.jsonl")
    pipeline = ResearchSearchPipeline(store)
    calls = {"ddgs": 0, "legacy": 0}

    def _unexpected_ddgs(*args, **kwargs):
        calls["ddgs"] += 1
        return []

    def _fake_legacy(query, num_results, recent_days=0):
        calls["legacy"] += 1
        return [
            SearchHit(
                title="Example",
                url="https://example.com/result",
                snippet="Fallback result",
                source_engine="test",
                position=1,
            )
        ]

    monkeypatch.setattr("core.search.research_pipeline._ddgs_enabled", lambda: False)
    monkeypatch.setattr(pipeline, "_ddgs_search", _unexpected_ddgs)
    monkeypatch.setattr(pipeline, "_legacy_html_search", _fake_legacy)

    hits = await pipeline._search_candidates(["fallback query"], num_results=1)

    assert calls["ddgs"] == 0
    assert calls["legacy"] == 1
    assert hits[0].url == "https://example.com/result"


@pytest.mark.asyncio
async def test_expanded_candidate_searches_run_concurrently(tmp_path: Path, monkeypatch):
    pipeline = ResearchSearchPipeline(SearchArtifactStore(tmp_path / "web_artifacts.jsonl"))
    barrier = threading.Barrier(2, timeout=2.0)

    def _fake_legacy(query, _num_results, _recent_days=0):
        barrier.wait()
        return [
            SearchHit(
                title=query,
                url=f"https://example.com/{query}",
                snippet="Independent result",
                source_engine="test",
                position=1,
            )
        ]

    monkeypatch.setattr("core.search.research_pipeline._ddgs_enabled", lambda: False)
    monkeypatch.setattr(pipeline, "_legacy_html_search", _fake_legacy)

    hits = await pipeline._search_candidates(["one", "two"], num_results=2)

    assert [hit.title for hit in hits] == ["one", "two"]


@pytest.mark.asyncio
async def test_deep_fetch_recovers_only_missing_pages_in_parallel(tmp_path: Path, monkeypatch):
    pipeline = ResearchSearchPipeline(SearchArtifactStore(tmp_path / "web_artifacts.jsonl"))
    hits = [
        SearchHit(
            title=f"Article {index}",
            url=f"https://example.com/{index}",
            snippet="Article snippet",
            source_engine="test",
            position=index,
        )
        for index in range(1, 4)
    ]
    active = 0
    max_active = 0
    browser_urls = []

    async def _fetch_page(_client, hit, *, timeout_val):
        del timeout_val
        if hit is hits[0]:
            return SearchPage(
                url=hit.url,
                title=hit.title,
                text="complete article body " * 80,
                snippet=hit.snippet,
                source_engine="test",
                position=hit.position,
            )
        return None

    async def _fetch_browser(hit):
        nonlocal active, max_active
        browser_urls.append(hit.url)
        active += 1
        max_active = max(max_active, active)
        await asyncio.sleep(0)
        active -= 1
        return SearchPage(
            url=hit.url,
            title=hit.title,
            text="browser recovered article body " * 50,
            snippet=hit.snippet,
            source_engine="browser:test",
            position=hit.position,
        )

    monkeypatch.setattr(pipeline, "_fetch_page", _fetch_page)
    monkeypatch.setattr(pipeline, "_fetch_page_with_browser", _fetch_browser)

    pages = await pipeline._fetch_pages(hits, deep=True)

    assert {page.url for page in pages} == {hit.url for hit in hits}
    assert hits[0].url not in browser_urls
    assert set(browser_urls) == {hits[1].url, hits[2].url}
    assert max_active == 2


_WIKIPEDIA_LIKE_PAGE = (
    "<html><head><title>Kaseya Center - Wikipedia</title></head><body>"
    + "".join(
        f"<li>{label}</li>"
        for label in (
            "Jump to content", "Main menu", "Navigation", "Main page", "Contents",
            "Current events", "Random article", "About Wikipedia", "Contact us",
            "Search", "Donate", "Create account", "Log in", "Personal tools",
        )
    )
    + "<p>Kaseya Center is a multi-purpose arena on Biscayne Bay in Miami, Florida. "
    "It opened on December 31, 1999, and is the home of the Miami Heat.</p>"
    "<p>The arena was designed by Arquitectonica and 360 Architecture. "
    "Construction cost about $213 million, paid in part by the county.</p>"
    + "".join(f"<li>{label}</li>" for label in ("Privacy policy", "Disclaimers", "Mobile view"))
    + "</body></html>"
)


def _gateway_returning(body: str, content_type: str):
    class _Gateway:
        def request(self, *_args, **_kwargs):
            return {
                "ok": True,
                "status_code": 200,
                "headers": {"content-type": content_type},
                "content": body.encode("utf-8"),
            }

    return _Gateway()


@pytest.mark.asyncio
async def test_a_fetched_page_keeps_its_prose_not_its_menus(tmp_path: Path, monkeypatch):
    # LIVE 2026-10-03: research she kept from a search began "Kaseya Center -
    # Wikipedia Jump to content Main menu ..." because the page text was the
    # whole converted HTML, navigation first.
    import core.search.research_pipeline as research_pipeline

    monkeypatch.setattr(
        research_pipeline,
        "get_network_gateway",
        lambda: _gateway_returning(_WIKIPEDIA_LIKE_PAGE, "text/html; charset=utf-8"),
    )
    pipeline = ResearchSearchPipeline(SearchArtifactStore(tmp_path / "web_artifacts.jsonl"))
    hit = SearchHit(title="Kaseya Center", url="https://en.wikipedia.org/wiki/Kaseya_Center")

    page = await pipeline._fetch_page(None, hit, timeout_val=1.0)

    assert page is not None
    assert page.text.startswith("Kaseya Center is a multi-purpose arena")
    assert "Main menu" not in page.text
    assert "Privacy policy" not in page.text
    assert page.read_chars > len(page.text)


@pytest.mark.asyncio
async def test_a_json_body_is_kept_whole(tmp_path: Path, monkeypatch):
    import core.search.research_pipeline as research_pipeline

    body = '{"name": "Kaseya Center", "opened": "1999-12-31"}\n' + '{"note": "x"}\n' * 40
    monkeypatch.setattr(
        research_pipeline,
        "get_network_gateway",
        lambda: _gateway_returning(body, "application/json"),
    )
    pipeline = ResearchSearchPipeline(SearchArtifactStore(tmp_path / "web_artifacts.jsonl"))
    hit = SearchHit(title="Kaseya Center", url="https://example.com/arena.json")

    page = await pipeline._fetch_page(None, hit, timeout_val=1.0)

    assert page is not None
    assert page.text.startswith('{"name": "Kaseya Center"')
    assert page.read_chars == len(page.text)


@pytest.mark.asyncio
async def test_deep_fetch_judges_completeness_by_what_was_read_not_the_prose(
    tmp_path: Path, monkeypatch
):
    pipeline = ResearchSearchPipeline(SearchArtifactStore(tmp_path / "web_artifacts.jsonl"))
    hit = SearchHit(title="Short news", url="https://example.com/news", position=1)
    browser_urls = []

    async def _fetch_page(_client, hit, *, timeout_val):
        del timeout_val
        return SearchPage(url=hit.url, title=hit.title, text="A short story. " * 20, read_chars=4000)

    async def _fetch_browser(hit):
        browser_urls.append(hit.url)
        return None

    monkeypatch.setattr(pipeline, "_fetch_page", _fetch_page)
    monkeypatch.setattr(pipeline, "_fetch_page_with_browser", _fetch_browser)

    pages = await pipeline._fetch_pages([hit], deep=True)

    assert [page.url for page in pages] == [hit.url]
    assert browser_urls == []


@pytest.mark.asyncio
async def test_source_discovery_uses_the_exact_query_and_no_synthesis(tmp_path, monkeypatch):
    from core.skills.web_search import EnhancedWebSearchSkill

    pipeline = ResearchSearchPipeline(SearchArtifactStore(tmp_path / "web_artifacts.jsonl"))
    hit = SearchHit("Limpet navigation", "https://example.com/limpets", "A search snippet", "test", 1)
    observed = []

    async def candidates(queries, *, num_results, recent_days, allow_cached=True):
        observed.append((tuple(queries), num_results, recent_days))
        return [hit]

    async def unexpected(*_args, **_kwargs):
        pytest.fail("discovering addresses must never synthesize an answer or read a page")

    monkeypatch.setattr(pipeline, "_search_candidates", candidates)
    monkeypatch.setattr(pipeline, "_reason", unexpected)
    monkeypatch.setattr(pipeline, "_fetch_pages", unexpected)
    monkeypatch.setattr(pipeline, "_retain_artifact", unexpected)
    skill = EnhancedWebSearchSkill()
    monkeypatch.setattr(skill, "pipeline", pipeline)
    result = await skill.execute(
        {"query": "How do limpets find their way home?", "deep": True, "retain": True, "num_results": 2},
        {"source_candidates_only": True, "recent_days": 30, "origin": "curiosity"},
    )

    assert observed == [(("How do limpets find their way home?",), 2, 30)]
    assert result["ok"] is True and result["mode"] == "source_discovery"
    assert [source["url"] for source in result["sources"]] == [hit.url]
    assert "answer" not in result and "retained" not in result and "chunks" not in result


@pytest.mark.asyncio
@pytest.mark.parametrize("consult", [False, True])
async def test_search_preserves_the_query_and_model_wording_cannot_set_confidence(tmp_path, monkeypatch, consult):
    from hashlib import sha256

    pipeline = ResearchSearchPipeline(SearchArtifactStore(tmp_path / "web_artifacts.jsonl"))
    query = 'Where is "Sierra Lake" and which USGS office mapped it?'
    address = "https://www.usgs.gov/maps"
    material = "USGS maps show Sierra Lake in the northern survey area. The North District office prepared the map."
    hit = SearchHit("Sierra Lake quadrangle", address)
    calls = []

    async def discover(queries, **_):
        assert list(queries) == [query]
        calls.append("discover")
        return [hit]

    async def fetch(hits, **_):
        assert hits == [hit]
        calls.append("fetch")
        return [SearchPage(address, hit.title, material, resolved_url=address)]

    async def word(_prompt, **_):
        assert consult
        calls.append("word")
        return '{"answer": "A proposed description.", "facts": ["Invented coordinates."], "confidence": 1.0}'

    monkeypatch.setattr(pipeline, "_search_candidates", discover)
    monkeypatch.setattr(pipeline, "_fetch_pages", fetch)
    monkeypatch.setattr(pipeline, "_reason", word)
    result = await pipeline.search(query, retain=True, context={"consult_model": consult})

    assert calls == ["discover", "fetch"] + (["word"] if consult else [])
    assert result["query"] == query and result["confidence"] == 0.0 and result["answer_verified"] is False
    assert "Invented coordinates." not in result["facts"]
    assert result["chunks"][0]["document_sha256"] == sha256(material.encode()).hexdigest()
    assert result["synthesis_mode"] == ("model_wording" if consult else "deterministic_evidence")
    cached = await pipeline.search(query, retain=False)
    assert cached["cached"] and cached["answer_verified"] is False and cached["confidence"] == 0.0


def test_candidate_cache_preserves_query_literals_and_filter_identity(tmp_path, monkeypatch):
    from core.search import research_pipeline
    from core.search.recent_pages import recency_key

    monkeypatch.setattr(research_pipeline, "_SEARCH_HIT_CACHE", {})
    pipeline = ResearchSearchPipeline(SearchArtifactStore(tmp_path / "unused.jsonl"))
    literal = 'Look up "Don\'t wait"'
    hit = SearchHit("Literal result", "https://example.org/one")
    current = recency_key(literal, 7)
    pipeline._store_cached_search_hits(current, [hit])
    assert pipeline._load_cached_search_hits(current, limit=1)[0].url == hit.url
    for different in (recency_key(literal.lower(), 7), recency_key(literal.replace('"', ""), 7),
                      recency_key(literal, 0), recency_key(f"{literal} |within 7d", 0)):
        assert pipeline._load_cached_search_hits(different, limit=1) == []


@pytest.mark.asyncio
async def test_evidence_only_search_skips_model_work_and_preserves_source_diversity(
    tmp_path: Path,
    monkeypatch,
):
    pipeline = ResearchSearchPipeline(SearchArtifactStore(tmp_path / "web_artifacts.jsonl"))
    observed = {}

    async def _no_reason(*_args, **_kwargs):
        raise AssertionError("evidence-only retrieval must not allocate a synthesis model")

    async def _search_candidates(queries, *, num_results, recent_days=0, allow_cached=True):
        observed["queries"] = list(queries)
        observed["num_results"] = num_results
        return [
            SearchHit(
                title=f"Recent article {index}",
                url=f"https://example.com/article-{index}",
                snippet="Recent independent reporting",
                source_engine="test",
                position=index,
            )
            for index in range(1, 4)
        ]

    async def _fetch_pages(hits, *, deep, current=False, completed=None):
        observed["fetched"] = len(hits)
        observed["deep"] = deep
        return [
            SearchPage(
                url=hit.url,
                title=hit.title,
                text=(
                    f"Article {hit.position} reports a distinct current finding about "
                    "orca cognition, social learning, and cooperative behavior. " * 12
                ),
                snippet=hit.snippet,
                source_engine="test",
                position=hit.position,
            )
            for hit in hits
        ]

    monkeypatch.setattr(pipeline, "_reason", _no_reason)
    monkeypatch.setattr(pipeline, "_search_candidates", _search_candidates)
    monkeypatch.setattr(pipeline, "_fetch_pages", _fetch_pages)

    result = await pipeline.search(
        "find 3 recent articles about orca cognition",
        num_results=3,
        deep=True,
        retain=False,
        force_refresh=True,
        context={"evidence_only": True},
    )

    assert result["ok"] is True
    assert result["synthesis_mode"] == "deterministic_evidence"
    assert set(result["timing_ms"]) == {
        "candidate_search",
        "source_fetch",
        "synthesis",
        "total",
    }
    assert observed == {
        "queries": ["find 3 recent articles about orca cognition"],
        "num_results": 3,
        "fetched": 3,
        "deep": True,
    }
    assert len({chunk["url"] for chunk in result["chunks"][:3]}) == 3


@pytest.mark.asyncio
async def test_research_cycle_integrates_findings_into_semantic_memory(monkeypatch):
    kg_entries = []
    semantic_entries = []
    state = SimpleNamespace(cognition=SimpleNamespace(long_term_memory=[]))

    class _FakeKG:
        def add_knowledge(self, *, content, type, source, confidence):
            kg_entries.append((content, type, source, confidence))

    class _FakeSemantic:
        async def remember(self, content, metadata=None):
            semantic_entries.append((content, metadata or {}))

    services = {
        "knowledge_graph": _FakeKG(),
        "memory_facade": None,
        "semantic_memory": _FakeSemantic(),
    }

    monkeypatch.setattr(
        "core.container.ServiceContainer.get",
        lambda name, default=None: services.get(name, default),
    )

    cycle = ResearchCycle(SimpleNamespace())
    cycle._get_state = lambda: state  # type: ignore[method-assign]

    await cycle._integrate_knowledge(
        ["Rayleigh scattering makes short wavelengths scatter more strongly."],
        "Research and learn something new about atmospheric optics",
        "curiosity",
    )

    assert kg_entries
    assert semantic_entries
    assert state.cognition.long_term_memory


@pytest.mark.asyncio
@pytest.mark.parametrize(("candidates", "failed"), [(6, 0), (9, 0), (11, 2)])
async def test_deep_search_reads_and_keeps_the_requested_count_without_model_work(
    tmp_path, monkeypatch, candidates, failed,
):
    from core.skills.web_search import EnhancedWebSearchSkill

    query = "history of basalt"
    skill = EnhancedWebSearchSkill()
    store = SearchArtifactStore(tmp_path / "deep-research.jsonl")
    skill.pipeline.artifact_store = store
    hits = [SearchHit(f"Reference {i}", f"https://example.org/report/{i}", position=i)
            for i in range(1, candidates + 1)]
    fetched = []
    opened = {hit.url for hit in hits if hit.position > failed}

    async def discover(queries, *, num_results, recent_days, allow_cached=True):
        assert list(queries) == [query] and num_results == skill.pipeline.MAX_PAGES
        return hits

    async def open_pages(selected, *, deep, current, completed=None):
        assert deep and not current
        fetched.extend(selected)
        return [SearchPage(hit.url, hit.title,
                           f"Report {hit.position} documents the history of basalt from a particular deposit.",
                           position=hit.position, resolved_url=hit.url)
                for hit in selected if hit.position > failed]

    async def no_model(*_, **__):
        pytest.fail("the provenance and count of the reads must come from the search itself")

    monkeypatch.setattr(skill.pipeline, "_search_candidates", discover)
    monkeypatch.setattr(skill.pipeline, "_fetch_pages", open_pages)
    monkeypatch.setattr(skill.pipeline, "_reason", no_model)
    outcome = await skill.execute({"query": query, "deep": True, "retain": True, "num_results": 9}, {})
    assert outcome["ok"] and outcome["retained"]
    assert outcome["answer_verified"] is False
    assert len(fetched) == candidates and set(row["url"] for row in outcome["chunks"] if row["fetched"]) == opened
    assert outcome["reading_coverage"] == {
        "requested": 9, "attempted": candidates, "opened": len(opened), "budget_ended": False,
    }
    saved = store.find_best(query)
    assert set(row["url"] for row in saved.evidence if row["fetched"]) == opened

    replay = await skill.execute({"query": query, "deep": True, "num_results": 9}, {})
    assert bool(replay.get("cached")) == (len(opened) == 9)
    assert len(fetched) == (candidates if len(opened) == 9 else 2 * candidates)


@pytest.mark.asyncio
async def test_page_budget_keeps_completed_reads_when_a_replacement_stalls(tmp_path, monkeypatch):
    pipeline = ResearchSearchPipeline(SearchArtifactStore(tmp_path / "deep-research.jsonl"))
    query = "weathering of volcanic rocks"
    hits = [SearchHit(f"Source {i}", f"https://example.org/article/{i}", position=i) for i in range(1, 4)]

    async def discover(*_, **__):
        return hits

    async def open_pages(selected, **_):
        if len(selected) > 1:
            first = selected[0]
            return [SearchPage(first.url, first.title, "Volcanic rock weathering leaves observable traces.",
                               position=first.position, resolved_url=first.url)]
        await asyncio.Event().wait()

    monkeypatch.setattr(pipeline, "_search_candidates", discover)
    monkeypatch.setattr(pipeline, "_fetch_pages", open_pages)
    monkeypatch.setattr(pipeline, "PAGE_READ_BUDGET_S", 0.03)
    result = await pipeline.search(query, num_results=2, deep=True, retain=False)
    assert result["ok"] and result["reading_coverage"] == {
        "requested": 2, "attempted": 3, "opened": 1, "budget_ended": True,
    }
    assert {row["url"] for row in result["chunks"] if row["fetched"]} == {hits[0].url}


@pytest.mark.asyncio
async def test_page_budget_keeps_a_completed_read_from_the_same_batch(tmp_path, monkeypatch):
    pipeline = ResearchSearchPipeline(SearchArtifactStore(tmp_path / "research.jsonl"))
    hits = [SearchHit(f"Source {i}", f"https://example.org/article/{i}", position=i) for i in range(1, 3)]
    slow_finished = asyncio.Event()

    async def discover(*_, **__):
        return hits

    async def fetch(_client, hit, **_):
        if hit is hits[0]:
            return SearchPage(hit.url, hit.title, "The coastline contains many measured deposits. " * 30,
                              position=hit.position, resolved_url=hit.url)
        try:
            await asyncio.Event().wait()
        finally:
            slow_finished.set()

    monkeypatch.setattr(pipeline, "_search_candidates", discover)
    monkeypatch.setattr(pipeline, "_fetch_page", fetch)
    monkeypatch.setattr(pipeline, "PAGE_READ_BUDGET_S", 0.05)
    result = await pipeline.search("coastline deposits", num_results=2, deep=True, retain=False)
    assert slow_finished.is_set()
    assert result["reading_coverage"] == {"requested": 2, "attempted": 2, "opened": 1, "budget_ended": True}
    assert {row["url"] for row in result["chunks"] if row["fetched"]} == {hits[0].url}


@pytest.mark.asyncio
async def test_a_stalled_browser_read_releases_its_worker_for_queued_sources(tmp_path, monkeypatch):
    pipeline = ResearchSearchPipeline(SearchArtifactStore(tmp_path / "research.jsonl"))
    hits = [SearchHit(f"Source {i}", f"https://example.org/article/{i}", position=i) for i in range(1, 7)]
    attempted = []

    async def fetch(*_, **__):
        return None

    async def render(hit):
        attempted.append(hit.url)
        if hit in hits[:2]:
            await asyncio.Event().wait()
        return SearchPage(hit.url, hit.title, "Recovered article material. " * 20, position=hit.position)

    monkeypatch.setattr(pipeline, "_fetch_page", fetch)
    monkeypatch.setattr(pipeline, "_fetch_page_with_browser", render)
    monkeypatch.setattr(pipeline, "BROWSER_READ_BUDGET_S", 0.01)
    pages = await pipeline._fetch_pages(hits, deep=True)
    assert attempted == [hit.url for hit in hits]
    assert [page.url for page in pages] == [hit.url for hit in hits[2:]]


@pytest.mark.asyncio
@pytest.mark.parametrize("mismatch", [False, True])
async def test_rendered_research_carries_the_browser_receipt_into_its_passages(tmp_path, monkeypatch, mismatch):
    from hashlib import sha256

    from core.capabilities import phantom_browser
    from core.utils.readable_text import source_text_digest

    original = "https://example.org/start"
    resolved = "https://example.org/rendered"
    canonical = "https://example.net/archive"
    material = "The report measured tidal changes and sediment transport in the harbour. " * 5
    at = time.time() - 2
    hit = SearchHit("Research candidate", original, position=1)

    class Browser:
        async def ensure_ready(self):
            return True

        async def browse(self, address):
            assert address == original
            return True

        async def read_content(self):
            return f"# Report\n\n{material}"

        def receipts(self):
            return {"extraction": {
                "page_bound": True, "final_url": resolved, "canonical_url": canonical,
                "title": "Report", "retrieved_at": at,
                "delivered_body_sha256": sha256((material + ("changed" if mismatch else "")).encode()).hexdigest(),
            }}

        async def close(self):
            pass

    monkeypatch.setattr(phantom_browser, "PhantomBrowser", lambda **_: Browser())
    pipeline = ResearchSearchPipeline(SearchArtifactStore(tmp_path / "observations.jsonl"))
    page = await pipeline._fetch_page_with_browser(hit)
    if mismatch:
        assert page is None
        return
    readings = pipeline._rerank_chunks("harbour sediment", ["harbour sediment"], [page], [hit])
    assert readings[0]["fetched_at"] == at
    assert readings[0]["resolved_url"] == resolved and readings[0]["canonical_url"] == canonical
    assert readings[0]["material_digest"] == source_text_digest(material)
    assert "Report" not in readings[0]["text"]


@pytest.mark.asyncio
async def test_uncached_retrieval_bypasses_retained_artifacts_and_candidate_hits(tmp_path, monkeypatch):
    from core.search import research_pipeline
    from core.search.research_pipeline import (
        ResearchSearchPipeline,
        SearchArtifactStore,
        SearchHit,
        recency_key,
    )
    from core.skills.web_search import EnhancedWebSearchSkill, WebSearchInput

    pipeline = ResearchSearchPipeline(SearchArtifactStore(tmp_path / "research.sqlite3"))
    skill = EnhancedWebSearchSkill()
    monkeypatch.setattr(skill, "pipeline", pipeline)
    query = "thermal insulation"
    old = SearchHit("Retained source", "https://past.example/insulation", "Previous passage", "old", 1)
    pipeline._store_cached_search_hits(recency_key(query, 0), [old])
    allowed_cache_reads = []
    legacy_queries = []

    def retained_artifact(*_args, **_kwargs):
        pytest.fail("A strict request read a retained artifact")

    def ddgs(asked, _limit, _days, *, allow_cached):
        assert asked == query
        allowed_cache_reads.append(allow_cached)
        return [] if not allow_cached else [old]

    def legacy(asked, _limit, _days):
        legacy_queries.append(asked)
        return []

    async def no_browser(*_args, **_kwargs):
        return []

    async def no_local(*_args, **_kwargs):
        pytest.fail("A strict request substituted an offline snapshot")

    monkeypatch.setattr(pipeline.artifact_store, "find_best", retained_artifact)
    monkeypatch.setattr(research_pipeline, "_ddgs_enabled", lambda: True)
    monkeypatch.setattr(pipeline, "_ddgs_search", ddgs)
    monkeypatch.setattr(pipeline, "_legacy_html_search", legacy)
    monkeypatch.setattr("core.search.engines_in_her_browser.hits_in_her_browser", no_browser)
    monkeypatch.setattr(skill, "_local_corpus_fallback_async", no_local)

    assert await pipeline._search_candidates([query], num_results=1) == [old]
    for context in ({}, {"source_candidates_only": True}):
        result = await skill.execute(WebSearchInput(query=query, require_uncached=True), context)
        assert result["ok"] is False and not result.get("results")
    assert allowed_cache_reads == [False, False]
    assert legacy_queries == [query, query]


def test_cached_mixed_results_rebuild_only_from_observed_pages(tmp_path):
    from dataclasses import replace
    from hashlib import sha256

    from core.search.research_pipeline import SearchArtifact

    pipeline = ResearchSearchPipeline(SearchArtifactStore(tmp_path / "retained.jsonl"))
    text = "The survey measured three ridges on the northern slope."
    page = {"title": "Survey", "url": "https://example.org/map", "text": text,
            "evidence_kind": "article_body", "fetched": True, "fetched_at": 100,
            "document_sha256": sha256(text.encode()).hexdigest()}
    listing = {"title": "Listing", "url": "https://example.org/listing", "text": "Unopened listing.",
               "evidence_kind": "search_snippet", "fetched": False}
    artifact = SearchArtifact(
        "archive", "survey ridges", "survey ridges", "Contaminated summary.", "Contaminated summary.",
        ["Unopened listing."], [listing], [listing, page], 100, 100, 100, 0.9, False, listing["url"],
    )
    result = pipeline._artifact_to_result(artifact, cached=True)
    assert result["answer"] == text and result["source"] == page["url"]
    assert result["chunks"] == [page] and result["facts"] == [text]
    assert all(result[key] and "listing" not in str(result[key]).lower()
               for key in ("results", "answer", "citations", "content", "result", "message"))
    legacy = pipeline._artifact_to_result(replace(artifact, evidence=[]), cached=True)
    assert legacy["results"] and legacy["facts"] == legacy["citations"] == []
    assert "unverified" in legacy["answer"] and not legacy["answer_verified"]


@pytest.mark.asyncio
@pytest.mark.parametrize("feed_type", ("json-ld", "rss", "atom", "section"))
async def test_recent_search_reads_a_publishers_dated_links_and_checks_the_address(tmp_path, monkeypatch, feed_type):
    from core.search import research_pipeline

    root = "https://publisher.example/"
    recent = datetime.now(UTC).replace(microsecond=0) - timedelta(hours=1)
    old = recent - timedelta(days=15)

    def listing(link, when=None, headline="Weathering report"):
        row = {"@type": "NewsArticle", "url": link, "headline": headline}
        if when is not None:
            row["datePublished"] = when.isoformat()
        return {"@type": "ListItem", "item": row}

    data = {"@type": "ItemList", "itemListElement": [
        listing("/ridge", recent, "Volcanic ridge weathering measurements"),
        listing("/elsewhere", recent, "Volcanic ridge weathering diversion"),
        listing("/past", old),
        listing("/undated"),
        listing("/", recent),
        listing("https://other.example/ridge", recent),
        listing("/ambiguous", recent),
        listing("/ambiguous", old),
        {"@type": "ListItem", "item": {"@type": 7}},
    ]}
    alternate = root + "feed.xml"
    section = root + "reports/"
    offered = section if feed_type == "section" else root
    if feed_type == "json-ld":
        markup = '<script type="application/ld+json">{"@type":"Thing","junk":}</script>'
        markup += f'<script type="application/ld+json">{json.dumps(data)}</script>'
        feed = ""
    else:
        syndication = "rss" if feed_type == "section" else feed_type
        markup = f'<link rel="alternate" type="application/{syndication}+xml" href="/feed.xml">'
        markup = '<link rel="alternate" type="application/rss+xml" href="https://other.example/feed">' + markup
        rows = [row["item"] for row in data["itemListElement"][:-1]]
        if syndication == "rss":
            entries = "".join(
                f'<item><title>{row["headline"]}</title><link>{row["url"]}</link><pubDate>'
                + (format_datetime(datetime.fromisoformat(row["datePublished"])) if "datePublished" in row else "")
                + "</pubDate></item>"
                for row in rows
            )
            feed = f"<rss><channel>{entries}</channel></rss>"
        else:
            entries = "".join(
                f'<entry><title>{row["headline"]}</title><link href="{row["url"]}"/>'
                f'<published>{row.get("datePublished", "")}</published></entry>'
                for row in rows
            )
            feed = f'<feed xmlns="http://www.w3.org/2005/Atom">{entries}</feed>'
    body = f"<head>{markup}</head><main><p>" + (
        "The publisher archives on-site research reports and regional bulletins. " * 10 + "</p></main>"
    )
    collection = '<script type="application/ld+json">{"@type":"CollectionPage"}</script>' + (
        "<main><p>" + "The publisher's section lists many research reports. " * 10 + "</p></main>"
    )
    report = ("Volcanic ridge weathering left a measurable layer of sediment. "
              "The field team measured the layer at each of six stations. ") * 7
    fetched = []

    class Gateway:
        def request(self, method, url, **kwargs):
            assert method == "GET" and kwargs["public_network_only"] is True
            fetched.append(url)
            if url == alternate:
                assert kwargs["follow_redirects"] is False and kwargs["max_response_bytes"] > len(feed)
                content = feed
            elif url == section:
                content = collection
            else:
                content = body if url == root else "<article><p>" + report + "</p></article>"
            return {
                "ok": True, "status_code": 200, "headers": {"content-type": "text/html"},
                "url": root + "unrelated" if url.endswith("/elsewhere") else url, "content": content.encode(),
            }

    async def discover(queries, *, num_results, recent_days, allow_cached):
        assert list(queries) == ["volcanic ridge weathering"] and recent_days == 7 and not allow_cached
        return [SearchHit("Publisher index", offered, position=1)]

    pipeline = ResearchSearchPipeline(SearchArtifactStore(tmp_path / "research.jsonl"))
    monkeypatch.setattr(research_pipeline, "get_network_gateway", Gateway)
    monkeypatch.setattr(pipeline, "_search_candidates", discover)
    result = await pipeline.search(
        "volcanic ridge weathering", num_results=3, retain=False, force_refresh=True,
        context={"recent_days": 7, "evidence_only": True, "read_result_pages": True},
    )

    infrastructure = [root, alternate] if feed else [root]
    if offered != root:
        infrastructure.insert(0, offered)
    assert fetched[:len(infrastructure)] == infrastructure
    assert set(fetched[len(infrastructure):]) == {root + "ridge", root + "elsewhere"}
    article, *_ = result["chunks"]
    assert "measurable layer" in article["text"] and article["fetched"]
    assert article["url"] == article["resolved_url"] == root + "ridge"
    assert article["listed_on"] == (alternate if feed else root) and article["publisher_date"] == recent.isoformat()
    assert result["results"][0]["url"] == root + "ridge"
    assert {item["url"] for item in result["citations"]} == {offered, root + "ridge"}
    from interface.routes.chat_desktop_evidence import _pages_from_search

    pages = {page["url"]: page for page in _pages_from_search(result)}
    assert pages[root + "ridge"]["evidence_kind"] == "article_body"
    assert pages[offered]["evidence_kind"] == ("publication_collection" if feed else "article_body")
    documents = {document["url"]: document for document in result["observed_documents"]}
    assert documents[root + "ridge"]["publisher_date"] == recent.isoformat()
    assert documents[root + "ridge"]["listed_on"] == (alternate if feed else root)
    assert bool(documents[offered].get("publication_collection")) is bool(feed)
    assert result["reading_coverage"]["attempted"] == 3


def test_publisher_date_is_bound_to_the_article_itself():
    import json

    from core.search.what_a_page_says_of_itself import publication_index

    address = "https://publication.example/research"
    linked = {"@type": "NewsArticle", "url": "/other", "headline": "Another article",
              "datePublished": "2026-12-21T13:00:00+00:00"}
    own = {"@type": "Article", "url": address, "headline": "The inspected article",
           "datePublished": "2026-12-20T13:00:00+00:00"}

    def inspected(rows: list[dict], meta: str = "") -> tuple:
        return publication_index(f'<script type="application/ld+json">{json.dumps(rows)}</script>{meta}', address)

    publications, _, _, dated = inspected([linked, own])
    assert dated == own["datePublished"]
    assert [entry.address for entry in publications] == ["https://publication.example/other"]
    assert inspected([linked])[3] == ""
    metadata = '<meta property="article:published_time" content="2026-12-19T13:00:00Z">'
    assert inspected([own], metadata)[3] == ""
    assert inspected([], metadata)[3] == "2026-12-19T13:00:00+00:00"
    assert inspected([{"@type": "CollectionPage"}, own], metadata)[3] == ""


@pytest.mark.asyncio
@pytest.mark.parametrize("destination", ["https://example.org/report", "https://example.org/other", ""])
async def test_rendered_page_inherits_the_publication_date_only_at_the_same_observed_address(tmp_path, monkeypatch, destination):
    address = "https://example.org/report"
    date = "2026-12-21T13:00:00+00:00"
    hit = SearchHit("Harbor report", address)
    pipeline = ResearchSearchPipeline(SearchArtifactStore(tmp_path / "research.jsonl"))

    async def read_http(*args, **kwargs):
        return SearchPage(address, hit.title, "Short reading", resolved_url=address, publisher_date=date)

    async def read_rendered(*args):
        return SearchPage(address, hit.title, "Longer reading", resolved_url=destination)

    monkeypatch.setattr(pipeline, "_fetch_page", read_http)
    monkeypatch.setattr(pipeline, "_fetch_page_with_browser", read_rendered)
    page, = await pipeline._fetch_pages([hit], deep=True)
    assert page.text == "Longer reading"
    assert page.publisher_date == (date if destination == address else "")
