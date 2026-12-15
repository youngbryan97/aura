"""Fetching one source must never destroy the whole search.

Typed into the live UI: "Can you look up what the current weather is in
Lisbon right now?"

The search SUCCEEDED — hits returned, "Tool web_search execution completed:
True", "Causal Link Recorded: web_search -> Success". Then one optional page
fetch called playwright's page.goto, which raised its own Error class. The
handler listed ImportError, ConnectionError, OSError, RuntimeError,
TimeoutError and AttributeError — playwright.Error is none of those — so the
exception escaped, the tool result became ok=False, and the person was told:

    I hit an error before I could finish that thought — the model lane was
    unavailable and the fallback was rate-limited.

None of which happened. The model lane was fine; a web page didn't load.

The pipeline already knows how to synthesize from snippets when no page can
be fetched — that path existed and was simply never reached. Enrichment is
optional by construction, so both fetch paths now swallow anything and skip
the hit.
"""

import inspect

import pytest

from core.search import research_pipeline

pytestmark = pytest.mark.unit


def _source_of(name: str) -> str:
    return inspect.getsource(getattr(research_pipeline.ResearchSearchPipeline, name))


@pytest.mark.parametrize("method", ["_fetch_page_with_browser", "_fetch_page"])
def test_a_single_page_fetch_swallows_anything(method: str):
    """A narrow except list is how the last one escaped."""
    source = _source_of(method)
    assert "except Exception" in source, (
        f"{method} must not let one page's failure escape into the search"
    )
    assert "record_degradation" in source, "silence is not allowed either"
    assert "return None" in source


@pytest.mark.asyncio
async def test_the_snippet_fallback_still_exists(monkeypatch):
    pipeline = research_pipeline.ResearchSearchPipeline()
    hit = research_pipeline.SearchHit("Harbor survey", "https://example.org/chart",
                                      "Harbor survey charts were revised after the winter storms.")

    async def candidates(*args, **kwargs):
        return [hit]

    async def failed(*args, **kwargs):
        raise RuntimeError("page unavailable")

    async def unexpected(*args, **kwargs):
        pytest.fail("discovery snippets cannot authorize model consultation")

    monkeypatch.setattr(pipeline, "_search_candidates", candidates)
    monkeypatch.setattr(pipeline, "_fetch_page", failed)
    monkeypatch.setattr(pipeline, "_fetch_page_with_browser", failed)
    monkeypatch.setattr(pipeline, "_reason", unexpected)
    result = await pipeline.search("harbor survey", deep=True, retain=False, force_refresh=True,
                                   context={"consult_model": True})
    assert result["reading_coverage"]["opened"] == 0
    assert hit.snippet in result["content"]
    assert result["chunks"][0]["evidence_kind"] == "search_snippet"
    assert result["facts"] == [] and result["answer_verified"] is False


@pytest.mark.asyncio
async def test_one_opened_page_cannot_vouch_for_an_unread_neighbor(monkeypatch):
    pipeline = research_pipeline.ResearchSearchPipeline()
    snippet = dict(url="https://example.org/a", title="Other", text="Unobserved material",
                   fetched=False, evidence_kind="search_snippet")
    article = dict(url="https://example.org/b", title="Chart", text="The survey found a sandbar.",
                   fetched=True, evidence_kind="article_body", fetched_at=12, document_sha256="a" * 64)
    prompts = []

    async def word(prompt, **kwargs):
        prompts.append(prompt)
        return '{"answer":"A sandbar."}'

    monkeypatch.setattr(pipeline, "_reason", word)
    result = await pipeline._synthesize_answer("survey", [snippet, article], {}, allow_model=True)
    assert len(prompts) == 1 and article["text"] in prompts[0] and snippet["text"] not in prompts[0]
    assert [row["url"] for row in result["citations"]] == [article["url"]]
    assert result["evidence"] == [snippet, article]
