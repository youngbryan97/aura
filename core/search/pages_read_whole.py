"""The pages a query finds, read whole and nothing synthesized from them.

The research pipeline (core/search/research_pipeline.py) reads pages to answer a question, and gives back the answer
and the passages that bear on it. A reader that wants the sources themselves, as a program's rebuild reads its own
manual and help pages (core/skills/program_dna_reconstruct.py), takes the pages here: the same search, the same
ranking, the same fetch, and every page's whole text.
"""
from __future__ import annotations

import asyncio
from collections.abc import Sequence
from typing import Any

__all__ = ["pages_about", "pages_from_browser_results"]


async def pages_from_browser_results(
    results: Sequence[tuple[str, str, str]], *, pipeline: Any = None, patience_s: float = 0.0,
) -> list[Any]:
    """Read the source pages in search result order through the public network gateway. A host that says when it may be
    asked again is asked once more then, where that is within ``patience_s``: Wikipedia says ten seconds to a reader who
    opens several of its pages together."""
    from core.runtime.what_a_host_has_left import held_back
    from core.search.research_pipeline import ResearchSearchPipeline, SearchHit

    if not results:
        return []
    pipeline = pipeline or ResearchSearchPipeline()
    hits = [
        SearchHit(url=url, title=title, source_engine="her_browser", position=position)
        for position, (url, title, _) in enumerate(results, 1)
    ]
    pages = await pipeline._fetch_pages(hits, deep=False)
    read = {page.url for page in pages}
    waits = [(float(held["retry_after_s"]), hit) for hit in hits if hit.url not in read and (held := held_back(hit.url)) is not None]
    within = [(wait, hit) for wait, hit in waits if wait <= patience_s]
    if within:
        await asyncio.sleep(max(wait for wait, _hit in within))
        pages += await pipeline._fetch_pages([hit for _wait, hit in within], deep=False)
        place = {hit.url: hit.position for hit in hits}
        pages.sort(key=lambda page: place.get(page.url, len(place)))
    return pages


async def pages_about(query: str, *, at_most: int = 4, deep: bool = False, pipeline: Any = None) -> list[Any]:
    """The pages ``query`` finds, best first, each read whole; [] where the query is empty or finds nothing."""
    from core.search.research_pipeline import ResearchSearchPipeline

    pipeline = pipeline or ResearchSearchPipeline()
    cleaned = query.strip()
    if not cleaned:
        return []
    hits = pipeline._rerank_hits(cleaned, await pipeline._search_candidates([cleaned], num_results=max(at_most, 5)))
    return await pipeline._fetch_pages(hits[:at_most], deep=deep) if hits else []
