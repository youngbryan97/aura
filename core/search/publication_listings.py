"""Match a publisher's dated entries to original and follow-up document reads."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

from core.search.recent_pages import publication_is_recent
from core.search.what_a_page_says_of_itself import (
    PUBLICATION_FEED_MAX_BYTES,
    DatedPublication,
    read_publication_feed,
)

if TYPE_CHECKING:
    from core.search.research_pipeline import ResearchSearchPipeline, SearchHit, SearchPage


def _same_publisher(source: str, target: str) -> bool:
    try:
        base, link = urlsplit(source), urlsplit(target)
        return bool(
            base.scheme in {"http", "https"} and base.hostname and base.username is None
            and (base.scheme, base.netloc, base.port) == (link.scheme, link.netloc, link.port)
            and link.geturl() == target and not link.fragment and not any(c.isspace() for c in target)
            and target.rstrip("/") != source.rstrip("/")
        )
    except ValueError:
        return False


class PublicationListings:
    """Keep the attempted addresses separate from the evidence for a publication date."""

    def __init__(self, pages: list[SearchPage], attempted: list[SearchHit], days: int) -> None:
        self._days = days
        self._now = datetime.now(UTC)
        self._seen = {url.rstrip("/") for page in pages for url in (page.url, page.resolved_url)}
        self._seen.update(hit.url.rstrip("/") for hit in attempted)
        self._entries: dict[str, tuple[DatedPublication, str]] = {}
        self._conflicts: set[str] = set()
        for page in pages:
            self._collect(page.publications, page.resolved_url or page.url)

    def _collect(self, publications: tuple[DatedPublication, ...], source: str) -> None:
        for publication in publications:
            address = publication.address
            if not _same_publisher(source, address):
                continue
            # Compare dates before applying the window. A newer listing must
            # not hide a disagreement with a date outside the window.
            when = publication.published_at
            first, _ = self._entries.setdefault(address, (publication, source))
            if (not isinstance(when, datetime) or when.utcoffset() is None
                    or first.published_at != when or not timedelta(0) <= self._now - when <= timedelta(days=self._days)):
                self._conflicts.add(address)

    def unread(self) -> list[DatedPublication]:
        return [entry for url, (entry, _) in self._entries.items()
                if url not in self._conflicts and url.rstrip("/") not in self._seen]

    def match(self, page: SearchPage) -> SearchPage | None:
        """Use only the listing of this exact observed article. Its own timestamp takes priority."""
        if (page.url != page.resolved_url or page.publication_collection or not page.text.strip()
                or page.url not in self._entries or page.url in self._conflicts):
            return None
        if page.publisher_date and not publication_is_recent(page.publisher_date, days=self._days, now=self._now):
            return None
        entry, source = self._entries[page.url]
        return replace(page, listed_on=source, publisher_date=page.publisher_date or entry.published_at.isoformat())

    async def supplement(self, pipeline: ResearchSearchPipeline, pages: list[SearchPage], deadline: float) -> None:
        """Consult one publisher feed, looking on its homepage if needed."""
        from core.search.research_pipeline import SearchHit

        feed = next((page.publication_feed for page in pages if page.publication_feed
                     and _same_publisher(page.resolved_url or page.url, page.publication_feed)), "")
        if not feed and (index := next((page for page in pages if page.publication_collection), None)):
            origin = urlsplit(index.resolved_url or index.url)
            homepage = origin._replace(path="/", query="", fragment="").geturl()
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining > 0 and homepage.rstrip("/") not in self._seen:
                home_budget = asyncio.timeout(min(remaining, 3.0))
                try:
                    async with home_budget:
                        home = await pipeline._fetch_page(None, SearchHit(index.title, homepage),
                                                          timeout_val=min(remaining, 3.0))
                except TimeoutError:
                    if not home_budget.expired():
                        raise
                    home = None
                if home and home.resolved_url.rstrip("/") == homepage.rstrip("/"):
                    self._collect(home.publications, home.resolved_url)
                    if _same_publisher(home.resolved_url, home.publication_feed):
                        feed = home.publication_feed
        remaining = deadline - asyncio.get_running_loop().time()
        if not feed or remaining <= 0 or feed.rstrip("/") in self._seen:
            return
        feed_budget = asyncio.timeout(min(remaining, 4.0))
        try:
            async with feed_budget:
                response = await pipeline._fetch_public_resource(
                    feed, timeout_val=min(remaining, 4.0), max_response_bytes=PUBLICATION_FEED_MAX_BYTES,
                    follow_redirects=False,
                )
                if response.get("ok") and response.get("url") == feed:
                    self._collect(await asyncio.to_thread(
                        read_publication_feed, bytes(response.get("content") or b""), feed,
                    ), feed)
        except TimeoutError:
            if not feed_budget.expired():
                raise
