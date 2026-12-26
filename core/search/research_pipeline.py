from __future__ import annotations

import asyncio
import hashlib
import html
import json
import logging
import os
import re
import sqlite3
import sys
import time
from collections import deque
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from core.conversation.word_markers import names_any
from core.governance_context import local_internal_governed_scope
from core.runtime.atomic_writer import interprocess_file_lock
from core.runtime.errors import record_degradation
from core.runtime.file_write_gateway import get_file_write_gateway
from core.runtime.lockdep import checked_lock
from core.runtime.network_gateway import get_network_gateway
from core.runtime.state_ownership import state_root
from core.search.how_near import nothing_about
from core.search.page_text import observed_page_passages
from core.search.recent_pages import ddg_within, ddgs_timelimit, recency_key
from core.search.what_a_page_says_of_itself import (
    PUBLICATION_FEED_MAX_BYTES,
    DatedPublication,
    publication_index,
    read_publication_feed,
)
from core.search.what_pages_agree_on import borne_out
from core.security.search_query_privacy import LOCAL_ADDRESS_ERROR, has_private_search_address
from core.thought_stream import get_emitter
from core.utils.readable_text import source_text_digest
from core.utils.where_a_link_goes import where_a_link_goes

logger = logging.getLogger("Aura.SearchPipeline")

_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
}

#: Said from where the clock of the person asking stands.
_SAID_FROM_NOW = {
    "current",
    "currently",
    "today",
    "latest",
    "recent",
    "recently",
    "now",
    # Temporal deictics. "today" and "now" were here; the rest of the family
    # was not, so "who won the election yesterday" and "what happened last
    # night" were classified as timeless and could be answered from a dated
    # snapshot. Anything anchored to the speaker's clock needs a live source.
    "yesterday",
    "tomorrow",
    "tonight",
    "this morning",
    "this afternoon",
    "this evening",
    "last night",
    "this week",
    "last week",
    "this month",
    "last month",
    "this year",
    "so far this",
    "right now",
    "at the moment",
    "today's",
    "upcoming",
    "just announced",
    "still",
}
_CURRENTNESS_TERMS = _SAID_FROM_NOW | {
    "news", "price", "weather", "stock", "score", "schedule", "release date", "live", "breaking", "as of",
}

_STOP_WORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "how",
    "i",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "that",
    "the",
    "this",
    "to",
    "was",
    "what",
    "when",
    "where",
    "who",
    "why",
    "with",
}

_PROMPT_FILLERS = (
    "can you",
    "could you",
    "would you",
    "please",
    "look up",
    "find out",
    "search for",
    "search the web for",
    "google",
    "check online",
    "tell me",
)

_SOURCE_DOCUMENT_TERMS = (
    "story",
    "article",
    "post",
    "page",
    "thread",
    "document",
    "source",
    "text",
    "link",
    "paper",
    "report",
    "guide",
    "entry",
)

_SOURCE_SUMMARY_TERMS = (
    "what happens",
    "summary",
    "summarize",
    "summarise",
    "recap",
    "plot",
    "ending",
    "how does it end",
    "what does it say",
    "read it",
    "read this",
    "read that",
)

_NOISY_RESULT_HOST_TERMS = (
    "youtube.com",
    "youtu.be",
    "google.com",
    "bing.com",
    "duckduckgo.com",
    "googleadservices.com",
)

_SEARCH_HIT_CACHE_TTL_SECONDS = 10 * 60
_MAX_CACHED_QUERIES = 512
_SEARCH_HIT_CACHE_LOCK = checked_lock("search.retrieval_cache")
_SEARCH_HIT_CACHE: dict[tuple[str, int], tuple[float, list[SearchHit]]] = {}


def _ddgs_enabled() -> bool:
    """Gate the native DDGS/primp lane behind an explicit opt-in on macOS.

    We have observed hard SIGABRT crashes inside primp on macOS 26.x. The
    legacy HTML search is less capable, but it fails gracefully instead of
    taking down the whole interpreter. Operators can opt back in explicitly
    once that upstream stack is stable again.
    """
    flag = os.getenv("AURA_ENABLE_UNSAFE_DDGS", "").strip().lower()
    if flag in {"1", "true", "yes", "on"}:
        return True
    if sys.platform == "darwin":
        return False
    return True


def _normalize_text(text: str, *, limit: int = 0) -> str:
    cleaned = re.sub(r"\s+", " ", str(text or "")).strip()
    if limit > 0 and len(cleaned) > limit:
        return cleaned[: limit - 1].rstrip() + "…"
    return cleaned


def _normalize_query(text: str) -> str:
    cleaned = str(text or "").strip().lower()
    for filler in _PROMPT_FILLERS:
        if cleaned.startswith(filler + " "):
            cleaned = cleaned[len(filler) + 1 :].strip()
    cleaned = re.sub(r"[\"'`]+", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.strip(" .?!,")


#: The passages an answer is quoted from: as many as are kept as evidence.
_CHUNKS_QUOTED = 5
#: How many sentences of them are quoted.
_SENTENCES_QUOTED = 3


def _tokenize(text: str) -> list[str]:
    return [
        token
        for token in re.findall(r"[a-z0-9]+", str(text or "").lower())
        if len(token) >= 3 and token not in _STOP_WORDS
    ]


def sentences_read_in(readings: Iterable[tuple[str, str]], *, longest: int = 200, shortest: int = 35) -> dict[str, str]:
    """Each sentence of ``readings``, each (the page it is from, its text), once, with the first page that says it."""
    said: dict[str, str] = {}
    for page, text in readings:
        for sentence in re.split(r"(?<=[.!?])\s+", text):
            clean = _normalize_text(sentence, limit=longest)
            if len(clean) >= shortest:
                said.setdefault(clean, page)
    return said


def quoted_for(asked: str, readings: Iterable[tuple[str, str]]) -> str:
    """What ``readings`` say that answers ``asked``: the three sentences nearest to it that other pages bear out. Empty where
    none holds a word of it."""
    said = sentences_read_in(readings)
    sentences = list(said)
    order = borne_out(asked, [(page, sentence) for sentence, page in said.items()], _tokenize)
    return " ".join(sentences[place] for place in order[:_SENTENCES_QUOTED])


def _domain(url: str) -> str:
    return urlparse(url).netloc.lower()


def _now() -> float:
    return time.time()


def _freshness_window(query: str) -> int:
    # Word boundaries, not containment: "now" sits inside "know", so "i dont
    # know what to do next" was treated as a question about the last hour.
    lowered = str(query or "").lower()
    if names_any(lowered, _CURRENTNESS_TERMS):
        return 60 * 60
    if names_any(lowered, ("version", "release", "pricing")):
        return 6 * 60 * 60
    return 14 * 24 * 60 * 60


def _query_is_current(query: str) -> bool:
    return names_any(query, _CURRENTNESS_TERMS)


def is_said_from_now(query: str) -> bool:
    """Whether a word of it stands on the clock: "yesterday", "the latest". A price or a score alone has no date."""
    return names_any(query, _SAID_FROM_NOW)


def _quoted_phrases(text: str) -> list[str]:
    phrases: list[str] = []
    # Boundary-guarded: a contraction is not a quotation.
    for group in re.findall(
        r"[\"“”]([^\"“”]{4,200})[\"“”]|(?<![A-Za-z])'([^']{4,200})'(?![A-Za-z])",
        str(text or ""),
    ):
        phrase = group[0] or group[1]
        cleaned = _normalize_text(phrase)
        if cleaned and cleaned not in phrases:
            phrases.append(cleaned)
    return phrases


def query_requires_source_reading(query: str) -> bool:
    lowered = _normalize_query(query)
    if not lowered:
        return False
    if _quoted_phrases(query):
        return True
    if names_any(lowered, _SOURCE_SUMMARY_TERMS):
        return True
    if names_any(lowered, _SOURCE_DOCUMENT_TERMS) and names_any(
        lowered,
        (
            "what happens",
            "summary",
            "summarize",
            "summarise",
            "ending",
            "read",
            "tell me",
            "what does it say",
            "look up",
            "search for",
            "find",
        )
    ):
        return True
    if re.search(r"\btitle\b", lowered) or re.search(r"\burl\b", lowered):
        return True
    return False


from core.search.page_text import _html_to_text  # noqa: E402,F401  (callers import it from here)


def _normalized_match_text(*parts: str) -> str:
    combined = " ".join(str(part or "") for part in parts if str(part or "").strip())
    combined = combined.lower()
    combined = re.sub(r"[^a-z0-9]+", " ", combined)
    return re.sub(r"\s+", " ", combined).strip()


def _extract_title(raw_html: str) -> str:
    match = re.search(r"(?is)<title[^>]*>(.*?)</title>", raw_html)
    return _normalize_text(html.unescape(match.group(1))) if match else ""


@dataclass(slots=True)
class SearchHit:
    title: str
    url: str
    snippet: str = ""
    source_engine: str = ""
    position: int = 0


@dataclass(slots=True)
class SearchPage:
    url: str
    title: str
    text: str
    snippet: str = ""
    source_engine: str = ""
    position: int = 0
    fetched_at: float = field(default_factory=_now)
    #: How much text the page had before its prose was taken; deep search
    #: asks the browser for a page only when this, not the prose, was short.
    read_chars: int = 0
    resolved_url: str = ""
    canonical_url: str = ""
    publications: tuple[DatedPublication, ...] = ()
    publication_feed: str = ""
    publication_collection: bool = False
    listed_on: str = ""
    publisher_date: str = ""

    def observed_document(self) -> dict[str, Any]:
        """Describe the full reading even when a consumer keeps only an excerpt."""
        return {
            "url": self.url,
            "title": self.title,
            "fetched": True,
            "fetched_at": self.fetched_at,
            "document_chars": len(self.text),
            "document_sha256": hashlib.sha256(self.text.encode("utf-8", errors="replace")).hexdigest(),
            "material_digest": source_text_digest(self.text) if self.resolved_url else "",
            "resolved_url": self.resolved_url,
            "canonical_url": self.canonical_url,
            "evidence_kind": "article_body",
            **({"publication_collection": True} if self.publication_collection else {}),
            **({"listed_on": self.listed_on, "publisher_date": self.publisher_date} if self.publisher_date else {}),
        }


@dataclass(slots=True)
class SearchArtifact:
    artifact_id: str
    query: str
    normalized_query: str
    answer: str
    summary: str
    facts: list[str]
    citations: list[dict[str, str]]
    evidence: list[dict[str, Any]]
    created_at: float
    updated_at: float
    freshness_seconds: int
    confidence: float
    current: bool
    source: str
    skill: str = "web_search"
    request_sha256: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class SearchArtifactStore:
    """Bounded storage for prior search renderings and their source material."""

    MAX_RECORDS = 500

    def __init__(self, path: Path | None = None):
        self.path = path or self._default_path()

    @staticmethod
    def _default_path() -> Path:
        try:
            from core.config import config

            return config.paths.data_dir / "search" / "web_artifacts.jsonl"
        except (ImportError, AttributeError):
            return state_root() / "data" / "search" / "web_artifacts.jsonl"

    def _read_all(self, *, for_write: bool = False) -> list[SearchArtifact]:
        records: deque[SearchArtifact] = deque(maxlen=self.MAX_RECORDS)
        try:
            with self.path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    payload = str(line or "").strip()
                    if not payload:
                        continue
                    try:
                        data = json.loads(payload)
                    except json.JSONDecodeError:
                        continue
                    try:
                        records.append(SearchArtifact(**data))
                    except TypeError:
                        continue
        except FileNotFoundError:
            return []
        except OSError as exc:
            if for_write:
                raise
            record_degradation("research_artifact_store", exc, severity="debug",
                               action="the prior search could not be read")
        return list(records)

    def keep(self, artifact: SearchArtifact) -> bool:
        """Commit a replayable record without racing another writer or tearing the current file.

        Not named ``append``: the async write ratchet (tests/test_async_write_lane_ratchet.py) resolves a call by its
        bare name within a file, and took every list's append in this file for this write."""
        try:
            lock_path = self.path.with_suffix(self.path.suffix + ".lock")
            with interprocess_file_lock(lock_path), local_internal_governed_scope(
                "research_artifact_store.append", domain="state_mutation",
            ):
                records = self._read_all(for_write=True)
                latest = {item.artifact_id: item for item in records}
                previous = latest.get(artifact.artifact_id)
                if previous is not None and previous.updated_at >= artifact.updated_at:
                    return True
                gateway = get_file_write_gateway()
                if previous is None and len(records) < self.MAX_RECORDS:
                    gateway.append_text(self.path, json.dumps(artifact.to_dict(), ensure_ascii=True) + "\n",
                                        source="research_artifact_store.append")
                else:
                    latest[artifact.artifact_id] = artifact
                    retained = sorted(latest.values(), key=lambda item: item.updated_at)[-self.MAX_RECORDS:]
                    if artifact not in retained:
                        return False
                    payload = "".join(json.dumps(item.to_dict(), ensure_ascii=True) + "\n" for item in retained)
                    gateway.write_text(self.path, payload, source="research_artifact_store.compact")
            return True
        except (OSError, RuntimeError) as exc:
            record_degradation("research_artifact_store", exc, severity="warning",
                               action="continued with source evidence without claiming search replay was saved")
            return False

    def find_best(
        self,
        query: str,
        *,
        freshness_seconds: int | None = None,
        allow_stale: bool = False,
        force_refresh: bool = False,
    ) -> SearchArtifact | None:
        if force_refresh:
            return None
        if not query:
            return None
        freshest = freshness_seconds if freshness_seconds is not None else _freshness_window(query)
        now = _now()
        request_digest = hashlib.sha256(query.encode("utf-8")).hexdigest()
        exact = (
            artifact for artifact in self._read_all()
            if (artifact.request_sha256 == request_digest if artifact.request_sha256 else artifact.query == query)
            and (allow_stale or 0.0 <= now - artifact.updated_at <= freshest)
        )
        return max(exact, key=lambda artifact: artifact.updated_at, default=None)


class ResearchSearchPipeline:
    """Bounded web retrieval with attributed passages and retention."""

    MAX_PAGES = 20
    CONCURRENT_REQUESTS = 6
    CONCURRENT_BROWSER_READS = 2
    BROWSER_READ_BUDGET_S = 30.0
    PAGE_READ_BUDGET_S = 120.0

    def __init__(self, artifact_store: SearchArtifactStore | None = None):
        self.artifact_store = artifact_store or SearchArtifactStore()

    async def discover_sources(
        self, query: str, *, num_results: int, recent_days: int = 0, force_refresh: bool = False,
    ) -> dict[str, Any]:
        """Offer addresses in retrieval order for a caller that will read the pages."""
        cleaned = query.strip()
        num_results = max(1, min(num_results, self.MAX_PAGES))
        if not cleaned:
            return {"ok": False, "error": "No search query provided."}
        if has_private_search_address(cleaned):
            return {"ok": False, "error": LOCAL_ADDRESS_ERROR}
        hits = await self._search_candidates(
            [cleaned], num_results=num_results, recent_days=recent_days, allow_cached=not force_refresh,
        )
        results = [asdict(hit) for hit in hits[:num_results]]
        if not results:
            return {"ok": False, "error": "Source discovery returned no results.", "query": cleaned, "results": []}
        return {"ok": True, "query": cleaned, "results": results, "count": len(results),
                "mode": "source_discovery"}

    async def search(
        self,
        query: str,
        *,
        num_results: int = 5,
        deep: bool = False,
        retain: bool | None = None,
        context: dict[str, Any] | None = None,
        force_refresh: bool = False,
    ) -> dict[str, Any]:
        search_started = time.perf_counter()
        timing_ms: dict[str, float] = {}
        emitter = get_emitter()
        ctx = dict(context or {})
        if has_private_search_address(query):
            return {"ok": False, "error": LOCAL_ADDRESS_ERROR}
        evidence_only = bool(ctx.get("evidence_only"))
        cleaned_query = query.strip()
        num_results = max(1, min(num_results, self.MAX_PAGES))
        if not cleaned_query:
            return {"ok": False, "error": "No search query provided."}

        freshness_seconds = _freshness_window(cleaned_query)
        recent_days = max(0, int(ctx.get("recent_days") or 0))
        # A cached answer is a prior rendering. When the caller requires
        # source evidence or has changed the retrieval scope, read again.
        cached = None
        if not (evidence_only or recent_days or force_refresh):
            cached = await asyncio.to_thread(
                self.artifact_store.find_best, query, freshness_seconds=freshness_seconds,
            )
        if cached is not None and deep:
            observed = {row.get("resolved_url") or row["url"] for row in observed_page_passages(cached.evidence)}
            if len(observed) < num_results:
                cached = None
        if cached is not None and await asyncio.to_thread(
            nothing_about, cleaned_query,
            [f"{row.get('title') or ''}. {str(row.get('text') or '')[:360]}" for row in cached.evidence],
        ):
            cached = None  # kept from an engine that answered about something else
        if cached is not None:
            emitter.emit("Search Reopened", f"Retrieved an earlier search for '{cleaned_query}'.", category="Research")
            result = self._artifact_to_result(cached, cached=True)
            if retain:
                result["retained"] = True
            return result

        emitter.emit("Searching...", f"Gathering sources for: {cleaned_query}", category="Research")
        admitted_queries = [cleaned_query]
        source_reading = query_requires_source_reading(cleaned_query)
        candidate_count = num_results if evidence_only and source_reading else max(num_results, 5)
        if deep and not evidence_only:
            candidate_count = self.MAX_PAGES
        stage_started = time.perf_counter()
        hits = await self._search_candidates(
            admitted_queries,
            num_results=candidate_count, recent_days=recent_days, allow_cached=not force_refresh,
        )
        timing_ms["candidate_search"] = round(
            (time.perf_counter() - stage_started) * 1000.0,
            1,
        )
        hits = self._rerank_hits(cleaned_query, hits)[:candidate_count]
        if hits and await asyncio.to_thread(nothing_about, cleaned_query, [f"{hit.title}. {hit.snippet}" for hit in hits]):
            logger.info("Nothing found is about the query, and none of it is taken.")
            hits = []
        if not hits:
            emitter.emit("Search Failed", f"No results found for '{cleaned_query}'.", level="warning", category="Research")
            return {
                "ok": False,
                "error": f"No results found for '{cleaned_query}'.",
                "query": cleaned_query,
                "results": [],
                "result": "",
                "source": "none",
                "mode": "standard",
            }

        wanted_pages = num_results if deep or source_reading else min(num_results, 3)
        emitter.emit("Reading Sources", f"Opening up to {wanted_pages} result pages.", category="Research")

        stage_started = time.perf_counter()
        attempted: list[SearchHit] = []
        opened: dict[str, SearchPage] = {}
        current = _query_is_current(query)
        budget_ended = False
        deadline = asyncio.get_running_loop().time() + self.PAGE_READ_BUDGET_S
        while len(opened) < wanted_pages:
            first = len(attempted)
            group = hits[first:first + wanted_pages - len(opened)]
            if not group:
                break
            attempted.extend(group)
            completed: dict[str, SearchPage] = {}
            within_budget = asyncio.timeout_at(deadline)
            try:
                async with within_budget:
                    observed = await self._fetch_pages(group, deep=deep, current=current, completed=completed)
            except asyncio.CancelledError:
                # The desktop deadline can expire while sibling pages are
                # still loading. Preserve completed reads in request order.
                from core.search.gathered_sources import record_gathered

                for hit in group:
                    if (page := completed.get(hit.url)) is not None:
                        opened.setdefault(page.resolved_url or page.url, page)
                try:
                    record_gathered(cleaned_query, opened.values() or attempted)
                except (AttributeError, TypeError, ValueError):
                    logger.warning("Could not retain interrupted reads", exc_info=True)
                raise
            except TimeoutError:
                if not within_budget.expired():
                    raise
                observed = [completed[hit.url] for hit in group if hit.url in completed]
                budget_ended = True
            for page in observed:
                opened.setdefault(page.resolved_url or page.url, page)
            if budget_ended:
                break
        pages = list(opened.values())

        # Record what is in hand BEFORE the summary is attempted.
        #
        # LIVE, 2026-08-22: five pages were fetched, the synthesis ran past the
        # caller's 35-second budget, and asyncio.wait_for cancelled the task —
        # taking the five pages with it. The turn ended in "I couldn't get to
        # an answer I'd stand behind" while the sources sat in memory.
        try:
            from core.search.gathered_sources import record_gathered

            record_gathered(cleaned_query, pages or attempted)
        except (ImportError, AttributeError, TypeError, ValueError) as exc:
            # The comment above is the live defect this record exists to
            # prevent: five pages gathered and the turn answering "I
            # couldn't get to an answer I'd stand behind". A record that
            # does not land puts it back, silently.
            logger.warning("Gathered sources were not recorded: %s", exc)

        if recent_days and not budget_ended:
            linked_hits, linked_pages, link_budget_ended = await self._read_listed_publications(
                cleaned_query, pages, attempted, days=recent_days, limit=min(2, wanted_pages), deadline=deadline,
            )
            attempted.extend(linked_hits)
            if linked_pages:
                pages = [*linked_pages, *pages]
                linked_addresses = {page.url for page in linked_pages}
                hits = [*(hit for hit in linked_hits if hit.url in linked_addresses), *hits]
                try:
                    record_gathered(cleaned_query, pages)
                except (ImportError, AttributeError, TypeError, ValueError) as exc:
                    logger.warning("Linked source readings were not recorded: %s", exc)
            budget_ended = budget_ended or link_budget_ended
        timing_ms["source_fetch"] = round((time.perf_counter() - stage_started) * 1000.0, 1)

        if pages:
            emitter.emit("Reading Results", f"Selecting passages from {len(pages)} pages.", category="Research")
        else:
            emitter.emit("Search Snippets", "The result contains search snippets.", level="warning", category="Research")

        evidence_limit = max(5, wanted_pages)
        read_addresses = {page.url for page in pages}
        evidence_hits = [hit for hit in attempted if hit.source_engine != "publisher_listing" or hit.url in read_addresses]
        chunks = self._rerank_chunks(cleaned_query, admitted_queries, pages, evidence_hits,
                                     evidence_limit=max(8, evidence_limit))
        allow_model = ctx.get("consult_model") is True and not evidence_only
        stage_started = time.perf_counter()
        synthesized = await self._synthesize_answer(
            cleaned_query, chunks, ctx, allow_model=allow_model, evidence_limit=evidence_limit,
        )
        timing_ms["synthesis"] = round(
            (time.perf_counter() - stage_started) * 1000.0,
            1,
        )

        emitter.emit("Research Complete", f"Collected material from {len(synthesized['citations'])} citations.",
                     level="success", category="Research")

        result = {
            "ok": True,
            "query": cleaned_query,
            "expanded_queries": admitted_queries,
            "results": [asdict(hit) for hit in hits[:num_results]],
            "answer": synthesized["answer"],
            "facts": synthesized["facts"],
            "confidence": 0.0,
            "answer_verified": False,
            "citations": synthesized["citations"],
            "summary": synthesized["answer"] or hits[0].snippet,
            "source": synthesized["citations"][0]["url"] if synthesized["citations"] else hits[0].url,
            "mode": "deep" if deep else "standard",
            "synthesis_mode": synthesized["mode"],
            "timing_ms": timing_ms,
            "count": len(hits[:num_results]),
            "reading_coverage": {"requested": wanted_pages, "attempted": len(attempted), "opened": len(pages),
                                 "budget_ended": budget_ended},
            "chunks": synthesized["evidence"],
            "content": "\n\n".join(item["text"] for item in synthesized["evidence"][:3]),
        }
        if ctx.get("read_result_pages") is True:
            result["observed_documents"] = [
                {**page.observed_document(), "url": page.resolved_url or page.url, "text": page.text[:600]}
                for page in pages
            ]
        result["result"] = result["answer"] or result["content"] or self._format_hits(hits[:num_results])
        result["message"] = self._format_message(cleaned_query, result)
        timing_ms["total"] = round(
            (time.perf_counter() - search_started) * 1000.0,
            1,
        )
        logger.info(
            "Research stages for %r: candidates=%.1fms fetch=%.1fms synthesis=%.1fms total=%.1fms mode=%s",
            cleaned_query[:100],
            timing_ms["candidate_search"],
            timing_ms["source_fetch"],
            timing_ms["synthesis"],
            timing_ms["total"],
            result["synthesis_mode"],
        )

        should_retain = self._should_retain(cleaned_query, deep=deep, retain=retain, context=ctx, result=result)
        if should_retain:
            artifact = self._result_to_artifact(result, freshness_seconds=freshness_seconds, request=query)
            retained, basis = await self._retain_artifact(artifact, ctx)
            result["retention_basis"] = basis
            result["retained"] = retained
            if retained:
                result["artifact_id"] = artifact.artifact_id

        return result

    async def _read_listed_publications(
        self, query: str, pages: list[SearchPage], attempted: list[SearchHit], *,
        days: int, limit: int, deadline: float,
    ) -> tuple[list[SearchHit], list[SearchPage], bool]:
        now = datetime.now(UTC)
        already_read = {address.rstrip("/") for page in pages for address in (page.url, page.resolved_url)}
        already_read.update(hit.url.rstrip("/") for hit in attempted)
        candidates: dict[str, tuple[DatedPublication, str]] = {}
        def collect(publications: tuple[DatedPublication, ...], source: str) -> None:
            for publication in publications:
                age_days = (now - publication.published_at).total_seconds() / 86400
                if 0 <= age_days <= days and publication.address.rstrip("/") not in already_read:
                    candidates.setdefault(publication.address, (publication, source))

        for page in pages:
            collect(page.publications, page.resolved_url or page.url)
        if len(candidates) < limit:
            feed = next((page.publication_feed for page in pages if page.publication_feed), "")
            if not feed and (index := next((page for page in pages if page.publication_collection), None)):
                origin = urlparse(index.resolved_url or index.url)
                homepage = origin._replace(path="/", params="", query="", fragment="").geturl()
                remaining = deadline - asyncio.get_running_loop().time()
                if remaining > 0 and homepage.rstrip("/") not in already_read:
                    home_budget = asyncio.timeout(min(remaining, 3.0))
                    try:
                        async with home_budget:
                            home = await self._fetch_page(None, SearchHit(index.title, homepage),
                                                          timeout_val=min(remaining, 3.0))
                    except TimeoutError:
                        if not home_budget.expired():
                            raise
                        home = None
                    if home and home.resolved_url.rstrip("/") == homepage.rstrip("/"):
                        collect(home.publications, home.resolved_url)
                        feed = home.publication_feed
            if feed:
                remaining = deadline - asyncio.get_running_loop().time()
                if remaining <= 0:
                    return [], [], True
                feed_budget = asyncio.timeout(min(remaining, 4.0))
                try:
                    async with feed_budget:
                        response = await self._fetch_public_resource(
                            feed, timeout_val=min(remaining, 4.0), max_response_bytes=PUBLICATION_FEED_MAX_BYTES,
                            follow_redirects=False,
                        )
                        publications = await asyncio.to_thread(
                            read_publication_feed, bytes(response.get("content") or b""), feed,
                        ) if response.get("ok") and response.get("url") == feed else ()
                except TimeoutError:
                    if not feed_budget.expired():
                        raise
                    publications = ()
                collect(publications, feed)
        source_reading = query_requires_source_reading(query)
        chosen = sorted(candidates.values(), key=lambda row: (
            -self._hit_relevance_score(query, row[0].title, row[0].address, rank=1, source_reading=source_reading),
            -row[0].published_at.timestamp(), row[0].address,
        ))[:limit]
        hits = [SearchHit(publication.title, publication.address, source_engine="publisher_listing", position=index)
                for index, (publication, _) in enumerate(chosen, 1)]
        if not hits:
            return [], [], False
        if asyncio.get_running_loop().time() >= deadline:
            return [], [], True
        completed: dict[str, SearchPage] = {}
        interruption: BaseException | None = None
        within_budget = asyncio.timeout_at(deadline)
        try:
            async with within_budget:
                found = await self._fetch_pages(hits, deep=False, current=False, completed=completed)
        except (TimeoutError, asyncio.CancelledError) as exc:
            if isinstance(exc, TimeoutError) and not within_budget.expired():
                raise
            interruption = exc
            found = [completed[hit.url] for hit in hits if hit.url in completed]
        retained = []
        for page in found:
            if page.url in candidates and page.url.rstrip("/") == page.resolved_url.rstrip("/"):
                publication, source = candidates[page.url]
                own_date = page.publisher_date
                if own_date and not 0 <= (now - datetime.fromisoformat(own_date)).total_seconds() <= days * 86400:
                    continue
                retained.append(replace(page, listed_on=source, publisher_date=own_date or publication.published_at.isoformat()))
        if isinstance(interruption, asyncio.CancelledError):
            if retained:
                from core.search.gathered_sources import record_gathered

                try:
                    record_gathered(query, [*retained, *pages])
                except (AttributeError, TypeError, ValueError):
                    logger.warning("Could not retain interrupted publication reads", exc_info=True)
            raise interruption
        return hits, retained, isinstance(interruption, TimeoutError)

    async def _search_candidates(
        self, queries: Iterable[str], *, num_results: int, recent_days: int = 0, allow_cached: bool = True,
    ) -> list[SearchHit]:
        aggregated: dict[str, SearchHit] = {}
        ordered: list[SearchHit] = []
        use_ddgs = _ddgs_enabled()

        async def _search_one(query: str) -> list[SearchHit]:
            if allow_cached:
                cached_hits = self._load_cached_search_hits(recency_key(query, recent_days), limit=num_results)
                if cached_hits:
                    return cached_hits
            if use_ddgs:
                ddgs_hits = await asyncio.to_thread(
                    self._ddgs_search, query, num_results, recent_days, allow_cached=allow_cached,
                )
                if ddgs_hits:
                    return ddgs_hits
            found = await asyncio.to_thread(self._legacy_html_search, query, num_results, recent_days)
            if not found:  # no engine answers a fetch: asked in her own browser
                from core.search.engines_in_her_browser import hits_in_her_browser

                found = await hits_in_her_browser(query, num_results, SearchHit, recent_days=recent_days)
                self._store_cached_search_hits(recency_key(query, recent_days), found)
            return found

        # Each supplied query is admitted before cache lookup or provider selection.
        query_list = [query for query in queries if not has_private_search_address(query)]
        batches = await asyncio.gather(
            *(_search_one(query) for query in query_list),
            return_exceptions=True,
        )
        for query, batch in zip(query_list, batches, strict=True):
            if isinstance(batch, asyncio.CancelledError):
                raise batch
            if isinstance(batch, Exception):
                record_degradation("research_pipeline.search_candidates", batch)
                logger.debug("Candidate search failed for %s: %s", query, batch)
                continue
            hits = batch
            for hit in hits:
                normalized_url = hit.url.rstrip("/")
                if not normalized_url or normalized_url in aggregated:
                    continue
                aggregated[normalized_url] = hit
                ordered.append(hit)
                if len(ordered) >= max(8, num_results):
                    return ordered
        return ordered

    def _ddgs_search(
        self, query: str, num_results: int, recent_days: int = 0, *, allow_cached: bool = True,
    ) -> list[SearchHit]:
        if not _ddgs_enabled() or has_private_search_address(query):
            return []

        ddgs_cls = None
        try:
            from ddgs import DDGS

            ddgs_cls = DDGS
        except ImportError:
            try:
                from duckduckgo_search import DDGS

                ddgs_cls = DDGS
            except ImportError:
                # not a failure: neither package is installed, and the
                # caller checks for None before searching.
                ddgs_cls = None

        if ddgs_cls is None:
            return []

        hits: list[SearchHit] = []
        try:
            with ddgs_cls(timeout=8) as client:
                methods = []
                if (_query_is_current(query) or recent_days) and hasattr(client, "news"):
                    methods.append(("news", {"max_results": max(4, num_results), **ddgs_timelimit(recent_days)}))
                methods.append(("text", {"max_results": max(4, num_results), **ddgs_timelimit(recent_days)}))

                for method_name, kwargs in methods:
                    method = getattr(client, method_name, None)
                    if method is None:
                        continue
                    try:
                        rows = method(query, **kwargs)
                    except TypeError:
                        if recent_days:
                            continue
                        rows = method(query)
                    for idx, row in enumerate(list(rows or [])[:num_results], start=1):
                        title = _normalize_text(str(row.get("title") or row.get("body") or ""), limit=220)
                        url = _normalize_text(str(row.get("href") or row.get("url") or ""), limit=500)
                        snippet = _normalize_text(str(row.get("body") or row.get("snippet") or ""), limit=360)
                        if title and url:
                            hits.append(
                                SearchHit(
                                    title=title,
                                    url=url,
                                    snippet=snippet,
                                    source_engine=f"ddgs:{method_name}",
                                    position=idx,
                                )
                            )
        except (ConnectionError, OSError, RuntimeError, TimeoutError, TypeError) as exc:
            record_degradation('research_pipeline', exc)
            logger.debug("DDGS search failed for %s: %s", query, exc)
            return self._load_cached_search_hits(recency_key(query, recent_days), limit=num_results) if allow_cached else []

        deduped = self._dedupe_hits(hits)
        if deduped:
            self._store_cached_search_hits(recency_key(query, recent_days), deduped)
        return deduped

    def _legacy_html_search(self, query: str, num_results: int, recent_days: int = 0) -> list[SearchHit]:
        if has_private_search_address(query):
            return []

        import urllib.parse

        from bs4 import BeautifulSoup

        from core.search.engines_in_her_browser import are_decoys, left_alone, whether_it_answered

        encoded = urllib.parse.quote_plus(query)
        endpoints = (
            ("https://html.duckduckgo.com/html/?q=", "ddg_html", self._parse_ddg_html_results),
            ("https://lite.duckduckgo.com/lite/?q=", "ddg_lite", self._parse_ddg_lite_results),
            ("https://www.bing.com/search?format=rss&q=", "bing_rss", self._parse_bing_rss_results),
            ("https://www.bing.com/search?q=", "bing_html", self._parse_bing_html_results),
        )

        aggregated: list[SearchHit] = []
        seen_urls: set[str] = set()

        for base_url, source_engine, parser in endpoints:
            filter_suffix = ddg_within(recent_days)
            if left_alone(base_url) or (filter_suffix and not source_engine.startswith("ddg")):
                continue
            url = f"{base_url}{encoded}{filter_suffix}"

            try:
                response = get_network_gateway().request(
                    "GET",
                    url,
                    headers=_HEADERS,
                    timeout=10,
                    source=f"research_pipeline.legacy_html_search.{source_engine}",
                    read_only=True,
                )
                if not response.get("ok"):
                    from core.runtime.network_gateway import failure_of

                    raise failure_of(response, otherwise="legacy search request failed")
                whether_it_answered(base_url, True)
                raw_html = bytes(response.get("content") or b"").decode("utf-8", errors="replace")
            except (ConnectionError, OSError, TimeoutError) as exc:
                whether_it_answered(base_url, False)
                record_degradation('research_pipeline', exc)
                logger.debug("Legacy HTML search failed for %s via %s: %s", query, source_engine, exc)
                continue

            soup = None if source_engine == "bing_rss" else BeautifulSoup(raw_html, "html.parser")
            results = parser(raw_html, soup, source_engine=source_engine, limit=num_results)
            if are_decoys(query, results, _tokenize):
                logger.info("%s gave results that are not about the query, and none of them is taken.", source_engine)
                continue
            for hit in results:
                normalized_url = hit.url.rstrip("/")
                if not normalized_url or normalized_url in seen_urls:
                    continue
                seen_urls.add(normalized_url)
                aggregated.append(
                    SearchHit(
                        title=hit.title,
                        url=hit.url,
                        snippet=hit.snippet,
                        source_engine=hit.source_engine,
                        position=len(aggregated) + 1,
                    )
                )
                if len(aggregated) >= num_results:
                    self._store_cached_search_hits(recency_key(query, recent_days), aggregated)
                    return aggregated

        if aggregated:
            self._store_cached_search_hits(recency_key(query, recent_days), aggregated)
        return aggregated

    def _parse_ddg_html_results(
        self,
        raw_html: str,
        soup: Any,
        *,
        source_engine: str,
        limit: int,
    ) -> list[SearchHit]:
        title_re = re.compile(
            r'class="result__a"[^>]*href="([^"]*)"[^>]*>(.*?)</a>',
            re.DOTALL | re.IGNORECASE,
        )
        snippet_re = re.compile(
            r'class="result__snippet"[^>]*>(.*?)</a>',
            re.DOTALL | re.IGNORECASE,
        )

        results: list[SearchHit] = []
        snippets = [match.group(1) for match in snippet_re.finditer(raw_html)]
        for index, (href, title) in enumerate(title_re.findall(raw_html)[:limit], start=1):
            real_url = where_a_link_goes(href)
            clean_title = _normalize_text(re.sub(r"<[^>]+>", "", title))
            clean_snippet = ""
            if index - 1 < len(snippets):
                clean_snippet = _normalize_text(re.sub(r"<[^>]+>", "", snippets[index - 1]))
            if real_url and clean_title:
                results.append(
                    SearchHit(
                        title=clean_title,
                        url=real_url,
                        snippet=clean_snippet,
                        source_engine=source_engine,
                        position=index,
                    )
                )

        if results:
            return results

        anchors = soup.select("a.result__a") or soup.select("a[href*='uddg=']")
        snippet_nodes = soup.select(".result__snippet") or soup.select(".result-snippet")
        for index, anchor in enumerate(anchors[:limit], start=1):
            href = anchor.get("href") or ""
            real_url = where_a_link_goes(href)
            clean_title = _normalize_text(anchor.get_text(" ", strip=True))
            clean_snippet = ""
            if index - 1 < len(snippet_nodes):
                clean_snippet = _normalize_text(snippet_nodes[index - 1].get_text(" ", strip=True))
            if real_url and clean_title:
                results.append(
                    SearchHit(
                        title=clean_title,
                        url=real_url,
                        snippet=clean_snippet,
                        source_engine=source_engine,
                        position=index,
                    )
                )
        return results

    def _parse_ddg_lite_results(
        self,
        raw_html: str,
        soup: Any,
        *,
        source_engine: str,
        limit: int,
    ) -> list[SearchHit]:
        del raw_html
        results: list[SearchHit] = []
        anchors = soup.select("a[href*='uddg=']") or soup.select("a.result-link")
        for anchor in anchors:
            if len(results) >= limit:
                break
            href = anchor.get("href") or ""
            real_url = where_a_link_goes(href)
            clean_title = _normalize_text(anchor.get_text(" ", strip=True))
            if not real_url or not clean_title:
                continue
            if "duckduckgo.com" in _domain(real_url):
                continue
            snippet = ""
            row = anchor.find_parent("tr")
            if row is not None:
                sibling = row.find_next_sibling("tr")
                if sibling is not None:
                    snippet = _normalize_text(sibling.get_text(" ", strip=True), limit=360)
            results.append(
                SearchHit(
                    title=clean_title,
                    url=real_url,
                    snippet=snippet,
                    source_engine=source_engine,
                    position=len(results) + 1,
                )
            )
        return results

    def _parse_bing_html_results(
        self,
        raw_html: str,
        soup: Any,
        *,
        source_engine: str,
        limit: int,
    ) -> list[SearchHit]:
        del raw_html
        results: list[SearchHit] = []
        for item in soup.select("li.b_algo")[:limit]:
            anchor = item.select_one("h2 a")
            if anchor is None:
                continue
            real_url = _normalize_text(where_a_link_goes(anchor.get("href") or ""), limit=500)
            clean_title = _normalize_text(anchor.get_text(" ", strip=True))
            snippet_node = item.select_one(".b_caption p") or item.select_one(".b_snippet")
            snippet = _normalize_text(
                snippet_node.get_text(" ", strip=True) if snippet_node is not None else "",
                limit=360,
            )
            if real_url and clean_title:
                results.append(
                    SearchHit(
                        title=clean_title,
                        url=real_url,
                        snippet=snippet,
                        source_engine=source_engine,
                        position=len(results) + 1,
                    )
                )
        return results

    def _parse_bing_rss_results(
        self,
        raw_html: str,
        soup: Any,
        *,
        source_engine: str,
        limit: int,
    ) -> list[SearchHit]:
        del soup
        import xml.etree.ElementTree as ET

        try:
            root = ET.fromstring(raw_html)
        except ET.ParseError:
            return []

        results: list[SearchHit] = []
        for item in root.findall("./channel/item")[:limit]:
            title = _normalize_text(item.findtext("title") or "")
            url = _normalize_text(item.findtext("link") or "", limit=500)
            snippet = _normalize_text(item.findtext("description") or "", limit=360)
            if title and url:
                results.append(
                    SearchHit(
                        title=title,
                        url=url,
                        snippet=snippet,
                        source_engine=source_engine,
                        position=len(results) + 1,
                    )
                )
        return results

    async def _fetch_pages(
        self, hits: list[SearchHit], *, deep: bool, current: bool = False,
        completed: dict[str, SearchPage] | None = None,
    ) -> list[SearchPage]:
        pages = completed if completed is not None else {}
        timeout_val = 14.0 if deep else 8.0

        async def read_in_parallel(
            candidates: list[SearchHit], read: Callable[[SearchHit], Awaitable[SearchPage | None]], width: int,
        ) -> None:
            # Only active workers are scheduled. A queued candidate has no
            # lock or timeout of its own, and a completed page survives the
            # caller's cancellation of other reads in the batch.
            queued = iter(candidates)

            async def worker() -> None:
                for hit in queued:
                    try:
                        page = await read(hit)
                    except Exception as exc:  # noqa: BLE001 - one source cannot fail the batch
                        record_degradation("research_pipeline", exc, action="continued reading other sources",
                                           enforce_failure_policy=False)
                        continue
                    if page is not None:
                        pages[hit.url] = page

            async with asyncio.TaskGroup() as group:
                for _ in range(min(width, len(candidates))):
                    group.create_task(worker())

        async def fetched(hit: SearchHit) -> SearchPage | None:
            return await self._fetch_page(None, hit, timeout_val=timeout_val)

        await read_in_parallel(hits, fetched, self.CONCURRENT_REQUESTS)

        # 2. Deep mode: browser-recover only pages that HTTP could not read
        # completely.  Recovery is parallel; a blocked source must not make
        # every other independent source wait behind its browser timeout.
        # A question about something as it is now is answered by pages that fill their values in with scripts: their
        # fetch can be long and hold none of it (LIVE 12 November 2026, Weather.com's was 1,152 characters of menus and
        # no temperature, so the 1,000-character rule took it as read). Those pages are all read rendered, in any mode.
        if deep or current:
            browser_hits = [
                hit
                for hit in hits
                if hit.url not in pages or (
                    not pages[hit.url].publication_collection
                    and (current or max(len(pages[hit.url].text), pages[hit.url].read_chars) <= 1000)
                )
            ]

            async def rendered(hit: SearchHit) -> SearchPage | None:
                async with asyncio.timeout(self.BROWSER_READ_BUDGET_S):
                    rendered_page = await self._fetch_page_with_browser(hit)
                initial_page = pages.get(hit.url)
                if (rendered_page is not None and initial_page is not None
                        and rendered_page.resolved_url and rendered_page.resolved_url == initial_page.resolved_url):
                    return replace(rendered_page, publications=initial_page.publications,
                                   publication_feed=initial_page.publication_feed,
                                   publication_collection=initial_page.publication_collection,
                                   publisher_date=initial_page.publisher_date)
                return rendered_page

            await read_in_parallel(browser_hits, rendered, self.CONCURRENT_BROWSER_READS)

        return [pages[hit.url] for hit in hits if hit.url in pages]

    async def _fetch_public_resource(
        self, url: str, *, timeout_val: float, max_response_bytes: int | None = None, follow_redirects: bool = True,
    ) -> dict[str, Any]:
        try:
            return await asyncio.to_thread(
                get_network_gateway().request, "GET", url, headers=_HEADERS, timeout=timeout_val,
                source="research_pipeline.fetch_page", read_only=True, public_network_only=True,
                **({"max_response_bytes": max_response_bytes} if max_response_bytes else {}),
                **({"follow_redirects": False} if not follow_redirects else {}),
            )
        except Exception as exc:  # noqa: BLE001 - an unavailable source cannot discard independent readings
            record_degradation("research_pipeline", exc)
            logger.debug("Page fetch failed for %s: %s", url, exc)
            return {}

    async def _fetch_page(self, client: Any, hit: SearchHit, *, timeout_val: float = 8.0) -> SearchPage | None:
        response = await self._fetch_public_resource(hit.url, timeout_val=timeout_val)
        status = int(response.get("status_code") or 0)
        if status >= 400 or not response.get("ok"):
            logger.debug("Page fetch failed with HTTP status %d for %s", status, hit.url)
            return None

        content_type = str(dict(response.get("headers") or {}).get("content-type", ""))
        body = bytes(response.get("content") or b"").decode("utf-8", errors="replace")
        # Component A3: Content-type handling
        if content_type and not any(t in content_type.lower() for t in ("html", "text/plain", "application/json")):
            return None

        # Its prose, not its menus: what a search keeps in her memory starts
        # with this text, and on 3 October it started "Jump to content Main
        # menu" (core/utils/readable_text.py).
        from core.search.page_text import the_page_text
        from core.utils.readable_text import prose_of, published_canonical_url

        read = _html_to_text(body)
        # Its own content where its markup says which that is, whole: cut by its median line as well, the short steps
        # of a procedure went with the menus (core/search/page_text.py).
        own, marked = await asyncio.to_thread(the_page_text, body) if "json" not in content_type.lower() else ("", False)
        read = own if own and not marked else read
        prose = "" if "json" in content_type.lower() or marked else prose_of(read)
        text = own if marked else (prose if len(prose) >= 200 else read)
        if len(text) < 200:
            return None

        title = _extract_title(body) or hit.title
        resolved = str(response.get("url") or hit.url)
        lowered = body.lower()
        publications, feed, collection, publisher_date = await asyncio.to_thread(publication_index, body, resolved) if (
            "application/ld+json" in lowered or "+xml" in lowered or "article:published_time" in lowered
        ) else ((), "", False, "")
        collection = collection or bool(feed and urlparse(resolved).path in {"", "/"})
        return SearchPage(
            url=hit.url,
            title=title,
            text=text[:60000],
            snippet=hit.snippet,
            source_engine=hit.source_engine,
            position=hit.position,
            read_chars=len(read),
            resolved_url=resolved,
            canonical_url=published_canonical_url(body, resolved),
            publications=publications,
            publication_feed=feed,
            publication_collection=collection,
            publisher_date=publisher_date if not collection else "",
        )

    async def _fetch_page_with_browser(self, hit: SearchHit) -> SearchPage | None:
        try:
            from core.capabilities.phantom_browser import PhantomBrowser

            browser = PhantomBrowser(visible=False, principal="research_pipeline")
            try:
                await browser.ensure_ready()
                ok = await browser.browse(hit.url)
                if not ok:
                    return None
                text = await browser.read_content()
                if not text:
                    return None
                observation = browser.receipts()["extraction"]
                _, separator, material = text.partition("\n\n")
                address = observation.get("final_url")
                when = observation.get("retrieved_at")
                if (observation.get("page_bound") is not True or not separator or not isinstance(address, str) or not address
                        or type(when) not in (int, float) or not 0 < when <= _now()
                        or hashlib.sha256(material.encode("utf-8", "replace")).hexdigest()
                        != observation.get("delivered_body_sha256")):
                    return None
                if len(material) < 200:
                    return None
                return SearchPage(
                    url=hit.url,
                    title=observation.get("title") or hit.title,
                    text=material,
                    snippet=hit.snippet,
                    source_engine=f"{hit.source_engine}|browser",
                    position=hit.position,
                    fetched_at=when,
                    resolved_url=address,
                    canonical_url=str(observation.get("canonical_url") or ""),
                )
            finally:
                await browser.close()
        except Exception as exc:  # noqa: BLE001 - see below
            # Deliberately broad: fetching ONE page is optional enrichment, and
            # the pipeline already knows how to synthesize from snippets when
            # no page is fetched. The old list — ImportError, ConnectionError,
            # OSError, RuntimeError, TimeoutError, AttributeError — does not
            # include playwright's own Error class, so a single navigation
            # failure escaped and destroyed the entire search.
            #
            # Live 2026-07-27: "Can you look up what the current weather is in
            # Lisbon right now?" The search itself SUCCEEDED — hits returned,
            # "Causal Link Recorded: web_search -> Success" — then one
            # page.goto raised, the whole tool result became ok=False, and the
            # user was told "the model lane was unavailable and the fallback
            # was rate-limited", which is not what happened at all.
            #
            # A partial result is the thing this pipeline exists to produce.
            record_degradation('research_pipeline', exc)
            logger.debug("Browser fetch failed for %s: %s", hit.url, exc)
            return None

    def _rerank_chunks(
        self,
        query: str,
        expanded_queries: Iterable[str],
        pages: list[SearchPage],
        hits: list[SearchHit],
        *,
        evidence_limit: int = 8,
    ) -> list[dict[str, Any]]:
        query_tokens = set(_tokenize(" ".join(expanded_queries)))
        quoted_phrases = _quoted_phrases(query)
        source_reading = query_requires_source_reading(query)
        page_by_url = {page.url: page for page in pages}
        ranked: list[dict[str, Any]] = []

        for hit in hits:
            page = page_by_url.get(hit.url)
            if page is None:
                pseudo_text = _normalize_text(f"{hit.title}. {hit.snippet}", limit=600)
                if pseudo_text:
                    ranked.append(
                        {
                            "title": hit.title,
                            "url": hit.url,
                            "text": pseudo_text,
                            "evidence_kind": "search_snippet",
                            "fetched": False,
                            "score": self._score_chunk(
                                query_tokens,
                                quoted_phrases,
                                pseudo_text,
                                rank=hit.position,
                                title=hit.title,
                                url=hit.url,
                                source_reading=source_reading,
                            ),
                            "source_engine": hit.source_engine,
                        }
                    )
                continue

            document = page.observed_document()
            for chunk in self._chunk_page(page):
                ranked.append(
                        {
                            **document,
                            "text": chunk,
                            "score": self._score_chunk(
                                query_tokens,
                                quoted_phrases,
                                chunk,
                                rank=page.position,
                                title=page.title,
                                url=page.url,
                                source_reading=source_reading,
                            ),
                            "source_engine": page.source_engine,
                        }
                )

        ranked.sort(key=lambda item: (
            item["fetched"], float(item["score"]) + (0.15 if item.get("publisher_date") else 0.0),
        ), reverse=True)

        # Preserve source diversity before taking additional chunks from the
        # same page.  Without this, the top eight chunks could all come from one
        # article even after three pages were fetched, forcing a second search
        # and making a multi-source synthesis semantically false.
        diversified: list[dict[str, Any]] = []
        seen_urls: set[str] = set()
        for item in ranked:
            url = str(item.get("url") or "")
            if url and url not in seen_urls:
                diversified.append(item)
                seen_urls.add(url)
            if len(diversified) >= evidence_limit:
                return diversified
        for item in ranked:
            if item in diversified:
                continue
            diversified.append(item)
            if len(diversified) >= evidence_limit:
                break
        return diversified

    def _chunk_page(self, page: SearchPage) -> list[str]:
        paragraphs = [
            _normalize_text(part)
            for part in re.split(r"\n{2,}", page.text)
            if len(_normalize_text(part)) >= 50
        ]
        if not paragraphs:
            paragraphs = [_normalize_text(page.text)]

        chunks: list[str] = []
        current = ""
        for paragraph in paragraphs:
            if len(current) + len(paragraph) + 1 <= 650:
                current = f"{current}\n{paragraph}".strip()
                continue
            if current:
                chunks.append(current)
            current = paragraph
        if current:
            chunks.append(current)
        return chunks[:6]

    def _rerank_hits(self, query: str, hits: Iterable[SearchHit]) -> list[SearchHit]:
        source_reading = query_requires_source_reading(query)
        ranked = sorted(
            list(hits),
            key=lambda hit: self._hit_relevance_score(
                query,
                hit.title,
                hit.url,
                rank=hit.position,
                source_reading=source_reading,
            ),
            reverse=True,
        )
        return ranked

    def _hit_relevance_score(
        self,
        query: str,
        title: str,
        url: str,
        *,
        rank: int,
        source_reading: bool,
    ) -> float:
        query_tokens = set(_tokenize(query))
        title_tokens = set(_tokenize(f"{title} {url}"))
        overlap = len(query_tokens & title_tokens) / max(1, len(query_tokens))
        normalized_target = _normalized_match_text(title, url)
        phrase_bonus = 0.0
        for phrase in _quoted_phrases(query):
            normalized_phrase = _normalized_match_text(phrase)
            if normalized_phrase and normalized_phrase in normalized_target:
                phrase_bonus += 1.2
        rank_bonus = max(0.0, 0.25 - ((max(rank, 1) - 1) * 0.03))
        document_bonus = 0.0
        if source_reading and re.search(r"(story|article|post|chapter|thread|page|document|report)", normalized_target):
            document_bonus += 0.2
        host_penalty = 0.0
        if any(term in str(url or "").lower() for term in _NOISY_RESULT_HOST_TERMS):
            host_penalty -= 0.45
        if str(url or "").lower().endswith(".pdf"):
            host_penalty -= 0.15
        return round(overlap + phrase_bonus + rank_bonus + document_bonus + host_penalty, 4)

    def _title_alignment_bonus(
        self,
        query_tokens: set[str],
        quoted_phrases: list[str],
        title: str,
        url: str,
        *,
        rank: int,
        source_reading: bool,
    ) -> float:
        title_tokens = set(_tokenize(f"{title} {url}"))
        overlap = len(query_tokens & title_tokens) / max(1, len(query_tokens))
        normalized_target = _normalized_match_text(title, url)
        phrase_bonus = 0.0
        for phrase in quoted_phrases:
            normalized_phrase = _normalized_match_text(phrase)
            if normalized_phrase and normalized_phrase in normalized_target:
                phrase_bonus += 1.0
        rank_bonus = max(0.0, 0.2 - ((max(rank, 1) - 1) * 0.025))
        document_bonus = 0.15 if source_reading and re.search(
            r"(story|article|post|chapter|thread|page|document|report)",
            normalized_target,
        ) else 0.0
        return overlap + phrase_bonus + rank_bonus + document_bonus

    def _score_chunk(
        self,
        query_tokens: set[str],
        quoted_phrases: list[str],
        text: str,
        *,
        rank: int,
        title: str = "",
        url: str = "",
        source_reading: bool = False,
    ) -> float:
        lowered = text.lower()
        tokens = set(_tokenize(lowered))
        overlap = len(query_tokens & tokens) / max(1, len(query_tokens))
        phrase_bonus = sum(0.2 for phrase in quoted_phrases if phrase.lower() in lowered)
        rank_bonus = max(0.0, 0.2 - ((max(rank, 1) - 1) * 0.02))
        currentness_bonus = 0.0
        if names_any(lowered, _CURRENTNESS_TERMS):
            currentness_bonus += 0.05
        if re.search(r"\b20\d{2}\b", lowered):
            currentness_bonus += 0.05
        title_bonus = self._title_alignment_bonus(
            query_tokens,
            quoted_phrases,
            title,
            url,
            rank=rank,
            source_reading=source_reading,
        ) * 0.35
        return round(overlap + phrase_bonus + rank_bonus + currentness_bonus + title_bonus, 4)

    async def _synthesize_answer(
        self,
        query: str,
        chunks: list[dict[str, Any]],
        context: dict[str, Any],
        *,
        allow_model: bool = False,
        evidence_limit: int = 5,
    ) -> dict[str, Any]:
        top_chunks = chunks[:evidence_limit]
        source_reading = query_requires_source_reading(query)
        # Discovery snippets survive a failed fetch. One successful page
        # cannot promote adjacent snippets to observations of other pages.
        passages = observed_page_passages(top_chunks)
        material = passages or top_chunks
        cited = {item["url"]: item["title"] for item in material if item.get("url")}
        citations = [{"title": title, "url": url} for url, title in cited.items()]

        answer, facts = self._deterministic_synthesis(query, material) if material else ("", [])
        if not passages:
            facts = []
        mode = "deterministic_evidence"
        if allow_model and passages:
            from core.security.injection_canary import canaried_lane
            from core.security.prompt_fencing import fence

            prompt_lines = [
                "Write a short account of what these passages say in response to the question.",
                "Return a JSON object with one field named answer.",
                fence(query, label="research question"),
            ]
            if source_reading:
                prompt_lines.append("Describe the requested source from the observed passages.")
            consulted = passages[:5]
            chars_per_source = 8000 if len(consulted) <= 3 else 4000
            with canaried_lane("research_pipeline.synthesis") as lane:
                for index, item in enumerate(consulted, start=1):
                    prompt_lines.append(fence(
                        f"{item['title']} | {item['url']}\n{item['text']}",
                        label=f"fetched page {index}",
                        limit=chars_per_source,
                    ))
                output = await self._reason(
                    "\n\n".join(prompt_lines), context=context,
                    timeout_seconds=20.0 if len(consulted) >= 4 else 12.0, output_shape="json_object",
                )
                lane.inspect(output)
            if wording := self._parse_synthesis_json(output):
                answer, mode = wording, "model_wording"
        return {"answer": answer, "facts": facts, "mode": mode, "citations": citations, "evidence": top_chunks}

    def _parse_synthesis_json(self, raw: str) -> str:
        try:
            data = json.loads(raw)
        except (TypeError, ValueError):
            return ""
        return _normalize_text(data["answer"], limit=25000) if isinstance(data, dict) and isinstance(data.get("answer"), str) else ""

    def _deterministic_synthesis(
        self,
        query: str,
        chunks: list[dict[str, Any]],
    ) -> tuple[str, list[str]]:
        standing: dict[str, float] = {}
        for item in chunks[:_CHUNKS_QUOTED]:
            page = str(item.get("url") or "")
            standing[page] = max(standing.get(page, 0.0), float(item.get("score", 0.0) or 0.0))
        said = sentences_read_in((str(item.get("url") or ""), item["text"]) for item in chunks[:_CHUNKS_QUOTED])
        sentences_read = list(said)
        order = borne_out(query, [(page, sentence) for sentence, page in said.items()], _tokenize, standing)
        if query_requires_source_reading(query):  # one page was asked for: all it says counts, and before any other page
            rank = {place: at for at, place in enumerate(order)}
            order = sorted(range(len(sentences_read)), key=lambda place: (
                -standing[said[sentences_read[place]]], rank.get(place, len(rank) + place)))
        best_sentences = [sentences_read[place] for place in order[:_SENTENCES_QUOTED]]

        # Where no sentence holds a word of the question, what the pages open with.
        if not best_sentences:
            top = chunks[0]
            lead = _normalize_text(top["text"], limit=320)
            second = _normalize_text(chunks[1]["text"], limit=220) if len(chunks) > 1 else ""
            answer = lead
            if second and second not in answer:
                answer = f"{lead} {second}"
            facts: list[str] = []
            for item in chunks[:3]:
                sentences = re.split(r"(?<=[.!?])\s+", item["text"])
                for sentence in sentences:
                    clean = _normalize_text(sentence, limit=200)
                    if clean and clean not in facts and len(clean) >= 35:
                        facts.append(clean)
                    if len(facts) >= 4:
                        break
                if len(facts) >= 4:
                    break
        else:
            answer = " ".join(best_sentences)
            facts = best_sentences[:4]
            
        return answer, facts

    async def _retain_artifact(self, artifact: SearchArtifact, context: dict[str, Any]) -> tuple[bool, str]:
        replayable = bool(await asyncio.to_thread(self.artifact_store.keep, artifact))

        readings = observed_page_passages(artifact.evidence)
        if not readings:
            return replayable, "prior_search_only" if replayable else "unretained"
        citations = [{"title": row["title"], "url": row["url"]} for row in readings]
        metadata = {
            "source": "web_search",
            "intent_source": "autonomous_research",
            "provenance_source": "web_search",
            "artifact_id": artifact.artifact_id,
            "query": artifact.query,
            "current": artifact.current,
            "retention_basis": "page_observations",
            "confidence_tier": "provisional",
            "requires_reconciliation": True,
            "citations": citations,
            "document_digests": [row["document_sha256"] for row in readings],
        }
        memory_text = self._build_memory_note(artifact, readings)
        retained = False
        deferral_reason = ""

        # 1. Primary: memory facade (episodic/dual memory)
        memory_facade = context.get("memory_facade")
        try:
            if memory_facade is None:
                from core.container import ServiceContainer
                memory_facade = ServiceContainer.get("memory_facade", default=None)
            if callable(write := getattr(memory_facade, "add_memory_result", None)):
                status = await write(memory_text, metadata=metadata)
                retained = status["ok"]
                if not retained:
                    deferral_reason = str(status.get("reason") or "")
            elif memory_facade is not None and hasattr(memory_facade, "add_memory"):
                result = memory_facade.add_memory(memory_text, metadata=metadata)
                if hasattr(result, "__await__"):
                    result = await result
                if result:
                    retained = True
                else:
                    status = getattr(memory_facade, "_last_add_memory_status", None)
                    if isinstance(status, dict):
                        deferral_reason = str(status.get("reason") or "")
        except (ImportError, AttributeError, RuntimeError, TypeError) as exc:
            record_degradation('research_pipeline', exc)
            logger.debug("Memory facade retention failed: %s", exc)

        # Legacy callers can provide a semantic store when no facade owns retention.
        semantic_memory = context.get("semantic_memory") if memory_facade is None else None
        try:
            if semantic_memory is not None and hasattr(semantic_memory, "store"):
                result = semantic_memory.store(
                    content=memory_text,
                    memory_type="semantic",
                    source="web_search",
                    tags=["research", "web_learning", artifact.query[:50]],
                    metadata=metadata,
                )
                if hasattr(result, "__await__"):
                    result = await result
                retained = bool(result) or retained
            elif semantic_memory is not None and hasattr(semantic_memory, "remember"):
                result = semantic_memory.remember(memory_text, metadata)
                if hasattr(result, "__await__"):
                    result = await result
                if result:
                    retained = True
        except (ImportError, AttributeError, RuntimeError, TypeError) as exc:
            record_degradation('research_pipeline', exc)
            logger.debug("Vector memory retention failed: %s", exc)

        # Each reference entry names the page that supplied its passage.
        # A multi-source synthesis would give its first citation ownership
        # of every other page's words when the corpus later returned it.
        try:
            from core.knowledge.local_corpus import PublishedPassage, get_local_corpus_store

            def write_passages() -> None:
                corpus = get_local_corpus_store()
                if not corpus.has_documents():
                    return
                for row in readings:
                    resolved, digest = row.get("resolved_url"), row.get("material_digest")
                    canonical = row.get("canonical_url") or ""
                    publication = None
                    if (isinstance(resolved, str) and resolved and isinstance(digest, str)
                            and re.fullmatch(r"[0-9a-f]{64}", digest) and isinstance(canonical, str)):
                        publication = PublishedPassage(
                            row["text"], resolved, digest, row["fetched_at"], canonical, row["url"],
                        )
                        parts = [resolved, digest, row["text"], canonical, row["url"]]
                    else:
                        parts = [row["url"], row["document_sha256"], row["text"]]
                    identity = json.dumps(parts, ensure_ascii=False)
                    corpus.add_retained_document(
                        (row["title"] or row["url"])[:300],
                        self._build_memory_note(artifact, [row]),
                        artifact_id=hashlib.sha256(identity.encode("utf-8")).hexdigest(),
                        publication=publication,
                    )

            if memory_facade is None or retained:
                await asyncio.to_thread(write_passages)
        except (ImportError, AttributeError, RuntimeError, OSError, ValueError, TypeError, sqlite3.Error) as exc:
            record_degradation(
                "research_pipeline", exc, severity="debug",
                action="corpus writeback skipped",
            )

        if not retained:
            # A deferral is a "not now", and research that already cost real
            # time and network calls must not evaporate because the runtime
            # happened to be unwilling at that instant. Hold it and retry;
            # a refusal on the merits is still dropped by the queue itself.
            held = False
            try:
                from core.memory.deferred_retention import (
                    get_deferred_retention_queue,
                )

                held = await get_deferred_retention_queue().enqueue_async(
                    memory_text,
                    metadata,
                    reason=deferral_reason or "memory_write_deferred",
                    origin="research_pipeline",
                )
            except (ImportError, RuntimeError, OSError, TypeError, ValueError) as exc:
                record_degradation(
                    "research_pipeline", exc, severity="warning",
                    action="deferred research artifact could not be held for retry",
                )
            if held:
                logger.info(
                    "Knowledge write deferred (%s); artifact held for retry.",
                    deferral_reason or "no reason given",
                )
            else:
                logger.warning(
                    "Knowledge persistence failed: no memory backend accepted "
                    "the artifact (%s).", deferral_reason or "no reason given",
                )

        return replayable, "page_observations"

    def _build_memory_note(self, artifact: SearchArtifact, readings: list[dict[str, Any]]) -> str:
        passages = "\n\n".join(f"[Passage {index}] {item['text']}" for index, item in enumerate(readings, 1))
        citations = "\n".join(f"- {item['title']}: {item['url']}" for item in readings)
        timestamp = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(artifact.updated_at))
        return (
            f"[Web source readings {timestamp}]\n"
            f"Observed passages:\n{passages}\n"
            f"Sources:\n{citations}"
        )

    def _result_to_artifact(
        self, result: dict[str, Any], *, freshness_seconds: int, request: str | None = None,
    ) -> SearchArtifact:
        query = str(result.get("query") or "").strip()
        citations = list(result.get("citations") or [])
        request_digest = hashlib.sha256((query if request is None else request).encode("utf-8")).hexdigest()
        digest_source = request_digest + "|" + "|".join(str(item.get("url") or "") for item in citations[:5])
        artifact_id = hashlib.sha256(digest_source.encode("utf-8")).hexdigest()[:16]
        now = _now()
        return SearchArtifact(
            artifact_id=artifact_id,
            request_sha256=request_digest,
            query=query,
            normalized_query=_normalize_query(query),
            answer=_normalize_text(str(result.get("answer") or ""), limit=25000),
            summary=_normalize_text(str(result.get("summary") or ""), limit=25000),
            facts=[
                _normalize_text(str(item or ""), limit=2000)
                for item in list(result.get("facts") or [])[:8]
            ],
            citations=[
                {
                    "title": _normalize_text(str(item.get("title") or ""), limit=500),
                    "url": _normalize_text(str(item.get("url") or ""), limit=1000),
                }
                for item in citations[:self.MAX_PAGES]
            ],
            evidence=[
                {
                    "title": _normalize_text(str(item.get("title") or ""), limit=500),
                    "url": _normalize_text(str(item.get("url") or ""), limit=1000),
                    "text": _normalize_text(str(item.get("text") or ""), limit=15000),
                    "evidence_kind": item.get("evidence_kind"),
                    "fetched": item.get("fetched") is True,
                    "fetched_at": item.get("fetched_at"),
                    "document_sha256": item.get("document_sha256"),
                    "material_digest": item.get("material_digest"),
                    "resolved_url": item.get("resolved_url"),
                    "canonical_url": item.get("canonical_url"),
                    "score": float(item.get("score", 0.0) or 0.0),
                }
                for item in list(result.get("chunks") or [])[:self.MAX_PAGES]
            ],
            created_at=now,
            updated_at=now,
            freshness_seconds=freshness_seconds,
            confidence=float(result.get("confidence") or 0.0),
            current=_query_is_current(query),
            source=_normalize_text(str(result.get("source") or ""), limit=500),
        )

    def _artifact_to_result(self, artifact: SearchArtifact, *, cached: bool) -> dict[str, Any]:
        passages = observed_page_passages(artifact.evidence)
        if passages:
            # Reconstruct from retained observations. Old artifacts could mix
            # a successful read with snippets and cache the composite as facts.
            answer, facts = self._deterministic_synthesis(artifact.query, passages)
            cited = {row["url"]: row["title"] for row in passages}
            citations = [{"title": title, "url": url} for url, title in cited.items()]
            evidence = passages
            mode = "replayed_page_observations"
        else:
            answer = f"Earlier search summary (unverified): {artifact.answer or artifact.summary}" if (
                artifact.answer or artifact.summary
            ) else ""
            facts, citations, evidence = [], [], []
            mode = "replayed_prior_search"
        hits = [
            SearchHit(
                title=_normalize_text(str(item.get("title") or ""), limit=220),
                url=_normalize_text(str(item.get("url") or ""), limit=500),
                snippet="",
                source_engine="retained_memory",
                position=index,
            )
            for index, item in enumerate(citations or artifact.citations, start=1)
            if item.get("url")
        ]
        result = {
            "ok": True,
            "query": artifact.query,
            "results": [asdict(hit) for hit in hits],
            "answer": answer,
            "facts": facts,
            "confidence": 0.0,
            "answer_verified": False,
            "citations": citations,
            "summary": answer,
            "source": citations[0]["url"] if citations else "",
            "mode": "cached",
            "count": len(hits),
            "chunks": evidence,
            "content": "\n\n".join(item["text"] for item in evidence[:3]),
            "cached": cached,
            "synthesis_mode": mode,
            "artifact_id": artifact.artifact_id,
        }
        result["result"] = answer or result["content"] or self._format_hits(hits)
        result["message"] = self._format_message(artifact.query, result)
        return result

    def _format_message(self, query: str, result: dict[str, Any]) -> str:
        answer = _normalize_text(str(result.get("answer") or result.get("summary") or ""), limit=500)
        citations = list(result.get("citations") or [])
        if not citations:
            return answer
        source_lines = "\n".join(
            f"- {item.get('title', '')}: {item.get('url', '')}"
            for item in citations[:3]
        )
        return f"I searched for '{query}'. {answer}\nSources:\n{source_lines}"

    def _format_hits(self, hits: Iterable[SearchHit]) -> str:
        return "\n\n".join(
            f"{index}. {hit.title}\n{hit.snippet}\n{hit.url}"
            for index, hit in enumerate(hits, start=1)
        )

    def _should_retain(
        self,
        query: str,
        *,
        deep: bool,
        retain: bool | None,
        context: dict[str, Any],
        result: dict[str, Any],
    ) -> bool:
        if retain is not None:
            return retain
        if context.get("evidence_only") is True:
            return False
        origin = str(
            context.get("intent_source")
            or context.get("origin")
            or context.get("request_origin")
            or ""
        ).lower()
        if origin in {
            "research_cycle",
            "curiosity_explorer",
            "autonomous_volition",
            "autonomous_thought",
            "impulse",
            "background",
            "world_monitor",
        }:
            return True
        if deep:
            return True
        if _query_is_current(query):
            return True
        return any(row.get("fetched") is True for row in result.get("chunks", ()))

    async def _reason(
        self,
        prompt: str,
        *,
        context: dict[str, Any],
        timeout_seconds: float,
        output_shape: str = "",
    ) -> str:
        """One model call. ``output_shape`` names what the caller will parse —
        "json_object", "json_array" — and the decoder holds that shape
        (core/brain/llm/a_shape_the_decoder_enforces.py), so the prompt no
        longer has to ask for it and the parser no longer has to hunt for a
        brace in prose."""
        shape_kwargs = {"output_shape": output_shape} if output_shape else {}
        router = context.get("llm_router")
        if router is None:
            try:
                from core.container import ServiceContainer

                router = ServiceContainer.get("llm_router", default=None)
            except (ImportError, AttributeError):
                # not a failure: the check below treats None as "no router",
                # which is what a container that cannot answer means.
                router = None
        if router is not None and hasattr(router, "think"):
            try:
                result = await asyncio.wait_for(
                    router.think(
                        prompt,
                        priority=0.25,
                        is_background=str(context.get("origin", "")).lower() not in {"user", "voice", "admin"},
                        **shape_kwargs,
                    ),
                    timeout=timeout_seconds,
                )
                return _normalize_text(str(result or ""), limit=4000)
            except TypeError:
                try:
                    result = await asyncio.wait_for(router.think(prompt, **shape_kwargs), timeout=timeout_seconds)
                    return _normalize_text(str(result or ""), limit=4000)
                except (TimeoutError, RuntimeError, AttributeError, TypeError) as exc:
                    # Both arms of the shape retry failed, and the caller
                    # gets an empty string either way. Which one it was
                    # decides whether this is a slow model or a bad call.
                    logger.debug("Router think retry failed: %s", exc)
            except (TimeoutError, RuntimeError, AttributeError) as exc:
                logger.debug("Router think failed: %s", exc)

        brain = context.get("brain")
        if brain is not None and hasattr(brain, "think"):
            try:
                result = brain.think(prompt)
                if hasattr(result, "__await__"):
                    result = await asyncio.wait_for(result, timeout=timeout_seconds)
                if hasattr(result, "content"):
                    return _normalize_text(str(result.content or ""), limit=4000)
                if isinstance(result, dict):
                    return _normalize_text(str(result.get("content") or result.get("text") or ""), limit=4000)
                return _normalize_text(str(result or ""), limit=4000)
            except (TimeoutError, RuntimeError, AttributeError, TypeError):
                return ""
        return ""

    def _dedupe_hits(self, hits: Iterable[SearchHit]) -> list[SearchHit]:
        deduped: list[SearchHit] = []
        seen: set[str] = set()
        for hit in hits:
            normalized = hit.url.rstrip("/")
            if not normalized or normalized in seen:
                continue
            seen.add(normalized)
            deduped.append(hit)
        return deduped

    def _load_cached_search_hits(self, key: tuple[str, int], *, limit: int) -> list[SearchHit]:
        now = _now()
        with _SEARCH_HIT_CACHE_LOCK:
            cached = _SEARCH_HIT_CACHE.get(key)
            if cached is None:
                return []
            cached_at, hits = cached
            if now - cached_at > _SEARCH_HIT_CACHE_TTL_SECONDS:
                _SEARCH_HIT_CACHE.pop(key, None)
                return []
        return [
            SearchHit(
                title=hit.title,
                url=hit.url,
                snippet=hit.snippet,
                source_engine=hit.source_engine,
                position=index,
            )
            for index, hit in enumerate(hits[:limit], start=1)
        ]

    def _store_cached_search_hits(self, key: tuple[str, int], hits: Iterable[SearchHit]) -> None:
        deduped = self._dedupe_hits(hits)
        if not deduped:
            return
        entry = (_now(), [SearchHit(hit.title, hit.url, hit.snippet, hit.source_engine, index)
                         for index, hit in enumerate(deduped, start=1)])
        with _SEARCH_HIT_CACHE_LOCK:
            _SEARCH_HIT_CACHE.pop(key, None)
            _SEARCH_HIT_CACHE[key] = entry
            if len(_SEARCH_HIT_CACHE) > _MAX_CACHED_QUERIES:
                _SEARCH_HIT_CACHE.pop(next(iter(_SEARCH_HIT_CACHE)))
