"""Prepare cited source evidence while preserving each observed text span."""
from __future__ import annotations

import asyncio
import hashlib
import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from core.runtime.component_health import ComponentHealth
from core.runtime.errors import record_degradation
from core.runtime.service_registry import get_runtime_service, register_runtime_service

logger = logging.getLogger("Aura.SourceSummarizer")

_MAX_SOURCE_CHARS = 1_000_000
_MAX_SOURCES = 64
_MAX_EXCERPT_WORDS = 4000
_WORD = re.compile(r"\S+")


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


@dataclass
class SourceEntry:
    """A single source used in summarization."""
    url: str = ""
    title: str = ""
    body: str = ""
    author: str = ""
    domain: str = ""
    word_count: int = 0


@dataclass(frozen=True, slots=True)
class SourceCoverage:
    citation: int
    source_sha256: str
    source_words: int
    excerpt_start: int
    excerpt_end: int
    excerpt_words: int
    excerpt_sha256: str


@dataclass
class SummarizationResult:
    """Result of a multi-source summarization."""
    summary: str
    sources: List[Dict[str, str | int]]
    word_count: int = 0
    generated_at: float = field(default_factory=lambda: time.time())
    model_used: str = ""
    coverage: tuple[SourceCoverage, ...] = ()
    kind: str = "source_excerpts"


class SourceSummarizer:
    """Deduplicate source snapshots and allocate an exact excerpt budget."""

    def __init__(self) -> None:
        self._started = False
        self._health = ComponentHealth(None, "no source evidence has been assembled")

    async def start(self) -> None:
        if self._started:
            return
        register_runtime_service(
            "source_summarizer",
            self,
            required=False,
            owner="core/capabilities/source_summarizer.py",
            registered_by="SourceSummarizer.start",
        )
        self._started = True
        logger.info("SourceSummarizer ONLINE")

    async def summarize_sources(
        self,
        sources: List[SourceEntry],
        objective: str = "Summarize the following sources",
        target_words: int = 500,
        *,
        per_source_chars: int = _MAX_SOURCE_CHARS,
        include_opinion: bool = False,
    ) -> SummarizationResult:
        """Keep attributable source material within the requested budget."""
        if len(sources) > _MAX_SOURCES:
            raise ValueError("too many sources for one evidence report")
        snapshots = tuple(SourceEntry(src.url, src.title, src.body, src.author, src.domain, src.word_count)
                          for src in sources)
        result = await asyncio.to_thread(
            self._assemble_evidence, snapshots, objective, target_words,
            per_source_chars, include_opinion,
        )
        if any(row.excerpt_words for row in result.coverage):
            self._health = ComponentHealth(1.0, "assembled cited excerpts from observed source text").at_sample()
        return result

    @staticmethod
    def _assemble_evidence(
        sources: tuple[SourceEntry, ...],
        objective: str,
        target_words: int,
        per_source_chars: int,
        include_opinion: bool,
    ) -> SummarizationResult:
        if (len(sources) > _MAX_SOURCES or type(target_words) is not int or target_words <= 0
                or type(per_source_chars) is not int or per_source_chars <= 0):
            raise ValueError("source count and excerpt budgets are out of range")

        refs = []
        available: dict[str, tuple[str, int, tuple[tuple[int, int], ...]]] = {}
        citations: dict[str, list[int]] = {}
        seen = set()
        for source in sources:
            body = source.body
            if not isinstance(body, str) or not body.strip():
                continue
            if len(body) > _MAX_SOURCE_CHARS:
                raise ValueError("source exceeds the admitted text size")
            digest = _digest(body)
            if (source.url, digest) in seen:
                continue
            seen.add((source.url, digest))
            refs.append({"index": len(refs) + 1, "title": source.title or "Untitled",
                         "url": source.url, "domain": source.domain})
            citations.setdefault(digest, []).append(len(refs))
            if digest not in available:
                words_seen = 0
                spans = []
                for token in _WORD.finditer(body):
                    words_seen += 1
                    if token.end() <= per_source_chars and len(spans) < _MAX_EXCERPT_WORDS:
                        spans.append(token.span())
                available[digest] = (body, words_seen, tuple(spans))

        if not refs:
            return SummarizationResult("No source text was available.", [], kind="no_source_text")

        # Sorted counts yield max-min allocation: release fully covered short
        # documents, then divide the remaining budget among the rest.
        remaining = min(target_words, _MAX_EXCERPT_WORDS)
        allocations: dict[str, int] = {}
        ranked = sorted(available, key=lambda key: len(available[key][2]))
        for index, digest in enumerate(ranked):
            share, extra = divmod(remaining, len(ranked) - index)
            count = min(len(available[digest][2]), share + bool(extra))
            allocations[digest] = count
            remaining -= count

        blocks = ["## Source excerpts"]
        if objective.strip():
            blocks.append(f"Objective: {' '.join(objective.split())}")
        coverage: list[SourceCoverage] = []
        for digest, (body, words_seen, spans) in available.items():
            count = allocations[digest]
            start, end = (spans[0][0], spans[count - 1][1]) if count else (0, 0)
            excerpt = body[start:end]
            indexes = citations[digest]
            label = "".join(f"[{index}]" for index in indexes)
            if excerpt:
                blocks.append(f"{label} {count} of {words_seen} words\n\n{excerpt}")
            else:
                blocks.append(f"{label} No complete words fit the excerpt budget.")
            if len(indexes) > 1:
                blocks.append(f"{label} These citations contain the same observed text.")
            for index in indexes:
                coverage.append(SourceCoverage(index, digest, words_seen, start, end, count, _digest(excerpt)))
        if include_opinion:
            blocks.append("## Assessment\n\nNo position was established from these excerpts.")
        summary = "\n\n".join(blocks)
        return SummarizationResult(
            summary, refs, word_count=len(summary.split()),
            coverage=tuple(sorted(coverage, key=lambda row: row.citation)),
        )

    async def summarize_urls(
        self,
        urls: List[str],
        objective: str = "Summarize",
        target_words: int = 500,
    ) -> SummarizationResult:
        """Fetch and summarize multiple URLs."""
        sources = []
        try:
            browser = get_runtime_service("browser_controller", default=None)
            if browser:
                for url in urls[:5]:
                    extract = await browser.extract_article_text(url)
                    sources.append(SourceEntry(
                        url=extract.url,
                        title=extract.title,
                        body=extract.body,
                        author=extract.author,
                        domain=extract.source_domain,
                        word_count=extract.word_count,
                    ))
        except (ImportError, AttributeError, RuntimeError) as e:
            record_degradation("summarizer.fetch", e)

        if not sources:
            return SummarizationResult(
                summary="Could not fetch any sources.",
                sources=[{"url": u} for u in urls],
                kind="no_source_text",
            )

        return await self.summarize_sources(sources, objective, target_words)

    def observe_health(self) -> ComponentHealth:
        return self._health

    def get_status(self) -> Dict[str, Any]:
        return {"started": self._started}


_instance: Optional[SourceSummarizer] = None


def get_source_summarizer() -> SourceSummarizer:
    global _instance
    if _instance is None:
        _instance = SourceSummarizer()
    return _instance


__all__ = ["SourceSummarizer", "SourceEntry", "SourceCoverage", "SummarizationResult", "get_source_summarizer"]
