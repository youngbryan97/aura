"""Evidence shared by chat and Work when they count inquiry results."""
from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any
from urllib.parse import urlsplit

from core.search.page_text import observed_page_passages
from core.search.recent_pages import publication_is_recent


@dataclass(frozen=True, slots=True)
class InquiryEntry:
    title: str
    source: str
    excerpt: str
    url: str = ""
    document_id: int | None = None
    digest: str = ""
    publisher_date: str = ""

    @property
    def witness(self) -> str:
        if self.document_id is not None:
            return f"{self.source}, document {self.document_id}, SHA-256 {self.digest}"
        return f"{self.url}, SHA-256 {self.digest}" if self.digest else self.url

    def render(self) -> str:
        title = f"[{self.title}]({self.url})" if self.url else self.title
        date = f" · Published {self.publisher_date}" if self.publisher_date else ""
        return f"**{title}** · {self.source}{date}\n{self.excerpt}".rstrip()


def _web_address(value: Any) -> tuple[str, str] | None:
    if not isinstance(value, str) or len(value) > 2048:
        return None
    try:
        parsed = urlsplit(value)
        if parsed.scheme in {"http", "https"} and parsed.hostname and parsed.username is None:
            return parsed._replace(fragment="").geturl(), parsed.hostname.removeprefix("www.")
    except ValueError:
        return None
    return None


def within_publication_window(value: str, days: int, now: datetime) -> bool:
    """For today's edition use the host calendar, even across a change of UTC offset."""
    if days != 1:
        return publication_is_recent(value, days=days, now=now)
    try:
        published = datetime.fromisoformat(value)
        return (published.utcoffset() is not None and published <= now
                and published.astimezone().date() == now.astimezone().date())
    except (TypeError, ValueError, OverflowError, OSError):
        return False


def observed_inquiry_entries(
    result: Mapping[str, Any], identity: str, limit: int, collection: str = "", *, require_read_pages: bool = False,
    publication_days: int = 0, observed_at: datetime | None = None,
) -> list[InquiryEntry]:
    """Keep one entry per witnessed document within the requested source."""
    if limit <= 0 or result.get("offline_fallback") is True:
        return []
    require_read_pages = require_read_pages or (publication_days > 0 and identity == "public_web")
    rows = observed_page_passages(result.get("observed_documents")) if require_read_pages else result.get("results")
    if not isinstance(rows, list):
        return []
    if publication_days and identity == "public_web":
        now = observed_at or datetime.now(UTC)
        rows = [row for row in rows if not row.get("publication_collection")
                and within_publication_window(row.get("publisher_date", ""), publication_days, now)]
        rows.sort(key=lambda row: datetime.fromisoformat(row["publisher_date"]), reverse=True)
    found: dict[tuple[str, str | int], InquiryEntry] = {}
    for row in rows:
        if not isinstance(row, Mapping) or not isinstance(row.get("title"), str):
            continue
        title = " ".join(row["title"].split())[:180]
        if not title:
            continue
        text = row.get("text") if require_read_pages else row.get("snippet") or row.get("text")
        excerpt = " ".join(text.split()) if isinstance(text, str) else ""
        if len(excerpt) > 220:
            clip = excerpt[:220]
            excerpt = (clip.rsplit(" ", 1)[0] if " " in clip else clip) + "…"
        if identity == "public_web":
            address = _web_address(row.get("url"))
            if address is None or row.get("provenance") == "local_corpus":
                continue
            url, host = address
            entry = InquiryEntry(title, host, excerpt, url, digest=row["document_sha256"] if require_read_pages else "",
                                 publisher_date=row["publisher_date"] if publication_days else "")
            key = (identity, url)
        else:
            source, doc, digest = row.get("source"), row.get("doc_id"), row.get("document_digest")
            if (row.get("provenance") != identity or not isinstance(source, str) or not source.strip()
                    or (collection and source != collection) or type(doc) is not int or doc <= 0
                    or not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest)):
                continue
            entry = InquiryEntry(title, " ".join(source.split())[:180], excerpt, document_id=doc, digest=digest)
            key = (identity, doc)
        found.setdefault(key, entry)
        if len(found) >= limit:
            break
    return list(found.values())
