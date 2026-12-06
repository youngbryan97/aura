"""The readable text of an HTML page: scripts and styles out, block tags as line breaks, short scraps dropped."""
from __future__ import annotations

import html
import re
from typing import Any
from urllib.parse import urlsplit

__all__ = ["_html_to_text", "observed_page_passages"]


def _html_to_text(raw_html: str) -> str:
    text = re.sub(
        r"(?is)<(script|style|noscript|svg|iframe|canvas).*?>.*?</\1>",
        " ",
        raw_html,
    )
    text = re.sub(
        r"(?i)</?(article|section|div|p|li|ul|ol|table|tr|td|th|h[1-6]|blockquote|br)[^>]*>",
        "\n",
        text,
    )
    text = re.sub(r"(?is)<[^>]+>", " ", text)
    text = html.unescape(text)
    lines = [
        re.sub(r"\s+", " ", line).strip()
        for line in text.splitlines()
    ]
    lines = [line for line in lines if len(line) >= 3]
    return "\n".join(lines)


def observed_page_passages(rows: object) -> list[dict[str, Any]]:
    """Read passages with the fetch time, page origin and document digest intact."""
    passages = []
    for row in rows if isinstance(rows, (list, tuple)) else ():
        if not isinstance(row, dict) or row.get("evidence_kind") != "article_body" or row.get("fetched") is not True:
            continue
        when, digest = row.get("fetched_at"), row.get("document_sha256")
        if (type(when) not in (int, float) or not 0.0 < when < float("inf")
                or not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest)):
            continue
        if (not isinstance(row.get("url"), str) or not isinstance(row.get("title"), str)
                or not isinstance(row.get("text"), str) or not row["text"].strip()):
            continue
        try:
            address = urlsplit(row["url"])
        except ValueError:
            continue
        if address.scheme in ("http", "https") and address.hostname:
            passages.append(row)
    return passages
