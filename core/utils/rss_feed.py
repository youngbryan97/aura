"""Read RSS and Atom through the runtime's network gateway."""
from __future__ import annotations

import xml.etree.ElementTree as ET
from types import SimpleNamespace
from typing import Any

from core.runtime.network_gateway import get_network_gateway

_MAX_FEED_BYTES = 1_000_000


class FeedReadError(OSError):
    """The source did not supply a usable feed for this poll."""


def parse_feed_url(url: str, *, timeout: float = 12.0) -> Any:
    """Fetch a bounded feed before passing its bytes to either parser."""
    response = get_network_gateway().request(
        "GET",
        url,
        headers={"User-Agent": "AuraWorldWatcher/1.0"},
        timeout=timeout,
        read_only=True,
        source="core.utils.rss_feed.parse_feed_url",
        max_response_bytes=_MAX_FEED_BYTES,
    )
    if not response.get("ok"):
        raise FeedReadError(str(response.get("error") or "feed request failed"))
    data = response["content"]
    try:
        import feedparser  # type: ignore
    except ImportError:
        try:
            return parse_feed_bytes(data)
        except ET.ParseError as exc:
            raise FeedReadError(str(exc)) from exc
    headers = {name.lower(): value for name, value in response.get("headers", {}).items()}
    if response.get("url"):
        headers.setdefault("content-location", response["url"])
    feed = feedparser.parse(data, response_headers=headers)
    if feed.bozo and not feed.entries:
        raise FeedReadError(str(feed.bozo_exception))
    return feed


def parse_feed_bytes(data: bytes) -> Any:
    root = ET.fromstring(data)
    channel = root.find("channel")
    if channel is not None:
        feed_title = _text(channel.find("title"))
        entries = []
        for item in channel.findall("item"):
            title = _text(item.find("title"))
            link = _text(item.find("link"))
            summary = _text(item.find("description"))
            guid = _text(item.find("guid")) or link or title
            if title:
                entries.append(SimpleNamespace(id=guid, title=title, link=link, summary=summary))
        return SimpleNamespace(entries=entries, feed={"title": feed_title})

    atom_ns = "{http://www.w3.org/2005/Atom}"
    feed_title = _text(root.find(f"{atom_ns}title"))
    entries = []
    for entry in root.findall(f"{atom_ns}entry"):
        title = _text(entry.find(f"{atom_ns}title"))
        summary = _text(entry.find(f"{atom_ns}summary")) or _text(entry.find(f"{atom_ns}content"))
        link_node = entry.find(f"{atom_ns}link")
        link = link_node.attrib.get("href", "") if link_node is not None else ""
        entry_id = _text(entry.find(f"{atom_ns}id")) or link or title
        if title:
            entries.append(SimpleNamespace(id=entry_id, title=title, link=link, summary=summary))
    return SimpleNamespace(entries=entries, feed={"title": feed_title})


def _text(node: ET.Element | None) -> str:
    return "".join(node.itertext()).strip() if node is not None else ""
