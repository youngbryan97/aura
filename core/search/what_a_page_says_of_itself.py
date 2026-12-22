"""What a page says it is: the structured data it carries, the links on it, and its text.

A page about one thing usually says so to machines: schema.org data in JSON, with the thing's name, place, price, hours,
pay or last day. That is read first, because it is the page's own statement and takes no reading. Its links are kept with
their words and numbered, so a page that lists things can be followed to the things.
"""
from __future__ import annotations

import json
import re
import urllib.parse
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from email.utils import parsedate_to_datetime
from typing import Any

__all__ = ["DatedPublication", "PageSays", "has_lapsed", "page_says", "publication_index", "read_publication_feed"]

_FEED_TYPES = frozenset({"application/rss+xml", "application/atom+xml"})
PUBLICATION_FEED_MAX_BYTES = 400_000

#: Kinds of structured data that are about the site or the page and not about a thing on it.
_NOT_A_THING = frozenset({"WebSite", "WebPage", "BreadcrumbList", "SearchAction", "ImageObject", "Organization", "Corporation",
                          "SiteNavigationElement", "CollectionPage", "Person", "ReadAction", "WPHeader", "WPFooter"})
#: The most links kept of a page, and the longest text.
MOST_LINKS, MOST_TEXT = 160, 60000


@dataclass
class PageSays:
    url: str
    title: str = ""
    text: str = ""
    #: Each thing the page states of itself, as flat facts.
    things: list[dict[str, str]] = field(default_factory=list)
    #: (words, address) of each link, the site's own chrome left out.
    links: list[tuple[str, str]] = field(default_factory=list)

    def stated(self) -> str:
        """The things it states, as lines."""
        lines = []
        for thing in self.things[:8]:
            lines.append("; ".join(f"{key}: {value}" for key, value in thing.items()))
        return "\n".join(lines)


@dataclass(frozen=True, slots=True)
class DatedPublication:
    title: str
    address: str
    published_at: datetime


def _flat(value: Any, *, deep: int = 0) -> str:
    if isinstance(value, dict):
        if deep >= 3:
            return ""
        parts = [(key, _flat(inner, deep=deep + 1)) for key, inner in value.items() if not str(key).startswith("@")]
        return ", ".join(f"{key} {inner}" if not re.fullmatch(r"name|value|text", str(key)) else inner for key, inner in parts if inner)
    if isinstance(value, (list, tuple)):
        return "; ".join(filter(None, (_flat(inner, deep=deep + 1) for inner in value[:6])))
    text = re.sub(r"<[^>]+>", " ", str(value if value is not None else ""))
    return " ".join(text.split())[:600]


def _things(data: Any) -> list[dict[str, str]]:
    found: list[dict[str, str]] = []
    if isinstance(data, list):
        for item in data:
            found += _things(item)
    elif isinstance(data, dict):
        if isinstance(data.get("@graph"), list):
            found += _things(data["@graph"])
        kinds = data.get("@type")
        if isinstance(kinds, str):
            kinds = [kinds]
        elif isinstance(kinds, list):
            kinds = [kind for kind in kinds if isinstance(kind, str)]
        else:
            kinds = []
        if "ItemList" in kinds:
            children = data.get("itemListElement")
            for item in children if isinstance(children, list) else ():
                found += _things(item.get("item") if isinstance(item, dict) and isinstance(item.get("item"), dict) else item)
        elif kinds and not set(kinds) <= _NOT_A_THING and "ListItem" not in kinds:
            facts = {"is": ", ".join(kinds)}
            for key, value in data.items():
                if str(key).startswith("@"):
                    continue
                said = _flat(value)
                if said:
                    facts[str(key)] = said
            if len(facts) > 2:
                found.append(facts)
    return found


def page_says(html: str, url: str) -> PageSays:
    """What a page says, from its HTML."""
    from bs4 import BeautifulSoup

    from core.search.page_text import _html_to_text

    soup = BeautifulSoup(html, "html.parser")
    says = PageSays(url=url, title=" ".join((soup.title.get_text() if soup.title else "").split())[:220])
    for script in soup.find_all("script", attrs={"type": re.compile(r"ld\+json", re.I)}):
        try:
            says.things += _things(json.loads(script.string or script.get_text() or ""))
        except ValueError:
            continue  # not a failure: a page's broken data is the page's, and its text is read instead
    seen: set[str] = set()
    for anchor in soup.find_all("a", href=True):
        words = " ".join(anchor.get_text(" ").split())
        address = urllib.parse.urljoin(url, str(anchor["href"])).split("#")[0]
        if len(words) < 6 or not address.startswith("http") or address.rstrip("/") == url.rstrip("/") or address in seen:
            continue
        seen.add(address)
        says.links.append((words[:160], address))
        if len(says.links) >= MOST_LINKS:
            break
    says.text = _html_to_text(html)[:MOST_TEXT]
    return says


def _publisher_address(address: str, link: str, *, allow_self: bool = False) -> str:
    try:
        base = urllib.parse.urlsplit(address)
        target = urllib.parse.urlsplit(urllib.parse.urljoin(address, link))
    except ValueError:
        return ""
    if (base.scheme not in {"http", "https"} or not base.hostname
            or (target.scheme, target.netloc) != (base.scheme, base.netloc)
            or target.username or target.password):
        return ""
    url = target._replace(fragment="").geturl()
    return url if allow_self or url.rstrip("/") != address.rstrip("/") else ""


def _publication_time(timestamp: str, *, rss: bool = False) -> datetime | None:
    try:
        when = parsedate_to_datetime(timestamp) if rss else datetime.fromisoformat(timestamp)
        if when.tzinfo is None and (rss or len(timestamp) != 10):
            return None
        return when.replace(tzinfo=when.tzinfo or UTC).astimezone(UTC)
    except (ValueError, OverflowError):
        return None


def _publication(
    address: str, title: str, link: str, timestamp: str, *, rss: bool = False, allow_self: bool = False,
) -> DatedPublication | None:
    if not (title and link and timestamp):
        return None
    url = _publisher_address(address, link, allow_self=allow_self)
    published_at = _publication_time(timestamp, rss=rss)
    return DatedPublication(title[:180], url, published_at) if url and published_at is not None else None


def _unambiguous(items: list[DatedPublication]) -> tuple[DatedPublication, ...]:
    published: dict[str, DatedPublication] = {}
    conflicts: set[str] = set()
    for item in items:
        if published.setdefault(item.address, item) != item:
            conflicts.add(item.address)
    return tuple(item for url, item in published.items() if url not in conflicts)


def publication_index(html: str, address: str) -> tuple[tuple[DatedPublication, ...], str, bool, str]:
    """Read a page's own publication date, linked publications, and alternate feed."""
    from bs4 import BeautifulSoup, SoupStrainer

    soup = BeautifulSoup(html, "html.parser", parse_only=SoupStrainer(["script", "link", "meta"]))
    published: list[DatedPublication] = []
    own_dates = {
        when for tag in soup.find_all("meta", property="article:published_time", limit=12)
        if (when := _publication_time(str(tag.get("content") or ""))) is not None
    }
    collection = False
    for script in soup.find_all("script", type=re.compile(r"^application/ld\+json$", re.IGNORECASE), limit=12):
        raw = script.string or script.get_text()
        if not raw or len(raw) > 250_000:
            continue
        try:
            data = json.loads(raw)
            things = _things(data)
        except (ValueError, TypeError, RecursionError):
            continue
        nodes = data if isinstance(data, list) else [data]
        for node in nodes[:60]:
            if not isinstance(node, dict):
                continue
            kinds = node.get("@type")
            if kinds == "CollectionPage" or (isinstance(kinds, list) and "CollectionPage" in kinds):
                collection = True
        for thing in things[:60]:
            if {"Article", "NewsArticle", "Report", "BlogPosting"} & set(thing["is"].split(", ")):
                item = _publication(address, thing.get("headline") or thing.get("name", ""),
                                    thing.get("url", ""), thing.get("datePublished", ""), allow_self=True)
                if item is not None:
                    if item.address.rstrip("/") == address.rstrip("/"):
                        own_dates.add(item.published_at)
                    else:
                        published.append(item)

    feed = next((url for tag in soup.find_all("link", rel="alternate", limit=30)
                 if str(tag.get("type")).lower() in _FEED_TYPES
                 if (url := _publisher_address(address, str(tag.get("href") or "")))), "")
    own_date = next(iter(own_dates)).isoformat() if not collection and len(own_dates) == 1 else ""
    return _unambiguous(published), feed, collection, own_date


def read_publication_feed(body: bytes, address: str) -> tuple[DatedPublication, ...]:
    """Read bounded RSS or Atom entries with an explicit publication date."""
    if not body or len(body) > PUBLICATION_FEED_MAX_BYTES:
        return ()
    try:
        xml = body.decode("utf-8-sig")
        if re.search(r"<!\s*(?:DOCTYPE|ENTITY)\b", xml, re.IGNORECASE):
            return ()
        root = ET.fromstring(xml)
    except (UnicodeDecodeError, ET.ParseError):
        return ()
    atom = "{http://www.w3.org/2005/Atom}"
    published = []
    if root.tag == "rss":
        for row in root.findall("./channel/item")[:60]:
            item = _publication(address, row.findtext("title", "").strip(), row.findtext("link", "").strip(),
                                row.findtext("pubDate", "").strip(), rss=True)
            if item:
                published.append(item)
    elif root.tag == atom + "feed":
        for row in root.findall(atom + "entry")[:60]:
            link = next((str(tag.get("href") or "") for tag in row.findall(atom + "link")
                         if tag.get("rel", "alternate") == "alternate"), "")
            item = _publication(address, row.findtext(atom + "title", "").strip(), link,
                                row.findtext(atom + "published", "").strip())
            if item:
                published.append(item)
    return _unambiguous(published)


def has_lapsed(thing: dict[str, str], *, today: date | None = None) -> bool:
    """Whether a thing states a last day that has passed."""
    today = today or date.today()
    for key in ("validThrough", "endDate", "expires", "availabilityEnds"):
        said = str(thing.get(key) or "").strip()
        found = re.match(r"(\d{4}-\d{2}-\d{2})", said)
        if found:
            try:
                if datetime.strptime(found.group(1), "%Y-%m-%d").date() < today:
                    return True
            except ValueError:
                continue
    return False
