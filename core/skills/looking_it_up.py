"""Looking something up on the web while she is in the middle of something else, and reading what it finds.

A person in the middle of something who needs to know how it is done searches,
reads a page or two, and goes back. She does it without leaving the page she is
working in: the search and the pages are fetched and read as text, beside it.

Search engines are asked in turn. One that refuses or answers with a challenge
("are you a robot?") is not argued with; the next is asked. LIVE 2026-10-09 one
engine answered every question by its first word alone ("how to win ..."
returned a page about archive software), and another asked to be shown a human;
a third answered as it answers anyone. LIVE 2026-10-10 the one that had answered
answered "Tom's Trap-O-Matic" with a talking-cat app: the page a search engine
makes for browsers without scripts is asked first, and found the game.
"""
from __future__ import annotations

import asyncio
import html
import logging
import re
import time
import urllib.parse
from collections.abc import Callable

__all__ = ["ENGINES", "search_and_read"]

logger = logging.getLogger("Skills.LookingItUp")

#: How a person's browser introduces itself, so pages answer as they answer people.
_AS_A_BROWSER = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) "
                               "Chrome/126.0 Safari/537.36", "Accept-Language": "en-US,en;q=0.9"}

#: The most pages read for one search, and the most words kept of each.
PAGES = 3
WORDS_KEPT = 2500

#: What a page says when it will not answer a script.
_CHALLENGED = re.compile(r"not a robot|are you a human|verify you are|unusual traffic|captcha|bots use|access denied|"
                         r"please enable (?:javascript|cookies)", re.I)


def _yahoo(text: str) -> list[tuple[str, str]]:
    """Each result as (its heading, where it goes): the heading is the anchor's own <h3>, not the address shown above it."""
    found: list[tuple[str, str]] = []
    for match in re.finditer(r'<a[^>]+href="([^"]+)"[^>]*>(.*?)</a>', text, re.S):
        heading = re.search(r"<h3[^>]*>(.*?)</h3>", match.group(2), re.S)
        if heading is None:
            continue
        href = html.unescape(match.group(1))
        wrapped = re.search(r"/RU=([^/]+)/", href)
        url = urllib.parse.unquote(wrapped.group(1)) if wrapped else href
        title = " ".join(html.unescape(re.sub(r"<[^>]+>", " ", heading.group(1))).split())
        if url.startswith("http") and "yahoo." not in url and title:
            found.append((title, url))
    return found


def _duckduckgo(text: str) -> list[tuple[str, str]]:
    """Each result of the page made for browsers without scripts: its heading, and where its link goes."""
    found: list[tuple[str, str]] = []
    for href, heading in re.findall(r'<a[^>]+class="result__a"[^>]+href="([^"]+)"[^>]*>(.*?)</a>', text, re.S):
        href = html.unescape(href)
        url = urllib.parse.parse_qs(urllib.parse.urlparse(href).query).get("uddg", [href])[0]
        title = " ".join(html.unescape(re.sub(r"<[^>]+>", " ", heading)).split())
        if url.startswith("http") and "duckduckgo.com" not in url and title:
            found.append((title, url))
    return found


def _marginalia(text: str) -> list[tuple[str, str]]:
    """Each result of an open search interface made for programs: its title, and where it is."""
    import json

    try:
        results = json.loads(text).get("results") or []
    except (ValueError, AttributeError):
        return []                                    # not an answer: a limit reached, said as a page
    return [(str(r.get("title") or ""), str(r.get("url") or "")) for r in results
            if str(r.get("url") or "").startswith("http") and r.get("title")]


def _wikipedia(text: str) -> list[tuple[str, str]]:
    """Each article the encyclopedia's own search interface for programs found: its title, and its address."""
    import json

    try:
        found = json.loads(text).get("query", {}).get("search") or []
    except (ValueError, AttributeError):
        return []
    return [(str(hit.get("title")), "https://en.wikipedia.org/wiki/" + urllib.parse.quote(str(hit.get("title")).replace(" ", "_")))
            for hit in found if hit.get("title")]


def _bing(text: str) -> list[tuple[str, str]]:
    from core.capabilities.browser_controller import _bing_results_in

    return [(hit["title"], hit["url"]) for hit in _bing_results_in(text, 10)]


#: Where to search, in turn: the address with the query in it, and how to read the results.
ENGINES: tuple[tuple[str, str, Callable[[str], list[tuple[str, str]]]], ...] = (
    # The encyclopedia's search, made for programs: LIVE 2026-10-10 every general engine asked from this network refused
    # it or answered by a query's first word, and a question of how a thing is done in general was heard by none.
    ("wikipedia", "https://en.wikipedia.org/w/api.php?action=query&list=search&format=json&srlimit=5&srsearch={q}", _wikipedia),
    # An index of the independent web with an interface open to programs; LIVE 2026-10-10 it found a game that two
    # engines would not search for from here and a third answered with a talking-cat app.
    ("marginalia", "https://api.marginalia.nu/public/search/{q}?count=10", _marginalia),
    ("duckduckgo", "https://html.duckduckgo.com/html/?q={q}", _duckduckgo),
    ("yahoo", "https://search.yahoo.com/search?p={q}", _yahoo),
    ("bing", "https://www.bing.com/search?q={q}&setlang=en-US", _bing),
)


def _text_of(page: str) -> str:
    from core.search.research_pipeline import _html_to_text

    return _html_to_text(page)


async def _get(url: str, seconds: float) -> tuple[int, str, str]:
    """(status, text, final address) of one GET, through her network gateway (core/runtime/reading_public_pages.py)."""
    from core.runtime.reading_public_pages import ThroughHerGateway

    reply = await ThroughHerGateway(headers=_AS_A_BROWSER, source="skills.looking_it_up").get(url, seconds=seconds)
    return reply.status_code, reply.text, reply.url


#: What her grammar calls a word that says what is asked about: a thing, a name, a doing, a quality, a number, or a word
#: it cannot place (a name in code, "MBCBoardView").
_SAYS_WHAT = frozenset({"NOUN", "PROPN", "VERB", "ADJ", "NUM", "X"})


def _answering(query: str, hits: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """The hits whose title or address has a word the query asks about, and every word it asks about that her parser's
    English does not know: such a word is a name, and pins what is asked. An engine that answers a word it does not know
    with whatever is popular has not answered: LIVE 12 December 2026 one answered "MBCBoardView", a name in a program's
    code, with Microsoft's home page, and "What are the rules of Kōnane?" with a dictionary's page on "rule". All of them
    where the query has no such word, or there is no parser to tell."""
    from core.language.english_grammar import parse

    doc = parse(query)
    if doc is None:
        return hits
    asked = {w for t in doc if t.pos_ in _SAYS_WHAT for w in (t.text.lower(), t.lemma_.lower())}
    if not asked:
        return hits
    # A parser with no vectors knows no word by them, and names none.
    names = {t.text.lower() for t in doc if t.pos_ in _SAYS_WHAT and not t.has_vector} if len(doc.vocab.vectors) else set()

    def words(title: str, url: str) -> set[str]:
        said = {w for text in (title, url) for w in re.findall(r"\w+", urllib.parse.unquote(text).lower())}
        titled = parse(title)
        return said | {t.lemma_.lower() for t in (titled if titled is not None else [])}

    return [(title, url) for title, url in hits if asked & (said := words(title, url)) and names <= said]


async def search_and_read(query: str, seconds: float, *, pages: int = PAGES) -> list[tuple[str, str, str]]:
    """``query`` searched, and the first pages found read: (title, address, words), all within ``seconds``."""
    began = time.monotonic()

    def left() -> float:
        return max(0.5, seconds - (time.monotonic() - began))

    hits: list[tuple[str, str]] = []
    for name, address, read in ENGINES:
        try:
            status, text, _where = await _get(address.format(q=urllib.parse.quote_plus(query)), min(left(), 8.0))
            if status >= 500:  # a busy engine is asked once more, as a person reloads
                await asyncio.sleep(1.0)
                status, text, _where = await _get(address.format(q=urllib.parse.quote_plus(query)), min(left(), 8.0))
        except Exception as why:  # noqa: BLE001 - an engine that does not answer is asked no more
            logger.info("%s did not answer: %s", name, str(why)[:120])
            continue
        # Anything but a plain answer (a 202 asks to be asked more slowly) is taken as no, and the next is asked.
        if status != 200 or _CHALLENGED.search(text[:4000]):
            logger.info("%s would not answer a search from here (%s)", name, status)
            continue
        hits = await asyncio.to_thread(_answering, query, read(text))
        if hits:
            break
        logger.info("%s answered with nothing of what was asked", name)
    read_pages: list[tuple[str, str, str]] = []

    async def fetch(title: str, url: str) -> None:
        try:
            status, text, where = await _get(url, min(left(), 8.0))
        except Exception as why:  # noqa: BLE001 - a page that will not open is one page fewer
            logger.info("could not read %s: %s", url[:80], str(why)[:100])
            return
        words = " ".join(_text_of(text).split()[:WORDS_KEPT])
        if status < 400 and not _CHALLENGED.search(words[:1500]):
            read_pages.append((title, where, words))

    await asyncio.gather(*(fetch(title, url) for title, url in hits[:pages]))
    logger.info("looked up %r: read %s", query, [(t[:60], u[:60]) for t, u, _w in read_pages])
    return read_pages
