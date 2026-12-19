"""What a query finds, asked of a search engine in her own browser.

The plain-HTML engines answer a handful of queries and then a challenge page, and Bing answers a fetch with decoys: pages
about the first word of the query and nothing else. LIVE 23 November 2026, four queries into a search for openings,
DuckDuckGo answered 202 with no results and Bing gave "Research - Wikipedia" for "research operations manager AI safety
remote job". The same engines answer a browser a person could be at. A challenge is never answered for anybody: an engine
that puts one up gives nothing and the next is asked.
"""
from __future__ import annotations

import logging
import re
import time
import urllib.parse
from collections.abc import Sequence
from typing import Any

from core.runtime.errors import record_degradation
from core.runtime.page_gateway import get_page_gateway, page_script
from core.search.how_near import mostly_about_something_else
from core.search.recent_pages import ddg_within, startpage_within
from core.security.search_query_privacy import has_private_search_address

logger = logging.getLogger("Aura.Search.Browser")

__all__ = ["ENGINES", "are_decoys", "hits_in_her_browser", "left_alone", "result_links", "search_in_her_browser", "whether_it_answered"]

#: The engines asked, in order, by the address of a search.
_DUCKDUCKGO = "https://duckduckgo.com/?q={}"
_STARTPAGE = "https://www.startpage.com/do/search?q={}"
ENGINES: tuple[str, ...] = (
    "https://search.yahoo.com/search?p={}",
    _STARTPAGE,
    _DUCKDUCKGO,
)
#: What a page's links are read as: each with its words and the words around it.
_LINKS = page_script("""() => [...document.querySelectorAll('a[href^="http"]')].map(a => ({
  href: a.href, words: (a.innerText || '').trim().slice(0, 300),
  heading: ((a.closest('h3') || a.querySelector('h3') || {}).innerText || '').trim().slice(0, 200),
  around: ((a.closest('li, article, [class*=result], [class*=algo]') || {}).innerText || '').trim().slice(0, 600)}))""")


def _where_it_goes(href: str) -> str:
    """The page a result's link goes to, past the engine's own redirect."""
    parts = urllib.parse.urlsplit(href)
    found = re.search(r"/RU=([^/]+)/R[KS]=", href)
    if found:
        return urllib.parse.unquote(found.group(1))
    query = urllib.parse.parse_qs(parts.query)
    for key in ("uddg", "u", "url"):
        value = (query.get(key) or [""])[0]
        if value.startswith("http"):
            return value
    return href


def result_links(rows: Sequence[dict[str, Any]], *, engine: str, at_most: int) -> list[tuple[str, str, str]]:
    """The results on a page of them: (address, title, words around it), the engine's own links left out."""
    own = ".".join(urllib.parse.urlsplit(engine).netloc.split(".")[-2:])
    found: dict[str, tuple[str, str, str]] = {}
    for row in rows:
        address = _where_it_goes(str(row.get("href") or ""))
        host = urllib.parse.urlsplit(address).netloc
        title = " ".join(str(row.get("heading") or row.get("words") or "").split())
        around = " ".join(str(row.get("around") or "").split())
        # A result has words of its own around its link. A menu's link has none, and an advertisement's goes through
        # a counter of somebody else's and not to a page.
        if not host or own in host or len(title) < 8 or len(around) <= len(title) or len(address) > 600:
            continue
        key = address.split("#")[0].rstrip("/")
        if key not in found:
            found[key] = (address, title[:200], around[:400])
        if len(found) >= at_most:
            break
    return list(found.values())


#: An engine that did not answer, by its own site: when it is asked again, and how long it was left this time.
_LEFT_ALONE: dict[str, tuple[float, float]] = {}
_LEFT_AT_FIRST_S, _LEFT_AT_MOST_S = 60.0, 3600.0


def _its_site(address: str) -> str:
    return ".".join(urllib.parse.urlsplit(address).netloc.split(".")[-2:])


def left_alone(address: str) -> bool:
    """Whether this engine did not answer lately and is not asked yet. Each look-up waited out two addresses of one engine
    that answered nothing, 20 seconds of the 25 it took (19 December 2026)."""
    return time.monotonic() < _LEFT_ALONE.get(_its_site(address), (0.0, 0.0))[0]


def whether_it_answered(address: str, answered: bool) -> None:
    """Keep whether an engine answered. One that did not is left alone twice as long each time."""
    site = _its_site(address)
    if answered:
        _LEFT_ALONE.pop(site, None)
        return
    wait = min(2 * _LEFT_ALONE.get(site, (0.0, _LEFT_AT_FIRST_S / 2))[1], _LEFT_AT_MOST_S)
    _LEFT_ALONE[site] = (time.monotonic() + wait, wait)


def are_decoys(query: str, hits: Sequence[Any], words_of: Any) -> bool:
    """Whether results are about one word of a query of several and not about the query: what an engine gives a fetch it
    takes for a machine. By how near they are to it, and by the words they share, which ``words_of`` reads, where that
    cannot be measured."""
    if not hits:
        return False
    elsewhere = mostly_about_something_else(query, [f"{hit.title}. {hit.snippet}" for hit in hits])
    if elsewhere is not None:
        return elsewhere
    wanted = set(words_of(query))
    if not wanted:
        return False
    shared = sorted(len(wanted & set(words_of(f"{hit.title} {hit.snippet} {hit.url}"))) for hit in hits)
    # A question of a word or two is answered by a page with one of them, and by none that has neither: on 19 December 2026,
    # before her encoder was in, "the theremin" was answered with a page about the health of a PC.
    return shared[len(shared) // 2] <= (1 if len(wanted) > 2 else 0)


async def search_in_her_browser(queries: Sequence[str], *, at_most: int = 10, principal: str = "research_pipeline",
                                browser: Any = None, recent_days: int = 0) -> dict[str, list[tuple[str, str, str]]]:
    """For each query, what the first engine that answers it finds: (address, title, words around it)."""
    answers: dict[str, list[tuple[str, str, str]]] = {query: [] for query in queries}
    admitted = [query for query in queries if not has_private_search_address(query)]
    if not admitted:
        return answers

    from core.capabilities.phantom_browser import PhantomBrowser

    own = browser is None
    browser = browser or PhantomBrowser(visible=False, principal=principal)
    refused: set[str] = set()
    engines = ((_STARTPAGE + startpage_within(recent_days), _DUCKDUCKGO + ddg_within(recent_days)) if recent_days
               else ENGINES)
    try:
        if not await browser.ensure_ready():
            return answers
        for query in admitted:
            for engine in engines:
                if engine in refused or left_alone(engine):
                    continue
                try:
                    if not await browser.browse(engine.format(urllib.parse.quote_plus(query))) or browser.page is None:
                        refused.add(engine)
                        continue
                    await browser.page.wait_for_timeout(1200)
                    rows = await get_page_gateway().read(browser.page, _LINKS, source="search.engines_in_her_browser")
                except Exception as exc:  # noqa: BLE001 - one engine is optional, whatever its page raises
                    logger.info("%s did not answer: %s: %s", urllib.parse.urlsplit(engine).netloc, type(exc).__name__,
                                str(exc)[:120])
                    refused.add(engine)
                    continue
                answers[query] = result_links(rows, engine=engine, at_most=at_most)
                if answers[query]:
                    break
    except (ImportError, OSError, RuntimeError, AttributeError) as exc:
        record_degradation("search.browser", exc, severity="info", action="searched without her browser")
    finally:
        if own:
            await browser.close()
    return answers


async def hits_in_her_browser(query: str, at_most: int, hit: Any, *, recent_days: int = 0) -> list[Any]:
    """What a query finds in her browser, as the search pipeline's hits."""
    rows = (await search_in_her_browser([query], at_most=at_most, recent_days=recent_days)).get(query) or []
    return [hit(title=title, url=url, snippet=around[:360], source_engine="her_browser", position=n)
            for n, (url, title, around) in enumerate(rows, 1)]
