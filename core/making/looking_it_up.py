"""How what she is making is looked up: the web first, as a person who did not know it would ask, and then the article her
library has on each thing named, every page read whole and kept only where it says what was wanted.

Each kit's reader looked things up its own way. The rules of a game were asked of the web, and a page kept where her reader
took it as rules; the formula of an app that works something out was asked of the web, and every page kept. Neither asked her
library, and neither said why nothing was kept. LIVE 10 December 2026, 19:05, "Make me a game of Halma": the web was asked,
nothing was kept in under a second, nothing said why, and the game was written by her model. Offline the same search found a
rules page her reader took as rules at 0.997, and her library has the article.

So there is one way. A page is kept where what it should say most likely follows from it (the reader each kit gives); a page
that came while her reader was loading for something else is read again once the rest are; where the web gives nothing kept,
the article her library has on each name is read, chosen as the named-things reader chooses it (``the_article_on``); and what
was looked at and why each was or was not kept goes with what is found.
"""
from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from typing import Any

logger = logging.getLogger("Making.LookingItUp")

__all__ = ["PAGE_CHARS", "Looked", "articles_on", "names_in", "pages_on"]

#: How much of a page or an article is read.
PAGE_CHARS = 60_000

#: How likely a page says what was wanted, 0 to 1; None where the reader cannot be had now.
Says = Callable[[str], "float | None"]


class Looked(list):
    """The pages kept, [(where, text)], with what was looked at and why each was or was not kept as ``why``."""

    def __init__(self, found: Sequence[tuple[str, str]] = (), why: Sequence[str] = ()) -> None:
        super().__init__(found)
        self.why = list(why)


def names_in(asked: str) -> list[str]:
    """What a request names, each noun phrase without its article, those named by a word her reader has no meaning for first:
    "Halma" before "game". Not on the event loop: the parser and her reader's spelling may load."""
    from core.epistemics.what_her_record_refutes import spelled_whole
    from core.language.english_grammar import parse

    doc = parse(asked)
    chunks = [chunk for chunk in (doc.noun_chunks if doc is not None else []) if chunk.root.pos_ in {"NOUN", "PROPN"}]
    unknown = {chunk.start for chunk in chunks if any(spelled_whole(t.text) is False for t in chunk if t.dep_ != "det")}
    ordered = sorted(chunks, key=lambda chunk: chunk.start not in unknown)
    return [" ".join(t.text for t in chunk if t.dep_ != "det") for chunk in ordered]


def articles_on(asked: str, names: Sequence[str], library: Any = None) -> list[tuple[str, str]]:
    """The article her library has on each thing named, read whole: titled with the name, in a sense the rest of the request
    shares (core/making/what_is_named.py)."""
    from core.language.english_grammar import parse
    from core.making.what_is_named import the_article_on

    if library is None:
        from core.knowledge.local_corpus import get_local_corpus_store

        library = get_local_corpus_store()
    doc = parse(asked)
    out: list[tuple[str, str]] = []
    for name in names:
        own = set(name.split())
        around = [t.text for t in (doc or []) if t.pos_ in {"NOUN", "PROPN", "VERB"} and t.text not in own]
        hit = the_article_on(library, name, around)
        where = f"the article {hit.title} in her library" if hit is not None else ""
        if hit is None or any(w == where for w, _text in out):
            continue
        text = str(library.body(hit.doc_id, max_chars=PAGE_CHARS) or "")
        if text.strip():
            out.append((where, text))
    return out


async def pages_on(questions: Sequence[str], *, asked: str, names: Sequence[str], says: Says | None = None,
                   library: Any = None, most: int = 2) -> Looked:
    """The pages that say what was wanted: the web asked each of ``questions`` in turn until one gives a page kept, its first
    ``most`` pages read whole; then, where none is kept, her library's article on each of ``names``. A page is kept where
    ``says`` takes it as saying what was wanted (more likely than not), or, without ``says``, where it has text. A page her
    reader could not be had for is read again once the rest are."""
    import asyncio

    from core.search.engines_in_her_browser import search_in_her_browser
    from core.search.pages_read_whole import pages_from_browser_results

    found: list[tuple[str, str]] = []
    why: list[str] = []
    unread: list[tuple[str, str]] = []

    async def judged(where: str, text: str, *, again: bool = False) -> None:
        chance = 1.0 if says is None else await asyncio.to_thread(says, text)
        if chance is None:
            if again:
                why.append(f"her reader could not be had to read {where}")
            else:
                unread.append((where, text))
        elif chance > 0.5:
            found.append((where, text))
        else:
            why.append(f"{where} did not say what was wanted ({chance:.2f})")

    for question in questions:
        try:
            results = await search_in_her_browser([question], at_most=most, principal="research_pipeline")
            pages = await pages_from_browser_results((results.get(question) or [])[:most])
        except Exception as exc:  # noqa: BLE001 - a page that cannot be had is one not read
            why.append(f"the web could not be asked {question!r} ({exc})")
            continue
        if not pages:
            why.append(f"no page could be read from the web for {question!r}")
        for page in pages:
            where = f"{page.title} <{page.resolved_url or page.url}>"
            text = str(getattr(page, "text", "") or "")[:PAGE_CHARS]
            if text.strip():
                await judged(where, text)
            else:
                why.append(f"{where} had no text to read")
        if found:
            break
    if not found and names:
        articles = await asyncio.to_thread(articles_on, asked, names, library)
        if not articles:
            why.append(f"her library has no article on {' or '.join(names)}")
        for where, text in articles:
            await judged(where, text)
            if found:
                break
    if not found:
        waiting, unread[:] = list(unread), []
        for where, text in waiting:
            await judged(where, text, again=True)
            if found:
                break
    for line in why:
        logger.info("looking up %r: %s", asked[:80], line)
    if found:
        logger.info("looking up %r: read %s", asked[:80], "; ".join(where for where, _text in found))
    return Looked(found, why)
