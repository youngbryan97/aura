"""What her library says of the things a request names that her reader has no word for.

"Make me a game of Halma" names a thing the person knows by name. Read alone, the request says nothing of what
Halma is, and her entailment reader cannot follow "a game played with pieces on a board" from it. Her library can.
Each noun phrase of the request, as the grammar of English parses it, is looked up only where her reader reads one of
its words in pieces (core/epistemics/what_her_record_refutes.spelled_whole). "Cat", "room" and "game" are words it
holds, and their articles say what it already knows, so they only add noise. A phrase is looked up whole, then
without the word it is headed by ("a Kalah game" is Kalah), and each time in the sense of the request's other words
first ("Breakthrough (board game)" beside "a game"). The article's opening is what her library says of the thing.
Nothing is matched to a word or a list.

A name her reader spells whole is not looked up, though the thing it names may be one the reader does not know by
that word. "Battleship" is the warship to it, and "Breakthrough" an event. That gap is open.
"""
from __future__ import annotations

from typing import Any

from core.runtime.errors import record_degradation

__all__ = ["the_article_on", "what_is_named", "with_what_is_named"]

#: How much of an article is read for its opening: past an image's caption, short of the body.
_OPENING_CHARS = 1500


def _opening(library: Any, hit: Any) -> str:
    """The first two sentences of an article, as the grammar of English splits them."""
    from core.language.english_grammar import LARGE, parse

    try:
        body = " ".join(str(library.body(hit.doc_id, max_chars=_OPENING_CHARS) or "").split())
    except Exception:  # noqa: BLE001 - an article that cannot be read says nothing
        return ""
    # What an image's caption left of its link markup before the text.
    if "]]" in body[:300]:
        body = body.split("]]")[-1].strip()
    doc = parse(body, LARGE)
    sentences = [str(s).strip() for s in (getattr(doc, "sents", None) or [])] if doc is not None else []
    return " ".join(sentences[:2]) if sentences else ""


def the_article_on(library: Any, name: str, around: list[str]) -> Any:
    """The article on the thing ``name`` names: titled with the name in a sense the words ``around`` it share, else
    titled with the name itself, else titled with it in the first sense listed."""
    wanted = name.lower()
    near = {w.lower() for w in around}
    titled: list[Any] = []
    if around:
        try:
            titled = [hit for hit in library.search_titles(name, limit=8, about=around)
                      if str(hit.title).lower() == wanted or str(hit.title).lower().startswith(wanted + " (")]
        except Exception:  # noqa: BLE001 - a search that fails is a name not known by it
            titled = []

    def shared(hit: Any) -> float:
        """How much of the sense the title names is the request's own words: "(game)" all of it, "(video game)" half."""
        sense = str(hit.title)[len(name):].strip(" ()").lower().split()
        return len(near & set(sense)) / len(sense) if sense else 0.0

    best = max(titled, key=shared, default=None)  # the first of the best, as the library ranks them
    if best is not None and shared(best) > 0:
        return best
    for spelling in dict.fromkeys((name, name[:1].upper() + name[1:], name.title())):
        try:
            hit = library.by_title(spelling)
        except Exception:  # noqa: BLE001 - a lookup that fails is a name not known
            hit = None
        if hit is not None:
            return hit
    return titled[0] if titled else None


def what_is_named(asked: str, *, library: Any = None, most: int = 3) -> list[tuple[str, str]]:
    """Each thing ``asked`` names by a word her reader has no meaning for, that her library has an article on, as (its
    title, its opening), in the order named. [] where there is none, or no reader's spelling to tell by."""
    from core.epistemics.what_her_record_refutes import spelled_whole
    from core.language.english_grammar import LARGE, parse

    doc = parse(str(asked or ""), LARGE)
    if doc is None:
        return []
    unread = {t.i for t in doc if t.pos_ in {"NOUN", "PROPN"} and spelled_whole(t.text) is False}
    if not unread:
        return []
    if library is None:
        from core.knowledge.local_corpus import get_local_corpus_store

        library = get_local_corpus_store()
    found: list[tuple[str, str]] = []
    for chunk in list(getattr(doc, "noun_chunks", None) or []):
        words = [t for t in chunk if t.pos_ not in {"DET", "PRON"}]
        if not any(t.i in unread for t in words):
            continue
        names = [words] + ([[t for t in words if t.i != chunk.root.i]] if len(words) > 1 else [])
        for named in names:
            if not any(t.i in unread for t in named):
                continue
            name = " ".join(t.text for t in named)
            around = [t.text for t in doc if t.pos_ in {"NOUN", "PROPN", "VERB"} and t not in named]
            hit = the_article_on(library, name, around)
            if hit is None or any(str(hit.title) == title for title, _said in found):
                continue
            said = _opening(library, hit)
            if said:
                found.append((str(hit.title), said))
                break
        if len(found) >= most:
            break
    return found


def with_what_is_named(asked: str, *, library: Any = None) -> str:
    """``asked``, followed by what her library says of each thing it names that her reader has no word for."""
    try:
        named = what_is_named(asked, library=library)
    except Exception as exc:  # noqa: BLE001 - a request whose names cannot be looked up is read as it was said
        record_degradation("what_is_named", exc, severity="info", action="the request is read without her library")
        return asked
    return " ".join([asked, *(said for _title, said in named)])
