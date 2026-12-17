"""Whatever she does not understand, she may ask about, as she goes: what a thing is, what she is looking at, what an
event or a situation means, how something is done, what the rules of a thing are, what doing well at it takes.

Bryan, 29 November 2026: "what things are conceptually, what she's looking at, what a situation is, what an event is,
what something means, etc. literally anything ... she should be able to ping all for general understandings of things
and descriptions and rules and strategies etc. even as she's in the middle of a task. she's free to ping and ask for help
or for what things are. big or small"; "lets not hard-code rules of chess at all"; "i think we can do better than
key-word matching. real systems engineering please"; and "her model and web search dont decide ... they only inform,
provide context and information, and help answer questions ... The combined MIND decides".

Two kinds of asking, each with its own identity:

- A question, in words (``asked``, ``wonder``): look in the web, the encyclopedia and her memory. Keep source provenance
  and the set of sources the lookup covered. An earlier question can be found by meaning through the encoder.
- An unresolved decision (``wonder_about_a_choice``): collect context in the background and publish the source
  receipts to the workspace. An explicitly public question may go to the web. The decision's situation goes only to
  local sources. The receipts carry the decision identity and never enter the option ledger as a vote.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
import sqlite3
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import asdict, dataclass, replace
from typing import TYPE_CHECKING, Any, Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, Field

from core.runtime.shared_read import SharedRead

if TYPE_CHECKING:
    from core.cognition.a_decision_asked_of_her_mind import Asked
    from core.epistemics.what_she_has_verified import SourceReading

logger = logging.getLogger("Aura.Cognition.AskingHerSources")

__all__ = ["CHECKED", "KEPT", "SOURCES", "THROWN_OUT", "UNCHECKED", "SourceRead", "Told", "asked", "consulted",
           "decision_source_reads", "the_part_that_answers", "told_about", "without_where_it_is_asked", "wonder",
           "wonder_about_a_choice"]

#: The retained source evidence for ordinary questions and unresolved decisions.
KEPT = "what-she-was-told"
#: Evidence sources in retrieval order. Model consultation is a separate step after retrieval and computation.
MEMORY, LIBRARY, MODEL, WEB = "her memories", "her library", "her own model", "the web"
SOURCES = (WEB, LIBRARY, MEMORY)
#: Each source's own time, in seconds: her memories and her library answer in well under a second; her model is given a
#: short answer's time on a busy lane; the web, a search's pages in her browser.
WITHIN_S = {MEMORY: 10.0, LIBRARY: 10.0, WEB: 90.0}
#: Answers of a source kept for a question, and how much of each is read.
OF_EACH, AN_ANSWER = 2, 600
_ATTEMPT_SCHEMA = "aura.source_lookup.v4"
_SOURCE_SCHEMA = "aura.source_lookup.v5"
_SCOPED_SCHEMAS = {"aura.source_lookup.v2", "aura.source_lookup.v3", _ATTEMPT_SCHEMA, _SOURCE_SCHEMA}


@dataclass(frozen=True)
class Told:
    question: str
    source: str
    where: str
    words: str
    at: float
    address: str = ""
    material_digest: str = ""
    canonical_url: str = ""
    related_urls: tuple[str, ...] = ()
    library_document_id: int | None = None
    publication_passage: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "related_urls", tuple(self.related_urls))


@dataclass(frozen=True)
class SourceRead:
    """One source attempt, distinguished from an answer attributed to it."""

    source: str
    status: Literal["complete", "empty", "timeout", "unavailable"]
    at: float
    told: tuple[Told, ...] = ()

    @property
    def completed(self) -> bool:
        return self.status in {"complete", "empty"}

    def receipt(self) -> dict[str, Any]:
        return {"source": self.source, "status": self.status, "at": self.at}


def _query_scope(about: str) -> str:
    return hashlib.sha256(about.encode()).hexdigest() if about else ""


def _short(text: str, most: int = AN_ANSWER) -> str:
    text = " ".join(str(text or "").split())
    return text if len(text) <= most else text[:most].rsplit(" ", 1)[0] + "…"


def _recalled() -> dict[str, Any]:
    from core.runtime.what_she_learned import recall

    return dict(recall(KEPT) or {})


def _kept(change: Callable[[dict[str, Any]], dict[str, Any]]) -> None:
    """A change to what she was told, kept within what one record holds: the oldest questions give way first, then the
    oldest choices."""
    from core.runtime.what_she_learned import _MOST_KEPT
    from core.runtime.what_she_learned import change as change_world

    def within(record: dict[str, Any]) -> dict[str, Any]:
        record = change(record)
        questions, choices = list(record.get("questions") or []), dict(record.get("choices") or {})
        while (questions or choices) and len(json.dumps({"questions": questions, "choices": choices})) > _MOST_KEPT * 0.9:
            if questions:
                questions.pop(0)
            else:
                choices.pop(next(iter(choices)))
        record["questions"], record["choices"] = questions, choices
        return record

    change_world(KEPT, within)


# ── a question, in words ────────────────────────────────────────────────────────────────────────────────────────────

def told_about(
    question: str, *, sources: Sequence[str] = SOURCES, require_coverage: bool = False,
    about: str = "", exact: bool = False,
) -> list[Told]:
    """Find earlier evidence of the requested kinds with its provenance intact."""
    question = " ".join(str(question or "").split())
    requested = {source for source in SOURCES if source in sources}
    if not question or not requested:
        return []
    scope = _query_scope(about)
    kept = []
    for row in _recalled().get("questions") or []:
        if not isinstance(row, dict) or (exact and row.get("question") != question):
            continue
        if str(row.get("query_scope") or "") != scope:
            continue
        scoped_memory = row.get("schema") in _SCOPED_SCHEMAS
        read_pages = row.get("schema") == _SOURCE_SCHEMA
        evidence = [told for told in row.get("told") or [] if isinstance(told, dict)
                    and told.get("question") == row.get("question")
                    and told.get("source") in requested and told.get("words")
                    and (told["source"] != MEMORY or scoped_memory)
                    and (told["source"] != WEB or read_pages)]
        coverage = (set(row.get("sources") or ()) if row.get("schema") in {_ATTEMPT_SCHEMA, _SOURCE_SCHEMA}
                    else {item["source"] for item in evidence})
        if not scoped_memory:
            coverage.discard(MEMORY)
        if not read_pages:
            coverage.discard(WEB)
        if not evidence or (require_coverage and not requested.issubset(coverage)):
            continue
        kept.append({"question": row.get("question"), "told": evidence})
    if not kept:
        return []
    same = [row for row in kept if row.get("question") == question]
    row = same[-1] if same else _nearest_by_meaning(question, kept)
    return [Told(**told) for told in (row or {}).get("told", ())]


def _nearest_by_meaning(question: str, kept: list[dict[str, Any]]) -> dict[str, Any] | None:
    from core.cognition.evidence_relevance import vectors_if_ready
    from core.intent.capability_by_meaning import CLEAR_OF, STANDS_OUT

    # Among n questions none can stand further out than the root of n - 1 deviations: too few, and none is chosen.
    if float(len(kept) - 1) ** 0.5 < STANDS_OUT:
        return None
    vectors = vectors_if_ready([question, *[str(row.get("question") or "") for row in kept]])
    if len(vectors) != len(kept) + 1:
        return None
    import numpy as np

    matrix = np.asarray(vectors, dtype=np.float64)
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-12
    near = matrix[1:] @ matrix[0]
    spread = float(near.std())
    order = np.argsort(-near)
    if spread <= 0.0 or (near[order[0]] - near.mean()) / spread < STANDS_OUT:
        return None
    if len(order) > 1 and (near[order[0]] - near[order[1]]) / spread < CLEAR_OF:
        return None
    return kept[int(order[0])]


async def _her_library(question: str, about: str) -> list[Told]:
    from core.epistemics.what_she_has_verified import source_text_digest
    from core.knowledge.local_corpus import get_local_corpus_store

    def read() -> list[Told]:
        library = get_local_corpus_store()
        hits = library.search(question, OF_EACH, require_complete=True, witness_documents=True)
        observations = []
        for hit in hits:
            material = library.body(hit.doc_id)
            if material and hit.document_digest and source_text_digest(material) == hit.document_digest:
                observations.append(Told(
                    question, LIBRARY, f"{hit.title} ({hit.source})", _short(hit.snippet or material),
                    time.time(), address=f"library:document/{hit.doc_id}", material_digest=hit.document_digest,
                    library_document_id=hit.doc_id,
                ))
        if hits and not observations:
            raise LookupError("the corpus matched documents but none of their material could be read")
        return observations

    return await asyncio.to_thread(read)


class _OneAnswer(BaseModel):
    answer: str = Field(default="", description="One sentence that answers the question; empty if you do not know.")


CHECKED, THROWN_OUT, UNCHECKED = "checked", "thrown out", "unchecked"


async def _publication_of(source: Told) -> SourceReading | None:
    """Recover publisher ancestry from a web observation or its retained library copy."""
    from core.epistemics.checked_answer import published_library_reading
    from core.epistemics.what_she_has_verified import SourceReading

    digest = source.material_digest
    if (not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest)
            or type(source.at) not in (int, float) or not 0 < source.at <= time.time()):
        return None
    if source.source == LIBRARY and source.library_document_id is not None:
        try:
            return await asyncio.to_thread(published_library_reading, source.library_document_id, note_digest=digest)
        except (OSError, RuntimeError, ValueError, TypeError, sqlite3.Error) as exc:
            logger.info("Could not recover the library's publication observation (%s)", type(exc).__name__)
            return None
    if source.source != WEB or source.publication_passage is None:
        return None
    try:
        address = urlsplit(source.address)
        if address.scheme not in {"http", "https"} or not address.hostname:
            return None
        read_at = time.strftime("%Y-%m-%d", time.localtime(source.at))
    except (OverflowError, OSError, ValueError):
        return None
    return SourceReading(source.publication_passage, source.address, digest, source.canonical_url, read_at, source.related_urls)


async def consulted(question: str, *, knowing: str = "", told: Sequence[Told] = ()) -> tuple[str, str]:
    """Ask for contextual wording after retrieval and computation.

    A model answer stays attributed to the model. A current source may
    refute it. Only independent published readings establish corroboration.
    """
    from core.epistemics.what_her_record_refutes import reading_of
    from core.epistemics.what_she_has_verified import (
        INCONCLUSIVE,
        SUPPORTED,
        VERIFIED,
        Attestation,
        Fact,
        counts,
        dated,
    )
    from core.rebuilding.her_model import ask_her_model
    from core.security.prompt_fencing import fence

    question = " ".join(question.split())
    sources = [t for t in told if t.source in SOURCES and str(t.words).strip()]
    context = "\n".join(fence(t.words, label=t.source, limit=300) for t in sources)
    prompt = "\n".join(p for p in (knowing.strip(), context, f"Question: {question}") if p)
    said = await ask_her_model(prompt, _OneAnswer, 120)
    answer = " ".join(str(getattr(said, "answer", "") or "").split()) if said is not None else ""
    if not answer:
        return "", THROWN_OUT
    readings: list[Attestation] = []
    today = time.strftime("%Y-%m-%d")
    requires_current = dated(question) or dated(answer)
    for source in sources:
        if source.question != question:
            continue
        publication = await _publication_of(source)
        if publication is None or requires_current and publication.read_at != today:
            continue
        excerpt = _short(publication.excerpt) if source.source == LIBRARY else publication.excerpt
        reading = Attestation(publication.url, INCONCLUSIVE, excerpt, publication.read_at, publication.material_digest,
                              canonical_url=publication.canonical_url, related_urls=publication.related_urls)
        if excerpt and counts(reading.tier):
            relation = await asyncio.to_thread(reading_of, excerpt, answer)
            if relation == "contradiction":
                logger.info("a published source contradicts the consultation answer")
                return "", THROWN_OUT
            if relation == "entailment":
                reading = replace(reading, verdict=SUPPORTED)
        # Material can connect copies even when its excerpt casts no vote.
        readings.append(reading)
    assessment = Fact(answer, readings).assessment(today)
    return answer, (CHECKED if assessment.status == VERIFIED else UNCHECKED)


async def _her_memories(question: str, about: str) -> list[Told]:
    from core.container import ServiceContainer

    facade = ServiceContainer.get("memory_facade", default=None)
    find = getattr(facade, "search", None)
    if not callable(find):
        raise LookupError("shared memory search is unavailable")
    found = await find(question, limit=OF_EACH, shared_only=True)
    return [Told(question, MEMORY, str(one.get("id") or "shared recall"), _short(str(one.get("content") or "")), time.time())
            for one in found or () if isinstance(one, dict) and str(one.get("content") or "").strip()]


#: The most of a page read for the part of it that answers a question, in characters.
A_PAGE_READ = 60_000


def without_where_it_is_asked(question: str, about: str) -> str:
    """``question`` without the words that name ``about``, the place it is asked of: every page found for a question
    about a place is about that place, so its name says nothing of which part of the page answers. The phrase that
    names it goes whole where the question can be parsed ("in En Croissant", read off its Universal Dependencies), the
    name alone where it cannot. ``question`` as it is where it does not name ``about``.

    LIVE 7 December 2026, asked how a game is played against the computer in a chess program, the getting-started page
    of that program was read from its "What is En Croissant?", nearer the question than anything else on it for the
    program's name alone, and she took its steps for installing it as the way to play. Without the name, the sentence
    that says to play a game against the computer is the nearest."""
    import re

    # Its words, written apart or joined by any mark ("en croissant", "En-Croissant", "chess.com").
    name = r"[\W_]+".join(re.escape(word) for word in re.split(r"[\W_]+", str(about or "")) if word)
    found = re.search(r"(?<![\w])" + name + r"(?![\w])", str(question or ""), re.IGNORECASE) if name else None
    if found is None:
        return str(question or "")
    start, end = found.span()
    try:
        from core.language.universal_dependencies import parse

        parsed = parse(question)
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        logger.debug("the question was not parsed (%s); only the name is taken out of it", type(exc).__name__)
        parsed = ()

    def at(word: Any) -> tuple[int, int]:
        held = word if word.start_char is not None else word.parent
        return int(held.start_char), int(held.end_char)

    for sentence in parsed:
        words = list(sentence.words)
        inside = {int(w.id) for w in words if start <= at(w)[0] and at(w)[1] <= end}
        top = next((w for w in words if int(w.id) in inside and int(w.head) not in inside), None)
        if top is None:
            continue
        # The name stands as where or of what the question is asked ("in it", "of it"): the phrase goes whole.
        if str(top.deprel or "").split(":")[0] in ("obl", "nmod"):
            phrase, left = {int(top.id)}, [int(top.id)]
            while left:
                above = left.pop()
                below = [int(w.id) for w in words if int(w.head) == above]
                phrase.update(below)
                left.extend(below)
            spans = [at(w) for w in words if int(w.id) in phrase]
            start, end = min(a for a, _ in spans), max(b for _, b in spans)
        break
    rest = " ".join((question[:start] + " " + question[end:]).split())
    return re.sub(r"\s+([?.!,;:])", r"\1", rest)


#: A line that begins with its number in a list, as a page's ordered lists are read (core/search/page_text.py).
_ITEM_NUMBER = re.compile(r"^(\d{1,3})[.)]\s+")


def _where_its_list_begins(nearest: int, of_line: list[int], numbers: list[int]) -> int:
    """The first sentence of item 1 of the numbered list whose item holds sentence ``nearest``: the items before it,
    read back, count down to 1 miscounted. ``nearest`` where it is in no such list."""
    expected = numbers[of_line[nearest]]
    for line in range(of_line[nearest] - 1, -1, -1):
        if expected <= 1:
            break
        if not numbers[line]:
            continue
        if numbers[line] != expected - 1:
            break
        expected -= 1
        if expected == 1 and line in of_line:
            return of_line.index(line)
    return nearest


def the_part_that_answers(question: str, text: str, about: str = "") -> str:
    """What a page says that answers ``question``: the sentence of it nearest the question in meaning, and the sentences
    after it, as a person reading a page for one thing finds the place and reads on from there. The place the question
    is ``about`` does not find it (without_where_it_is_asked). "" where her sense of what the words mean cannot be had
    now, and the page is read from its top as before.

    Until 6 December 2026 every page was kept by its first words, which on most pages are its menu and its title: asked
    how a meeting is scheduled in a video-calling program, the page that says to click its Schedule icon was kept as
    "Zoom, learn more, grow more efficiently across teams".

    Where that sentence is an item of a numbered list after its first, she reads from the first: steps are followed
    from where they begin, and the one nearest the question is often a later one. Asked how a call is set up, the step
    "Enter the meeting time, date, and duration" was nearest, and "Click the Schedule icon" before it was never read.
    The numbers are the list's, not the words', and are not kept in what is read."""
    return _read_page_passages(question, text, about)[0]


def _read_page_passages(question: str, text: str, about: str) -> tuple[str, str]:
    """Select display material and preserve separately the complete source assertions in it."""
    import numpy as np

    from core.language.english_grammar import parse
    from core.language.learned_matcher import embed_sentences
    from core.language.typography import quotation_spans

    sentences: list[str] = []
    asserted: list[bool] = []
    of_line: list[int] = []
    numbers: list[int] = []
    raw = str(text or "")
    quotations = quotation_spans(raw, include_unclosed=True)
    offset = 0
    for original in raw[:A_PAGE_READ].splitlines(keepends=True):
        start = offset + len(original) - len(original.lstrip())
        offset += len(original)
        line = original.strip()
        if not line:
            continue
        numbered = _ITEM_NUMBER.match(line)
        numbers.append(int(numbered.group(1)) if numbered else 0)
        if numbered:
            start += numbered.end()
            line = line[numbered.end():]
        doc = parse(line)
        for said in (doc.sents if doc is not None else [line]):
            words = " ".join(str(getattr(said, "text", said)).split())
            if words:
                began = start + getattr(said, "start_char", 0)
                ended = start + getattr(said, "end_char", len(line))
                sentences.append(words)
                asserted.append(doc is not None and not (ended >= A_PAGE_READ and len(raw) > A_PAGE_READ)
                                and not any(low < ended and began < high for low, high in quotations))
                of_line.append(len(numbers) - 1)
    if not sentences or not str(question or "").strip():
        return "", ""
    vectors = embed_sentences([without_where_it_is_asked(question, about), *sentences])
    selected = len(vectors) == len(sentences) + 1
    first = 0
    if selected:
        matrix = np.asarray(vectors, dtype=np.float64)
        matrix /= np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-12
        nearest = int(np.argmax(matrix[1:] @ matrix[0]))
        first = _where_its_list_begins(nearest, of_line, numbers)
    remaining = AN_ANSWER
    publication = []
    for words, is_asserted in zip(sentences[first:], asserted[first:], strict=True):
        if len(words) > remaining:
            break
        if is_asserted:
            publication.append(words)
        remaining -= len(words) + 1
    display = "\n".join(sentences[first:]) if selected else ""
    return display, "\n".join(publication)


async def _the_web(question: str, about: str) -> list[Told]:
    from core.search.engines_in_her_browser import search_in_her_browser

    found = await search_in_her_browser([question], at_most=OF_EACH, principal="research_pipeline")
    told = await _read_web_pages(question, about, (found.get(question) or [])[:OF_EACH])
    if not told:
        raise LookupError("no result page could be read from the browser search")
    return told


async def read_search_results(question: str, results: Any) -> list[Told]:
    """Open links from a registered search result before reading any claim."""
    if not isinstance(results, (list, tuple)):
        return []
    found = {}
    for item in results:
        if not isinstance(item, dict) or item.get("provenance") == "local_corpus":
            continue
        address = item.get("url")
        if isinstance(address, str) and address.startswith(("https://", "http://")):
            found.setdefault(address, str(item.get("title") or ""))
            if len(found) == OF_EACH:
                break
    return await _read_web_pages(question, "", [(url, title, "") for url, title in found.items()])


async def _read_web_pages(question: str, about: str, results: Sequence[tuple[str, str, str]]) -> list[Told]:
    from core.epistemics.what_she_has_verified import source_text_digest
    from core.search.pages_read_whole import pages_from_browser_results

    pages = await pages_from_browser_results(results)
    told: list[Told] = []
    seen: dict[str, int] = {}
    for page in pages:
        digest = source_text_digest(page.text)
        if not digest:
            continue
        address = page.resolved_url or page.url
        canonical = getattr(page, "canonical_url", "")
        if digest in seen:
            index = seen[digest]
            original = told[index]
            roots = tuple(dict.fromkeys(
                value for value in (*original.related_urls, page.url, address, canonical)
                if value and value not in (original.address, original.canonical_url)
            ))
            told[index] = replace(original, related_urls=roots)
            continue
        seen[digest] = len(told)
        answers, publication = await asyncio.to_thread(_read_page_passages, question, page.text, about)
        aliases = (page.url,) if page.url != address else ()
        told.append(Told(question, WEB, f"{_short(page.title, 90)} <{address}>", _short(answers or page.text),
                         page.fetched_at, address=address, material_digest=digest, canonical_url=canonical,
                         related_urls=aliases, publication_passage=publication))
    return told


#: Each source by name, where something stands in for it (a test, or another way of reaching it).
_ASKS: dict[str, Callable[[str, str], Awaitable[list[Told]]]] = {}


def _ask_of(source: str) -> Callable[[str, str], Awaitable[list[Told]]]:
    return _ASKS.get(source) or {MEMORY: _her_memories, LIBRARY: _her_library, WEB: _the_web}[source]


async def _from(sources: Sequence[str], question: str, about: str) -> list[SourceRead]:
    async def read(source: str) -> SourceRead:
        evidence: tuple[Told, ...] = ()
        try:
            answers = await asyncio.wait_for(_ask_of(source)(question, about), timeout=WITHIN_S[source])
            evidence = tuple(t for t in answers if isinstance(t, Told) and t.source == source and t.question == question and t.words.strip())
            if answers and not evidence:
                raise LookupError("source returned no evidence scoped to this request")
            status = "complete" if evidence else "empty"
        except TimeoutError:
            status = "timeout"
            logger.info("%s did not answer within %.0f s", source, WITHIN_S[source])
        except (OSError, RuntimeError, ValueError, TypeError, ImportError, AttributeError, LookupError, sqlite3.Error) as exc:
            status = "unavailable"
            logger.info("%s could not be asked (%s)", source, type(exc).__name__)
        return SourceRead(source, status, time.time(), evidence)

    return await asyncio.gather(*(read(source) for source in sources))


async def read_local_sources(question: str) -> tuple[SourceRead, ...]:
    """Read local sources for the caller to retain under its own question identity."""
    return tuple(await _from((LIBRARY, MEMORY), question, ""))


async def read_local_source(question: str, source: str) -> SourceRead:
    """Try one local reading operation without widening the question's scope."""
    if source not in (LIBRARY, MEMORY):
        raise ValueError("a local inquiry resource must stay on the host")
    result, = await _from((source,), question, "")
    return result


def _prior_readings(question: str, scope: str, selected: tuple[str, ...]) -> dict[str, SourceRead]:
    """Reuse completed attempts for the exact same source request."""
    for row in reversed(_recalled().get("questions") or []):
        if (
            not isinstance(row, dict) or row.get("schema") not in {_ATTEMPT_SCHEMA, _SOURCE_SCHEMA}
            or (row.get("question"), row.get("query_scope"), row.get("requested_sources")) != (question, scope, list(selected))
        ):
            continue
        prior = _completed_readings(row, "told", dict.fromkeys(selected, question))
        if row.get("schema") != _SOURCE_SCHEMA:
            prior.pop(WEB, None)
        return prior
    return {}


def _scoped_readings(row: dict[str, Any], evidence_key: str, queries: dict[str, str]) -> tuple[SourceRead, ...]:
    return tuple(read for read in _retained_readings(row, evidence_key)
                 if read.source in queries and all(piece.question == queries[read.source] for piece in read.told)
                 and (read.status != "complete" or read.told))


def _completed_readings(row: dict[str, Any], evidence_key: str, queries: dict[str, str]) -> dict[str, SourceRead]:
    return {read.source: read for read in _scoped_readings(row, evidence_key, queries) if read.completed}


def _retained_readings(row: dict[str, Any], evidence_key: str) -> tuple[SourceRead, ...]:
    try:
        pieces = [Told(**item) for item in row.get(evidence_key) or ()]
        return tuple(SourceRead(**read, told=tuple(piece for piece in pieces if piece.source == read["source"]))
                     for read in row.get("readings", row.get("attempts")) or ())
    except (TypeError, KeyError, ValueError):
        return ()


_LOOKUPS = SharedRead(retention_s=0)


async def asked(question: str, *, about: str = "", sources: Sequence[str] = SOURCES, again: bool = False) -> list[Told]:
    """Retrieve independent evidence and retain the outcome of each source attempt."""
    question = " ".join(str(question or "").split())
    selected = tuple(source for source in SOURCES if source in sources)
    if not question or not selected:
        return []
    scope = _query_scope(about)
    key = (question, scope, selected, again)
    told = await _LOOKUPS.read(
        key, lambda: _lookup(question, about, scope, selected, again=again),
        wait_s=sum(WITHIN_S[source] for source in selected) + 1.0,
    )
    return list(told)


async def _lookup(question: str, about: str, scope: str, selected: tuple[str, ...], *, again: bool) -> list[Told]:
    started = time.time()
    prior = {} if again else await asyncio.to_thread(_prior_readings, question, scope, selected)
    # A broader completed lookup can also cover a narrower request.
    if not prior and not again:
        before = await asyncio.to_thread(told_about, question, sources=selected, require_coverage=True, about=about, exact=True)
        if before:
            return before
    missing = tuple(source for source in selected if source not in prior)
    latest = await _from(missing, question, about)
    by_source = {**prior, **{read.source: read for read in latest}}
    readings = [by_source[source] for source in selected]
    told = [piece for read in readings for piece in read.told]
    if not latest:
        return told

    def keep(record: dict[str, Any]) -> dict[str, Any]:
        questions = []
        for row in record.get("questions") or []:
            if not isinstance(row, dict):
                continue
            same = (row.get("question"), row.get("query_scope"), row.get("requested_sources")) == (question, scope, list(selected))
            if not same:
                questions.append(row)
            elif float(row.get("started") or 0) > started:
                return record
        return {**record, "questions": [*questions, {
            "schema": _SOURCE_SCHEMA, "question": question, "query_scope": scope, "started": started,
            "requested_sources": list(selected), "sources": [read.source for read in readings if read.completed],
            "told": [asdict(piece) for piece in told], "readings": [read.receipt() for read in readings],
        }]}

    await asyncio.to_thread(_kept, keep)
    logger.info("Evidence retrieval: %s", ", ".join(f"{read.source} {read.status}" for read in readings))
    _publish("asked", {"question": question,
                       "told": [asdict(piece) for piece in told],
                       "attempts": [read.receipt() for read in readings]})
    return told


# ── a choice she could not make ─────────────────────────────────────────────────────────────────────────────────────

def _identity(asked: Asked) -> str:
    """Bind retained context to the choice, its alternatives and the source questions."""
    scope = (asked.kind, asked.key or dict(asked.situation), sorted(set(asked.options)), asked.one_right, _choice_questions(asked))
    encoded = json.dumps(scope, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)
    return hashlib.sha256(encoded.encode()).hexdigest()


_CONTEXT_SCHEMA = "aura.decision_context.v6"
# Retry empty lookups later so an unavailable source cannot monopolize the background lane.
_EMPTY_RETRY_S = 300.0


def _choice_questions(decision: Asked) -> tuple[str, str]:
    local = decision.local_context_question.strip()
    if not local:
        local = " ".join(f"{key} {value}" for key, value in sorted(decision.situation.items()) if str(value).strip())
    return local, decision.public_context_question.strip()


def _choice_source_queries(local: str, public: str) -> dict[str, str]:
    queries = {LIBRARY: local or public, MEMORY: local or public} if local or public else {}
    if public:
        queries[WEB] = public
    return queries


def decision_source_reads(decision: Asked) -> tuple[SourceRead, ...]:
    """Return context retained for the current decision's exact source scope."""
    if not decision.asks_her_sources:
        return ()
    local, public = _choice_questions(decision)
    if not (local or public):
        return ()
    row = _decision_context(_identity(decision), local, public)
    return _scoped_readings(row, "found", _choice_source_queries(local, public))


async def _collect_choice_context(
    decision: Asked, local: str, public: str,
) -> None:
    identity = _identity(decision)
    prior = await asyncio.to_thread(_decision_context, identity, local, public)
    retained = _completed_readings(prior, "found", _choice_source_queries(local, public)) if not prior.get("complete") else {}
    pending_web = (WEB,) if public and WEB not in retained else ()
    pending_local = tuple(source for source in (LIBRARY, MEMORY) if (local or public) and source not in retained)
    web, local_reads = await asyncio.gather(_from(pending_web, public, ""), _from(pending_local, local or public, ""))
    fresh = [*web, *local_reads]
    by_source = {**retained, **{read.source: read for read in fresh}}
    readings = [by_source[source] for source in SOURCES if source in by_source]
    context = {"schema": _CONTEXT_SCHEMA, "queries": [local, public], "at": time.time(),
               "complete": all(read.completed for read in readings),
               "found": [asdict(told) for read in readings for told in read.told],
               "attempts": [read.receipt() for read in readings]}

    def keep(record: dict[str, Any]) -> dict[str, Any]:
        by_decision = dict(record.get("choices") or {})
        by_decision.pop(identity, None)
        by_decision[identity] = context
        return {**record, "choices": by_decision}

    await asyncio.to_thread(_kept, keep)
    _publish("decision context", {"kind": decision.kind, "decision_id": decision.id, "found": context["found"],
                                  "attempts": context["attempts"]})


# ── setting either going, and going on ──────────────────────────────────────────────────────────────────────────────

_WONDERING: dict[str, asyncio.Task[Any]] = {}


def _set_going(identity: str, work: Callable[[], Awaitable[Any]], said: str) -> bool:
    """``work`` set going beside what she is doing: only inside her running mind, where her workspace is, since what
    comes back is for it; one at a time, so a question that still matters comes again; nowhere off her event loop."""
    if not identity or any(not running.done() for running in _WONDERING.values()):
        return False
    from core.container import ServiceContainer

    if ServiceContainer.get("global_workspace", default=None) is None:
        return False
    try:
        from core.runtime.task_ownership import create_owned_asyncio_task

        asyncio.get_running_loop()
        task = create_owned_asyncio_task(work(), name="asking her sources")
    # not a failure: off her loop there is nothing to set a question going beside.
    except RuntimeError:
        return False
    _WONDERING[identity] = task
    task.add_done_callback(lambda done: (_WONDERING.pop(identity, None), done.cancelled() or done.exception()))
    logger.info("she wonders: %s", said[:200])
    return True


def wonder(question: str, *, about: str = "", sources: Sequence[str] = SOURCES) -> bool:
    """``question`` set going while she goes on; whether it was. Not where she was told of it already."""
    question = " ".join(str(question or "").split())
    if not question or told_about(question, sources=sources, require_coverage=True, about=about, exact=True):
        return False
    identity = f"question|{_query_scope(about)}|{question}"
    return _set_going(identity, lambda: asked(question, about=about, sources=sources), question)


def wonder_about_a_choice(decision: Asked) -> bool:
    """Schedule independent evidence gathering for an unresolved decision."""
    local, public = _choice_questions(decision)
    if not decision.asks_her_sources or not (local or public):
        return False
    identity = _identity(decision)
    prior = _decision_context(identity, local, public)
    at = prior.get("at")
    readings = _scoped_readings(prior, "found", _choice_source_queries(local, public))
    complete = prior.get("complete") and any(read.told for read in readings)
    if complete or (isinstance(at, (int, float)) and 0 <= time.time() - at < _EMPTY_RETRY_S):
        return False
    return _set_going(identity, lambda: _collect_choice_context(decision, local, public), decision.kind)


def _decision_context(identity: str, local: str, public: str) -> dict[str, Any]:
    prior = (_recalled().get("choices") or {}).get(identity)
    if isinstance(prior, dict) and prior.get("schema") == _CONTEXT_SCHEMA and prior.get("queries") == [local, public]:
        return prior
    return {}


def _publish(what: str, payload: dict[str, Any]) -> None:
    from core.cognition.a_decision_asked_of_her_mind import _publish as into_the_stream

    into_the_stream("her_sources", {"schema": "aura.what_she_was_told.v1", "what": what, **payload}, what)
