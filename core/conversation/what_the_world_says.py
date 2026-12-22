"""What the world says about what a turn names, gathered before she answers.

LIVE 2026-10-03, between 00:29 and 00:46, five turns in a row:

* "Which was better, Bam's 83 point game or Kobe's 81 point game?" Her cortex
  answered "It didn't happen. Bam Adebayo never scored 83 in a game". Her
  offline Wikipedia holds the article "Bam Adebayo's 83-point game", found in
  7 milliseconds, opening "On March 10, 2026, at Kaseya Center in Miami,
  Florida, Bam Adebayo scored 83 points". Nothing looked, because whether to
  look was decided from the wording of the question, and "which was better"
  reads as asking for an opinion.
* "Google it. Bam had an 83 point game" searched for the film "It", and the
  next request opened a results page and reported "Done". Nothing was read.
* A Wikipedia link was answered "I can't open that link".
* "What did you learn" had nothing to draw on.

Each of these asks the same thing of her: find out what the world says about
what was named, and read it, before answering. That happens here, in three
ways, none of which depends on how the request is phrased:

* a link the person sends is fetched and read, because sending one hands her a
  document; a Wikipedia link is also read from the offline copy when the
  network cannot reach it;
* a request to find something out ("google it", "look that up") is read by
  the language substrate (core/language/search_request.py) for what it is
  about, from the request or, when it only says "it", from what was asked
  before, then searched and its pages read;
* a question about what was found ("what did you learn") gets the sources the
  conversation's most recent lookup read, since it names nothing of its own;
* the offline corpus is consulted for every phrase of the request that names
  something. It is local and private, and a lookup takes milliseconds. The
  web is consulted beyond an explicit request only where the caller admits
  a public evidence query. Evidence relevance can suggest that more reading
  would help with an answer. It does not authorize disclosing a query.

What is admitted is decided by the calibrated evidence-alignment judge in
core/cognition/evidence_relevance.py, not by shared words, and what reaches her
is the sources themselves, each labelled with where it came from. Nothing here
tells her how to answer.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any
from urllib.parse import quote, unquote, urlparse

from core.intent.opaque_spans import NAMED_URL_RE, named_web_addresses
from core.runtime.lockdep import checked_async_lock, checked_semaphore
from core.utils.readable_text import SENTENCE_END as _SENTENCE_END
from core.utils.readable_text import prose_paragraphs as _prose_paragraphs

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from core.conversation.answer_provenance import AnswerProvenance
    from core.epistemics.epistemic_reach import ReachVerdict

#: A web address as people paste them.
URL_RE = NAMED_URL_RE

#: Where a request divides into the separate things it names.
_BETWEEN_REFERENTS = re.compile(r"[,;:?!.]+|\s+(?:or|and|vs\.?|versus|than)\s+", re.IGNORECASE)

#: Characters of one source carried into the turn.
_PASSAGE_CHARS = 1400
#: Characters of all sources together.
_EVIDENCE_CHARS = 7000
#: Sources read per search.
_PAGES_PER_SEARCH = 4
#: How long a turn's looking-up may take, from its start.
LOOKING_UP_S = 45.0


@dataclass(frozen=True)
class WorldSource:
    """One passage, with where it came from."""

    origin: str
    title: str
    location: str
    text: str
    score: float | None = None
    #: The whole document the passage was taken from, never shown: what a
    #: reply that goes beyond the passage is checked against
    #: (core/conversation/claims_against_sources.py).
    full_text: str = ""
    evidence_kind: str = ""
    material_digest: str = ""
    canonical_url: str = ""
    requested_url: str = ""
    publisher_date: str = ""


def world_source_from_retrieval(result: dict[str, Any], terms: Sequence[str] = (), *, origin: str = "web") -> WorldSource | None:
    """Carry the retrieval owner's observed document identity into chat."""
    text = str(result.get("text") or result.get("snippet") or "").strip()
    if not text:
        return None
    kind = str(result.get("evidence_kind") or "")
    requested = str(result.get("url") or "")
    resolved = str(result.get("resolved_url") or requested)
    title = str(result.get("title") or resolved)
    digest = result.get("material_digest")
    if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
        digest = ""
    if kind == "search_snippet":
        return WorldSource(f"{origin} search snippet", title, resolved, passage_of(text, terms), evidence_kind=kind)
    if kind == "offline_reference_snapshot":
        origin = "offline reference snapshot"
    if kind == "publication_collection":
        origin = "observed publisher collection"
    return WorldSource(
        origin, title, resolved, passage_of(text, terms), full_text=text, evidence_kind=kind,
        material_digest=digest, canonical_url=str(result.get("canonical_url") or ""),
        requested_url=requested if requested != resolved else "",
        publisher_date=str(result.get("publisher_date") or "") if kind == "article_body" else "",
    )


@dataclass
class WorldEvidence:
    """What was looked up for a turn, what was read, and what was admitted."""

    sources: list[WorldSource] = field(default_factory=list)
    searched: list[str] = field(default_factory=list)
    read: list[str] = field(default_factory=list)
    unreadable: list[str] = field(default_factory=list)
    #: Whether what a search found was saved to her memory.
    saved: bool = False
    seconds: float = 0.0

    @property
    def found_anything(self) -> bool:
        return bool(self.sources)

    def render(self) -> str:
        """The sources as she reads them: labelled, fenced, and nothing else.

        A fetched page can carry text written to be read as instructions; the
        fence (core/security/prompt_fencing.py) keeps it a quotation.
        """
        from collections import Counter

        from core.epistemics.what_she_has_verified import SourceReading, material_origins
        from core.security.prompt_fencing import fence

        observations = [
            SourceReading(source.text, source.location, source.material_digest, source.canonical_url,
                          related_urls=(source.requested_url,) if source.requested_url else ())
            for source in self.sources
        ]
        ancestry = material_origins(observations)
        copies = Counter(ancestry[reading] for reading in observations if reading in ancestry)
        shared: dict[str, int] = {}
        lines: list[str] = []
        for number, (source, reading) in enumerate(zip(self.sources, observations, strict=True), start=1):
            where = f", {source.location}" if source.location else ""
            label = f"source {number}: {source.origin}, \"{source.title}\"{where}"
            material = ancestry.get(reading)
            if material is not None and copies[material] > 1:
                first = shared.setdefault(material, number)
                if first != number:
                    label += f", same publication lineage as source {first}"
            lines.append(fence(source.text, label=label))
        for query in self.searched:
            kept = "; saved to memory" if self.saved else ""
            lines.append(f"[SEARCHED the web for \"{query}\"; {len(set(self.read))} page(s) read{kept}]")
        for url in self.unreadable:
            lines.append(f"[COULD NOT READ {url}]")
        return "\n\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "sources": [
                {"origin": s.origin, "title": s.title, "location": s.location, "score": s.score,
                 "evidence_kind": s.evidence_kind}
                for s in self.sources
            ],
            "searched": list(self.searched),
            "read": list(self.read),
            "unreadable": list(self.unreadable),
            "saved": self.saved,
            "seconds": round(self.seconds, 3),
        }


def answer_from_earlier_reading(
    evidence: WorldEvidence, request: str, prior_answer: AnswerProvenance | None,
) -> bool:
    """Bring source passages from the selected delivered answer."""
    if prior_answer is None or not prior_answer.world_readings:
        return False
    from core.language.search_request import asks_about_grounds, asks_what_was_found

    grounds = asks_about_grounds(request) is True
    if not grounds and (evidence.sources or asks_what_was_found(request) is not True):
        return False
    label = "available to the answer being asked about"
    evidence.sources = within_the_evidence_budget([
        WorldSource(f"{label} ({source['origin']})", source["title"], source["location"], source["passage"],
                    evidence_kind=source.get("evidence_kind", ""), material_digest=source.get("material_digest", ""),
                    canonical_url=source.get("canonical_url", ""), requested_url=source.get("requested_url", ""),
                    publisher_date=source.get("publisher_date", ""))
        for source in prior_answer.world_readings
    ] + evidence.sources)
    if evidence.sources:
        from core.language.search_request import teach_from_the_floor

        teach_from_the_floor(request)
    return bool(evidence.sources)


#: Where one claim in an answer ends and the next begins. An en dash between
#: two numbers is a range ("1999–2021"), not a break.
_BETWEEN_CLAIMS = re.compile(r"(?<=[.!?])\s+|\s*[;:—]\s*|\s+–\s+")


def claim_asked_about(request: str, previous_reply: str, previous_request: str = "") -> str:
    """The part of her last answer that a question about her grounds points at, as a query.

    The clauses that carry a name the question uses ("the FTX part" names FTX),
    after what was asked about when the clause does not say it ("It opened
    with a Gloria Estefan concert" is about the Kaseya Center). A question
    that names nothing ("where did that come from?") puts the whole answer in
    question, and the query is what was asked.
    """
    named = {
        word.lower()
        for phrase in referent_phrases(request)
        for word in phrase.split()
        if word[:1].isupper() or word.isdigit()
    }
    if named:
        clauses = [
            clause.strip(" .!?")
            for clause in _BETWEEN_CLAIMS.split(str(previous_reply or ""))
            if named & {word.lower() for word in re.findall(r"[A-Za-z0-9][A-Za-z0-9'’-]*", clause)}
        ]
        if clauses:
            claim = " ".join(clauses)
            topic = " ".join(referent_phrases(previous_request))
            said = {word.lower() for word in claim.split()}
            if topic and not {word.lower() for word in topic.split()} <= said:
                claim = f"{topic}: {claim}"
            return claim[:300]
    return str(previous_request or "").strip()


def links_in(request: str) -> list[str]:
    return list(named_web_addresses(request))


def searches_for(text: str) -> list[str]:
    """One web search for each sentence of a request that names something of its own; one for the whole otherwise.

    A request can name several things to find out about. LIVE 17 November 2026, "You should be able to google them.
    All flights were grounded on Friday. Major banks were having outages yesterday. Apple outages today. NSA outage
    today" named four, and one search for all of them is a query no engine reads well. A sentence that names nothing
    ("You should be able to google them") is left out; a request of one sentence is one search, so "who won the
    Lakers and Celtics game" is not split where the encyclopedia's phrases are.
    """
    sentences = [part.strip() for part in re.split(r"(?<=[.!?])\s+", str(text or "").strip()) if part.strip()]
    named = [sentence.rstrip(" .!?") for sentence in sentences if referent_phrases(sentence)]
    return named if len(named) > 1 else [str(text or "").strip()]


def referent_phrases(text: str) -> list[str]:
    """The separate things a request names, as corpus queries.

    Numbers are kept: "83" is what tells Bam Adebayo's 83-point game from his
    career. Question scaffolding is dropped, so a phrase that names nothing
    gives no query. Addresses are not words: LIVE 2026-10-04 "The Pong game
    at /Users/bryan/aura-demos/pong/pong.html is broken" searched the
    encyclopedia for "Pong game Users bryan aura-demos pong".
    """
    from core.intent.opaque_spans import without_absolute_paths
    from core.knowledge.corpus_grounding import _QUESTION_SCAFFOLDING

    phrases: list[str] = []
    for part in _BETWEEN_REFERENTS.split(without_absolute_paths(URL_RE.sub(" ", str(text or "")))):
        words = re.findall(r"[A-Za-z][A-Za-z'’-]*|\d+", part)
        kept = []
        for word in words:
            plain = re.sub(r"['’]s$", "", word)
            if plain.lower() in _QUESTION_SCAFFOLDING or (len(plain) < 3 and not plain.isdigit()):
                continue
            kept.append(plain)
        named = any(word[:1].isupper() or word.isdigit() for word in kept)
        if kept and named and " ".join(kept) not in phrases:
            phrases.append(" ".join(kept[:6]))
    return phrases


def wikipedia_title(url: str) -> str | None:
    """The article a Wikipedia link names."""
    parsed = urlparse(str(url or ""))
    if not parsed.netloc.lower().endswith("wikipedia.org") or not parsed.path.startswith("/wiki/"):
        return None
    title = unquote(parsed.path[len("/wiki/"):]).replace("_", " ").strip()
    return title or None


def _paragraphs(text: str) -> list[str]:
    return [part.strip() for part in re.split(r"\n\s*\n|\n(?=[A-Z][^\n]{0,60}\.\n)", str(text or "")) if len(part.strip()) > 40]


def passage_of(text: str, terms: Sequence[str] = (), *, limit: int = _PASSAGE_CHARS) -> str:
    """The opening of a document, then the paragraphs that carry the request's terms.

    The opening is the first paragraph of more than one sentence, so a caption
    is not taken for a lead. With no terms (a bare link names nothing), the
    document's own order follows the opening.
    """
    paragraphs = _prose_paragraphs(text) or _paragraphs(text) or [str(text or "").strip()]
    opening = next(
        (index for index, paragraph in enumerate(paragraphs) if len(_SENTENCE_END.findall(paragraph)) > 1), 0
    )
    chosen = [paragraphs[opening]]
    rest = paragraphs[opening + 1 :]
    wanted = {term.lower() for term in terms if term}
    if wanted:
        def density(paragraph: str) -> float:
            lowered = paragraph.lower()
            return sum(lowered.count(term) for term in wanted) / max(1, len(paragraph))

        chosen.extend(paragraph for paragraph in sorted(rest, key=density, reverse=True)[:2] if density(paragraph) > 0)
    else:
        chosen.extend(rest[:2])
    passage = "\n\n".join(chosen)
    if len(passage) <= limit:
        return passage
    cut = passage[:limit]
    end = max(cut.rfind(". "), cut.rfind(".\n"))
    return cut[: end + 1] if end > limit // 2 else cut


Fetch = Callable[[str], Awaitable[dict[str, Any] | None]]
Search = Callable[[str], Awaitable[list[dict[str, Any]]]]


def _judge(question: str, candidates: list[WorldSource], *, solicited: bool) -> list[WorldSource]:
    """The candidates the evidence-alignment judge says bear on the question.

    What the person asked for (a search, a page) is admitted at the judge's
    boundary. What nobody asked for has to score where the judge's matched
    pairs did, and is not admitted at all when the judge could not measure.
    """
    if not candidates:
        return []
    if not question.strip():
        return candidates
    from core.cognition.evidence_relevance import EVIDENCE_MATCHED_FLOOR, assess_evidence_alignments

    verdicts = assess_evidence_alignments(question, [f"{c.title}\n{c.text}" for c in candidates])
    admitted = [
        replace(c, score=verdict.score)
        for c, verdict in zip(candidates, verdicts, strict=True)
        if verdict.relevant
        and (solicited or (verdict.measured and verdict.score is not None and verdict.score >= EVIDENCE_MATCHED_FLOOR))
    ]
    return sorted(admitted, key=lambda c: -(c.score if c.score is not None else 0.0))


def _as_of(store: Any) -> str:
    """", as of <date>" for an offline copy that records when it was taken.

    Without the date she cannot tell an event the copy predates from one that
    never happened; with it, the web is where anything later is found.
    """
    try:
        date = str(store.snapshot_date() or "")
    except (AttributeError, OSError, ValueError) as exc:
        logger.info("The offline copy's date could not be read, so none is said: %s", exc)
        date = ""
    return f", as of {date}" if date else ""


#: The first line of a kept search, which names the query it was asked (research_pipeline._build_memory_note).
_KEPT_QUERY_LINE = re.compile(r"^\[WebLearning [^\]]*\] Query: .*$", re.MULTILINE)


def _corpus_origin(hit: Any, body: str, as_of: str) -> tuple[str, str]:
    """Where a corpus document came from and when, and the page it was read from.

    The corpus holds the encyclopedia dump and what her own searches kept
    (core/search/research_pipeline.py, source ``web_retained``). LIVE
    2026-10-03 a kept search came back labelled "offline copy (web_retained),
    as of 2026-07-03": the dump's date on something read from the web that
    evening, with no page named.
    """
    if hit.source == "wikipedia":
        return "offline Wikipedia" + as_of, ""
    stamp = float(getattr(hit, "ingested_at", 0.0) or 0.0)
    when = time.strftime("%Y-%m-%d %H:%M", time.localtime(stamp)) if stamp > 0 else ""
    if hit.source != "web_retained":
        return f"offline copy ({hit.source})" + (f", added {when}" if when else ""), ""
    _, _, cited = body.partition("\nSources:")
    page = URL_RE.search(cited)
    return "kept from a web search" + (f", read {when}" if when else ""), page.group(0) if page else ""


def _from_corpus(
    phrases: Sequence[str], terms: Sequence[str], *, store: Any, read_since: float = 0.0
) -> list[WorldSource]:
    """The corpus documents the phrases name, at the conversation lane's deadline.

    The offline deadline (5 s) lets a phrase that no document matches whole run
    its any-term fallback over seven million pages. Every chat turn from 4
    October 16:24 UTC spent 7.3 to 8.2 s here and found nothing; a real topic
    answers in under 0.1 s.

    The encyclopedia and what her searches kept are searched as separate
    shelves. A kept note is short and full of its query's words, so it
    outranks the article it was read from: LIVE 2026-10-04 "When did the
    Kaseya Center open?" took two kept notes and never the offline article. A
    note kept at or after ``read_since`` is this turn's own reading, already
    among its sources; it came back as a second copy of the page it read.
    """
    from core.knowledge.local_corpus import CONVERSATION_SEARCH_DEADLINE_S, RETAINED_SOURCE

    candidates: list[WorldSource] = []
    as_of = _as_of(store)
    seen: set[int] = set()
    shelves = ({"not_source": RETAINED_SOURCE}, {"source": RETAINED_SOURCE, "witness_documents": True})
    for phrase, shelf in ((phrase, shelf) for phrase in phrases[:4] for shelf in shelves):
        for hit in store.search(phrase, limit=2, deadline_s=CONVERSATION_SEARCH_DEADLINE_S, **shelf):
            if hit.doc_id in seen:
                continue
            seen.add(hit.doc_id)
            if hit.source == RETAINED_SOURCE and read_since and getattr(hit, "ingested_at", 0.0) >= read_since:
                continue
            if hit.source == RETAINED_SOURCE and (original := _observed_corpus_passage(store, hit, terms)):
                candidates.append(original)
                continue
            body = store.body(hit.doc_id)
            if body:
                origin, location = _corpus_origin(hit, body, as_of)
                title = hit.title
                if hit.source == RETAINED_SOURCE:
                    title, body = what_a_kept_search_read(body)
                    origin += ", notes without the original publication observation"
                candidates.append(WorldSource(origin, title, location, passage_of(body, terms), full_text=body,
                                              material_digest=getattr(hit, "document_digest", "")
                                              if hit.source != RETAINED_SOURCE else "",
                                              evidence_kind="retained_search_note" if hit.source == RETAINED_SOURCE else ""))
    return candidates


def _exact_encyclopedia_topics(question: str, *, store: Any) -> list[WorldSource]:
    """Read lower-case nominal topics from the public shelf, without a web search."""
    from core.knowledge.local_corpus import CONVERSATION_SEARCH_DEADLINE_S
    from core.knowledge.passages_about import scored_passages
    from core.language.english_grammar import UNIVERSAL, parse

    document = parse(question, UNIVERSAL)
    if document is None:
        document = parse(question)
    if document is None or not any(word.tag_ in {"WP", "WRB", "WDT"} for word in document):
        return []
    topics = []
    for noun in document:
        if noun.pos_ != "NOUN" or noun.dep_ not in {"nsubj", "nsubjpass", "dobj", "obj", "pobj", "obl", "nmod", "attr"}:
            continue
        if any(says_whose_it_is(word) for word in noun.children):
            continue
        modifiers = [word for word in noun.children if word.dep_ in {"compound", "amod", "nummod"} and word.i < noun.i]
        if modifiers:
            topics.append(tuple(word.text for word in (*modifiers[-4:], noun)))
    terms = {word.text.lower() for word in document if word.pos_ in {"NOUN", "VERB", "ADJ", "NUM"}}
    candidates = []
    visited = set()
    for topic in sorted(topics, key=lambda words: -len(words))[:2]:
        # Try the full phrase and the head with its final modifier. A bare
        # noun (e.g. "hole" in "black hole") changes the meaning too far.
        for words in dict.fromkeys((topic, topic[-2:])):
            title = " ".join(words)
            title = title[:1].upper() + title[1:]
            if title in visited:
                continue
            visited.add(title)
            hit = store.by_title(title, deadline_s=CONVERSATION_SEARCH_DEADLINE_S)
            if hit is None or hit.source != "wikipedia":
                continue
            if body := store.body(hit.doc_id):
                url = f"https://en.wikipedia.org/wiki/{quote(hit.title.replace(' ', '_'))}"
                ranked = sorted(scored_passages(terms, body), key=lambda row: (-row[0], row[1]))
                selected = [passage_of(part, limit=450) for _, _, part in ranked[:6]]
                excerpt = "\n\n".join(selected) if selected else passage_of(body)
                candidates.append(WorldSource(
                    "offline Wikipedia" + _as_of(store), hit.title, url,
                    excerpt[:2 * _PASSAGE_CHARS], full_text=body,
                    evidence_kind="offline_reference_snapshot", material_digest=getattr(hit, "document_digest", ""),
                ))
                break
    return candidates


def _observed_corpus_passage(store: Any, hit: Any, terms: Sequence[str]) -> WorldSource | None:
    """Recover the actual passage before a research note can stand for its publisher."""
    from core.utils.readable_text import source_text_digest

    observe = getattr(store, "published_passage", None)
    recorded = observe(hit.doc_id) if callable(observe) else None
    if recorded is None:
        return None
    publication, note = recorded
    if (publication.fetched_at > time.time()
            or source_text_digest(note) != getattr(hit, "document_digest", "")):
        return None
    when = time.strftime("%Y-%m-%d %H:%M", time.localtime(publication.fetched_at))
    return WorldSource(
        f"kept publication passage, observed {when}", hit.title, publication.url,
        passage_of(publication.text, terms), full_text=publication.text,
        evidence_kind="retained_article_body", material_digest=publication.material_digest,
        canonical_url=publication.canonical_url,
        requested_url=publication.requested_url if publication.requested_url != publication.url else "",
    )


def what_a_kept_search_read(note: str) -> tuple[str, str]:
    """A kept search as what it read: titled by the pages it cites, with its query left out.

    A kept search is a note in one format (core/search/research_pipeline.py, ``_build_memory_note``), titled in the
    corpus by its query until 19 November 2026. A query is the asker's words, and worded as a claim it read as the page
    making it. LIVE that evening, typed into her window after a restart: asked "What is the locker code for the
    Brimvaltor depot?", she answered 6182, which she had been told, with a game guide on polygon.com as its source. A
    search of "Please remember this for later: the locker code for the Brimvaltor depot is 6182" had kept that page under
    the request's own words."""
    read = _KEPT_QUERY_LINE.sub("", note, count=1).lstrip("\n")
    _, _, cited = note.partition("\nSources:")
    titles = [line[2:].rpartition(": ")[0].strip() for line in cited.splitlines()
              if line.startswith("- ") and ": " in line[2:]]
    titles = [title for title in titles if title]
    return ("; ".join(titles[:3]) if titles else "notes a web search kept, with no page cited"), read


def _asks_her_view(question: str) -> bool:
    """A question asking for her view is not a research question.

    Bryan, 5 October: an opinion is a subjective view, though evidence can
    support it. What the offline copy holds is still offered when it bears on
    the question; the web is reached only when she is asked to look, or when
    the question is about something current.
    """
    from core.language.her_view import asks_for_her_view

    return asks_for_her_view(question) is True


async def read_as_shown(results: list[dict[str, Any]], render: Fetch, remaining: Callable[[], float]) -> None:
    """The top pages of a search, read again as her browser renders them, two at a time and within the turn's time.
    A page's rendered text takes the place of what the fetch returned; a page that did not render keeps it. Two at a
    time because each is its own browser beside her cortex's weights; one at a time, five weather pages took 22.5 s
    of a 120 s turn on 12 November 2026."""
    # Bounded by the turn's own time: a page that waits longer for a browser than the turn has left is not read.
    rendering = checked_semaphore("what_the_world_says.read_as_shown", 2, budget_s=max(1.0, remaining()))

    async def one(result: dict[str, Any]) -> None:
        url = str(result.get("url") or "")
        if (not url or result.get("evidence_kind") in {"offline_reference_snapshot", "publication_collection"}
                or result.get("publisher_date")):
            return
        try:
            # The semaphore's own entry waits at most its budget, the turn's time (core/runtime/lockdep.py).
            async with rendering:
                if remaining() <= 1.0:
                    return
                try:
                    page = await asyncio.wait_for(render(url), timeout=min(20.0, remaining()))
                except (TimeoutError, OSError, RuntimeError, ValueError) as exc:
                    logger.info("Rendering %s gave nothing to read: %s", url,
                                type(exc).__name__ if isinstance(exc, TimeoutError) else exc)
                    page = None
        except TimeoutError:
            logger.info("No browser came free for %s within the turn's time; it is read as fetched", url)
            return
        text = str((page or {}).get("text") or "").strip()
        if text:
            from core.utils.readable_text import source_text_digest

            digest = await asyncio.to_thread(source_text_digest, text)
            result.update(
                text=text, evidence_kind="article_body", material_digest=digest,
                resolved_url=str(page.get("resolved_url") or page.get("url") or url),
                canonical_url=str(page.get("canonical_url") or ""),
            )
            result.setdefault("title", page.get("title") or url)

    await asyncio.gather(*(one(result) for result in results[:_PAGES_PER_SEARCH]))


def _answers_only_in_part(local: Sequence[WorldSource], fact: bool | None) -> bool:
    """A factual question about a named thing that the offline copy leaves open. ``fact`` is whether the question asks
    for a fact about something named, read by meaning (core/conversation/asks_for_a_fact.py); only a question read as
    one is looked up here, and a question the reading cannot place is answered from what she has.

    LIVE 2026-10-03: "Who designed the Kaseya Center, and what did it cost to
    build?" was answered from the offline article (0.69, the bottom of the
    judge's matched range); the cost was not in it, and she said she would
    want to verify it rather than look. Bryan: something should decide to
    look elsewhere, or double-check online.
    """
    if fact is not True:
        return False
    from core.cognition.evidence_relevance import matched_alignment_median

    median = matched_alignment_median()
    if median is None:
        return False
    best = max((source.score for source in local if source.score is not None), default=None)
    return best is None or best < median


def is_about_neither_of_them(words: str) -> bool:
    """Whether ``words`` say nothing of the person or of her, quote nobody, and hold no address: what may be put to a search
    engine, where the person asks for that."""
    from core.language.english_grammar import parse
    from core.language.typography import quotation_spans
    from core.security.search_query_privacy import has_private_search_address

    if not words or len(words) > 4096 or quotation_spans(words) or links_in(words) or has_private_search_address(words):
        return False
    document = parse(words)
    return document is not None and not any(says_whose_it_is(word) for word in document)


def says_whose_it_is(word: Any) -> bool:
    """Whether a word stands for the person or for her. Her grammar gives "yours" and "ours" no person at all, so a word for
    somebody is one of theirs unless it is said to be a third's."""
    persons = set(word.morph.get("Person"))
    return word.pos_ in {"PRON", "DET"} and (bool({"1", "2"} & persons) or ("Prs" in word.morph.get("PronType") and "3" not in persons))


def inferred_public_query(request: str) -> str:
    """Keep implicit web evidence within the intact, independently asked question.

    Source-directed requests are handled by the registered inquiry binder.
    This path accepts an intact, unowned question as its only search payload.
    It cannot publish parts of the preceding exchange or reinterpret an
    unresolved action, quoted text, or owned object as a public topic.
    """
    from core.language.english_grammar import parse
    from core.language.what_she_is_asked_to_do import independent_question_roots

    if not is_about_neither_of_them(request):
        return ""
    document = parse(request)
    sentences = tuple(document.sents) if document is not None else ()
    if len(sentences) != 1:
        return ""
    sentence, = sentences
    root = sentence.root
    # A standalone request for news can be a noun phrase with a time
    # modifier and no question verb. Keep the same whole-question boundary.
    if (request.rstrip().endswith("?") and root.pos_ == "NOUN" and root.lemma_ == "news"
            and all(word.dep_ in {"det", "amod", "npadvmod", "punct"} for word in root.children)
            and all(word == root or word.head == root for word in sentence)):
        return " ".join(request.strip().rstrip("?").split())
    if not any(word.tag_ in {"WDT", "WP", "WP$", "WRB"} and word.head == root and word.i <= root.i
               for word in sentence):
        subject = next((word for word in root.children if word.dep_ == "nsubj"), None)
        if subject is None or not any(word.i < subject.i and word.dep_ == "aux" for word in root.children):
            return ""
    questions = independent_question_roots(sentence)
    admitted = {part.i for part in questions}
    if any(
        word.dep_ in {"parataxis", "conj"} and word.pos_ in {"VERB", "AUX"} and word.i not in admitted
        for part in questions for word in part.children
    ):
        return ""
    return " ".join(request.strip().rstrip("?").split())


async def gather_world_evidence(
    request: str,
    *,
    previous_request: str = "",
    fetch: Fetch | None = None,
    search: Search | None = None,
    store: Any = None,
    outside_wanted: bool = False,
    deadline_s: float = LOOKING_UP_S,
    read_since: float = 0.0,
    previous_reply: str = "",
    render: Fetch | None = None,
    now_wanted: bool = False,
    progress: WorldEvidence | None = None,
    told_to_look_up: bool = False,
) -> WorldEvidence:
    """Read what the request names, from the page sent, a search asked for, or the offline corpus.

    ``told_to_look_up``: the request is itself what a person told her to look up (core/agency/look_ups_asked_for.py), so it is
    searched for as it stands, whatever her offline corpus has.

    ``read_since`` is when the turn began (epoch seconds): what its own
    searches kept since then is not read back as a separate source.

    ``render`` reads a page as her browser shows it, scripts run. Given, the pages a search found are read that way
    before they are judged: LIVE 12 November 2026, "Can you look up what the weather is in Paris right now?" fetched
    AccuWeather, Weather.com and three more, and every one came back the shell its scripts fill in, no temperature in
    any of them; she said so, and Bryan: she should absolutely be able to pull the values.

    ``now_wanted``: the request is about something as it is now, which no stored copy answers, so it is searched even
    when her offline corpus has the thing (LIVE 12 November 2026, "What's the score of the latest Lakers game?" was
    answered from a stored page with a game from 6 October, and nothing was searched).
    """
    started = time.monotonic()
    evidence = WorldEvidence() if progress is None else progress
    question = URL_RE.sub(" ", str(request or "")).strip()
    terms = [word for phrase in referent_phrases(question) for word in phrase.split()]
    if store is None:
        from core.knowledge.local_corpus import get_local_corpus_store

        store = get_local_corpus_store()

    def remaining() -> float:
        return max(1.0, deadline_s - (time.monotonic() - started))

    urls = links_in(request)
    excluded: frozenset[str] = frozenset()
    if urls:
        from core.cognition.what_each_input_is import literals_under_denial

        excluded = await asyncio.to_thread(literals_under_denial, request)
    # A supplied document is available for reading within the caller's scope.
    # Give each address the same deadline and keep completed sibling observations
    # immediately, even when an earlier address is still waiting on IO.
    named = list(dict.fromkeys(url for url in urls if url not in excluded))[:3]

    async def read_named(index: int, url: str) -> tuple[int, WorldSource | None, bool]:
        page = None
        if fetch is not None:
            try:
                page = await asyncio.wait_for(fetch(url), timeout=min(20.0, remaining()))
            except (TimeoutError, OSError, RuntimeError, ValueError) as exc:
                logger.info("Fetching %s gave nothing to read: %s", url, type(exc).__name__ if isinstance(exc, TimeoutError) else exc)
                page = None
        if page and str(page.get("text") or "").strip():
            source = world_source_from_retrieval({**page, "url": url}, terms, origin="the page you sent")
            if source is not None:
                source = replace(source, text=passage_of(page["text"], terms, limit=2 * _PASSAGE_CHARS))
            return index, source, True
        title = wikipedia_title(url)
        hit = await asyncio.to_thread(store.by_title, title) if title else None
        body = await asyncio.to_thread(store.body, hit.doc_id) if hit else ""
        if body:
            source = WorldSource(
                f"offline Wikipedia copy of the page you sent{await asyncio.to_thread(_as_of, store)}",
                hit.title, url, passage_of(body, terms, limit=2 * _PASSAGE_CHARS), full_text=body,
            )
            return index, source, False
        return index, None, False

    existing_sources, existing_reads, existing_unreadable = (
        list(evidence.sources), list(evidence.read), list(evidence.unreadable),
    )
    documents: dict[int, tuple[WorldSource | None, bool]] = {}
    readers = [asyncio.create_task(read_named(index, url)) for index, url in enumerate(named)]
    try:
        for finished in asyncio.as_completed(readers):
            index, source, fetched = await finished
            documents[index] = source, fetched
            completed = sorted(documents.items())
            evidence.sources = existing_sources + [source for _, (source, _) in completed if source is not None]
            evidence.read = existing_reads + [named[i] for i, (_, fetched) in completed if fetched]
            evidence.unreadable = existing_unreadable + [
                named[i] for i, (source, fetched) in completed if source is None and not fetched
            ]
    finally:
        for task in readers:
            task.cancel()
        await asyncio.gather(*readers, return_exceptions=True)

    from core.language.search_request import read_search_request

    asked = await asyncio.to_thread(read_search_request, request, previous_request)
    asked_for = question if told_to_look_up else asked.query if asked.about_the_world and asked.query else None
    if asked_for is None and previous_reply:
        from core.language.search_request import asks_about_grounds

        if asks_about_grounds(question) is True:
            # Checked against the world: what the question points at in her
            # last answer, not the question's own words.
            asked_for = claim_asked_about(question, previous_reply, previous_request) or None
    # "He" or "she" in a question names whom the person's last turn named, as
    # core/knowledge/talked_about.py reads it. Live 2026-10-17 "How many MVP
    # awards did he win?", after a turn about a player, looked up only "MVP",
    # judged what it found against a question that names nobody, and read
    # nothing; she answered one, where his page says two.
    carried: list[str] = []
    if asked_for is None and previous_request:
        from core.knowledge.talked_about import points_back

        if points_back(question):
            carried = referent_phrases(previous_request)
    phrases = [*carried, *(phrase for phrase in referent_phrases(asked_for or question) if phrase not in carried)]
    # An archived corpus passage cannot establish an explicitly fresh answer.
    # Keep the live budget for the read that could satisfy the time scope.
    local = []
    if not now_wanted:
        if phrases:
            candidates = await asyncio.to_thread(_from_corpus, phrases, terms, store=store, read_since=read_since)
        else:
            candidates = await asyncio.to_thread(_exact_encyclopedia_topics, question, store=store)
        local = await asyncio.to_thread(
            _judge, f"{previous_request}\n{question}" if carried else question, candidates,
            solicited=asked_for is not None,
        )
    evidence.sources.extend(local[:3])

    wanted = bool(asked_for or (outside_wanted and (not local or now_wanted)))
    if search is not None and not wanted and not _asks_her_view(question):
        from core.conversation.asks_for_a_fact import asks_for_a_fact

        # Read by meaning, off her event loop: it computes on her encoder.
        wanted = _answers_only_in_part(local, await asyncio.to_thread(asks_for_a_fact, question))
    if search is not None and wanted:
        queries = searches_for(asked_for) if asked_for else [question]

        held = list(evidence.sources)
        prior_reads = list(evidence.read)
        judged: dict[int, list[WorldSource]] = {}
        observed: dict[int, list[str]] = {}
        browsers = checked_async_lock("conversation.world_evidence.browser")

        async def keep(index: int, candidates: list[WorldSource]) -> None:
            relevant = await asyncio.to_thread(_judge, queries[index], candidates, solicited=True)
            judged[index] = within_the_evidence_budget(relevant)[:_PAGES_PER_SEARCH]
            # Round-robin in request order keeps faster sources from taking
            # another topic's budget.
            ranked = [pages[rank] for rank in range(_PAGES_PER_SEARCH)
                      for _, pages in sorted(judged.items()) if rank < len(pages)]
            evidence.sources = within_the_evidence_budget([*held, *ranked])

        def readings(index: int, results: list[dict[str, Any]]) -> list[WorldSource]:
            candidates, read = [], []
            for result in results:
                source = world_source_from_retrieval(result, terms)
                if source is None:
                    continue
                if result.get("text") and source.evidence_kind not in {"search_snippet", "offline_reference_snapshot"}:
                    read.append(source.location)
                candidates.append(source)
            observed[index] = read
            evidence.read = list(dict.fromkeys([*prior_reads, *(page for _, pages in sorted(observed.items())
                                                               for page in pages)]))
            return candidates

        async def one(index: int, query: str) -> None:
            try:
                results = await asyncio.wait_for(search(query), timeout=remaining())
            except (TimeoutError, OSError, RuntimeError, ValueError) as exc:
                logger.info("Search could not return a reading: %s", type(exc).__name__)
                return
            pages = [dict(result) for result in results if result.get("url") not in excluded][
                :2 * _PAGES_PER_SEARCH]
            fetched = readings(index, pages)
            await keep(index, fetched)
            if render is None:
                return
            # Keep fetched observations before asking browsers to enhance
            # them. A stalled enhancement must not delay other search reads.
            async with browsers:
                await read_as_shown(pages, render, remaining)
            rendered = readings(index, pages)
            if rendered != fetched:
                await keep(index, rendered)

        evidence.searched.extend(queries)
        searches = [asyncio.create_task(one(index, query)) for index, query in enumerate(queries)]
        try:
            await asyncio.gather(*searches)
        finally:
            for task in searches:
                task.cancel()
            await asyncio.gather(*searches, return_exceptions=True)
        if asked.decided_by == "instruction":
            from core.language.search_request import teach_from_the_floor

            teach_from_the_floor(question)

    evidence.sources = within_the_evidence_budget(evidence.sources)
    evidence.seconds = time.monotonic() - started
    return evidence


#: How long her check of a claim a person asked her to check may read before she answers.
CHECK_ASKED_S = 45.0


def _computed_source(verdict: ReachVerdict) -> WorldSource:
    from core.epistemics.epistemic_reach import VERDICT_SUPPORTED

    standing = "verified" if verdict.verdict == VERDICT_SUPPORTED else "refuted"
    return WorldSource(f"computed by exact arithmetic. Claim standing: {standing}", "Arithmetic",
                       verdict.source_url, verdict.evidence_excerpt)


def explicit_arithmetic_read(request: str) -> WorldSource | None:
    """Compute the entirety of an explicit arithmetic claim check on this turn."""
    from core.conversation.session_scope import record_solved_answer
    from core.conversation.turn_evidence_custody import (
        CompleteRuntimeAnswer,
        record_complete_runtime_answer,
    )
    from core.epistemics.epistemic_reach import VERDICT_SUPPORTED, check_arithmetic_claim
    from core.language.search_request import asks_to_check

    asked = asks_to_check(request, explicit_only=True)
    if not asked.only_explicit_claim:
        return None
    verdict = check_arithmetic_claim(asked.claim)
    if verdict is None:
        return None
    answer = "The equality holds." if verdict.verdict == VERDICT_SUPPORTED else "The equality does not hold."
    text = f"{answer} {verdict.evidence_excerpt}"
    record_solved_answer("exact arithmetic", text)
    record_complete_runtime_answer(CompleteRuntimeAnswer(request, text, "verified_arithmetic_claim", "computed"))
    return _computed_source(verdict)


async def her_check_reads(request: str, previous_reply: str = "", *, timeout_s: float = CHECK_ASKED_S) -> list[WorldSource]:
    """What her check read of a claim the person asked her to check, as sources for her answer (L10).

    The claim the request states ("Is it true that X?", "X. Can you check that?"), or, when it only points back
    ("is that true?"), the shakiest checkable sentence of her last answer. Read from her list of reputable sources
    before she answers, each source's verdict kept in what she has verified, where a later turn finds it.
    """
    from core.language.search_request import asks_to_check

    # Off the loop: her grammar cannot be loaded on it, and the first turn of a day may come before it is.
    asked = await asyncio.to_thread(asks_to_check, request)
    if not asked.asked:
        return []
    from types import SimpleNamespace

    from core.conversation.what_her_check_found import read_for_this_turn
    from core.epistemics.epistemic_reach import get_epistemic_reach
    from core.epistemics.what_she_has_verified import (
        UNSETTLED,
        her_verified_facts,
        publisher,
        tier_of,
    )

    reach = get_epistemic_reach()
    claim = asked.claim or (reach.select_claim(SimpleNamespace(text_excerpt=previous_reply, spikes=()))
                            if asked.points_back and previous_reply else "")
    if not claim:
        return []
    read = await read_for_this_turn(claim, timeout_s=timeout_s)
    fact = her_verified_facts().get(claim) if read else None
    standing = fact.status if fact is not None else UNSETTLED
    logger.info("Asked to check %r: %s", claim[:120],
                ", ".join(f"{v.verdict.lower()} by {publisher(v.source_url)}" for v in read) or "nothing read")
    sources = []
    for verdict in read:
        if verdict.source_url == "program:arithmetic":
            sources.append(_computed_source(verdict))
        elif verdict.from_retained_readings:
            for reading in verdict.basis:
                sources.append(WorldSource(
                    f"retained from {reading.read_at} for her check of \"{claim[:160]}\", "
                    f"which it {reading.verdict.lower()} ({reading.tier}). Claim standing: {standing}",
                    reading.publisher, reading.url, reading.quote,
                ))
        elif verdict.source_url and verdict.evidence_excerpt:
            read_at = time.strftime("%H:%M on %d %B %Y", time.localtime(verdict.timestamp))
            sources.append(WorldSource(
                f"fetched from the web at {read_at} for her check of \"{claim[:160]}\", "
                f"which it {verdict.verdict.lower().replace('_', ' ')} "
                f"({tier_of(verdict.source_url)}). Claim standing: {standing}",
                publisher(verdict.source_url), verdict.source_url, verdict.evidence_excerpt,
            ))
    return sources


def within_the_evidence_budget(sources: Sequence[WorldSource]) -> list[WorldSource]:
    """Spend one slot on each observed text revision, even if mirrors served it."""
    admitted: set[str] = set()
    total = 0
    kept: list[WorldSource] = []
    for source in sources:
        if source.material_digest in admitted:
            continue
        if total + len(source.text) > _EVIDENCE_CHARS and kept:
            break
        kept.append(source)
        if source.material_digest:
            admitted.add(source.material_digest)
        total += len(source.text)
    return kept


__all__ = [
    "URL_RE",
    "WorldEvidence",
    "WorldSource",
    "answer_from_earlier_reading",
    "claim_asked_about",
    "gather_world_evidence",
    "links_in",
    "passage_of",
    "referent_phrases",
    "wikipedia_title",
    "within_the_evidence_budget",
    "world_source_from_retrieval",
]
