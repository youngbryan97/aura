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
import json
import logging
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from core.cognition.a_decision_asked_of_her_mind import Asked

logger = logging.getLogger("Aura.Cognition.AskingHerSources")

__all__ = ["CHECKED", "KEPT", "SOURCES", "THROWN_OUT", "UNCHECKED", "Told", "asked", "consulted", "told_about", "wonder",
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
_SOURCE_SCHEMA = "aura.source_lookup.v2"


@dataclass(frozen=True)
class Told:
    question: str
    source: str
    where: str
    words: str
    at: float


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
) -> list[Told]:
    """Find earlier evidence of the requested kinds with its provenance intact."""
    question = " ".join(str(question or "").split())
    requested = {source for source in SOURCES if source in sources}
    if not question or not requested:
        return []
    kept = []
    for row in _recalled().get("questions") or []:
        if not isinstance(row, dict):
            continue
        scoped_memory = row.get("schema") == _SOURCE_SCHEMA
        evidence = [told for told in row.get("told") or [] if isinstance(told, dict)
                    and told.get("source") in requested and told.get("words")
                    and (told["source"] != MEMORY or scoped_memory)]
        coverage = set(row.get("sources") or ())
        if not scoped_memory:
            coverage.discard(MEMORY)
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
    from core.knowledge.local_corpus import get_local_corpus_store

    hits = await asyncio.to_thread(get_local_corpus_store().search, question, OF_EACH)
    return [Told(question, LIBRARY, f"{hit.title} ({hit.source})", _short(hit.snippet), time.time())
            for hit in hits if str(getattr(hit, "snippet", "") or "").strip()]


class _OneAnswer(BaseModel):
    answer: str = Field(default="", description="One sentence that answers the question; empty if you do not know.")


#: What her sources made of her model's answer: one agreed with it, one said otherwise, or none could tell.
CHECKED, THROWN_OUT, UNCHECKED = "checked", "thrown out", "unchecked"


async def consulted(question: str, *, knowing: str = "", told: Sequence[Told] = ()) -> tuple[str, str]:
    """Her own model, asked last and as a consultant: after her sources, and after what can be worked out or answered by
    her whole mind, which the caller has asked first. One small question, with what she knows and what her sources
    said, for one sentence. What it says is compared with web and library evidence by an inference model
    (core/epistemics/what_her_record_refutes.py reading_of): a source that contradicts it throws it out; one that entails
    it checks it; else it stays unchecked, something she thinks may be so and has not checked. Never the deciding word:
    (what it said, which of the three), ("", THROWN_OUT) where it said nothing or was thrown out.

    Bryan, 1 December 2026: her model is "a last resort and consultant whose answer can get thrown out if legit sources
    disagree with it", asked "smaller, more manageable, more targeted ... objective contextual questions"."""
    from core.epistemics.what_her_record_refutes import reading_of
    from core.rebuilding.her_model import ask_her_model

    sources = [t for t in told if t.source in SOURCES and str(t.words).strip()]
    context = "\n".join(f"{t.source} says: {_short(t.words, 300)}" for t in sources)
    prompt = "\n".join(p for p in (knowing.strip(), context, f"Question: {question}") if p)
    said = await ask_her_model(prompt, _OneAnswer, 120)
    answer = " ".join(str(getattr(said, "answer", "") or "").split()) if said is not None else ""
    if not answer:
        return "", THROWN_OUT
    readings = [await asyncio.to_thread(reading_of, t.words, answer) for t in sources if t.source in (WEB, LIBRARY)]
    if "contradiction" in readings:
        logger.info("her model's answer to %r was thrown out: a source says otherwise", question[:120])
        return "", THROWN_OUT
    return answer, (CHECKED if "entailment" in readings else UNCHECKED)


async def _her_memories(question: str, about: str) -> list[Told]:
    from core.container import ServiceContainer

    facade = ServiceContainer.get("memory_facade", default=None)
    find = getattr(facade, "search", None)
    if not callable(find):
        return []
    found = await find(question, limit=OF_EACH, shared_only=True)
    return [Told(question, MEMORY, str(one.get("id") or "shared recall"), _short(str(one.get("content") or "")), time.time())
            for one in found or () if isinstance(one, dict) and str(one.get("content") or "").strip()]


async def _the_web(question: str, about: str) -> list[Told]:
    from core.search.engines_in_her_browser import search_in_her_browser

    found = await search_in_her_browser([question], at_most=OF_EACH, principal="research_pipeline")
    return [Told(question, WEB, f"{_short(title, 90)} <{url}>", _short(around), time.time())
            for url, title, around in (found.get(question) or [])[:OF_EACH] if str(around).strip()]


#: Each source by name, where something stands in for it (a test, or another way of reaching it).
_ASKS: dict[str, Callable[[str, str], Awaitable[list[Told]]]] = {}


def _ask_of(source: str) -> Callable[[str, str], Awaitable[list[Told]]]:
    return _ASKS.get(source) or {MEMORY: _her_memories, LIBRARY: _her_library, WEB: _the_web}[source]


async def _from(sources: Sequence[str], question: str, about: str) -> list[Told]:
    told: list[Told] = []
    for source in sources:
        try:
            answers = await asyncio.wait_for(_ask_of(source)(question, about), timeout=WITHIN_S[source])
            told.extend(answer for answer in answers if answer.source == source)
        except TimeoutError:
            logger.info("%s did not answer %r in %.0f s", source, question[:120], WITHIN_S[source])
        # not a failure: a source that cannot be asked now is one source fewer for this question.
        except (OSError, RuntimeError, ValueError, TypeError, ImportError, AttributeError) as why:
            logger.info("%s could not be asked %r: %s", source, question[:120], str(why)[:160])
    return told


async def asked(question: str, *, about: str = "", sources: Sequence[str] = SOURCES, again: bool = False) -> list[Told]:
    """Retrieve evidence from the web, encyclopedia and memory in that order."""
    question = " ".join(str(question or "").split())
    selected = tuple(source for source in SOURCES if source in sources)
    if not question or not selected:
        return []
    before = [] if again else await asyncio.to_thread(told_about, question, sources=selected, require_coverage=True)
    if before:
        return before
    told = await _from(selected, question, about)

    def keep(record: dict[str, Any]) -> dict[str, Any]:
        questions = [row for row in record.get("questions") or []
                     if isinstance(row, dict) and (row.get("question"), row.get("sources")) != (question, list(selected))]
        return {**record, "questions": [*questions, {
            "schema": _SOURCE_SCHEMA, "question": question, "sources": list(selected), "told": [asdict(t) for t in told],
        }]}

    _kept(keep)
    logger.info("asked %r: %s", question[:160], ", ".join(t.source for t in told) or "nothing came back")
    _publish("asked", {"question": question, "told": [{"source": t.source, "where": t.where, "words": t.words}
                                                      for t in told]})
    return told


# ── a choice she could not make ─────────────────────────────────────────────────────────────────────────────────────

def _identity(asked: Asked) -> str:
    """A decision's identity: its kind and the situation it was asked in, as the seam keys it."""
    where = asked.key or json.dumps(dict(asked.situation or {}), sort_keys=True, default=str)
    return f"{asked.kind}|{where}"


_CONTEXT_SCHEMA = "aura.decision_context.v2"
# Retry empty lookups later so an unavailable source cannot monopolize the background lane.
_EMPTY_RETRY_S = 300.0


def _choice_questions(decision: Asked) -> tuple[str, str]:
    local = " ".join(f"{key} {value}" for key, value in sorted(decision.situation.items()) if str(value).strip())
    return local, decision.public_context_question.strip()


async def _collect_choice_context(
    decision: Asked, local: str, public: str,
) -> None:
    evidence = await _from((WEB,), public, "") if public else []
    if local or public:
        evidence.extend(await _from((LIBRARY, MEMORY), local or public, ""))
    identity = _identity(decision)
    context = {"schema": _CONTEXT_SCHEMA, "queries": [local, public], "at": time.time(),
               "found": [asdict(told) for told in evidence if told.source in SOURCES]}

    def keep(record: dict[str, Any]) -> dict[str, Any]:
        by_decision = dict(record.get("choices") or {})
        by_decision.pop(identity, None)
        by_decision[identity] = context
        return {**record, "choices": by_decision}

    _kept(keep)
    _publish("decision context", {"kind": decision.kind, "decision_id": decision.id, "found": context["found"]})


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
    if not question or told_about(question, sources=sources, require_coverage=True):
        return False
    return _set_going(f"question|{question}", lambda: asked(question, about=about, sources=sources), question)


def wonder_about_a_choice(decision: Asked) -> bool:
    """Schedule independent evidence gathering for an unresolved decision."""
    local, public = _choice_questions(decision)
    if not local and not public:
        return False
    identity = _identity(decision)
    prior = (_recalled().get("choices") or {}).get(identity)
    if isinstance(prior, dict) and prior.get("schema") == _CONTEXT_SCHEMA and prior.get("queries") == [local, public]:
        at = prior.get("at")
        if prior.get("found") or (isinstance(at, (int, float)) and 0 <= time.time() - at < _EMPTY_RETRY_S):
            return False
    return _set_going(identity, lambda: _collect_choice_context(decision, local, public), decision.kind)


def _publish(what: str, payload: dict[str, Any]) -> None:
    from core.cognition.a_decision_asked_of_her_mind import _publish as into_the_stream

    into_the_stream("her_sources", {"schema": "aura.what_she_was_told.v1", "what": what, **payload}, what)
