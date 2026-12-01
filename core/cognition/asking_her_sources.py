"""Whatever she does not understand, she may ask about, as she goes: what a thing is, what she is looking at, what an
event or a situation means, how something is done, what the rules of a thing are, what doing well at it takes.

Bryan, 29 November 2026: "what things are conceptually, what she's looking at, what a situation is, what an event is,
what something means, etc. literally anything ... she should be able to ping all for general understandings of things
and descriptions and rules and strategies etc. even as she's in the middle of a task. she's free to ping and ask for help
or for what things are. big or small"; "lets not hard-code rules of chess at all"; "i think we can do better than
key-word matching. real systems engineering please"; and "her model and web search dont decide ... they only inform,
provide context and information, and help answer questions ... The combined MIND decides".

Two kinds of asking, each with its own identity:

- A question, in words (``asked``, ``wonder``): put to her sources cheapest first, each within its own time (her
  library, the encyclopaedia on this machine; her own model; the web in her own browser), and kept with where each
  answer came from. Asked again in other words, it is found by meaning: her encoder's nearest kept question, where it
  stands out from the rest by the rule her other readings by meaning use.
- A choice she could not make (``wonder_about_a_choice``): a decision her whole mind left open
  (core/cognition/a_decision_asked_of_her_mind.py), known by its kind and the situation it was asked in. The web is
  searched for the situation, and her own model reads what was found against the choices themselves, answering with
  one of them and those it holds do not do it, and why. What it read is kept under the decision's identity.

Neither decides. What she is told is evidence: in a decision, the faculty "what she was told" is one voice among her
faculties, worth what its views have come to on that kind of decision, and it never rules a choice out. Her whole mind
weighs it with the rest and chooses, and what the world shows her outweighs it.
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

from pydantic import BaseModel, Field

logger = logging.getLogger("Aura.Cognition.AskingHerSources")

__all__ = ["CHECKED", "KEPT", "SOURCES", "THROWN_OUT", "UNCHECKED", "Told", "asked", "consulted", "choice_read", "read_a_choice", "told_about", "wonder",
           "wonder_about_a_choice"]

#: Where what she was told is kept: questions in words with what each source said, and choices with how her model read
#: them.
KEPT = "what-she-was-told"
#: Her sources, cheapest first. Her memories are asked by name, for what she remembers that names it
#: (core/memory/memory_facade.py search_by_entity_mention), and only where a caller asks them.
MEMORY, LIBRARY, MODEL, WEB = "her memories", "her library", "her own model", "the web"
SOURCES = (LIBRARY, MODEL, WEB)
#: Each source's own time, in seconds: her memories and her library answer in well under a second; her model is given a
#: short answer's time on a busy lane; the web, a search's pages in her browser.
WITHIN_S = {MEMORY: 10.0, LIBRARY: 10.0, MODEL: 120.0, WEB: 90.0}
#: Answers of a source kept for a question, and how much of each is read.
OF_EACH, AN_ANSWER = 2, 600


@dataclass(frozen=True)
class Told:
    question: str
    source: str
    where: str
    words: str
    at: float


class _Said(BaseModel):
    answer: str = Field(default="", description="What it is, means or comes to, in a few sentences; empty if unknown.")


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

def told_about(question: str) -> list[Told]:
    """What she was told of ``question`` before: the kept question that is the same one, or, asked in other words, the
    one her encoder holds nearest where it stands out from every other kept question; [] where none is."""
    question = " ".join(str(question or "").split())
    kept = [row for row in _recalled().get("questions") or [] if isinstance(row, dict) and row.get("told")]
    if not question or not kept:
        return []
    same = [row for row in kept if row.get("question") == question]
    row = same[-1] if same else _nearest_by_meaning(question, kept)
    return [Told(**told) for told in (row or {}).get("told") or [] if isinstance(told, dict) and told.get("words")]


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
    said, for one sentence. What it says is held against each source by an inference model
    (core/epistemics/what_her_record_refutes.py reading_of): a source that contradicts it throws it out; one that entails
    it checks it; else it stays unchecked, something she thinks may be so and has not checked. Never the deciding word:
    (what it said, which of the three), ("", THROWN_OUT) where it said nothing or was thrown out.

    Bryan, 1 December 2026: her model is "a last resort and consultant whose answer can get thrown out if legit sources
    disagree with it", asked "smaller, more manageable, more targeted ... objective contextual questions"."""
    from core.epistemics.what_her_record_refutes import reading_of
    from core.rebuilding.her_model import ask_her_model

    sources = [t for t in told if t.source != MODEL and str(t.words).strip()]
    context = "\n".join(f"{t.source} says: {_short(t.words, 300)}" for t in sources)
    prompt = "\n".join(p for p in (knowing.strip(), context, f"Question: {question}") if p)
    said = await ask_her_model(prompt, _OneAnswer, 120)
    answer = " ".join(str(getattr(said, "answer", "") or "").split()) if said is not None else ""
    if not answer:
        return "", THROWN_OUT
    readings = [await asyncio.to_thread(reading_of, t.words, answer) for t in sources]
    if "contradiction" in readings:
        logger.info("her model's answer to %r was thrown out: a source says otherwise", question[:120])
        return "", THROWN_OUT
    return answer, (CHECKED if "entailment" in readings else UNCHECKED)


async def _her_memories(question: str, about: str) -> list[Told]:
    from core.container import ServiceContainer

    facade = ServiceContainer.get("memory_facade", default=None)
    find = getattr(facade, "search_by_entity_mention", None)
    if not callable(find):
        return []
    found = await find(question, limit=OF_EACH)
    return [Told(question, MEMORY, "what she remembers", _short(str(one.get("content") or "")), time.time())
            for one in found or () if isinstance(one, dict) and str(one.get("content") or "").strip()]


async def _her_model(question: str, about: str) -> list[Told]:
    from core.rebuilding.her_model import ask_her_model

    said = await ask_her_model(f"{about}\n\n{question}" if about else question, _Said, 400)
    words = getattr(said, "answer", "") if said is not None else ""
    return [Told(question, MODEL, "asked", _short(words), time.time())] if str(words).strip() else []


async def _the_web(question: str, about: str) -> list[Told]:
    from core.search.engines_in_her_browser import search_in_her_browser

    found = await search_in_her_browser([question], at_most=OF_EACH, principal="research_pipeline")
    return [Told(question, WEB, f"{_short(title, 90)} <{url}>", _short(around), time.time())
            for url, title, around in (found.get(question) or [])[:OF_EACH] if str(around).strip()]


#: Each source by name, where something stands in for it (a test, or another way of reaching it).
_ASKS: dict[str, Callable[[str, str], Awaitable[list[Told]]]] = {}


def _ask_of(source: str) -> Callable[[str, str], Awaitable[list[Told]]]:
    return _ASKS.get(source) or {MEMORY: _her_memories, LIBRARY: _her_library, MODEL: _her_model, WEB: _the_web}[source]


async def _from(sources: Sequence[str], question: str, about: str) -> list[Told]:
    told: list[Told] = []
    for source in sources:
        try:
            told += await asyncio.wait_for(_ask_of(source)(question, about), timeout=WITHIN_S.get(source, 60.0))
        except TimeoutError:
            logger.info("%s did not answer %r in %.0f s", source, question[:120], WITHIN_S.get(source, 60.0))
        # not a failure: a source that cannot be asked now is one source fewer for this question.
        except (OSError, RuntimeError, ValueError, TypeError, ImportError, AttributeError) as why:
            logger.info("%s could not be asked %r: %s", source, question[:120], str(why)[:160])
    return told


async def asked(question: str, *, about: str = "", sources: Sequence[str] = SOURCES, again: bool = False) -> list[Told]:
    """What her sources say of ``question``: what she was told before, where she was, unless ``again``; otherwise each
    source in turn, cheapest first, each within its own time. ``about`` is what she is doing, given to her model with
    the question. Nothing that does not answer in its time holds anything up."""
    question = " ".join(str(question or "").split())
    if not question:
        return []
    before = [] if again else await asyncio.to_thread(told_about, question)
    if before:
        return before
    told = await _from(sources, question, about)

    def keep(record: dict[str, Any]) -> dict[str, Any]:
        questions = [row for row in record.get("questions") or [] if row.get("question") != question]
        record["questions"] = [*questions, {"question": question, "told": [asdict(t) for t in told]}]
        return record

    _kept(keep)
    logger.info("asked %r: %s", question[:160], ", ".join(t.source for t in told) or "nothing came back")
    _publish("asked", {"question": question, "told": [{"source": t.source, "where": t.where, "words": t.words}
                                                      for t in told]})
    return told


# ── a choice she could not make ─────────────────────────────────────────────────────────────────────────────────────

def _identity(asked: Any) -> str:
    """A decision's identity: its kind and the situation it was asked in, as the seam keys it."""
    where = asked.key or json.dumps(dict(asked.situation or {}), sort_keys=True, default=str)
    return f"{asked.kind}|{where}"


def choice_read(asked: Any) -> dict[str, Any] | None:
    """How her model read this decision's choices from what was found, where it has: {"choices", "does",
    "does_not", "because", "found", "at"}; None where it has not."""
    read = (_recalled().get("choices") or {}).get(_identity(asked))
    return dict(read) if isinstance(read, Mapping) else None


def _a_reading_of(choices: Sequence[str]) -> type[BaseModel]:
    """What her model is asked to give: one of the choices as written, or none; those it holds do not do it; and why.
    Its answer is held to the choices by the form it fills in, not read for their words."""
    from typing import Literal

    from pydantic import create_model

    one = Literal[tuple(choices) + ("",)]  # type: ignore[valid-type]
    return create_model(
        "AReadingOfTheChoices",
        does=(one, Field(default="", description="The choice that does what is to be decided, or empty if none does.")),
        does_not=(list[one], Field(default_factory=list, description="Choices that do not do it.")),
        because=(str, Field(default="", description="Why, in a sentence or two, from what was found.")),
    )


async def read_a_choice(asked: Any) -> dict[str, Any] | None:
    """The web searched for the situation, and her model asked to read the choices against what was found and what it
    knows; what it read kept under the decision's identity. None where her model gave no reading."""
    from core.rebuilding.her_model import ask_her_model

    choices = [str(o) for o in asked.options]
    if not choices:
        return None
    situation = "; ".join(f"{k}: {v}" for k, v in sorted(dict(asked.situation or {}).items()) if str(v).strip())
    looked_for = " ".join(str(v) for _k, v in sorted(dict(asked.situation or {}).items()) if str(v).strip())
    found = await _from((WEB,), looked_for, situation) if looked_for else []
    shown = "\n".join(f"- {t.where}: {t.words}" for t in found) or "- nothing was found"
    try:
        read = await asyncio.wait_for(ask_her_model(
            f"Where: {situation}\nWhat is to be decided: {asked.kind}\nThe choices: {json.dumps(choices)}\n"
            f"What was found about it:\n{shown}", _a_reading_of(choices), 400), timeout=WITHIN_S[MODEL])
    except TimeoutError:
        logger.info("her model did not read %s in %.0f s", asked.kind, WITHIN_S[MODEL])
        return None
    if read is None:
        return None
    reading = {"choices": choices, "does": str(getattr(read, "does", "") or ""),
               "does_not": [str(o) for o in getattr(read, "does_not", []) or [] if o],
               "because": _short(str(getattr(read, "because", "") or "")),
               "found": [asdict(t) for t in found], "at": time.time()}
    identity = _identity(asked)

    def keep(record: dict[str, Any]) -> dict[str, Any]:
        choices_so_far = dict(record.get("choices") or {})
        choices_so_far.pop(identity, None)
        choices_so_far[identity] = reading
        record["choices"] = choices_so_far
        return record

    _kept(keep)
    logger.info("her model read %s (%s): %s does it%s", asked.kind, identity.split("|", 1)[-1][:80],
                reading["does"] or "none", f"; {reading['because']}" if reading["because"] else "")
    _publish("read a choice", {"kind": asked.kind, "identity": identity,
                               **{k: reading[k] for k in ("does", "does_not", "because")}})
    return reading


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
    if not question or told_about(question):
        return False
    return _set_going(f"question|{question}", lambda: asked(question, about=about, sources=sources), question)


def wonder_about_a_choice(asked: Any) -> bool:
    """A decision her whole mind left open, set going to be read while she goes on; whether it was. Not where her
    model has read these choices in this situation already."""
    read = choice_read(asked)
    if read is not None and set(read.get("choices") or []) >= {str(o) for o in asked.options}:
        return False
    return _set_going(_identity(asked), lambda: read_a_choice(asked), f"{asked.kind} ({_identity(asked)})")


def _publish(what: str, payload: dict[str, Any]) -> None:
    from core.cognition.a_decision_asked_of_her_mind import _publish as into_the_stream

    into_the_stream("her_sources", {"schema": "aura.what_she_was_told.v1", "what": what, **payload}, what)


# ── what she was told, as one faculty of her whole mind ─────────────────────────────────────────────────────────────

def _register() -> None:
    from core.cognition.a_decision_asked_of_her_mind import HER_MODEL, Answer, answers

    @answers("what she was told", kinds=None, rests_on=(HER_MODEL,))
    def what_she_was_told(asked: Any) -> Answer | None:
        """How her model read these choices from what was found: for the one it held does it, and against those it held
        do not. It is her model's judgement, so it is heard and scored, and decides nothing."""
        read = choice_read(asked)
        if read is None:
            return None
        here = {str(o) for o in asked.options}
        favours = {o: -1.0 for o in read.get("does_not") or [] if o in here}
        if read.get("does") in here:
            favours[read["does"]] = 1.0
        if not favours:
            return None
        return Answer("what she was told", favours, because=f"her model read it: {read.get('because') or 'no reason'}")


_register()
