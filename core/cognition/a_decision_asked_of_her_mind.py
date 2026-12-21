"""A decision asked of her whole mind: each faculty that can speak to it answers, and what each has been worth on
decisions of that kind decides how much it counts.

Her faculties met in one place, the global workspace, and only one way: a decision made in a task was offered there,
and the faculties that heard it noted that she was attending to something. Nothing went back to the decision. Bryan,
29 November 2026: "This is all one mind and can talk to and work together"; "Everything is at her disposal".

A decision is asked here as what it is: its kind, its options, and what makes two situations the same one. Every
faculty registered for the kind answers at once, each within its own bound, with what it favours or holds against
each option and anything it rules out. What one faculty rules out is out however much the others want it
(core/interiority/arbitration.py's first rule). A faculty whose answer costs much is asked only where the others leave
the decision open. The question and what was heard go into the workspace, the stream the rest of her mind reads.

Her model decides none of it. Bryan, 30 November 2026: "it shouldn't be the authority or deciding factor. As a
consultant, yes. But the entire purpose is for the model to be used as a semantic and vocal organ. Not as the mind."
What rests on its judgement is heard, put in the stream, and scored by what comes of the decision. What the decision
comes to is what it would be without any of that (``Answer.decides``): it chooses nothing, rules nothing out, and
breaks no tie. That also applies when a faculty labels its model output
as a reading of language.

The rest is summed, and what is summed is evidence:

- Each view counts by how much better than chance its faculty has been on this kind of decision (``counts_for``): the
  log of the odds that it is right, which is the best any weighing of faculties that err apart can do. Each is taken to
  be no worse than chance until it is shown to be better. Chance is one in as many options as there are where one of
  them is right, and one in two where any number may be.
- Faculties that rest on the same thing say one thing between them (``rests_on``). What her model planned, what it read
  in a page for her and what it says when asked are one model's view. Together they count as much as the most borne
  out of them, for the mean of what they say.
- What a faculty that rests on her model has been worth is of the model that said it. A different model starts from
  none of it.

These were measured on made-up decisions on 29 November 2026, learning only from what came of what was chosen, over the
last 200 of 600, 200 times each. Summed by the share of each faculty's views borne out, as they had been, where one
right 85% of the time stood beside three copies of one right 60% of the time, the right one of two was chosen 60% of
the time, as it is by a majority. The good one alone chose it 85% of the time, and so does this. Of ten, with one right
70% of the time beside three copies of one right 35% of the time, 35% became 70%. Where one right 90% of the time stood
beside two right 60% of the time that err apart, 79% became 90%. In none of the seven worlds tried was it more than one
in a hundred behind whichever was better of the best alone and a majority.

Where any number of options can be right, over the last 200 of 400 in sixteen worlds, 60 times each, it was never worse
than the sum had been, and as much as 13 in a hundred better. It can still be well behind the best alone: with one
option in five right, of four, 55% against 69%. Only what was chosen is ever tried, and what is learned from that cannot
always tell which faculty is the best.

What came of the decision is told back (``came_of_it``). That keeps what each option came to in each situation, which
is her memory of her own decisions and one of the faculties here, and it scores every faculty that gave a view.

Nothing here knows a kind of decision. A kind, its options and its situations are the asker's.
"""
from __future__ import annotations

import asyncio
import inspect
import logging
import math
import uuid
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field, replace
from functools import lru_cache
from numbers import Real
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import numpy as np

from core.runtime.evidence_ancestry import MODEL_ROOT, UNKNOWN_ROOT, observe_evidence
from core.runtime.lockdep import checked_lock

if TYPE_CHECKING:
    from core.cognition.asking_her_sources import SourceRead

logger = logging.getLogger("Aura.Cognition.ADecisionAsked")

__all__ = ["Answer", "Asked", "DecisionAdjudication", "HER_MODEL", "Heard", "WHAT_CAME_OF_IT", "answers", "ask_her_mind", "came_of_it", "counts_for",
           "declare_whole_mind_faculty", "faculties_for", "what_each_came_to", "worth_of"]

#: What more than one faculty rests on: her language model, and what came of what she chose before.
HER_MODEL = MODEL_ROOT
WHAT_CAME_OF_IT = "what came of what she chose"

#: Where what she has learned of her decisions is kept: per kind, each faculty's views and how many the outcome bore
#: out, and each situation's options with how many times each came out well of how many it was tried.
KEPT = "decisions-asked-of-her-mind"
#: The standing in the workspace of a question asked of her mind: that of a decision made in a task, which is what
#: it becomes (core/skills/screen_pursuit.py, _publish_decision).
IN_THE_STREAM = 0.9
#: The longest a faculty is waited on, as a share of what the asker gives the whole decision.
_ONE_FACULTY_S = 1.0


@dataclass(frozen=True)
class Asked:
    """A decision as it is put: its kind, the options, and what makes two situations of it the same one.

    ``one_right`` declares that the offered options contain exactly one correct answer.
    ``given_up_after`` is a retry limit on options with failures and no success in this situation.
    Exhausting that limit makes an option ineligible to retry, without proving anything about the alternatives.
    """

    kind: str
    options: tuple[str, ...]
    key: str = ""
    situation: Mapping[str, Any] = field(default_factory=dict)
    one_right: bool = False
    given_up_after: int = 0
    within_s: float = 5.0
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    #: Collect independent context in the background if the decision remains open.
    asks_her_sources: bool = True
    #: A caller-supplied question explicitly suitable to send to an external search source.
    public_context_question: str = ""
    #: A caller-supplied question for the local sources about the uncertainty behind this choice.
    local_context_question: str = ""
    #: Read receipts restored by the runtime for this decision's exact context.
    source_reads: tuple[SourceRead, ...] = field(default=(), repr=False, compare=False)
    #: Whether the question and what was heard go into the workspace: not where the asker puts the decision there
    #: itself, as a task does each act it takes, so the stream does not carry one decision three times.
    in_the_stream: bool = True
    #: Historical counts read by the arbiter for this exact decision snapshot.
    prior_outcomes: Mapping[str, tuple[int, int]] = field(default_factory=dict, repr=False, compare=False)
    #: What each option came to in the other situations of this kind, each counted by how nearly its key means this one.
    outcomes_nearby: Mapping[str, tuple[float, float]] = field(default_factory=dict, repr=False, compare=False)
    #: Reuse observed outcomes only for the same situation when selecting an effect target.
    same_situation_only: bool = False


@dataclass(frozen=True)
class Answer:
    """What one faculty says of the options: support in [-1, 1] for those it has a view on, and those it rules out.

    ``rules_out`` is for what is known to be impossible or is not allowed. Nothing another faculty says brings back what
    is ruled out, so what is only expected is never put there, however sure: that is support below nothing, which is
    weighed. Each place that rules something out is named, with why it is known, in
    tests/test_what_is_only_expected_rules_nothing_out.py.
    """

    faculty: str
    favours: Mapping[str, float] = field(default_factory=dict)
    rules_out: frozenset[str] = frozenset()
    because: str = ""
    #: What its view rests on that another's may rest on too, as it was registered; none where that is its own.
    rests_on: frozenset[str] = frozenset()
    #: What its record is kept by: its own name, and where it rests on her model, which model that was.
    record: str = ""
    #: Whether all it says is what the options mean, where they are words, as it was registered.
    reads_words: bool = False

    @property
    def decides(self) -> bool:
        """Whether what it says has a part in what the decision comes to: not where it is her model's judgement."""
        return not self.rests_on.intersection({HER_MODEL, UNKNOWN_ROOT})


@dataclass
class Heard:
    """Everything said of a decision, what it came to, and why."""

    asked: Asked
    answers: list[Answer]
    chosen: str | None
    why: str
    standing: dict[str, float] = field(default_factory=dict)
    retry_exhausted: frozenset[str] = frozenset()


@dataclass(frozen=True)
class DecisionAdjudication:
    """A decision owner's observed answer to this exact closed question."""

    decision_id: str
    correct_option: str
    source: str
    receipt: str


Answerer = Callable[[Asked], "Awaitable[Answer | None] | Answer | None"]
#: Each faculty's answerer for the kinds it answers, by its name and those kinds: one faculty may answer several kinds
#: of decision, each its own way.
_ANSWERERS: dict[tuple[str, frozenset[str] | None], tuple[Answerer, bool, float | None]] = {}
#: What each of those rests on that another may rest on too.
_RESTS_ON: dict[tuple[str, frozenset[str] | None], frozenset[str]] = {}
#: Those that say only what the options mean, where they are words.
_READS_WORDS: set[tuple[str, frozenset[str] | None]] = set()
_LOCK = checked_lock("cognition.a_decision_asked_of_her_mind.answerers")


def answers(faculty: str, *, kinds: tuple[str, ...] | None = None, costly: bool = False,
            within_s: float | None = None, rests_on: tuple[str, ...] = (),
            reads_words: bool = False) -> Callable[[Answerer], Answerer]:
    """Register ``faculty`` as one that answers decisions of ``kinds`` (all, where None). ``within_s`` is how long it
    may take within the caller's overall deadline. ``rests_on`` is what
    its view comes from that another faculty's may come from too, and everything that asks her model says so. What says
    so has no part in what is decided. ``reads_words`` records the purpose of
    a reading in its evidence metadata."""

    def register(answerer: Answerer) -> Answerer:
        this = (faculty, frozenset(kinds) if kinds is not None else None)
        with _LOCK:
            _ANSWERERS[this] = (answerer, costly, within_s)
            _RESTS_ON[this] = frozenset(rests_on)
            (_READS_WORDS.add if reads_words else _READS_WORDS.discard)(this)
        return answerer

    return register


def faculties_for(kind: str) -> list[str]:
    """The faculties that answer decisions of ``kind``."""
    with _LOCK:
        return list(dict.fromkeys(name for (name, kinds) in _ANSWERERS if kinds is None or kind in kinds))


def who_answers() -> dict[str, tuple[frozenset[str] | None, frozenset[str]]]:
    """Every faculty that answers decisions: the kinds it answers, None where all, and what its views rest on."""
    with _LOCK:
        found: dict[str, tuple[frozenset[str] | None, frozenset[str]]] = {}
        for (name, kinds) in _ANSWERERS:
            had, rests = found.get(name, (frozenset(), frozenset()))
            found[name] = (None if kinds is None or had is None else had | kinds, rests | _RESTS_ON.get((name, kinds), frozenset()))
        return found


def how_each_was_borne_out() -> dict[str, dict[str, tuple[int, int]]]:
    """Of each faculty that answers decisions, how many of its views were borne out and of how many, by the kind of
    decision. Of one that rests on her model, those the model she has now gave."""
    kept, found = _kept(), {}
    for name, (_kinds, rests) in who_answers().items():
        of = {str(kind): _borne_out(str(kind), _record_of(name, rests), kept) for kind in kept}
        found[name] = {kind: (right, said) for kind, (right, said) in of.items() if said}
    return found


def _kept() -> dict[str, Any]:
    from core.runtime.what_she_learned import recall

    return dict(recall(KEPT) or {})


def _which_model() -> str:
    """Which model hers is now: the checkpoint it runs, since its name is the same whichever one that is."""
    try:
        from core.brain.llm.model_registry import runtime_model_measurement_key

        return str(runtime_model_measurement_key() or "")
    # not a failure: where it cannot be told which it is, its record is kept as one of a model that is not known.
    except (AttributeError, ImportError, KeyError, OSError, RuntimeError, TypeError, ValueError):
        return ""


def _record_of(faculty: str, rests_on: frozenset[str]) -> str:
    """What a faculty's record is kept by now."""
    if HER_MODEL in rests_on:
        return f"{faculty}, by {_which_model() or 'a model not known'}"
    if UNKNOWN_ROOT in rests_on:
        return f"{faculty}, with unverified ancestry"
    return faculty


def _rests_on(kind: str, faculty: str) -> frozenset[str]:
    with _LOCK:
        return frozenset().union(*(sources for (name, kinds), sources in _RESTS_ON.items()
                                   if name == faculty and (kinds is None or kind in kinds)))


def _borne_out(kind: str, record: str, kept: Mapping[str, Any]) -> tuple[int, int]:
    """How many of the views kept by ``record`` on decisions of ``kind`` were borne out, and of how many."""
    right, said = ((kept.get(kind) or {}).get("faculties") or {}).get(record) or (0, 0)
    return int(right), int(said)


def _kept_by(kind: str, answer: Answer) -> str:
    """What the record of one answer is kept by: where it rests on her model, the one that gave it, whichever is hers by
    now."""
    roots = answer.rests_on | _rests_on(kind, answer.faculty)
    if UNKNOWN_ROOT in roots and HER_MODEL not in roots:
        return _record_of(answer.faculty, roots)
    return answer.record or _record_of(answer.faculty, roots)


def worth_of(kind: str, faculty: str, kept: Mapping[str, Any] | None = None) -> float:
    """How far ``faculty``'s views on decisions of ``kind`` have been borne out: (right + 1) / (said + 2). Of one that
    rests on her model, those the model she has now gave."""
    right, said = _borne_out(kind, _record_of(faculty, _rests_on(kind, faculty)), kept if kept is not None else _kept())
    return (right + 1) / (said + 2)


@lru_cache(maxsize=4096)
def counts_for(right: int, said: int, among: int) -> float:
    """How much a view counts, from a faculty ``right`` times of ``said``, where one option of ``among`` would be right by
    chance: the log of the odds that it is right, over those of chance, as it is expected to be given its record and
    that it is no worse than chance. With no record, that is as much as it could be worth, so it is heard; with one
    that is no better than chance, it comes to nearly nothing. It is never less than nothing, so being wrong often
    never makes what a faculty is against count for an option."""
    chance = 1.0 / max(2, among)
    # Taken by the square root of how often it is wrong, the odds have nowhere to run off to as that nears nothing.
    ends = math.sqrt(1.0 - chance)
    root = (np.arange(_STEPS, dtype=np.float64) + 0.5) * ends / _STEPS
    wrong = root * root
    how_likely = right * np.log1p(-wrong) + (said - right) * np.log(wrong) + np.log(root)
    weights = np.exp(how_likely - how_likely.max())
    odds = np.log1p(-wrong) - np.log(wrong) - math.log(chance / (1.0 - chance))
    return float((weights * odds).sum() / weights.sum())


#: Into how many parts what a faculty could be worth is divided to take the mean of it.
_STEPS = 2000


def _resting_together(heard: list[Answer]) -> list[list[Answer]]:
    """What was heard, with those that rest on the same thing together, whether on the same one or through another that
    rests on both."""
    together: list[tuple[set[str], list[Answer]]] = []
    for answer in heard:
        sources, these = set(answer.rests_on), [answer]
        apart = []
        for others_sources, others in together:
            if sources & others_sources:
                sources |= others_sources
                these = others + these
            else:
                apart.append((others_sources, others))
        together = [*apart, (sources, these)]
    return [these for _sources, these in together]


async def _one(faculty: str, answerer: Answerer, asked: Asked, within_s: float,
               rests_on: frozenset[str] = frozenset(), reads_words: bool = False) -> Answer | None:
    from core.runtime.errors import record_degradation

    try:
        with observe_evidence() as reads:
            async with asyncio.timeout(within_s):
                if inspect.iscoroutinefunction(answerer):
                    said = await answerer(asked)
                else:
                    said = await asyncio.to_thread(answerer, asked)
                    if inspect.isawaitable(said):
                        said = await said
        if (
            not isinstance(said, Answer) or not isinstance(said.favours, Mapping)
            or not isinstance(said.rests_on, (set, frozenset)) or not isinstance(said.rules_out, (set, frozenset))
        ):
            return None
        origins = rests_on | frozenset(said.rests_on) | reads.snapshot()
        removed = frozenset(said.rules_out)
        favours = {}
        for option in asked.options:
            value = said.favours.get(option)
            if isinstance(value, Real) and not isinstance(value, bool) and -math.inf < value < math.inf:
                favours[option] = float(max(-1.0, min(1.0, value)))
        return Answer(faculty=faculty, favours=favours, rules_out=removed.intersection(asked.options),
                      because=said.because, rests_on=origins, record=_record_of(faculty, origins),
                      reads_words=reads_words or said.reads_words)
    except TimeoutError:
        logger.info("%s gave no answer to %r within %.1f s", faculty, asked.kind, within_s)
        return None
    except Exception as exc:  # noqa: BLE001 - one faculty failing does not stop the others answering
        record_degradation("a_decision_asked_of_her_mind", exc, severity="info",
                           action=f"decided {asked.kind!r} without {faculty}")
        return None


def _prior_outcomes(asked: Asked, kept: Mapping[str, Any]) -> Mapping[str, tuple[int, int]]:
    history = ((kept.get(asked.kind) or {}).get("situations") or {}).get(asked.key) if asked.key else None
    counts = {}
    if isinstance(history, Mapping):
        for option in asked.options:
            pair = history.get(option)
            if isinstance(pair, (list, tuple)) and len(pair) == 2:
                successes, attempts = pair
                if type(successes) is int and type(attempts) is int and 0 <= successes <= attempts:
                    counts[option] = (successes, attempts)
    return MappingProxyType(counts)


def what_each_came_to(asked: Asked) -> Mapping[str, tuple[int, int]]:
    """What each option of ``asked`` came to in this very situation before: how often it came good, of how often it was
    tried. One never tried is not in it. Not on the event loop: it reads her record."""
    return _prior_outcomes(asked, _kept())


#: The vectors of the situations' keys read so far: the words of a key do not change, and a kind asked of every act she
#: takes keeps as many situations as are read on each decision.
_KEY_VECTORS: dict[str, np.ndarray] = {}
_KEY_VECTORS_LOCK = checked_lock("cognition.a_decision_asked_of_her_mind.key_vectors")


def _key_vectors(keys: list[str]) -> np.ndarray | None:
    """Each key's vector by meaning, of unit length, from her encoder; None where it gives none."""
    with _KEY_VECTORS_LOCK:
        missing = [key for key in dict.fromkeys(keys) if key not in _KEY_VECTORS]
    if missing:
        from core.language.learned_matcher import embed_sentences

        vectors = embed_sentences(missing)
        if len(vectors) != len(missing):
            return None
        with _KEY_VECTORS_LOCK:
            for key, vector in zip(missing, vectors, strict=True):
                one = np.asarray(vector, dtype=np.float64)
                _KEY_VECTORS[key] = one / (np.linalg.norm(one) + 1e-12)
            for old in list(_KEY_VECTORS)[:max(0, len(_KEY_VECTORS) - 2 * SITUATIONS_KEPT)]:
                del _KEY_VECTORS[old]
    with _KEY_VECTORS_LOCK:
        held = [_KEY_VECTORS.get(key) for key in keys]
    if any(vector is None for vector in held) or len({len(vector) for vector in held}) != 1:
        return None
    return np.vstack(held)


def _outcomes_nearby(asked: Asked, kept: Mapping[str, Any]) -> Mapping[str, tuple[float, float]]:
    """What each option offered came to in the other situations of this kind where it was tried, each situation counted
    by how nearly its key means this one's: a request put in other words is the same request, and what was learned of
    it is not lost for the wording. LIVE 5 December 2026 she had pressed "Play Chess" 27 times for "Play a game against
    the other player" and 26 times it led on; asked "Please start a fresh game of chess in En Croissant against
    Stockfish", worded a little differently from the time before, she had no memory of it and pressed "Puzzles"."""
    if not asked.key or asked.same_situation_only:
        return MappingProxyType({})
    situations = (kept.get(asked.kind) or {}).get("situations") or {}
    offered = set(asked.options)
    others = [(key, history) for key, history in situations.items()
              if key != asked.key and isinstance(history, Mapping) and offered.intersection(history)]
    if not others:
        return MappingProxyType({})
    vectors = _key_vectors([asked.key, *(key for key, _history in others)])
    if vectors is None:
        return MappingProxyType({})
    counts: dict[str, tuple[float, float]] = {}
    for (_key, history), likeness in zip(others, vectors[1:] @ vectors[0], strict=True):
        # A situation unlike this one says nothing of it; one like it says as much as it is like it.
        weight = max(0.0, float(likeness))
        if weight <= 0.0:
            continue
        for option in offered.intersection(history):
            pair = history[option]
            if not (isinstance(pair, (list, tuple)) and len(pair) == 2):
                continue
            successes, attempts = pair
            if type(successes) is not int or type(attempts) is not int or not 0 <= successes <= attempts:
                continue
            good, tried = counts.get(option, (0.0, 0.0))
            counts[option] = (good + weight * successes, tried + weight * attempts)
    return MappingProxyType(counts)


def _exhausted_retries(asked: Asked) -> frozenset[str]:
    if asked.given_up_after <= 0:
        return frozenset()
    return frozenset(
        option for option, (successes, attempts) in asked.prior_outcomes.items()
        if successes == 0 and attempts >= asked.given_up_after
    )


def _weighed(
    asked: Asked, heard: list[Answer], kept: Mapping[str, Any],
    *, retry_exhausted: frozenset[str] = frozenset(),
) -> tuple[str | None, str, dict[str, float]]:
    """What a decision comes to, by what her model's judgement has no part in."""
    heard = [answer for answer in heard if answer.decides]
    out = set().union(*(a.rules_out for a in heard)) if heard else set()
    possible = set(asked.options) - out
    standing = {option: 0.0 for option in asked.options if option in possible and option not in retry_exhausted}
    viewed = {option for answer in heard for option in answer.favours if option in standing}
    among = len(asked.options) if asked.one_right else 2
    for together in _resting_together(heard):
        weights = {id(answer): counts_for(*_borne_out(asked.kind, _kept_by(asked.kind, answer), kept), among) for answer in together}
        for option in standing:
            says = [(weights[id(answer)], answer.favours[option]) for answer in together if option in answer.favours]
            whole = sum(weight for weight, _support in says)
            if whole > 0.0:
                # They count between them as much as the most borne out of them, for the mean of what they say.
                standing[option] += max(weight for weight, _support in says) * sum(w * s for w, s in says) / whole
    if not possible:
        return None, "every option was ruled out", standing
    if not standing:
        return None, "the remaining options exhausted their retry budgets", standing
    if asked.one_right and out and len(possible) == 1:
        # Only exclusions established by current evidence can prove an answer.
        return next(iter(standing)), "", standing
    ranked = sorted(standing.items(), key=lambda kv: -kv[1])
    best, score = ranked[0]
    if best not in viewed or score <= 0.0:
        return None, "no faculty spoke for any option", standing
    if len(ranked) > 1 and ranked[1][1] >= score:
        return None, f"{best!r} and {ranked[1][0]!r} stand level", standing
    return best, "", standing


def _publish(source: str, payload: dict[str, Any], reason: str) -> None:
    """Into the workspace, the stream the rest of her mind reads; nothing where none is running."""
    try:
        from core.consciousness.workspace_candidate import ContentType
        from core.container import ServiceContainer
        from core.runtime.task_ownership import create_owned_asyncio_task

        workspace = ServiceContainer.get("global_workspace", default=None)
        publish = getattr(workspace, "publish", None) if workspace is not None else None
        if publish is None:
            return
        asyncio.get_running_loop()
        task = create_owned_asyncio_task(publish(priority=IN_THE_STREAM, source=source, payload=payload,
                                                 reason=reason[:200], content_type=ContentType.INTENTIONAL),
                                         name=f"workspace.{source}")
        task.add_done_callback(lambda done: done.cancelled() or done.exception())
    # not a failure: outside a running loop, or with no workspace, there is no stream to put it in.
    except (ImportError, AttributeError, RuntimeError, TypeError, ValueError):
        return


def _not_published(_source: str, _payload: dict[str, Any], _reason: str) -> None:
    """Where the asker puts the decision into the workspace itself."""


async def _gather_faculties(registered: list, asked: Asked, *, costly: bool, deadline: float) -> list[Answer]:
    left = deadline - asyncio.get_running_loop().time()
    if left <= 0:
        return []
    return [
        answer for answer in await asyncio.gather(*(
            _one(name, answerer, asked, min(left, own) if own is not None else left, rests_on, reads)
            for name, answerer, is_costly, own, rests_on, reads in registered if is_costly == costly
        )) if answer is not None
    ]


async def ask_her_mind(asked: Asked) -> Heard:
    """``asked`` put to every faculty that answers its kind: the cheap ones at once, the costly only where they leave it
    open; what they said, weighed by what each has been worth on this kind, and the option it comes to."""
    with _LOCK:
        registered = [(name, fn, costly, own, _RESTS_ON.get((name, kinds), frozenset()), (name, kinds) in _READS_WORDS)
                      for (name, kinds), (fn, costly, own) in _ANSWERERS.items() if kinds is None or asked.kind in kinds]
    deadline = asyncio.get_running_loop().time() + max(0.0, asked.within_s) * _ONE_FACULTY_S
    try:
        async with asyncio.timeout_at(deadline):
            kept, source_reads = await asyncio.to_thread(_decision_evidence, asked)
    except TimeoutError:
        kept, source_reads = {}, ()
    try:
        async with asyncio.timeout_at(deadline):
            nearby = await asyncio.to_thread(_outcomes_nearby, asked, kept)
    except TimeoutError:
        nearby = {}
    asked = replace(asked, source_reads=source_reads, prior_outcomes=_prior_outcomes(asked, kept),
                    outcomes_nearby=nearby)
    retry_exhausted = _exhausted_retries(asked)
    publish = _publish if asked.in_the_stream else _not_published
    publish("a_decision_asked", {"schema": "aura.decision_asked.v1", "kind": asked.kind, "id": asked.id,
                                 "options": list(asked.options)[:20], "key": asked.key},
            f"asked: {asked.kind}")
    heard = await _gather_faculties(registered, asked, costly=False, deadline=deadline)
    chosen, why, standing = _weighed(asked, heard, kept, retry_exhausted=retry_exhausted)
    if chosen is None and standing:
        more = await _gather_faculties(registered, asked, costly=True, deadline=deadline)
        if more:
            heard += more
            chosen, why, standing = _weighed(asked, heard, kept, retry_exhausted=retry_exhausted)
    result = Heard(asked=asked, answers=heard, chosen=chosen, why=why, standing=standing,
                   retry_exhausted=retry_exhausted)
    if chosen is None and standing and asked.asks_her_sources:
        # Source receipts enter the workspace separately from the faculties' votes.
        from core.cognition.asking_her_sources import wonder_about_a_choice

        wonder_about_a_choice(asked)
    with _LOCK:
        _PARTICIPATION["asked"] += 1
        _PARTICIPATION["answered"] += len(heard)
        _PARTICIPATION["registered"] += len(registered)
    logger.info("%s: %s (%s)", asked.kind, chosen if chosen is not None else f"undecided, {why}",
                "; ".join(f"{a.faculty}: {', '.join(f'{o} {v:+.2f}' for o, v in a.favours.items()) or 'no view'}"
                          + (f", rules out {sorted(a.rules_out)}" if a.rules_out else "") for a in heard) or "nobody")
    publish("a_decision_heard", {"schema": "aura.decision_heard.v1", "kind": asked.kind, "id": asked.id,
                                 "chosen": chosen, "why": why,
                                 "faculties": [a.faculty for a in heard],
                                 "evidence_roots": [
                                     {"faculty": a.faculty, "roots": sorted(a.rests_on), "decides": a.decides}
                                     for a in heard
                                 ],
                                 "retry_exhausted": sorted(retry_exhausted),
                                 "source_reads": [read.receipt() for read in source_reads]},
            f"{asked.kind}: {chosen}")
    return result


def _decision_evidence(asked: Asked) -> tuple[dict[str, Any], tuple[SourceRead, ...]]:
    from core.cognition.asking_her_sources import decision_source_reads

    return _kept(), decision_source_reads(asked)


#: How many outcomes of each kind of decision are remembered as told, the latest last.
TOLD = 500
#: How many situations of each kind of decision are remembered with what each option came to there, the latest last.
SITUATIONS_KEPT = 2000


def came_of_it(
    heard: Heard, option: str, good: bool, *, adjudication: DecisionAdjudication | None = None,
) -> None:
    """What came of taking ``option`` in ``heard``'s decision: kept for that situation, and each faculty that had a view
    on it scored by whether the outcome bore that view out. The grounding faculty's affordances are told too.

    The retained outcome window counts each decision and option once, including after restart. The same commit
    records the outcome and its learning effects. Other consumers hear about it after that commit."""
    from core.runtime.what_she_learned import change

    asked = heard.asked
    if option not in asked.options:
        raise ValueError("an outcome must name an offered option")
    if type(good) is not bool:
        raise TypeError("an observed outcome must be a boolean")
    if adjudication is not None and (
        not asked.one_right or not good or adjudication.decision_id != asked.id
        or adjudication.correct_option != option or not adjudication.source.strip() or not adjudication.receipt.strip()
    ):
        raise ValueError("an adjudication must establish the correct option of this exact decision")
    this = f"{asked.id}|{option}"

    def counted(kept: dict[str, Any]) -> dict[str, Any] | None:
        kind = dict(kept.get(asked.kind) or {})
        told = list(kind.get("told") or [])
        if this in told:
            logger.info("what came of %r was told already, so it is not counted again", asked.kind)
            return None
        kind["told"] = [*told, this][-TOLD:]
        if adjudication is not None:
            receipts = dict(kind.get("adjudications") or {})
            if asked.id in receipts:
                return None
            receipts[asked.id] = {"option": option, "source": adjudication.source,
                                  "receipt": adjudication.receipt}
            kind["adjudications"] = dict(list(receipts.items())[-TOLD:])
        faculties = dict(kind.get("faculties") or {})
        for answer in heard.answers:
            support = answer.favours.get(option)
            if support:
                bore_out = (support > 0) == good
            elif adjudication is not None and any(
                view > 0.0 for other, view in answer.favours.items() if other != option
            ):
                bore_out = False
            else:
                continue
            record = _kept_by(asked.kind, answer)
            right, said = (faculties.get(record) or [0, 0])
            faculties[record] = [int(right) + int(bore_out), int(said) + 1]
        kind["faculties"] = faculties
        if asked.key:
            situations = dict(kind.get("situations") or {})
            here = dict(situations.pop(asked.key, None) or {})
            came_good, tried = here.get(option) or [0, 0]
            here[option] = [int(came_good) + int(good), int(tried) + 1]
            # The latest last, and only so many: a kind asked of every act she takes meets more situations than any
            # record read on every decision can hold, and the one met longest ago is the least likely to come again.
            situations[asked.key] = here
            kind["situations"] = dict(list(situations.items())[-SITUATIONS_KEPT:])
        kept[asked.kind] = kind
        return kept

    try:
        owner_loop = asyncio.get_running_loop()
    except RuntimeError:
        owner_loop = None

    def committed() -> None:
        if asked.in_the_stream:
            payload = {"schema": "aura.decision_came_to.v1", "kind": asked.kind, "id": asked.id,
                       "option": option, "good": good}
            reason = f"{asked.kind}: {option} {'held' if good else 'failed'}"
            if owner_loop is None:
                _publish("a_decision_came_to", payload, reason)
            elif not owner_loop.is_closed():
                owner_loop.call_soon_threadsafe(_publish, "a_decision_came_to", payload, reason)
        _told_to_her_grounding(asked, option, good)

    change(KEPT, counted, then=committed)


def _told_to_her_grounding(asked: Asked, option: str, good: bool) -> None:
    try:
        from core.container import ServiceContainer

        model = ServiceContainer.get("affordance_model", default=None)
        if model is not None and asked.key:
            model.update_affordance(asked.kind, f"{asked.key}|{option}", good, 0.0, 0.0 if good else 1.0)
    # not a failure: a grounding faculty that is not running learns nothing of it.
    except (AttributeError, TypeError, ValueError):
        return


@answers("her memory of her own decisions", rests_on=(WHAT_CAME_OF_IT,))
def _what_came_of_it_before(asked: Asked) -> Answer | None:
    """Previous outcomes provide empirical support for options that were tried."""
    favours = {
        option: 2 * (successes + 1) / (attempts + 2) - 1
        for option, (successes, attempts) in asked.prior_outcomes.items()
    }
    return Answer("her memory of her own decisions", favours,
                  because="what each option came to here before") if favours else None


@answers("her memory of situations like this one", rests_on=(WHAT_CAME_OF_IT,))
def _what_came_of_it_in_situations_like_this(asked: Asked) -> Answer | None:
    """What each option came to in other situations of this kind, as nearly as they mean this one. It rests on what
    came of her choices, as her memory of this very situation does, so where both speak they count between them once."""
    favours = {
        option: 2 * (good + 1) / (tried + 2) - 1
        for option, (good, tried) in asked.outcomes_nearby.items()
    }
    return Answer("her memory of situations like this one", favours,
                  because="what each option came to in situations like this one") if favours else None


@answers("her sense of what can be done", rests_on=(WHAT_CAME_OF_IT,))
def _what_can_be_done(asked: Asked) -> Answer | None:
    """Her grounding faculty's affordances, where it has tried an option in this situation and her memory of her
    decisions has not: each held for or against by how often it worked."""
    from core.container import ServiceContainer

    model = ServiceContainer.get("affordance_model", default=None)
    table = getattr(model, "affordances", None)
    if not isinstance(table, dict) or not asked.key:
        return None
    remembered = asked.prior_outcomes
    favours = {}
    for option in asked.options:
        info = table.get((asked.kind, f"{asked.key}|{option}"))
        if info is not None and option not in remembered and getattr(info, "execution_count", 0):
            favours[option] = 2 * float(info.success_rate) - 1
    return Answer("her sense of what can be done", favours, because="what has worked here") if favours else None


#: Since she woke: decisions asked, and across them how many of the faculties registered for each kind answered.
_PARTICIPATION = {"asked": 0, "answered": 0, "registered": 0}


def _participation() -> float | None:
    """The share of the faculties registered for a decision's kind that answered it, over every decision since she
    woke; None before any was asked."""
    held = dict(_PARTICIPATION)
    return held["answered"] / held["registered"] if held["registered"] else None


def _views_borne_out() -> float | None:
    """The share of all her faculties' views on decisions, of every kind, that the outcome bore out; None before any
    was scored."""
    right = said = 0
    for kind in _kept().values():
        for counts in ((kind or {}).get("faculties") or {}).values():
            right, said = right + int(counts[0]), said + int(counts[1])
    return right / said if said else None


def declare_whole_mind_faculty(registry: Any = None) -> Any:
    """Declare deciding with her whole mind, so her model of her own faculties can see and score it."""
    from core.metacognition.faculty_model import Faculty, ImprovementMetric, get_faculty_registry

    target = registry if registry is not None else get_faculty_registry()
    return target.declare(Faculty(
        faculty_id="deciding_with_her_whole_mind",
        description="A decision put to every faculty that can speak to it, each weighed by what it has been worth.",
        owner="core.cognition.a_decision_asked_of_her_mind",
        gates=("memory", "attention_allocation"),
        metrics=(
            ImprovementMetric(metric_id="views_borne_out", unit="", direction="higher_is_better",
                              probe=_views_borne_out, floor=0.0, target=1.0, ceiling=1.0, weight=2.0,
                              description="Share of her faculties' views on decisions that the outcome bore out."),
            ImprovementMetric(metric_id="faculties_taking_part", unit="", direction="higher_is_better",
                              probe=_participation, floor=0.0, target=1.0, ceiling=1.0, weight=1.0,
                              description="Share of the faculties registered for a decision's kind that answered it."),
        ),
    ))


# The faculty that reads what her sources told her answers every kind of decision; it registers itself as it loads.
from core.cognition import asking_her_sources as _asking_her_sources  # noqa: E402,F401
