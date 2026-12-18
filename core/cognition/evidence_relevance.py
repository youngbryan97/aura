"""Deciding what evidence a turn needs, by meaning rather than by phrasing.

Bryan, live 2026-08-04: "a lot of these requests are tied into specific
phrases and that shouldn't be the case. part of her reasoning has to include
general associations and a general understanding of what is being asked."

He was right, and he had the evidence. "Which file in your repository does
that function live in?" reached her source and was answered correctly.
"What python module is that from" — the same question — did not, because it
missed a regex. A keyword gate that misses does not merely mis-route: it
leaves her blind to something she can actually see, and then the phrasing
IS the behaviour.

So relevance is measured, not matched. Each kind of evidence is described by
a few sentences that say what the KIND OF QUESTION is about, the request is
embedded in the same space (MiniLM, local, already resident), and the
decision is a cosine distance. Paraphrases she has never seen land near the
concept; a question about arithmetic does not.

The anchors are concept descriptions, not triggers — nothing here fires
because a particular word appeared. The distinction that matters for Bryan's
objection: adding a new way to ask "show me your code" requires no change
here, because the sentence does not have to resemble any of these, only to
MEAN something similar.

Lexical patterns remain as a floor, and only as a floor: when the embedding
model is unavailable or has fallen back to hashing — where cosine distance
carries no meaning — a missed gate would put her back to answering from
weights. Degrading to the old behaviour is acceptable; degrading to blindness
is not.
"""
from __future__ import annotations

import hashlib
import logging
import math
import re
import time
from collections import OrderedDict
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any

from core.runtime.lockdep import LockRank, checked_lock
from core.verify.invariants import Violation, invariant

logger = logging.getLogger("Aura.Cognition.EvidenceRelevance")

__all__ = [
    "semantic_routing_ready",
    "warm_semantic_routing",
    "PHYSICAL_PERCEPTION",
    "SCREEN_PERCEPTION",
    "OWN_SOURCE",
    "SOURCE_PROVENANCE",
    "OTHER_SOURCE",
    "EXTERNAL_WORLD",
    "EvidenceAlignment",
    "assess_evidence_alignment",
    "assess_evidence_alignments",
    "assess_evidence_cohort",
    "EVIDENCE_MATCHED_FLOOR",
    "matched_alignment_median",
    "relevance",
    "prewarm_evidence_relevance",
    "wants_evidence",
    "semantic_routing_available",
    "meaning_space_revision",
]

#: Questions whose answer depends on sensing the person's present physical
#: surroundings. This is deliberately separate from screen perception: pixels
#: from a desktop cannot establish who is in the room, what somebody is
#: holding, or what is in front of the camera.
PHYSICAL_PERCEPTION = "physical_perception"

#: Questions about what is on the person's screen, in several unrelated
#: phrasings. These describe the CONCEPT; the match is by meaning.
SCREEN_PERCEPTION = "screen_perception"

#: Questions about Aura's own implementation — her files, her functions,
#: where a piece of her code lives.
OWN_SOURCE = "own_source"

#: Asking where something she ALREADY put on the table came from, or whether
#: it was real. Its subject is the previous turn, not this one, so it rarely
#: repeats any of the words that made the first request — which is exactly
#: why a pattern kept missing it. Live 2026-08-04, "Where did you get that
#: from?" and "Where in the codebase can I find that" both matched nothing,
#: so the citation she had on record was never spoken and the turn was left
#: to the model, which then failed a reliability gate and served nothing.
SOURCE_PROVENANCE = "source_provenance"

#: Somebody ELSE's code. Nothing requests this kind — it exists to be a
#: better match than :data:`OWN_SOURCE` when the question is about a library,
#: so the dominance test drops her source rather than answering "show me the
#: actual code for numpy" by checking numpy against HER tree, correctly
#: finding it absent, and substituting a piece of herself for it.
#:
#: A contrast sentence in the baseline set was the wrong instrument: phrased
#: near "show me code" it suppressed every genuine request too, including
#: "share a snippet of code and let me know where it's from". Whose code it
#: is was never a question of degree — it is a rival reading, and this
#: module already knows how to let one reading beat another.
OTHER_SOURCE = "third_party_source"

#: Facts whose source of truth is outside Aura and the local machine: named
#: organizations and people, current events, releases, prices, schedules, and
#: other claims that memory alone cannot establish.  This is distinct from a
#: timeless explanation *about* an external-world concept.
EXTERNAL_WORLD = "external_world"

_ANCHORS: dict[str, tuple[str, ...]] = {
    PHYSICAL_PERCEPTION: (
        "look at the physical surroundings right now and report what is there",
        "use a present sensor reading to determine whether another person is nearby",
        "tell who or what is currently in the room with the person",
        "inspect what the person is holding or showing in front of the camera",
        "determine from current physical perception what is happening around us",
        "which of your senses can actually establish what is present here now",
        "take a fresh look rather than answer from memory or general knowledge",
    ),
    SCREEN_PERCEPTION: (
        "what is currently displayed on the computer screen",
        "describe the windows and applications that are open right now",
        "what can you see in front of you on the monitor",
        "is a particular thing visible somewhere on the display",
        "what was on the screen a moment ago",
        "what is hidden behind or underneath the front window",
        "what are you looking at at this moment",
    ),
    OWN_SOURCE: (
        "show me a piece of your own program code",
        "which file of your implementation does that function live in",
        "what module or path in your repository contains that code",
        "where in your codebase is that written",
        "let me see the actual source you are built from",
        # Asking what a part of her IS, without ever saying "code". Live
        # 2026-08-04 "what does your memory system actually look like"
        # scored 0.08 here and 0.26 against the screen — "look like" read
        # as a request to LOOK — so a question about her implementation
        # pulled a window listing.
        "what does that part of you look like on the inside",
        "how is your memory system actually implemented",
        "walk me through how you really do that internally",
        # Asking her to OPEN something of hers, rather than to show code.
        # The act is the same; none of the words are.
        "open one of your own files and read me part of it",
        "pull up something you are built out of",
    ),
    OTHER_SOURCE: (
        "show me the source code of the numpy library",
        "how is that implemented inside the pandas package",
        "what does the standard library do in that function",
        "show me how that open source project wrote it",
    ),
    SOURCE_PROVENANCE: (
        "where did you get that from",
        "which file did that come out of",
        "where can I find that in the repository",
        "is that real code or did you make it up",
        "can I look that up on github myself",
        "what is the path to the thing you just showed me",
        "did you read that somewhere or write it just now",
    ),
    EXTERNAL_WORLD: (
        "find current facts about a specifically named company and cite reliable sources",
        "who founded this named organization and when did it happen",
        "what did this company announce or release recently",
        "check the present price schedule weather score or office holder",
        "look up a named person product institution or event outside this machine",
        "verify a factual claim about a specific external entity against public evidence",
    ),
}

#: Sentences that are emphatically NOT about the above, used as a contrast
#: set. A question is routed to evidence only when it is closer to the
#: concept than to ordinary conversation — an absolute threshold alone drifts
#: with how verbose the person happens to be.
_BASELINE_ANCHORS: tuple[str, ...] = (
    "what is seventeen multiplied by four",
    "how are you feeling today",
    "tell me a joke about penguins",
    "write a python function that sorts a list",
    "what did we decide about the schedule",
    "explain how photosynthesis works",
    # Asking her to WRITE ABOUT a subject is a different act from asking her
    # to LOOK at something or to open a file. Without this contrast, "give me
    # two concise sentences about reliable desktop tool use" scored as a
    # question about the desktop and pulled a screen reading into a request
    # for prose.
    "write a couple of concise sentences about a general principle",
    "summarise a topic briefly in your own words",
    # Asking what she CAN DO is not asking to see what she is made of.
    # Live: "what external tools could you use from the live desktop
    # path" scored as a question about her source and had a capability
    # answer replaced with a file excerpt.
    "what tools and capabilities do you have available to use",
    "describe what you are able to do for me",
)

# Near-neighbour contrasts belong to one concept, not the global baseline. A
# physical-perception contrast such as "how cameras work" must not make a
# source-code paraphrase harder to route. Conversely, generic visual language
# must not activate a present sensor merely because it is close to "look".
_CONTRAST_ANCHORS: dict[str, tuple[str, ...]] = {
    PHYSICAL_PERCEPTION: (
        "answer a general question about the visible world from knowledge",
        "discuss camera or microphone hardware without using it now",
        "describe what kinds of sensors a robot could use in general",
        "explain a visual metaphor rather than inspect the surroundings",
    ),
    EXTERNAL_WORLD: (
        "explain a timeless engineering concept from established knowledge",
        "describe a general tradeoff in an AI system architecture",
        "reason about a hypothetical design without looking up current facts",
        "answer a mathematics logic or programming question",
        "discuss a broad scientific idea rather than a named current entity",
        "explain how a CPU architecture works in general",
    ),
}

#: How much closer to the concept than to ordinary talk a request must be.
#: Calibrated against the live 2026-08-04 transcript: every phrasing Bryan
#: actually used, plus the unrelated turns from the same conversation that
#: must NOT pull evidence in.
_MARGIN = 0.12

# Calibrated per evidence family. Short source/provenance follow-ups naturally
# contain little semantic material ("where can it be found?") and need a lower
# absolute margin than a privacy-sensitive decision to activate a camera.
_KIND_MARGINS: dict[str, float] = {
    # Leave-one-out centroid calibration on the current local encoder puts the
    # balanced physical-perception boundary at 0.0368 (balanced accuracy
    # 0.929).  The former 0.12 belonged to the retired embedding geometry and
    # rejected ordinary requests for a current reading.
    PHYSICAL_PERCEPTION: 0.0368,
    # The weakest retained multi-intent screen reading is +0.0398 after the
    # embedding batch-invariance repair; the strongest unrelated prose case
    # is -0.053.  Keep a measured gap on both sides instead of rounding the
    # positive case out of its own class.
    SCREEN_PERCEPTION: 0.035,
    OWN_SOURCE: 0.02,
    SOURCE_PROVENANCE: 0.04,
    OTHER_SOURCE: 0.04,
    # Re-measured after MPS batch invariance was restored. Entity/current-fact
    # positives are +0.0416..+0.0882; the architecture contrasts are
    # -0.2073..-0.2521. Explicit current/search language remains an independent
    # structural floor for short local-event questions below this semantic
    # boundary.
    EXTERNAL_WORLD: 0.04,
}

#: How far behind the best-matching concept a kind may fall and still be
#: considered part of what was asked.
_DOMINANCE = 0.20

_LOCK = checked_lock("evidence_relevance.cache")
_ANCHOR_CACHE: dict[str, Any] = {}
_REQUEST_CACHE: dict[str, Any] = {}
_ALIGNMENT_QUERY_CACHE: dict[str, Any] = {}
_DOCUMENT_CACHE: OrderedDict[str, Any] = OrderedDict()
_SHARED_ENGINE_LEASE: Any | None = None
_CACHE_ENGINE_TOKEN: tuple[str, str, int, int] | None = None
_CACHE_ENGINE_EPOCH = 0
#: Bounded: this is a per-turn lookup, not a store.
_REQUEST_CACHE_MAX = 256
#: Texts read by meaning already, by their digest: a turn asks again about the memories and the earlier requests the turn
#: before it asked about. LIVE 25 November 2026 a recall read 51 texts, 40 of them the same as the last one's, in 1.6 s.
_MEANT: OrderedDict[str, Any] = OrderedDict()
#: How many are kept: six megabytes of them.
_MEANT_MAX = 2048

_ALIGNMENT_POSITIVES: tuple[tuple[str, str], ...] = (
    (
        "Who founded Hugging Face?",
        "Hugging Face was founded by Clement Delangue, Julien Chaumond, and Thomas Wolf.",
    ),
    (
        "What is the latest Mistral model release?",
        "Mistral announced a new model release this week.",
    ),
    (
        "What events are happening in San Jose this weekend?",
        "San Jose hosts a downtown arts festival this Saturday.",
    ),
    (
        "What is one tradeoff in hybrid recurrent transformer architectures?",
        "Hybrid recurrent designs reduce growing KV-cache memory but make state recovery harder.",
    ),
)
_ALIGNMENT_NEGATIVES: tuple[tuple[str, str], ...] = (
    (
        "Who founded Hugging Face?",
        "A tomato sauce improves when onions are browned before the liquid is added.",
    ),
    (
        "What is the latest Mistral model release?",
        "Ocean Network Express provides international container shipping services.",
    ),
    (
        "What events are happening in San Jose this weekend?",
        "The Antarctic ice sheet contains most of Earth's fresh water.",
    ),
    (
        "What is one tradeoff in hybrid recurrent transformer architectures?",
        "Ocean Network Express provides cargo tracking and shipping schedules.",
    ),
)

# Measured on the local evidence encoder shipped with Aura, 2026-08-24:
# matched query-document pairs scored 0.6892..0.8783 and mismatched pairs
# 0.1291..0.3173.  The midpoint leaves at least 0.18 cosine margin on either
# side.  The calibration cohort stays beside the value so a model migration
# can remeasure it rather than inheriting it silently.
_EVIDENCE_ALIGNMENT_BOUNDARY = 0.50

#: The lowest score a matched pair reached in that calibration. Evidence that
#: nobody asked for has to clear it: a passage only as close as the boundary
#: is as near to a mismatched pair as to a matched one, and unrequested text
#: competes with everything else she is reading.
EVIDENCE_MATCHED_FLOOR = 0.6892


@dataclass(frozen=True, slots=True)
class EvidenceAlignment:
    """Whether retrieved material addresses the request that authorized it."""

    relevant: bool
    measured: bool
    score: float | None
    boundary: float | None
    lexical_overlap: tuple[str, ...]
    reason: str


def _engine_token(engine: Any) -> tuple[str, str, int, int]:
    """Identity of one vector space and the object currently producing it."""

    kind = f"{type(engine).__module__}.{type(engine).__qualname__}"
    model = str(
        getattr(engine, "PREFERRED_MODEL", "")
        or getattr(engine, "model_name", "")
        or getattr(engine, "identity", "")
    )
    try:
        width = int(getattr(engine, "VECTOR_DIM", 0) or 0)
    except (TypeError, ValueError):
        # not a failure: an engine that does not declare a width is
        # identified by the rest of the tuple.
        width = 0
    return kind, model, width, id(engine)


def _bind_cache_to_engine(engine: Any) -> None:
    """Prevent cosines between vectors produced by different engines.

    The container may install or remove its vector-memory engine after this
    module has warmed.  Anchor and request caches are process globals, so an
    engine switch previously left old anchors beside new request vectors.
    Their widths still matched and the resulting cosine looked valid.  Bind
    both caches to the producing object and invalidate them as one operation.
    """

    global _CACHE_ENGINE_TOKEN, _CACHE_ENGINE_EPOCH
    token = _engine_token(engine)
    with _LOCK:
        if _CACHE_ENGINE_TOKEN == token:
            return
        _ANCHOR_CACHE.clear()
        _REQUEST_CACHE.clear()
        _ALIGNMENT_QUERY_CACHE.clear()
        _DOCUMENT_CACHE.clear()
        _MEANT.clear()
        _CACHE_ENGINE_TOKEN = token
        _CACHE_ENGINE_EPOCH += 1
    # The anchors are cold again, so the next turn may ask for a warm again.
    _WARMING["asked"] = False


def _embedder(*, initialize: bool = True) -> Any | None:
    """The live embedding engine, or None when there is not one.

    ``initialize=False`` only looks: no service is built and no lease taken. A readiness question asks that way; LIVE
    17 November 2026 the desktop router asked whether her encoder was up, and asking built the vector memory engine
    from inside a routing check.
    """

    global _SHARED_ENGINE_LEASE
    engine: Any | None = None
    try:
        from core.container import get_container

        container = get_container()
        memory = (container.get("vector_memory_engine", default=None) if initialize
                  else container.peek("vector_memory_engine", default=None))
        engine = getattr(memory, "embedder", None)
    except (ImportError, AttributeError, RuntimeError, LookupError):
        # not a failure: no memory engine to borrow one from, so the shared
        # lease below is tried instead.
        pass
    if engine is None:
        with _LOCK:
            engine = _SHARED_ENGINE_LEASE
        if engine is None and not initialize:
            return None
        if engine is None:
            try:
                from core.memory.embedding_runtime import acquire_shared_embedding_engine

                candidate = acquire_shared_embedding_engine("evidence-relevance")
            except (ImportError, AttributeError, RuntimeError):
                # not a failure: no shared engine to lease, and the caller
                # falls back to lexical relevance.
                return None
            with _LOCK:
                if _SHARED_ENGINE_LEASE is None:
                    _SHARED_ENGINE_LEASE = candidate
                else:
                    candidate.close()
                engine = _SHARED_ENGINE_LEASE
    if engine is None:
        return None
    _bind_cache_to_engine(engine)
    return engine


#: Set once a warm has been asked for, so a turn asks at most once.
_WARMING = {"asked": False}


def semantic_routing_ready() -> bool:
    """Whether the embedding model is loaded ALREADY, loading nothing.

    The routing question at the end of `sight_intent.classify` runs on every
    turn the cheap lexical rules do not settle, and answering it called
    `semantic_routing_available`, which checks the model out — that is, loads
    it. The first turn after a restart paid for that load in the foreground,
    before anything had been said back.

    A readiness question must not do the thing it is asking about.

    The anchors count as part of the model. LIVE 2026-09-16: the boot
    warmup was skipped on a loaded host, the model was resident, and the
    first turn encoded every anchor sentence of every evidence kind through
    the resident model, synchronously, on the API server's event loop. The
    server answered nothing for fifty minutes, health probes included.
    """
    embedder = _embedder(initialize=False)
    if embedder is None:
        return False
    if getattr(embedder, "_model", None) is None:
        return False
    return anchors_warm()


def meaning_space_revision() -> int | None:
    """Identify the current resident vector space across independent reads without loading it."""
    engine = _embedder(initialize=False)
    if engine is None:
        return None
    with _LOCK:
        return _CACHE_ENGINE_EPOCH if _engine_token(engine) == _CACHE_ENGINE_TOKEN else None


def vectors_if_ready(texts: Sequence[str]) -> list[Any]:
    """Vectors for ``texts`` from the encoder this judge uses, only when it is loaded already; [] otherwise.

    Loads nothing, as ``semantic_routing_ready`` does not. The shared embedding runtime is a different handle, and in
    her app it held no model while this one did: a judge that asked it fell back to words on every live turn
    (13 November 2026). Never hashed words in the model's place, which the engine gives while its lane is being
    yielded or a refused load is asked for again.
    """
    if not semantic_routing_ready():
        return []
    wanted = [str(text or "") for text in texts]
    embedder = _embedder(initialize=False)
    by_meaning = getattr(embedder, "embed_batch_by_meaning", None)
    if callable(by_meaning):
        return _read_by_meaning(wanted, embedder, by_meaning)
    vectors = _encode_documents(wanted, embedder)
    return [] if any(vector is None for vector in vectors) else [[float(x) for x in vector] for vector in vectors]


def _read_by_meaning(
    wanted: list[str], engine: Any, by_meaning: Callable[[list[str]], Any],
) -> list[list[float]]:
    """The vectors of ``wanted``, reading only the texts not read already by the engine that is loaded."""
    keys = [hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest() for text in wanted]
    token = _engine_token(engine)
    with _LOCK:
        if token != _CACHE_ENGINE_TOKEN:
            return []
        epoch = _CACHE_ENGINE_EPOCH
        found = {key: _MEANT[key] for key in keys if key in _MEANT}
        for key in found:
            _MEANT.move_to_end(key)
    missing = {key: text for key, text in zip(keys, wanted, strict=True) if key not in found}
    if missing:
        from core.memory.vector_memory_engine import encoding_is_in_the_background

        # Work nobody waits for reads a text at a time and keeps each, so when it yields the encoder to somebody
        # waiting it loses only the text in hand. Read whole, a surface's examples yielded part-way were all read
        # again the next time.
        parts = [[key] for key in missing] if encoding_is_in_the_background() else [list(missing)]
        for part in parts:
            made = by_meaning([missing[key] for key in part])
            if made is None or len(made) != len(part):
                return []
            found.update(zip(part, made, strict=True))
            with _LOCK:
                if epoch != _CACHE_ENGINE_EPOCH or token != _engine_token(engine):
                    return []
                for key in part:
                    _MEANT[key] = found[key]
                while len(_MEANT) > _MEANT_MAX:
                    _MEANT.popitem(last=False)
    return [[float(x) for x in found[key]] for key in keys]


def anchors_warm() -> bool:
    """Whether every evidence kind's concept and baseline are encoded already."""
    with _LOCK:
        cached = set(_ANCHOR_CACHE)
    for kind in _ANCHORS:
        if kind not in cached or f"__baseline__:{kind}" not in cached:
            return False
    return True


#: One anchor warm at a time. A turn's warm request and the boot warmup ran
#: side by side on 2026-09-16 and encoded every anchor twice; the second
#: caller now waits and finds them warm.
#:
#: It is held across the whole encode, and the encoder takes its own leaf
#: lock inside, so this one coordinates work and is ranked as a lane. Ranked
#: as a leaf, every warm was a rank inversion (live, 2026-09-17).
_WARM_LOCK = checked_lock("evidence_relevance.warm", rank=LockRank.LANE)


def warm_semantic_routing() -> bool:
    """Load the embedding model and its anchors. For a background task or boot, never a turn."""
    try:
        if not semantic_routing_available():
            return False
        _prewarm_anchor_vectors()
        return anchors_warm()
    except (AttributeError, RuntimeError, OSError, ValueError, TypeError) as exc:
        # This runs on a background task, and False is the only signal it
        # gives. A warm that keeps failing looks the same as one nobody
        # asked for.
        logger.debug("Semantic routing did not warm: %s", exc)
        return False


def _ask_for_a_warm() -> None:
    """Get the model and its anchors loaded off the critical path, once."""
    if _WARMING["asked"]:
        return
    _WARMING["asked"] = True
    try:
        import asyncio

        loop = asyncio.get_running_loop()
    except RuntimeError:
        # not a failure: no loop to warm on, and warming is never required.
        return
    loop.run_in_executor(None, warm_semantic_routing)


def semantic_routing_available() -> bool:
    """Whether cosine distance means anything here right now.

    The engine falls back to a character-hash embedding when
    sentence-transformers is missing. Hash vectors are stable and
    meaningless: two paraphrases are as far apart as two unrelated
    sentences. Routing on them would be worse than the lexical floor,
    because it would look like it was working.
    """
    embedder = _embedder()
    if embedder is None:
        return False
    try:
        model = embedder._checkout_model()  # noqa: SLF001 - availability probe
    except (AttributeError, RuntimeError, OSError):
        # not a failure: a model that cannot be checked out is not available,
        # which is what this probe reports.
        return False
    if model is None:
        # Nothing was checked out, so nothing goes back: returning one here
        # took a count from an encode still running elsewhere.
        return False
    try:
        embedder._return_model()  # noqa: SLF001
    except (AttributeError, RuntimeError) as exc:
        # A model checked out and not returned is a lease that leaks.
        logger.warning("Probe did not return the embedding model: %s", exc)
    return True


def _embed(text: str, *, as_query: bool = False, engine: Any | None = None) -> Any | None:
    """Embed one side of an evidence comparison.

    The claim is the QUERY side and carries the "evidence" instruction; the
    candidate evidence is the DOCUMENT side and carries none. That instruction
    matters here more than anywhere else in the tree: the encoder's shipped
    default asks for "passages that answer the query", which quietly demotes
    evidence that CONTRADICTS the claim — the one thing an audit most needs to
    surface. See TASK_INSTRUCTIONS in core/memory/embedding_model.py.
    """
    embedder = _embedder() if engine is None else engine
    if embedder is None:
        return None
    try:
        if as_query:
            measure_query = getattr(embedder, "embed_query_by_meaning", None)
            if callable(measure_query):
                return measure_query(str(text or ""), task="evidence")
            embed_query = getattr(embedder, "embed_query", None)
            if callable(embed_query):
                return embed_query(str(text or ""), task="evidence")
        measure_documents = getattr(embedder, "embed_batch_by_meaning", None)
        if callable(measure_documents):
            measured = measure_documents([str(text or "")])
            return measured[0] if measured is not None and len(measured) == 1 else None
        return embedder.embed(str(text or ""))
    except (RuntimeError, ValueError, TypeError, OSError) as exc:
        logger.debug("Evidence relevance embedding failed: %s", exc)
        return None


def _encode_documents(texts: Sequence[str], embedder: Any) -> list[Any | None]:
    """Encode document-side evidence anchors in one model invocation.

    The routing catalogue is a fixed document cohort. Encoding each sentence
    separately paid the transformer setup cost for every anchor and made chat
    readiness wait tens of seconds. Keep result cardinality stable so callers
    can bind each vector to the exact sentence that produced it.
    """

    wanted = [str(text or "") for text in texts]
    if not wanted:
        return []
    if embedder is not None:
        measure_documents = getattr(embedder, "embed_batch_by_meaning", None)
        if callable(measure_documents):
            try:
                measured = measure_documents(wanted)
            except (AttributeError, RuntimeError, ValueError, TypeError, OSError) as exc:
                logger.debug("Semantic document measurement unavailable: %s", exc)
            else:
                if measured is not None and len(measured) == len(wanted):
                    return list(measured)
            return [None] * len(wanted)
        embed_batch = getattr(embedder, "embed_batch", None)
        if callable(embed_batch):
            try:
                vectors = list(embed_batch(wanted))
            except (RuntimeError, ValueError, TypeError, OSError) as exc:
                logger.debug("Evidence relevance batch embedding failed: %s", exc)
            else:
                if len(vectors) == len(wanted):
                    return vectors
                logger.warning(
                    "Evidence relevance batch cardinality mismatch: wanted=%d got=%d",
                    len(wanted),
                    len(vectors),
                )
    vectors = []
    for text in wanted:
        try:
            vectors.append(embedder.embed(text) if embedder is not None else None)
        except (RuntimeError, ValueError, TypeError, OSError) as exc:
            logger.debug("Evidence relevance embedding failed: %s", exc)
            vectors.append(None)
    return vectors


def _embed_documents(texts: Sequence[str], *, engine: Any | None = None) -> list[Any | None]:
    """Reuse unchanged evidence only within the encoder that measured it."""
    wanted = [str(text or "") for text in texts]
    if not wanted:
        return []
    if engine is None:
        engine = _embedder()
        if engine is None:
            return [None] * len(wanted)
        _bind_cache_to_engine(engine)
    keys = [hashlib.sha256(text.encode('utf-8', 'surrogatepass')).hexdigest() for text in wanted]
    missing: dict[str, str] = {}
    with _LOCK:
        generation = _CACHE_ENGINE_TOKEN
        if generation != _engine_token(engine):
            return [None] * len(wanted)
        found = {key: _DOCUMENT_CACHE[key] for key in keys if key in _DOCUMENT_CACHE}
        for key in found:
            _DOCUMENT_CACHE.move_to_end(key)
        for key, text in zip(keys, wanted, strict=True):
            if key not in found:
                missing[key] = text
    if missing:
        vectors = _encode_documents(list(missing.values()), engine)
        with _LOCK:
            if generation != _CACHE_ENGINE_TOKEN or generation != _engine_token(engine):
                # An in-flight encode cannot populate a replacement engine's cache.
                return [None] * len(wanted)
            for key, vector in zip(missing, vectors, strict=True):
                found[key] = vector
                try:
                    retained_width = len(vector) if vector is not None else 0
                except TypeError:
                    # not a failure: a vector with no length has no width to keep
                    retained_width = 0
                if 0 < retained_width <= 4096:
                    _DOCUMENT_CACHE[key] = vector
                    _DOCUMENT_CACHE.move_to_end(key)
            while len(_DOCUMENT_CACHE) > _REQUEST_CACHE_MAX:
                _DOCUMENT_CACHE.popitem(last=False)
    return [found.get(key) for key in keys]


@invariant('cognition.evidence_document_cache_bounded', scope='cognition',
           owner='core/cognition/evidence_relevance.py')
def document_cache_is_bounded() -> Iterator[Violation]:
    """Retained document vectors cannot grow past their serving budget."""
    with _LOCK:
        count, meant = len(_DOCUMENT_CACHE), len(_MEANT)
    if count > _REQUEST_CACHE_MAX:
        yield Violation(subject='evidence-documents', message=f'{count} retained vectors exceed {_REQUEST_CACHE_MAX}.')
    if meant > _MEANT_MAX:
        yield Violation(subject='texts-read-by-meaning', message=f'{meant} retained vectors exceed {_MEANT_MAX}.')


def _cosine(left: Any, right: Any) -> float | None:
    """Compare two complete vectors in the same finite-dimensional space."""
    try:
        dot = left_energy = right_energy = 0.0
        for first, second in zip(left, right, strict=True):
            a, b = float(first), float(second)
            dot += a * b
            left_energy += a * a
            right_energy += b * b
    except (TypeError, ValueError, OverflowError):
        return None
    if not (left_energy > 0 and right_energy > 0 and all(map(math.isfinite, (dot, left_energy, right_energy)))):
        return None
    return dot / math.sqrt(left_energy) / math.sqrt(right_energy)


def _centroid(vectors: Sequence[Any]) -> tuple[float, ...]:
    """Mean direction for one declared semantic class."""

    if not vectors:
        return ()
    rows = [tuple(float(value) for value in vector) for vector in vectors]
    width = min((len(row) for row in rows), default=0)
    if width <= 0:
        return ()
    scale = 1.0 / float(len(rows))
    return tuple(sum(row[index] for row in rows) * scale for index in range(width))


_ALIGNMENT_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9'’-]*", re.IGNORECASE)
_ALIGNMENT_STOPWORDS = frozenset(
    """
    a about an and are as at be by can did do does for from had has have how i
    in into is it its me more of on one or our should that the their them there
    they this to was were what when where which who why will with would you your
    """.split()
)


def _alignment_terms(text: str) -> set[str]:
    return {
        token
        for token in (
            match.group(0).casefold()
            for match in _ALIGNMENT_TOKEN_RE.finditer(str(text or ""))
        )
        if len(token) >= 3 and token not in _ALIGNMENT_STOPWORDS
    }


def assess_evidence_alignment(request: Any, evidence: Any) -> EvidenceAlignment:
    """Measure whether one retrieved passage can answer ``request``.

    The boundary is derived from declared matched and mismatched query-document
    pairs encoded by the same local evidence model used at runtime.  If that
    model is unavailable, one shared content term is the conservative floor:
    absence cannot prove relevance, so unmatched material is withheld.
    """

    return assess_evidence_alignments(request, (evidence,))[0]


_MATCHED_MEDIAN: list[float | None] = []


def matched_alignment_median() -> float | None:
    """The median score the calibration's matched pairs reach with the encoder running now.

    A passage at the bottom of the matched range answers its question only in
    part; one at the median answers it as well as a typical matched pair. None
    when the encoder cannot measure. Measured once per process.
    """
    if _MATCHED_MEDIAN:
        return _MATCHED_MEDIAN[0]
    scores = []
    for question, passage in _ALIGNMENT_POSITIVES:
        verdict = assess_evidence_alignment(question, passage)
        if not verdict.measured or verdict.score is None:
            return None
        scores.append(float(verdict.score))
    scores.sort()
    middle = len(scores) // 2
    median = scores[middle] if len(scores) % 2 else (scores[middle - 1] + scores[middle]) / 2
    _MATCHED_MEDIAN.append(median)
    return median


def assess_evidence_alignments(request: Any, passages: Sequence[Any]) -> list[EvidenceAlignment]:
    """Measure one query against several passages."""
    return assess_evidence_cohort((request,), passages)[0]


def assess_evidence_cohort(requests: Sequence[Any], passages: Sequence[Any]) -> list[list[EvidenceAlignment]]:
    """Measure each request independently against the same set of passages."""
    queries = [" ".join(str(request or "").split()) for request in requests]
    texts = [" ".join(str(passage or "").split()) for passage in passages]
    wanted = [index for index, text in enumerate(texts) if text]
    query_vectors: dict[str, Any] = {}
    vectors: list[Any | None] = [None] * len(texts)
    engine = _embedder(initialize=False) if any(queries) and wanted and semantic_routing_ready() else None
    if engine is not None:
        with _LOCK:
            generation = _engine_token(engine)
            if generation == _CACHE_ENGINE_TOKEN:
                query_vectors = {query: _ALIGNMENT_QUERY_CACHE[query]
                                 for query in queries if query in _ALIGNMENT_QUERY_CACHE}
        missing = list(dict.fromkeys(query for query in queries if query and query not in query_vectors))
        if missing:
            measure = getattr(engine, "embed_queries_by_meaning", None)
            if len(missing) > 1 and callable(measure):
                try:
                    batch = measure(missing, task="evidence")
                    if batch is not None and len(batch) == len(missing):
                        query_vectors.update((query, vector)
                                             for query, vector in zip(missing, batch, strict=True) if vector is not None)
                except (RuntimeError, ValueError, TypeError, OSError) as exc:
                    logger.debug("Evidence query cohort measurement failed: %s", exc)
            else:
                for query in missing:
                    if (vector := _embed(query, as_query=True, engine=engine)) is not None:
                        query_vectors[query] = vector
        for index, vector in zip(wanted, _embed_documents([texts[index] for index in wanted], engine=engine), strict=True):
            vectors[index] = vector
        with _LOCK:
            if generation != _CACHE_ENGINE_TOKEN or generation != _engine_token(engine):
                query_vectors.clear()
            else:
                for query in missing:
                    if query in query_vectors:
                        if len(_ALIGNMENT_QUERY_CACHE) >= _REQUEST_CACHE_MAX:
                            _ALIGNMENT_QUERY_CACHE.clear()
                        _ALIGNMENT_QUERY_CACHE[query] = query_vectors[query]
    terms = [_alignment_terms(text) for text in texts]
    return [_evidence_row(query, query_vectors.get(query), texts, terms, vectors) for query in queries]


def _evidence_row(
    query: str, query_vector: Any | None, texts: list[str], terms: list[set[str]], vectors: list[Any | None],
) -> list[EvidenceAlignment]:
    query_terms = _alignment_terms(query)
    overlaps = [tuple(sorted(query_terms & passage_terms)) for passage_terms in terms]
    boundary = _EVIDENCE_ALIGNMENT_BOUNDARY
    verdicts = []
    for text, overlap, vector in zip(texts, overlaps, vectors, strict=True):
        score = _cosine(query_vector, vector) if query_vector is not None and vector is not None else None
        if not query or not text:
            verdicts.append(EvidenceAlignment(False, False, None, None, overlap, "empty"))
        elif score is not None:
            verdicts.append(EvidenceAlignment(
                score >= boundary,
                True,
                score,
                boundary,
                overlap,
                "semantic_match" if score >= boundary else "semantic_mismatch",
            ))
        else:
            verdicts.append(EvidenceAlignment(
                bool(overlap),
                False,
                None,
                None,
                overlap,
                "lexical_overlap" if overlap else "no_measured_alignment",
            ))
    return verdicts


def _anchor_vectors(key: str, sentences: Sequence[str]) -> list[Any]:
    engine = _embedder()
    if engine is None:
        return []
    generation = _engine_token(engine)
    with _LOCK:
        if generation != _CACHE_ENGINE_TOKEN:
            return []
        cached = _ANCHOR_CACHE.get(key)
    if cached is not None:
        return cached
    vectors = _embed_documents(sentences, engine=engine)
    with _LOCK:
        if generation != _CACHE_ENGINE_TOKEN or any(vector is None for vector in vectors):
            return []
        _ANCHOR_CACHE[key] = vectors
    return vectors


def _prewarm_anchor_vectors() -> int:
    """Materialize every missing anchor cache from one deduplicated batch."""

    with _WARM_LOCK:
        encoded, publish = _prewarm_anchor_vectors_locked()
    if publish is not None:
        publish()
    return encoded


def _prewarm_anchor_vectors_locked() -> tuple[int, Callable[[], None] | None]:
    engine = _embedder()
    if engine is None:
        raise RuntimeError("semantic evidence encoder unavailable")
    generation = _engine_token(engine)
    cohorts: dict[str, tuple[str, ...]] = {}
    for kind, anchors in _ANCHORS.items():
        cohorts[kind] = tuple(anchors)
        cohorts[f"__baseline__:{kind}"] = tuple(
            _BASELINE_ANCHORS + _CONTRAST_ANCHORS.get(kind, ())
        )
    with _LOCK:
        if generation != _CACHE_ENGINE_TOKEN:
            raise RuntimeError("semantic evidence encoder changed before prewarm")
        missing = {
            key: sentences
            for key, sentences in cohorts.items()
            if key not in _ANCHOR_CACHE
        }
    if not missing:
        return 0, None

    unique_sentences = tuple(
        dict.fromkeys(sentence for sentences in cohorts.values() for sentence in sentences)
    )
    from core.memory.static_meaning_cache import measure_static_evidence

    vectors, publish = measure_static_evidence(unique_sentences, engine, lambda: _embed_documents(unique_sentences, engine=engine))
    if len(vectors) != len(unique_sentences) or any(vector is None for vector in vectors):
        raise RuntimeError("semantic evidence routing batch is incomplete")
    by_sentence = dict(zip(unique_sentences, vectors, strict=True))
    with _LOCK:
        if generation != _CACHE_ENGINE_TOKEN or generation != _engine_token(engine):
            raise RuntimeError("semantic evidence encoder changed during prewarm")
        for key, sentences in missing.items():
            _ANCHOR_CACHE.setdefault(key, [by_sentence[sentence] for sentence in sentences])
    return len(unique_sentences), publish


def _request_vector(request: str) -> Any | None:
    """Embed an utterance in the same geometry as the intent catalogue.

    Evidence retrieval is asymmetric: a query asks which document answers it.
    Intent classification is symmetric: an utterance and an intent description
    are two sentences whose meanings are compared.  Sending the utterance
    through the retrieval query adapter while the catalogue used document
    vectors made the adapter's task instruction part of the classification.
    On the current encoder, that turned a request to *write about* desktop
    tools into a request to inspect the screen.
    """

    engine = _embedder()
    if engine is None:
        return None
    generation = _engine_token(engine)
    with _LOCK:
        if generation != _CACHE_ENGINE_TOKEN:
            return None
        cached = _REQUEST_CACHE.get(request)
    if cached is not None:
        return cached
    vector = _embed(request, engine=engine)
    if vector is None:
        return None
    with _LOCK:
        if generation != _CACHE_ENGINE_TOKEN or generation != _engine_token(engine):
            return None
        if len(_REQUEST_CACHE) >= _REQUEST_CACHE_MAX:
            _REQUEST_CACHE.clear()
        _REQUEST_CACHE[request] = vector
    return vector


def _relevance_once(text: str, kind: str) -> tuple[float, bool]:
    """One score and whether every vector came from one engine generation."""

    _embedder()
    with _LOCK:
        engine_before = _CACHE_ENGINE_TOKEN
    vector = _request_vector(text)
    if vector is None:
        return 0.0, True
    concept = _anchor_vectors(kind, _ANCHORS[kind])
    baseline_sentences = _BASELINE_ANCHORS + _CONTRAST_ANCHORS.get(kind, ())
    baseline = _anchor_vectors(f"__baseline__:{kind}", baseline_sentences)
    with _LOCK:
        same_engine = engine_before == _CACHE_ENGINE_TOKEN
    if not same_engine:
        return 0.0, False
    if not concept or not baseline:
        return 0.0, True
    concept_center = _centroid(concept)
    baseline_center = _centroid(baseline)
    if not concept_center or not baseline_center:
        return 0.0, True
    matched = _cosine(vector, concept_center)
    unrelated = _cosine(vector, baseline_center)
    return (matched - unrelated if matched is not None and unrelated is not None else 0.0), True


def relevance(request: Any, kind: str) -> float:
    """How much closer this request is to ``kind`` than to ordinary talk.

    Positive means the concept fits better than small talk does. Returns
    0.0 when nothing can be measured, so a caller falls through to its
    floor rather than acting on a number that means nothing.
    """
    text = " ".join(str(request or "").split())
    if not text or kind not in _ANCHORS:
        return 0.0
    # A class is the shared direction across its examples, not whichever one
    # sentence happens to share a noun with the request.  Nearest-example
    # scoring made "CPU architecture" look like Aura's own source because one
    # implementation anchor dominated the rest of that concept.
    score, stable = _relevance_once(text, kind)
    if stable:
        return score
    # The container can install its vector-memory engine while boot warming is
    # still using the retained shared lease. Retry once after the cache was
    # rebound; never compare local vectors across that transition.
    score, stable = _relevance_once(text, kind)
    return score if stable else 0.0


def _wait_for_the_encoder() -> None:
    """Wait out an encoder load in flight, or start one and wait it out.

    A live caller that finds the load in flight is answered "nothing yet" so
    it does not queue behind it. A prewarm exists to pay for that load before
    a turn does, and taking "nothing yet" as "unavailable" failed it: LIVE
    2026-09-26 the encoder was still loading on a loaded host, and all three
    warmup attempts reported semantic routing unavailable.
    """
    warm = getattr(_embedder(), "warm_in_background", None)
    loading = warm() if callable(warm) else None
    if loading is None:
        return
    from core.runtime.shutdown_coordinator import is_shutdown_requested

    while loading.is_alive() and not is_shutdown_requested():
        loading.join(1.0)


def prewarm_evidence_relevance() -> dict[str, Any]:
    """Materialize every semantic routing surface before chat is advertised.

    A resident embedding model is not enough: every evidence family has an
    encoded concept and contrast set. Constructing those on the first user
    turn previously consumed tens of seconds before generation even began.
    """

    started = time.perf_counter()
    _wait_for_the_encoder()
    if not semantic_routing_available():
        raise RuntimeError("semantic evidence routing is unavailable")

    encoded_documents = _prewarm_anchor_vectors()
    dimensions: dict[str, dict[str, int]] = {}
    for kind, anchors in _ANCHORS.items():
        concept = _anchor_vectors(kind, anchors)
        baseline_sentences = _BASELINE_ANCHORS + _CONTRAST_ANCHORS.get(kind, ())
        baseline = _anchor_vectors(f"__baseline__:{kind}", baseline_sentences)
        if not concept or not baseline:
            raise RuntimeError(f"semantic evidence routing cache is empty for {kind}")
        dimensions[kind] = {
            "concept_vectors": len(concept),
            "baseline_vectors": len(baseline),
        }

    # Exercise the same symmetric sentence encoder the live intent path uses
    # before declaring readiness. Query-side warmup belongs to evidence
    # retrieval and is performed when query-document alignment is measured.
    probe = _request_vector("How are you feeling today?")
    if probe is None:
        raise RuntimeError("semantic evidence query encoder is unavailable")
    return {
        "elapsed_ms": round((time.perf_counter() - started) * 1000.0, 2),
        "families": dimensions,
        "query_dimensions": len(probe),
        "encoded_documents": encoded_documents,
        "evidence_alignment_boundary": _EVIDENCE_ALIGNMENT_BOUNDARY,
    }


def wants_evidence(
    request: Any,
    kind: str,
    *,
    lexical_floor: Callable[[str], bool] | None = None,
    margin: float = _MARGIN,
) -> bool:
    """Whether this turn should be given ``kind`` evidence.

    Meaning decides. ``lexical_floor`` is consulted as a floor — it can add
    a turn the embedding missed, and it is the whole decision when semantic
    routing is unavailable — but it can never veto one the meaning found.
    """
    text = " ".join(str(request or "").split())
    if not text:
        return False

    floor = False
    if lexical_floor is not None:
        try:
            floor = bool(lexical_floor(text))
        except (RuntimeError, TypeError, ValueError):
            # not a failure: a floor that cannot be evaluated does not raise
            # the bar, which is the permissive side and the one the caller
            # already takes when no floor is supplied.
            floor = False
    if floor:
        return True
    # Never load a model to answer this. A turn that arrives before the
    # embedding is warm gets the lexical floor and asks for a warm in the
    # background; the turn after it gets meaning.
    if not semantic_routing_ready():
        _ask_for_a_warm()
        return False
    score = relevance(text, kind)
    required_margin = (
        _KIND_MARGINS.get(kind, margin)
        if margin == _MARGIN
        else margin
    )
    if score < required_margin:
        return False
    # Competitive, not independent. "What's on my screen?" scores +0.59
    # against perception and +0.09 against her source — both above an
    # absolute floor, and only one of them is the question. A kind that is
    # plainly beaten by another kind is not what was asked about, and
    # attaching both would put a file listing in front of a question about
    # a window. A turn that genuinely concerns two things scores near-level
    # on both and keeps them.
    best = max(relevance(text, other) for other in _ANCHORS)
    return score >= best - _DOMINANCE
