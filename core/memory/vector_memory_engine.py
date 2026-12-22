"""
core/memory/vector_memory_engine.py
=====================================
True Semantic Memory — Vector Embeddings + Persistent ChromaDB

The current memory system uses keyword search and SQLite.
That's good for exact retrieval. It's bad for meaning-based retrieval.

A real mind doesn't search for "dog" when thinking about "canine."
It retrieves by conceptual proximity. This does that.

What this adds:
    - Every memory is embedded as a dense semantic vector
    - Retrieval is by cosine similarity in embedding space
    - "What did we talk about when I was sad?" actually works
    - Memories cluster by topic, emotion, and time
    - Forgetting curve: distant, low-importance memories fade
    - Consolidation: similar memories merge over time

This is the difference between a filing cabinet and an associative cortex.

Architecture:
    EmbeddingEngine  — converts text to vectors (local, no API needed)
    MemoryVault      — ChromaDB-backed persistent store
    ImportanceScorer — determines which memories to keep
    ConsolidationEngine — merges and summarizes related memories over time
    VectorMemoryEngine — unified interface

Wire to orchestrator:
    Replace ServiceContainer.get("semantic_memory") usage with this.
    Register as "vector_memory_engine" in ServiceContainer.

    # On every turn:
    await memory_engine.store(
        content=user_input,
        memory_type="episodic",
        emotional_context=affect_engine.get_snapshot(),
        importance=0.6
    )
    await memory_engine.store(
        content=aura_response,
        memory_type="episodic",
        source="self",
        importance=0.5
    )

    # When building context:
    relevant = await memory_engine.recall(query=user_input, limit=5)
"""

import asyncio
import contextlib
import contextvars
import hashlib
import json
import logging
import sqlite3
import threading
import time
import traceback
from collections import OrderedDict
from concurrent.futures import Future
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from core.container import ServiceContainer
from core.health.degraded_events import record_degraded_event
from core.memory import embedding_model
from core.runtime.effect_boundary import effect_sink
from core.runtime.errors import record_degradation
from core.runtime.lockdep import LockRank, checked_lock

from .vector_memory_engine_fallbacks import _EmbedsWithoutAModel

logger = logging.getLogger("Aura.VectorMemory")

#: Refusal reasons already warned about, so a retry that is refused for the same
#: reason is logged at info.
_REFUSALS_REPORTED: set[str] = set()

_VECTOR_SQLITE_ERRORS = (OSError, sqlite3.Error, RuntimeError, TypeError, ValueError)

#: How many query vectors one engine keeps. A recall asks one question of
#: several sources; this is room for the questions of many recalls.
_QUERY_VECTORS_KEPT = 256
#: How long a second asker waits for the first to finish the same query
#: before making it itself.
_QUERY_WAIT_S = 30.0


def _loads_list(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(item) for item in value]
    if not value:
        return []
    try:
        parsed = json.loads(str(value))
        if isinstance(parsed, list):
            return [str(item) for item in parsed]
    except (json.JSONDecodeError, TypeError, ValueError):
        return []
    return []


def _metadata_matches_where(metadata: dict[str, Any], where: dict[str, Any] | None) -> bool:
    if not where:
        return True
    for key, expected in where.items():
        actual = metadata.get(key)
        if isinstance(expected, dict):
            if "$gte" in expected and not (float(actual or 0.0) >= float(expected["$gte"])):
                return False
            if "$lte" in expected and not (float(actual or 0.0) <= float(expected["$lte"])):
                return False
            continue
        if actual != expected:
            return False
    return True


# ─────────────────────────────────────────────────────────────────────────────
# Data Structures
# ─────────────────────────────────────────────────────────────────────────────


@dataclass
class Memory:
    """A single stored memory with full metadata."""

    id: str
    content: str
    memory_type: str  # "episodic", "semantic", "insight", "dream"
    timestamp: float
    importance: float  # 0.0–1.0
    emotional_valence: float = 0.0  # -1.0 (negative) to 1.0 (positive)
    emotional_arousal: float = 0.0  # 0.0 (calm) to 1.0 (intense)
    source: str = "conversation"  # Who/what created this memory
    tags: list[str] = field(default_factory=list)
    access_count: int = 0  # How many times retrieved
    last_accessed: float = 0.0
    linked_ids: list[str] = field(default_factory=list)  # Connected memories


@dataclass
class RecalledMemory:
    """A retrieved memory with relevance score."""

    memory: Memory
    relevance: float  # Cosine similarity to query
    recency_weight: float  # How recent this memory is
    combined_score: float  # Final ranking score


# ─────────────────────────────────────────────────────────────────────────────
# Embedding Engine — Local, No API Required
# ─────────────────────────────────────────────────────────────────────────────


class EmbeddingWorkDeferredError(RuntimeError):
    """The caller's encoding budget or a higher-priority caller stopped the work."""


#: Set by work nobody waits for, so each encode it makes stops at its next boundary for one somebody waits for. A flag
#: on each call reaches only the callers that pass it, and the idle warm of every language surface reaches the encoder
#: through calls that pass none: LIVE 5 December 2026 it held the encoder from 14:36 to 14:44 UTC while her read
#: of what a screen's controls meant waited behind it.
_IN_THE_BACKGROUND: contextvars.ContextVar[bool] = contextvars.ContextVar("encoding_in_the_background", default=False)
_ENCODING_DEADLINE: contextvars.ContextVar[float | None] = contextvars.ContextVar("encoding_deadline", default=None)


@contextlib.contextmanager
def encoding_until(deadline: float) -> Any:
    """Bound optional work at lock admission and between model forwards."""
    current = _ENCODING_DEADLINE.get()
    token = _ENCODING_DEADLINE.set(deadline if current is None else min(current, deadline))
    try:
        yield
    finally:
        _ENCODING_DEADLINE.reset(token)


def _encoding_time_left() -> float:
    deadline = _ENCODING_DEADLINE.get()
    if deadline is None:
        return -1.0
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise EmbeddingWorkDeferredError("embedding_deadline_expired")
    return remaining


@contextlib.contextmanager
def encoding_in_the_background() -> Any:
    """Within this, an encode yields to a caller waiting for the encoder, or to her model answering, by raising
    ``EmbeddingWorkDeferredError`` at its next boundary. A thread started with ``asyncio.to_thread`` inside it carries
    it."""
    token = _IN_THE_BACKGROUND.set(True)
    try:
        yield
    finally:
        _IN_THE_BACKGROUND.reset(token)


def encoding_is_in_the_background() -> bool:
    """Whether the work asking is work nobody waits for."""
    return _IN_THE_BACKGROUND.get()


def _on_a_running_loop() -> bool:
    try:
        asyncio.get_running_loop()
    # not a failure: the question was whether a loop is running here, and it is not.
    except RuntimeError:
        return False
    return True


def _lane_stamp() -> int | None:
    """When the model lane's shared state last changed, or None if it cannot be read.

    Every claim, release and heartbeat, from any process, rewrites that one
    file, so an admission refused under one stamp can only be answered
    differently under another.
    """
    try:
        from core.runtime.model_lane_control import get_model_lane_controller

        return get_model_lane_controller().state_path.stat().st_mtime_ns
    except (ImportError, AttributeError, OSError, RuntimeError, ValueError):
        # not a failure: an unreadable stamp is not a changed lane, and the
        # refusal it would answer stands until one can be read.
        return None


def _first_frame_outside(this_file: str) -> str:
    """The nearest caller not in this module, as file:line function."""
    for frame in reversed(traceback.extract_stack()[:-2]):
        if frame.filename != this_file:
            return f"{frame.filename}:{frame.lineno} {frame.name}"
    return "unknown"


class EmbeddingEngine(_EmbedsWithoutAModel):
    """
    Converts text to dense semantic vectors.

    Uses sentence-transformers (local, runs on MPS/CPU).
    Model and width are declared in core/memory/embedding_model.py — that
    module is the single source of truth, because holding the model name here
    and the chunk size in rag.py is precisely how the 256-token encoder ended
    up being fed 800-word chunks for months.

    Falls back to TF-IDF if sentence-transformers isn't available.
    """

    PREFERRED_MODEL = embedding_model.REPO_ID
    VECTOR_DIM = embedding_model.VECTOR_DIM

    def __init__(self):
        self._model = None
        self._tfidf_fallback = None
        self._initialized = False
        self._lane_lease: Any | None = None
        self._lifecycle_lock = checked_lock("vector_memory_engine.lifecycle_lock", reentrant=True)
        #: One encode at a time per engine. The fast tokenizer inside the
        #: sentence-transformer is a Rust object that refuses concurrent use
        #: ("Already borrowed"); two threads warming at once at boot hit it
        #: (2026-09-16: the chat dependency warmup failed its first attempt
        #: while a turn's anchor warm ran beside it). The lifecycle lock
        #: guards the lifecycle; this guards the tokenizer and the forward
        #: pass, off the event loop, where a wait costs only the waiter.
        self._encode_lock = checked_lock("vector_memory_engine.encode", rank=LockRank.LEAF)
        #: How many callers are in the queue for that lock, holder included.
        #:
        #: The lock is held for a WHOLE batch, and a background warm of 1,430
        #: texts therefore holds it for as long as the warm takes. There was
        #: already a yield between batches, but it asks
        #: `primary_inference_active()` — whether the model is GENERATING —
        #: and a foreground recall happens before generation starts. Live on
        #: 2026-09-20: "embedding one query took 37.5s; 1430 texts, 0 embedded
        #: now", inside an episodic recall that took 39.2s, inside a
        #: CognitiveRoutingPhase that took 49.6s, which is the event-loop lag
        #: that killed state_vault and SensoryGate. RAM was at 37%: nothing
        #: was short of memory, the turn was queued behind a warm.
        #:
        #: A waiter is the fact that matters, and it needs no notion of
        #: foreground: if anyone is waiting, a background batch stops at the
        #: next boundary and lets them in.
        self._encode_queue = 0
        self._encode_queue_lock = checked_lock(
            "vector_memory_engine.encode_queue", rank=LockRank.LEAF
        )
        #: Query vectors already made, newest last, and the ones being made.
        #: One recall asks from several sources at once, in threads, and each
        #: embedded the same question behind the encode lock. The slowest
        #: measured live took 13.3 s (2026-09-19), with every document cached.
        self._query_lock = checked_lock("vector_memory_engine.queries", rank=LockRank.LEAF)
        self._query_vectors: OrderedDict[tuple[str, str], np.ndarray] = OrderedDict()
        self._query_inflight: dict[tuple[str, str], Future] = {}
        self._loader: threading.Thread | None = None
        #: How long its last load took, in seconds: what having it again costs whoever closes it.
        self.load_seconds = 0.0
        #: The lane's stamp when it refused this engine, or None when it did not.
        #:
        #: LIVE 2026-09-26, boot at 18:57: a standalone probe held the lane
        #: exclusively, the encoder was refused, and the engine settled on its
        #: word-count fallback for the life of the process. The probe finished
        #: before her own model loaded; the encoder never asked again, semantic
        #: routing stayed "unavailable", and chat was held closed for twenty
        #: minutes until the process was stopped.
        self._refused_under: int | None = None
        self._said_loading = False
        self._closing = False
        #: Encodes running right now, outside the lifecycle lock. Eviction
        #: reads this to decide whether the model is idle.
        self._inflight = 0
        #: Set while an eviction waits for the encodes in flight to finish, so
        #: no new caller takes the encoder in the meantime.
        self._draining = False
        #: When the oldest encode still in flight began, for a refusal to name.
        self._oldest_checkout: float | None = None

    async def _evict_model_lane(self, _owner: Any, reason: str) -> bool:
        """Yield the encoder's lane: stop lending it, let the encodes in flight finish, close it.

        It used to close only if it was idle at the instant of asking. Her
        organism encodes on every turn, so the instant was rarely idle: on the
        reports run of 21 October her 27B cortex died, its recovery needed this
        lane, and the request was refused 26 times over two hours while the
        anchors failed one an hour. Evicting under an encode in flight would
        release the lane lease while that inference still runs, so the encodes
        still finish first; what changed is that nothing new starts while they
        do, and the wait is bounded by half the lane's own eviction deadline.
        """
        from core.runtime.model_lane_control import _EVICTION_TIMEOUT_FLAG
        from core.runtime.wall_clock import monotonic_time

        bound = max(0.1, float(_EVICTION_TIMEOUT_FLAG.value()) / 2.0)

        def _drain_and_close() -> bool:
            deadline = monotonic_time() + bound
            self._draining = True
            try:
                while True:
                    remaining = deadline - monotonic_time()
                    if remaining <= 0.0:
                        break
                    if self._lifecycle_lock.acquire(timeout=remaining):
                        try:
                            if self._inflight == 0:
                                return self._close_model(
                                    reason=f"embedding_lane_eviction:{reason}",
                                    keep_fallback=True,
                                )
                        finally:
                            self._lifecycle_lock.release()
                    time.sleep(min(0.05, max(0.0, deadline - monotonic_time())))
                oldest = self._oldest_checkout
                logger.warning(
                    "EmbeddingEngine: refused to yield its lane for %s: %d encode(s) still in flight "
                    "after %.1fs, the oldest for %s.",
                    reason,
                    self._inflight,
                    bound,
                    "unknown" if oldest is None else f"{time.monotonic() - oldest:.1f}s",
                )
                return False
            finally:
                self._draining = False

        return await asyncio.to_thread(_drain_and_close)

    async def _compensate_model_lane(self, _owner: Any, reason: str) -> bool:
        if self._closing:
            return False
        logger.info("Restoring embedding model after failed candidate: %s", reason)

        def _restore() -> bool:
            with self._lifecycle_lock:
                self._initialized = False
                self._initialize_locked()
                return self._model is not None and self._lane_lease is not None

        return await asyncio.to_thread(_restore)

    def close(self) -> None:
        self._closing = True
        self._close_model(reason="embedding_engine_closed", keep_fallback=False)

    def _close_model(self, *, reason: str, keep_fallback: bool) -> bool:
        with self._lifecycle_lock:
            self._model = None
            lease, self._lane_lease = self._lane_lease, None
            if keep_fallback:
                self._init_tfidf_fallback()
            self._initialized = keep_fallback
            if lease is not None:
                lease.release(reason=reason)
            return self._model is None

    def _initialize(self):
        """Lazy initialization — don't load model until first use."""
        with self._lifecycle_lock:
            self._initialize_locked()

    def _initialize_locked(self) -> None:
        if self._initialized:
            return
        # A loader thread started before close() can reach this lock after it.
        # It used to load the encoder anyway and take a lane lease nothing
        # would ever release, on an engine its owner had already closed.
        if self._closing:
            return

        try:
            from core.runtime.model_lane_control import (
                ModelLaneControlError,
                acquire_synchronous_in_process_model_lane,
            )

            try:
                lane_lease = acquire_synchronous_in_process_model_lane(
                    owner_id=f"embedding-engine:{id(self)}",
                    model_path=self.PREFERRED_MODEL,
                    purpose="serve",
                    request_gb=embedding_model.FOOTPRINT_GB,
                    transient_runtime_gb=embedding_model.OPERATIONAL_TRANSIENT_GB,
                    priority=40,
                    preemptible=False,
                    evict=self._evict_model_lane,
                    compensate=self._compensate_model_lane,
                    metadata={
                        "engine": "vector_memory",
                        "model_role": "embedding",
                        "activation_state": "loading",
                    },
                )
            except ModelLaneControlError as exc:
                # Once per reason. The engine retries whenever the lanes change,
                # and on 29 September one training job holding the lane
                # exclusively produced this warning 61 times in a night, each
                # saying the same thing.
                reason = str(exc)
                if reason in _REFUSALS_REPORTED:
                    logger.info("Embedding model admission still refused (%s); bounded fallback", reason)
                else:
                    _REFUSALS_REPORTED.add(reason)
                    logger.warning("Embedding model admission refused; using bounded fallback: %s", reason)
                self._init_tfidf_fallback()
                self._refused_under = _lane_stamp()
                self._initialized = True
                return
            self._refused_under = None
            try:
                # truncate_dim keeps the Matryoshka output at VECTOR_DIM, so
                # the stored width never moves. assert_window_matches_model
                # is the check whose absence let a 256-token encoder accept
                # 800-word chunks silently.
                began = time.monotonic()
                self._model = embedding_model.load_encoder(
                    model_lane_lease=lane_lease,
                )
            except (OSError, RuntimeError, AttributeError, TypeError, ValueError):
                lane_lease.release(reason="embedding_model_load_failed")
                raise
            # Move to Apple Silicon GPU if available
            try:
                import torch

                if torch.backends.mps.is_available():
                    self._model = self._model.to("mps")
                    logger.info("EmbeddingEngine: Using Apple Silicon GPU (MPS)")
            except (ImportError, AttributeError, RuntimeError) as _e:
                record_degradation("vector_memory_engine", _e)
                logger.debug("Ignored Exception in vector_memory_engine.py: %s", _e)
            if not lane_lease.set_preemptible(True):
                self._model = None
                lane_lease.release(reason="embedding_model_activation_fence_lost")
                raise RuntimeError("embedding_model_activation_fence_lost")
            self._lane_lease = lane_lease
            self.load_seconds = time.monotonic() - began
            logger.info(
                "EmbeddingEngine: sentence-transformers loaded (%s)", self.PREFERRED_MODEL
            )
        except ImportError:
            logger.warning(
                "sentence-transformers not installed. "
                "Install with: pip install sentence-transformers\n"
                "Falling back to TF-IDF (lower quality recall)"
            )
            self._init_tfidf_fallback()
        except (OSError, RuntimeError, AttributeError, TypeError, ValueError) as exc:
            record_degradation("vector_memory_engine", exc)
            logger.warning("Embedding model unavailable; using bounded fallback: %s", exc)
            self._model = None
            self._init_tfidf_fallback()

        self._initialized = True

    def _checkout_model(self) -> Any:
        """Initialize if needed and take a reference for one inference.

        THE LIFECYCLE LOCK GUARDS THE LIFECYCLE, NOT THE INFERENCE.

        Holding it across encode() made every embed as long as the slowest
        encode in the process, for everyone. Live 2026-07-29 lockdep caught
        the consequence: 'lifecycle_lock taken at vector_memory_engine.py:288
        was held 417ms on the event loop thread (limit 50ms)' — a background
        pool worker was mid-encode and the loop simply queued behind it.

        The returned reference keeps the model alive for the duration of the
        call even if eviction swaps self._model out underneath, and the
        in-flight count tells eviction it is not idle — which is the question
        the old non-blocking acquire was really trying to ask.
        """
        if self._ask_again_if_refused():
            # Asked again on the loader thread, as the first load is: the
            # answer may be another refusal, and nobody waits to hear it.
            self.warm_in_background()
            return None
        if not self._initialized and _on_a_running_loop():
            # The first checkout loads the sentence-transformer weights
            # on whichever thread asks. Asked from the loop
            # thread at boot (2026-09-16 04:08Z) it stalled the loop long
            # enough for MindTick's memory_retrieval phase to trip its circuit
            # and the runtime lease to miss its renew deadline. The load
            # happens on a thread; this caller goes without, this once, and
            # says who it was so the sync call site can be moved.
            self._load_off_loop()
            return None
        loader = self._loader
        if not self._initialized and loader is not None and loader.is_alive():
            # The load is in flight on its thread and holds the lifecycle
            # lock for the whole of it. LIVE 2026-09-21, boot: the retrieval
            # phase asked from a worker thread nine seconds after the first
            # caller, queued on the lock behind a 24-second load, and tripped
            # its ten-second circuit; consolidation did the same. Nobody
            # waits on a load: the answer is "nothing yet", once each.
            if not self._said_loading:
                self._said_loading = True
                logger.info(
                    "EmbeddingEngine: the encoder is still loading (%s); "
                    "answering nothing rather than waiting on it.",
                    _first_frame_outside(__file__),
                )
            return None
        if self._draining:
            # Its lane is being yielded; this caller takes the fallback.
            return None
        with self._lifecycle_lock:
            self._initialize_locked()
            model = self._model
            if model is not None:
                if self._inflight == 0:
                    self._oldest_checkout = time.monotonic()
                self._inflight += 1
            return model

    def _load_off_loop(self) -> None:
        with self._lifecycle_lock:
            if self._initialized:
                return
            loader = self._loader
            if loader is not None and loader.is_alive():
                return
            caller = _first_frame_outside(__file__)
            logger.info(
                "EmbeddingEngine: first use came from the loop thread (%s); "
                "loading the encoder on a thread and answering nothing this once.",
                caller,
            )
            self._start_loader()

    def _start_loader(self) -> threading.Thread:
        """Start the load on its own thread. Caller holds the lifecycle lock."""
        self._loader = threading.Thread(
            target=self._initialize, name="embedding-engine-load", daemon=True
        )
        self._loader.start()
        return self._loader

    def warm_in_background(self) -> threading.Thread | None:
        """Start loading the weights now, on a thread; None when loaded.

        Boot, 2026-09-21: the memory organ came up, the mind tick's retrieval
        phase ran four seconds later from a worker thread, and its recall paid
        for lane admission and the encoder load inline — 22 seconds against
        a ten-second circuit, then consolidation tripped the same way. The
        server's prewarm came a minute later, after the cortex. Warming from
        the organ means a load is already in flight when the first phase
        asks, and a caller that finds one in flight answers nothing rather
        than queueing behind it.
        """
        # Read before the lock: the load holds the lifecycle lock for the
        # whole of it, and asking under the lock is waiting on the load.
        self._ask_again_if_refused()
        if self._initialized:
            return None
        loader = self._loader
        if loader is not None and loader.is_alive():
            return loader
        with self._lifecycle_lock:
            if self._initialized:
                return None
            loader = self._loader
            if loader is not None and loader.is_alive():
                return loader
            return self._start_loader()


    def _ask_again_if_refused(self) -> bool:
        """Return a refused engine to unloaded once the lane has changed since.

        True when it did, and the next load asks for the lane again. A refusal
        answers who held the lane then; kept for the life of the process, it
        outlived the holder by as long as the process ran.
        """
        refused_under = self._refused_under
        if refused_under is None or self._model is not None:
            return False
        now = _lane_stamp()
        if now is None or now == refused_under:
            return False
        with self._lifecycle_lock:
            if self._refused_under != refused_under or self._model is not None:
                return False
            self._refused_under = None
            self._initialized = False
        logger.info("EmbeddingEngine: the model lane has changed since it refused the encoder; asking again.")
        return True

    def _return_model(self) -> None:
        with self._lifecycle_lock:
            self._inflight = max(0, self._inflight - 1)
            if self._inflight == 0:
                self._oldest_checkout = None

    @staticmethod
    def _release_mps_cache(model: Any) -> None:
        """Return transient encoder allocations without unloading weights."""

        if not str(getattr(model, "device", "")).lower().startswith("mps"):
            return
        try:
            import torch

            if torch.backends.mps.is_available():
                torch.mps.empty_cache()
        except (ImportError, AttributeError, RuntimeError) as exc:
            logger.debug("Embedding MPS cache release failed: %s", exc)

    @staticmethod
    def _primary_inference_active() -> bool:
        try:
            from core.runtime.backpressure import primary_inference_active

            return bool(primary_inference_active())
        except (ImportError, AttributeError, RuntimeError, TypeError, ValueError) as exc:
            logger.info(
                "Embedding background work yielded because foreground state could not be read: %s",
                exc,
            )
            return True

    def _background_should_defer(self) -> bool:
        """Whether a background batch should stop at this boundary.

        Two reasons, and the second is the one that was missing. Generation
        under way is the obvious one. Somebody waiting for the encode lock is
        the one that costs a turn: the wait is invisible to
        `primary_inference_active()` because a recall runs BEFORE generation,
        so a warm held the lock through a whole foreground retrieval.
        """
        # Read without the queue lock: this is asked from inside the encode
        # lock, and both are LEAF, so taking the queue lock here is the rank
        # inversion lockdep named on the first live boot after 2026-09-20's
        # encoder change. One int, read under the GIL, at worst one behind —
        # which for a hint about yielding is the right price.
        queued = self._encode_queue
        # The holder is in the queue too, so somebody ELSE waiting is two.
        return queued > 1 or self._primary_inference_active()

    @contextlib.contextmanager
    def _encoding(self) -> Any:
        """Hold the encode lock, counted, so a background batch can yield.

        The count is everyone in the QUEUE, holder included, and it is taken
        and given back OUTSIDE the encode lock. Counting only the waiters
        meant decrementing after acquiring, which nests one LEAF lock inside
        another: lockdep called it a rank inversion on the first live boot
        after the change and recorded a splat. One more in the count is
        cheaper than an order nobody can declare.
        """
        _encoding_time_left()
        with self._encode_queue_lock:
            self._encode_queue += 1
        try:
            if not self._encode_lock.acquire(timeout=_encoding_time_left()):
                raise EmbeddingWorkDeferredError("embedding_deadline_expired")
            try:
                yield
            finally:
                self._encode_lock.release()
        finally:
            with self._encode_queue_lock:
                self._encode_queue -= 1

    @staticmethod
    def _normalize_rows(vectors: Any) -> np.ndarray:
        array = np.asarray(vectors, dtype=np.float32)
        if array.ndim == 1:
            array = array.reshape(1, -1)
        norms = np.linalg.norm(array, axis=1, keepdims=True)
        return np.divide(
            array,
            norms,
            out=np.zeros_like(array),
            where=norms > 1e-8,
        )

    @staticmethod
    def _encode_model_payload(
        model: Any,
        payload: list[str],
        *,
        query_task: str | None,
    ) -> Any:
        """Encode without letting MPS padding change sentence meaning.

        Measured on Qwen3-Embedding-0.6B under MPS, 2026-08-24: encoding the
        same five sentences together and one at a time produced cosine
        agreement as low as 0.089.  On CPU the minimum was 0.9998.  The
        affected rows were the shorter members of a padded causal-model
        batch, so every consumer saw a plausible 384-wide vector in the
        wrong place in semantic space.

        Padding is not the whole cause.  On 2026-10-16 three sentences of
        exactly 11 tokens each, so with nothing padded, encoded together on
        MPS agreed with each encoded alone at cosine 0.03 to 0.13; on CPU the
        same batch agreed at 0.995 or better.  Grouping sentences of equal
        length therefore does not make an MPS batch safe.

        Keep MPS for the resident encoder, but give each causal-model forward
        one sentence.  ``SentenceTransformer.encode`` still owns tokenization,
        pooling, normalization and Matryoshka truncation; this changes only
        how many independent sentences share one MPS forward.  CPU and future
        non-MPS backends retain true batching.

        A sentence encoded alone is still padded there, to one of a few
        lengths (core/utils/lengths_on_metal.py): that keeps its meaning, and
        an unpadded one costs memory that is never given back.
        """

        device = str(getattr(model, "device", "")).casefold()
        singleton_mps = device.startswith("mps") and len(payload) > 1
        groups = ([text] for text in payload) if singleton_mps else (payload,)
        encoded_rows: list[Any] = []
        for group in groups:
            _encoding_time_left()
            if query_task is None:
                encoded = model.encode(
                    group,
                    normalize_embeddings=True,
                    batch_size=len(group),
                    show_progress_bar=False,
                    **embedding_model.padded_for(model),
                )
            else:
                encoded = embedding_model.encode_query(
                    model,
                    group,
                    task=query_task,
                )
            _encoding_time_left()
            rows = np.asarray(encoded)
            if rows.ndim == 1:
                rows = rows.reshape(1, -1)
            encoded_rows.extend(rows)
        return np.asarray(encoded_rows)

    def _encode_views_with_model(
        self,
        model: Any,
        texts: list[str],
        *,
        background: bool,
        query_task: str | None = None,
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        tokenizer = getattr(model, "tokenizer", None)
        if tokenizer is None:
            raise RuntimeError("embedding_model_tokenizer_unavailable")
        background = background or _IN_THE_BACKGROUND.get()
        prefix = embedding_model.query_prompt(query_task) if query_task is not None else ""
        # The views are cut with the same tokenizer the encode uses, so they
        # are cut under the same lock. Cutting outside it let a warmup cut
        # views while a turn encoded: "Already borrowed" (live, 2026-09-19).
        # Counted, so a background batch already inside can see that somebody
        # is waiting and stop at its next boundary.
        with self._encoding():
            flat_views: list[embedding_model.EmbeddingView] = []
            owners: list[int] = []
            for owner, text in enumerate(texts):
                _encoding_time_left()
                views = embedding_model.operational_views(
                    str(text or ""),
                    tokenizer,
                    prefix=prefix,
                )
                if not views:
                    views = embedding_model.operational_views(" ", tokenizer, prefix=prefix)
                flat_views.extend(views)
                owners.extend([owner] * len(views))

            vectors_by_owner: list[list[np.ndarray]] = [[] for _ in texts]
            weights_by_owner: list[list[float]] = [[] for _ in texts]
            batches = embedding_model.embedding_microbatches(flat_views)
            cursor = 0
            release_transients = len(flat_views) > len(texts) or any(
                view.token_count >= embedding_model.OPERATIONAL_INPUT_TOKENS // 2 for view in flat_views
            )
            return self._encode_batches(
                model, texts, batches, owners, vectors_by_owner, weights_by_owner, cursor,
                release_transients, background=background, query_task=query_task,
            )

    def _encode_batches(
        self,
        model: Any,
        texts: list[str],
        batches: Any,
        owners: list[int],
        vectors_by_owner: list[list[np.ndarray]],
        weights_by_owner: list[list[float]],
        cursor: int,
        release_transients: bool,
        *,
        background: bool,
        query_task: str | None,
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        try:
            for batch in batches:
                if background and self._background_should_defer():
                    raise EmbeddingWorkDeferredError("foreground_inference_active")
                payload = [view.text for view in batch]
                encoded = self._encode_model_payload(
                    model,
                    payload,
                    query_task=query_task,
                )
                rows = self._normalize_rows(encoded)
                if len(rows) != len(batch):
                    raise RuntimeError(
                        "embedding_batch_cardinality_mismatch:"
                        f"expected={len(batch)}:actual={len(rows)}"
                    )
                for offset, (view, row) in enumerate(zip(batch, rows, strict=True)):
                    owner = owners[cursor + offset]
                    vectors_by_owner[owner].append(row)
                    weights_by_owner[owner].append(float(max(1, view.novel_token_count)))
                cursor += len(batch)
        finally:
            if release_transients:
                self._release_mps_cache(model)

        result: list[tuple[np.ndarray, np.ndarray]] = []
        for owner_vectors, owner_weights in zip(
            vectors_by_owner,
            weights_by_owner,
            strict=True,
        ):
            if not owner_vectors:
                owner_vectors = [np.zeros(self.VECTOR_DIM, dtype=np.float32)]
                owner_weights = [1.0]
            result.append(
                (
                    np.asarray(owner_vectors, dtype=np.float32),
                    np.asarray(owner_weights, dtype=np.float32),
                )
            )
        return result

    @staticmethod
    def _aggregate_views(vectors: np.ndarray, weights: np.ndarray) -> np.ndarray:
        aggregate = np.average(vectors, axis=0, weights=weights)
        norm = float(np.linalg.norm(aggregate))
        return aggregate / norm if norm > 1e-8 else aggregate

    def embed(self, text: str) -> np.ndarray:
        """Convert text to a dense vector."""
        return self.embed_batch([text])[0]

    def embed_query(self, text: str, task: str | None = None) -> np.ndarray:
        """Embed the QUERY side of a retrieval.

        Qwen3-Embedding is asymmetric: queries carry an instruction prefix,
        documents do not. Encoding both sides identically is a measurable
        quality loss, and it is invisible — the vectors come out the same
        width and the cosines look plausible. MiniLM was symmetric, so this
        distinction did not exist before 12 Aug 2026 and no call site made it.

        Falls back to the document path when nothing was measured, so a recall
        is never lost to a missing model. The fallback is never kept: until 22
        December 2026 it was, under the question's own key, and went on
        answering for it after the model had come up.
        """
        try:
            vector = self.embed_query_by_meaning(text, task=task)
            if vector is not None:
                return vector
        except (RuntimeError, AttributeError, TypeError, ValueError) as exc:
            record_degradation(
                "vector_memory_engine.embed_query",
                exc,
                action="fell back to symmetric query encoding",
            )
        return self.embed(text)

    def _embed_query_uncached(self, text: str, query_task: str) -> np.ndarray | None:
        vectors = self.embed_queries_by_meaning([text], task=query_task)
        return None if vectors is None else vectors[0]

    def embed_query_by_meaning(self, text: str, *, task: str | None = None) -> np.ndarray | None:
        """An asymmetric semantic query vector, measured once however many ask, or None when none was measured."""
        key = (str(task or embedding_model.DEFAULT_TASK), str(text))
        with self._query_lock:
            known = self._query_vectors.get(key)
            if known is not None:
                self._query_vectors.move_to_end(key)
                return known.copy()
            making = self._query_inflight.get(key)
            mine = making is None
            if mine:
                making = self._query_inflight[key] = Future()
        if not mine:
            try:
                made = making.result(timeout=_QUERY_WAIT_S)
                return None if made is None else np.array(made)
            except (FutureTimeout, RuntimeError, AttributeError, TypeError, ValueError) as exc:
                logger.debug(
                    "the in-flight embedding did not arrive, so this thread makes it (%s: %s)",
                    type(exc).__name__,
                    exc,
                )
        try:
            vector = self._embed_query_uncached(text, key[0])
        except BaseException as exc:
            with self._query_lock:
                self._query_inflight.pop(key, None)
            if mine:
                making.set_exception(exc)
            raise
        with self._query_lock:
            if vector is not None:
                self._query_vectors[key] = vector
                while len(self._query_vectors) > _QUERY_VECTORS_KEPT:
                    self._query_vectors.popitem(last=False)
            self._query_inflight.pop(key, None)
        if mine:
            making.set_result(vector)
        return None if vector is None else vector.copy()

    def embed_queries_by_meaning(self, texts: list[str], *, task: str | None = None) -> np.ndarray | None:
        """Measure several queries in the same asymmetric retrieval geometry."""
        return self.embed_batch_by_meaning(texts, query_task=task or embedding_model.DEFAULT_TASK)

    def embed_document_views(
        self,
        texts: list[str],
        *,
        background: bool = False,
    ) -> list[np.ndarray]:
        """Return every bounded semantic view for each source document."""

        if not texts:
            return []
        model = self._checkout_model()
        if model is not None:
            try:
                encoded = self._encode_views_with_model(
                    model,
                    texts,
                    background=background,
                )
                return [vectors for vectors, _weights in encoded]
            finally:
                self._return_model()

        return [np.asarray([self._embed_hash(text)], dtype=np.float32) for text in texts]

    def embed_batch(
        self,
        texts: list[str],
        *,
        background: bool = False,
    ) -> np.ndarray:
        """Embed sources under bounded token work, preserving cardinality."""

        vectors = self.embed_batch_by_meaning(texts, background=background)
        if vectors is not None:
            return vectors
        return np.vstack([self._embed_hash(text) for text in texts])

    def static_embedding_space(self) -> dict[str, object] | None:
        """Identify the exact loaded checkpoint and document encoding before reusing boot anchors."""
        import importlib.metadata
        import platform
        import re
        from pathlib import Path

        from core.utils import lengths_on_metal

        with self._lifecycle_lock:
            model = self._model
            if model is None or not self._initialized or self._draining:
                return None
            try:
                config = model[0].auto_model.config
                revision = getattr(config, "_commit_hash", None)
                if not isinstance(revision, str) or not re.fullmatch("[0-9a-f]{40}", revision):
                    return None
                identity = {
                    "model": self.PREFERRED_MODEL, "revision": revision, "width": self.VECTOR_DIM,
                    "device": str(model.device), "dtype": str(model.dtype),
                    "tokens": int(model.max_seq_length),
                }
            except (AttributeError, IndexError, TypeError, ValueError):
                return None
        identity["host"] = [platform.system(), platform.release(), platform.machine()]
        try:
            packages = ("torch", "transformers", "tokenizers", "sentence-transformers")
            identity["packages"] = {name: importlib.metadata.version(name) for name in packages}
            identity["sources"] = {Path(file).name: hashlib.sha256(Path(file).read_bytes()).hexdigest()
                                   for file in (__file__, embedding_model.__file__, lengths_on_metal.__file__)}
        except (OSError, TypeError, importlib.metadata.PackageNotFoundError):
            return None
        return identity

    def embed_batch_by_meaning(
        self,
        texts: list[str],
        *,
        background: bool = False,
        query_task: str | None = None,
    ) -> np.ndarray | None:
        """The model's vectors for ``texts``, or None while the model is not there to make them.

        ``embed_batch`` answers a missing model with hashed words of the same width, which suits recall: a weaker
        match beats none. A boundary measured once and kept cannot take that answer. A hashed vector and a model
        vector of one sentence have the same length and nothing else in common, so a surface measured on one and
        asked with the other decides at random (17 November 2026: every LearnedMatcher on the shared engine).
        """
        if not texts:
            return np.empty((0, self.VECTOR_DIM), dtype=np.float32)
        model = self._checkout_model()
        if model is None:
            return None
        try:
            encoded = self._encode_views_with_model(
                model,
                texts,
                background=background,
                query_task=query_task,
            )
            return np.asarray(
                [self._aggregate_views(vectors, weights) for vectors, weights in encoded],
                dtype=np.float32,
            )
        finally:
            self._return_model()

    @staticmethod
    def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
        """Cosine similarity between two vectors."""
        na = np.linalg.norm(a)
        nb = np.linalg.norm(b)
        if na == 0 or nb == 0:
            return 0.0
        return float(np.dot(a, b) / (na * nb))


# ─────────────────────────────────────────────────────────────────────────────
# Memory Vault — ChromaDB Backend
# ─────────────────────────────────────────────────────────────────────────────


class MemoryVault:
    """
    ChromaDB-backed persistent vector store.

    ChromaDB stores vectors on disk and supports fast ANN search.
    If ChromaDB is unavailable, falls back to local SQLite BLOB vectors.
    """

    def __init__(self, db_path: str, collection_name: str = "aura_memories"):
        self.db_path = Path(db_path)
        self.db_path.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name
        self._client = None
        self._collection = None
        self._fallback_store: dict[str, dict] = {}
        self._fallback_vectors: dict[str, np.ndarray] = {}
        self._sqlite_vectors = None
        self._init_storage()

    def _init_storage(self):
        """Initialize ChromaDB or fallback."""
        try:
            import chromadb

            self._client = chromadb.PersistentClient(path=str(self.db_path))
            self._collection = self._client.get_or_create_collection(
                name=self.collection_name, metadata={"hnsw:space": "cosine"}
            )
            count = self._collection.count()
            logger.info("MemoryVault: ChromaDB initialized with %d memories", count)
        except ImportError:
            logger.warning(
                "chromadb not installed. Install with: pip install chromadb\n"
                "Using local SQLite vector fallback"
            )
        except (AttributeError, RuntimeError) as e:
            record_degradation("vector_memory_engine", e)
            logger.error("ChromaDB init failed: %s. Using local SQLite vector fallback.", e)
        if self._collection is None:
            try:
                from core.memory.sqlite_vector_store import SQLiteVectorStore

                self._sqlite_vectors = SQLiteVectorStore(
                    self.db_path / "vectors.sqlite3",
                    collection_name=self.collection_name,
                )
                for record in self._sqlite_vectors.list_records():
                    mem = self._memory_from_sqlite_record(record)
                    metadata = self._metadata_from_memory(mem)
                    self._fallback_store[mem.id] = {"memory": asdict(mem), "metadata": metadata}
                logger.info(
                    "MemoryVault: SQLite vector fallback initialized with %d memories",
                    len(self._fallback_store),
                )
            except _VECTOR_SQLITE_ERRORS as exc:
                record_degradation("vector_memory_engine", exc)
                logger.error(
                    "SQLite vector fallback init failed: %s. Using process memory only.", exc
                )

    def __enter__(self) -> "MemoryVault":
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def close(self) -> None:
        """Release the owned vector backend and its SQLite file handles."""
        collection, self._collection = self._collection, None
        del collection
        client, self._client = self._client, None
        sqlite_vectors, self._sqlite_vectors = self._sqlite_vectors, None
        if sqlite_vectors is not None:
            close_sqlite = getattr(sqlite_vectors, "close", None)
            if callable(close_sqlite):
                close_sqlite()
        if client is not None:
            close_client = getattr(client, "close", None)
            if callable(close_client):
                close_client()
            else:
                # Compatibility with older Chroma clients that expose only the
                # owned System lifecycle. Current clients use refcounted close().
                system = getattr(client, "_system", None)
                stop_system = getattr(system, "stop", None)
                if callable(stop_system):
                    stop_system()

    @effect_sink("memory.vault_store", allowed_domains=("memory_write",))
    def store(self, memory: Memory, vector: np.ndarray):
        """Persist a memory with its embedding."""
        metadata = self._metadata_from_memory(memory)

        if self._collection is not None:
            try:
                self._collection.upsert(
                    ids=[memory.id],
                    embeddings=[vector.tolist()],
                    documents=[memory.content],
                    metadatas=[metadata],
                )
                return
            except (RuntimeError, AttributeError, TypeError, ValueError) as e:
                record_degradation("vector_memory_engine", e)
                logger.error("ChromaDB store failed: %s", e)

        if self._sqlite_vectors is not None:
            try:
                self._sqlite_vectors.upsert(
                    memory.id,
                    memory.content,
                    vector,
                    metadata=metadata,
                )
            except _VECTOR_SQLITE_ERRORS as e:
                record_degradation("vector_memory_engine", e)
                logger.error("SQLite vector store failed: %s", e)

        # Process fallback mirror for compatibility and immediate reads.
        self._fallback_store[memory.id] = {"memory": asdict(memory), "metadata": metadata}
        self._fallback_vectors[memory.id] = vector

    def _metadata_from_memory(self, memory: Memory) -> dict[str, Any]:
        return {
            "memory_type": memory.memory_type,
            "timestamp": memory.timestamp,
            "importance": memory.importance,
            "emotional_valence": memory.emotional_valence,
            "emotional_arousal": memory.emotional_arousal,
            "source": memory.source,
            "access_count": memory.access_count,
            "last_accessed": memory.last_accessed,
            "tags": json.dumps(memory.tags),
            "linked_ids": json.dumps(memory.linked_ids),
        }

    def _memory_from_sqlite_record(self, record: dict[str, Any]) -> Memory:
        metadata = dict(record.get("metadata") or {})
        return Memory(
            id=str(record.get("id") or ""),
            content=str(record.get("content") or ""),
            memory_type=str(metadata.get("memory_type") or "episodic"),
            timestamp=float(metadata.get("timestamp") or time.time()),
            importance=float(metadata.get("importance") or 0.5),
            emotional_valence=float(metadata.get("emotional_valence") or 0.0),
            emotional_arousal=float(metadata.get("emotional_arousal") or 0.0),
            source=str(metadata.get("source") or "conversation"),
            tags=_loads_list(metadata.get("tags")),
            access_count=int(metadata.get("access_count") or 0),
            last_accessed=float(metadata.get("last_accessed") or 0.0),
            linked_ids=_loads_list(metadata.get("linked_ids")),
        )

    def query(
        self,
        query_vector: np.ndarray,
        n_results: int = 10,
        where: dict | None = None,
    ) -> list[tuple[str, str, dict, float]]:
        """
        Query by vector similarity.
        Returns list of (id, content, metadata, distance) tuples.
        """
        if self._collection is not None:
            try:
                kwargs = {
                    "query_embeddings": [query_vector.tolist()],
                    "n_results": min(n_results, self._collection.count() or 1),
                    "include": ["documents", "metadatas", "distances"],
                }
                if where:
                    kwargs["where"] = where

                results = self._collection.query(**kwargs)

                output = []
                for i, doc_id in enumerate(results["ids"][0]):
                    output.append(
                        (
                            doc_id,
                            results["documents"][0][i],
                            results["metadatas"][0][i],
                            results["distances"][0][i],
                        )
                    )
                return output
            except (RuntimeError, AttributeError, TypeError, ValueError) as e:
                record_degradation("vector_memory_engine", e)
                logger.error("ChromaDB query failed: %s", e)

        if self._sqlite_vectors is not None:
            try:
                rows = self._sqlite_vectors.query(
                    query_vector,
                    limit=n_results,
                    matches_metadata=lambda metadata: _metadata_matches_where(metadata, where),
                )
                return [
                    (row.id, row.content, row.metadata, row.distance)
                    for row in rows
                ]
            except _VECTOR_SQLITE_ERRORS as e:
                record_degradation("vector_memory_engine", e)
                logger.error("SQLite vector query failed: %s", e)

        # Last-resort process mirror search.
        if not self._fallback_vectors:
            return []

        scores = []
        for mem_id, vec in self._fallback_vectors.items():
            sim = EmbeddingEngine.cosine_similarity(query_vector, vec)
            scores.append((mem_id, sim))

        scores.sort(key=lambda x: x[1], reverse=True)

        results = []
        for mem_id, sim in scores[:n_results]:
            stored = self._fallback_store.get(mem_id, {})
            mem_data = stored.get("memory", {})
            meta = stored.get("metadata", {})
            results.append((mem_id, mem_data.get("content", ""), meta, 1.0 - sim))
        return results

    def count(self) -> int:
        if self._collection is not None:
            return self._collection.count()
        if self._sqlite_vectors is not None:
            return self._sqlite_vectors.count()
        return len(self._fallback_store)


# ─────────────────────────────────────────────────────────────────────────────
# Importance Scorer
# ─────────────────────────────────────────────────────────────────────────────


class ImportanceScorer:
    """
    Determines how important a memory is.

    Important memories are kept longer and retrieved with higher priority.
    Unimportant memories fade (but aren't deleted immediately — they're
    deprioritized in retrieval first).
    """

    def score(
        self,
        content: str,
        memory_type: str,
        emotional_valence: float = 0.0,
        emotional_arousal: float = 0.0,
        source: str = "conversation",
        explicitly_important: bool = False,
    ) -> float:
        """Calculate importance score for a memory."""
        score = 0.3  # Baseline

        # Memory type weights
        type_weights = {
            "insight": 0.8,
            "dream": 0.5,
            "semantic": 0.6,
            "episodic": 0.4,
            "self_play": 0.5,
            "correction": 0.9,  # User corrections are extremely important
            "conversation": 0.3,
        }
        score = type_weights.get(memory_type, 0.3)

        # Emotional intensity increases importance
        emotional_intensity = abs(emotional_valence) * 0.5 + emotional_arousal * 0.3
        score += emotional_intensity * 0.3

        # Content signals
        word_count = len(content.split())
        if word_count > 50:
            score += 0.1  # Substantive content

        important_keywords = [
            "remember",
            "important",
            "always",
            "never",
            "promise",
            "my name",
            "i am",
            "i feel",
            "i want",
            "i believe",
            "discovered",
            "realized",
            "understood",
            "solved",
        ]
        if any(k in content.lower() for k in important_keywords):
            score += 0.15

        if explicitly_important:
            score = max(score, 0.85)

        return float(np.clip(score, 0.0, 1.0))


# ─────────────────────────────────────────────────────────────────────────────
# Consolidation Engine — Memory Merging
# ─────────────────────────────────────────────────────────────────────────────


class ConsolidationEngine:
    """
    Periodically consolidates related memories.

    Similar to how sleep consolidates human memory:
    - Groups semantically similar memories
    - Merges them into a richer, generalized representation
    - This is how "insights" emerge from repeated experience

    Call consolidate() during Aura's sleep/idle cycle.
    """

    SIMILARITY_THRESHOLD = 0.85  # Memories above this are candidates for merging

    def __init__(self, vault: MemoryVault, embedding_engine: EmbeddingEngine):
        self.vault = vault
        self.embedder = embedding_engine

    async def consolidate(self, brain=None, max_merges: int = 5) -> int:
        """
        Run a consolidation pass.
        Returns number of memories consolidated.
        """
        if self.vault.count() < 10:
            return 0  # Not enough memories to consolidate

        logger.info("ConsolidationEngine: Starting memory consolidation pass")
        consolidated = 0

        # We can't easily get all memories for comparison without ChromaDB iteration
        # This is a simplified version that works with the available API
        # A full implementation would iterate collections in batches

        if brain and self.vault._collection is not None:
            try:
                # Get a sample of recent memories for consolidation
                recent = self.vault._collection.get(
                    limit=100, include=["documents", "metadatas", "embeddings"]
                )

                if not recent["ids"]:
                    return 0

                # Find clusters of similar memories
                ids = recent["ids"]
                docs = recent["documents"]
                embeddings = [np.array(e) for e in recent["embeddings"]]

                for i in range(len(ids)):
                    for j in range(i + 1, min(i + 10, len(ids))):
                        sim = EmbeddingEngine.cosine_similarity(embeddings[i], embeddings[j])
                        if sim > self.SIMILARITY_THRESHOLD and consolidated < max_merges:
                            # Merge these two memories into an insight
                            merged = await self._merge_memories(docs[i], docs[j], brain)
                            if merged:
                                consolidated += 1
                                logger.debug(
                                    "Consolidated memories:\n  A: %s...\n  B: %s...\n  → %s...",
                                    docs[i][:50],
                                    docs[j][:50],
                                    merged[:50],
                                )

            except (OSError, ConnectionError, TimeoutError) as e:
                record_degradation("vector_memory_engine", e)
                logger.error("Consolidation failed: %s", e)

        logger.info("Consolidation complete: %d memories merged", consolidated)
        return consolidated

    async def _merge_memories(self, content_a: str, content_b: str, brain) -> str | None:
        """Ask the LLM to synthesize two similar memories into a generalized insight."""
        if not brain:
            return None

        prompt = f"""Two related memories:
Memory A: {content_a[:200]}
Memory B: {content_b[:200]}

Synthesize these into a single, generalized insight or principle.
CRITICAL: Remove redundancies but DO NOT hallucinate or interpolate missing details.
Keep uncertainty and retain factual fidelity. Do not invent connections that are not explicitly present.
Be concise (1-2 sentences). Extract the universal pattern."""

        try:
            from core.brain.types import ThinkingMode

            result = await brain.think(prompt, mode=ThinkingMode.FAST, max_tokens=150)
            return result.content if hasattr(result, "content") else str(result)
        except (ImportError, AttributeError, RuntimeError) as exc:
            record_degradation("vector_memory_engine", exc)
            logger.debug("Memory merge failed: %s", exc)
            return None


# ─────────────────────────────────────────────────────────────────────────────
# Vector Memory Engine — Unified Interface
# ─────────────────────────────────────────────────────────────────────────────


class VectorMemoryEngine:
    """
    The complete memory system. This is what gets wired to the orchestrator.

    Usage:
        engine = VectorMemoryEngine()

        # Store
        await engine.store("User mentioned they love jazz music",
                          memory_type="episodic", importance=0.6)

        # Recall
        memories = await engine.recall("music preferences", limit=5)
        for m in memories:
            print(f"{m.relevance:.2f}: {m.memory.content[:80]}")
    """

    def __init__(self, db_path: str | None = None):
        from core.config import config
        from core.memory.embedding_runtime import acquire_shared_embedding_engine

        self.db_path = str(Path(db_path or config.paths.data_dir / "memory" / "vector_store"))
        self.embedder = acquire_shared_embedding_engine(f"vector-memory-engine:{id(self)}")
        self.vault = MemoryVault(self.db_path)
        self.scorer = ImportanceScorer()
        self.consolidator = ConsolidationEngine(self.vault, self.embedder)
        self._recent_memory_ids: list[str] = []  # For recency weighting
        self._closed = False

        # --- SPATIAL MEMORY LAYER ---
        # Map: (level, x, y) -> list of feature descriptions
        self._spatial_registry: dict[tuple[int, int, int], list[str]] = {}

        logger.info("VectorMemoryEngine initialized. Memories: %d", self.vault.count())

    def __enter__(self) -> "VectorMemoryEngine":
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    async def __aenter__(self) -> "VectorMemoryEngine":
        return self

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
        await self.on_stop_async()

    def close(self) -> None:
        """Release every storage and embedding resource owned by this engine."""
        if self._closed:
            return
        self._closed = True
        try:
            self.embedder.close()
        finally:
            self.vault.close()

    async def on_stop_async(self) -> None:
        await asyncio.to_thread(self.close)

    def _constitutional_runtime_live(self) -> bool:
        return (
            ServiceContainer.has("executive_core")
            or ServiceContainer.has("aura_kernel")
            or ServiceContainer.has("kernel_interface")
            or bool(getattr(ServiceContainer, "_registration_locked", False))
        )

    async def _approve_memory_write(
        self,
        content: str,
        *,
        memory_type: str,
        importance: float,
        source: str,
        tags: list[str] | None = None,
        return_decision: bool = False,
    ) -> bool | tuple[bool, Any]:
        try:
            from core.constitution import get_constitutional_core, unpack_governance_result

            approved, reason, decision = unpack_governance_result(
                await get_constitutional_core().approve_memory_write(
                    memory_type,
                    str(content or "")[:240],
                    source=source or "vector_memory_engine",
                    importance=max(0.0, min(1.0, float(importance or 0.0))),
                    metadata={"tags": list(tags or [])[:10]},
                    return_decision=True,
                )
            )
            if not approved:
                record_degraded_event(
                    "vector_memory_engine",
                    "memory_write_blocked",
                    detail=str(content or "")[:160],
                    severity="warning",
                    classification="background_degraded",
                    context={"reason": reason},
                )
            if return_decision:
                return approved, decision
            return approved
        except (ImportError, AttributeError, RuntimeError) as exc:
            record_degradation("vector_memory_engine", exc)
            if self._constitutional_runtime_live():
                record_degraded_event(
                    "vector_memory_engine",
                    "memory_write_gate_failed",
                    detail=str(content or "")[:160],
                    severity="warning",
                    classification="background_degraded",
                    context={"error": type(exc).__name__},
                    exc=exc,
                )
                raise  # Fail closed: reject memory write entirely
            logger.debug("VectorMemoryEngine constitutional gate unavailable: %s", exc)
            if return_decision:
                return False, None
            return False

    async def store(
        self,
        content: str,
        memory_type: str = "episodic",
        emotional_context: dict | None = None,
        importance: float | None = None,
        source: str = "conversation",
        tags: list[str] = None,
        explicitly_important: bool = False,
    ) -> str:
        """
        Store a new memory.
        Returns the memory ID.
        """
        if not content or not content.strip():
            return ""

        emotional_context = emotional_context or {}
        valence = emotional_context.get("valence", 0.0)
        arousal = emotional_context.get("arousal", 0.0)

        if importance is None:
            importance = self.scorer.score(
                content=content,
                memory_type=memory_type,
                emotional_valence=valence,
                emotional_arousal=arousal,
                source=source,
                explicitly_important=explicitly_important,
            )

        approved, governance_decision = await self._approve_memory_write(
            content,
            memory_type=memory_type,
            importance=importance,
            source=source,
            tags=tags,
            return_decision=True,
        )
        if not approved:
            return ""

        memory_id = hashlib.sha256(f"{content}{time.time()}".encode()).hexdigest()[:16]

        memory = Memory(
            id=memory_id,
            content=content,
            memory_type=memory_type,
            timestamp=time.time(),
            importance=importance,
            emotional_valence=valence,
            emotional_arousal=arousal,
            source=source,
            tags=tags or [],
        )

        # Embed and store
        vector = await asyncio.to_thread(self.embedder.embed, content)
        if governance_decision is not None:
            from core.governance_context import governed_scope

            async with governed_scope(governance_decision):
                self.vault.store(memory, vector)
        else:
            self.vault.store(memory, vector)

        # Track recency
        self._recent_memory_ids.append(memory_id)
        if len(self._recent_memory_ids) > 1000:
            self._recent_memory_ids = self._recent_memory_ids[-1000:]

        return memory_id

    # ------------------------------------------------------------------
    # Spatial Memory Methods
    # ------------------------------------------------------------------

    async def store_spatial(self, level: int, x: int, y: int, feature: str):
        """Store a feature at a specific spatial coordinate."""
        key = (level, x, y)
        if key not in self._spatial_registry:
            self._spatial_registry[key] = []

        if feature not in self._spatial_registry[key]:
            self._spatial_registry[key].append(feature)

        # Also store in episodic for semantic context
        await self.store(
            content=f"At level {level}, position ({x}, {y}), there is a {feature}.",
            memory_type="episodic",
            source="perception",
            tags=["spatial", f"level_{level}"],
        )

    async def recall_spatial(self, level: int, x: int, y: int) -> list[str]:
        """Recall what is at a specific spatial coordinate."""
        return self._spatial_registry.get((level, x, y), [])

    async def find_feature(self, feature_query: str) -> list[tuple[tuple[int, int, int], str]]:
        """Find the coordinates of a specific feature."""
        results = []
        query_lower = feature_query.lower()
        for coord, features in self._spatial_registry.items():
            for f in features:
                if query_lower in f.lower():
                    results.append((coord, f))
        return results

    async def recall(
        self,
        query: str,
        limit: int = 5,
        memory_type: str | None = None,
        min_importance: float = 0.0,
        recency_weight: float = 0.2,
    ) -> list[RecalledMemory]:
        """
        Retrieve memories by semantic similarity.

        Scoring = (relevance * 0.7) + (importance * 0.1) + (recency * recency_weight)

        Args:
            query: What to search for (embedded and compared semantically)
            limit: Number of memories to return
            memory_type: Filter by type (episodic, semantic, insight, etc.)
            min_importance: Filter by minimum importance
            recency_weight: How much to favor recent memories (0.0–0.5)
        """
        if not query:
            return []

        # Embed query
        query_vector = await asyncio.to_thread(self.embedder.embed, query)

        # Build filter
        where = {}
        if memory_type:
            where["memory_type"] = memory_type
        if min_importance > 0:
            where["importance"] = {"$gte": min_importance}

        # Query vault
        raw_results = self.vault.query(
            query_vector=query_vector,
            n_results=limit * 3,  # Get more, then re-rank
            where=where if where else None,
        )

        if not raw_results:
            return []

        # Re-rank with recency and importance
        recent_set = set(self._recent_memory_ids[-100:])

        recalled = []
        for mem_id, content, metadata, distance in raw_results:
            relevance = 1.0 - distance  # ChromaDB returns distance, not similarity
            importance = float(metadata.get("importance", 0.5))
            is_recent = mem_id in recent_set
            recency = 0.3 if is_recent else 0.0

            combined = (relevance * 0.7) + (importance * 0.1) + (recency * recency_weight)

            memory = Memory(
                id=mem_id,
                content=content,
                memory_type=metadata.get("memory_type", "unknown"),
                timestamp=float(metadata.get("timestamp", 0)),
                importance=importance,
                emotional_valence=float(metadata.get("emotional_valence", 0)),
                emotional_arousal=float(metadata.get("emotional_arousal", 0)),
                source=metadata.get("source", "unknown"),
                tags=json.loads(metadata.get("tags", "[]")),
                access_count=int(metadata.get("access_count", 0)),
            )

            recalled.append(
                RecalledMemory(
                    memory=memory,
                    relevance=relevance,
                    recency_weight=recency,
                    combined_score=combined,
                )
            )

        # Sort by combined score
        recalled.sort(key=lambda r: r.combined_score, reverse=True)
        return recalled[:limit]

    async def recall_formatted(self, query: str, limit: int = 5) -> str:
        """
        Recall and format memories as a context string for prompt injection.
        Drop-in replacement for old memory.retrieve() calls.
        """
        memories = await self.recall(query, limit=limit)
        if not memories:
            return ""

        lines = ["RELEVANT MEMORIES:"]
        for r in memories:
            age_s = time.time() - r.memory.timestamp
            age_str = f"{int(age_s / 3600)}h ago" if age_s < 86400 else f"{int(age_s / 86400)}d ago"
            lines.append(
                f"  [{r.memory.memory_type}, {age_str}, relevance={r.relevance:.2f}] "
                f"{r.memory.content[:150]}"
            )

        return "\n".join(lines)

    async def consolidate(self, brain=None) -> int:
        """Run memory consolidation (call from sleep/idle cycle)."""
        return await self.consolidator.consolidate(brain=brain)

    def get_status(self) -> dict[str, Any]:
        return {
            "total_memories": self.vault.count(),
            "recent_tracked": len(self._recent_memory_ids),
            "db_path": self.db_path,
        }


# ─────────────────────────────────────────────────────────────────────────────
# Registration
# ─────────────────────────────────────────────────────────────────────────────


def register_vector_memory(orchestrator=None) -> VectorMemoryEngine:
    """
    Wire to orchestrator in _init_memory or equivalent.

    Replaces:
        ServiceContainer.get("semantic_memory")
        ServiceContainer.get("vector_memory")
        ServiceContainer.get("episodic_memory")

    All now point to this engine.
    """
    from core.container import ServiceContainer

    engine = VectorMemoryEngine()
    ServiceContainer.register_instance("vector_memory_engine", engine)

    # Register legacy aliases so existing code doesn't break
    ServiceContainer.register_instance("semantic_memory", engine)
    ServiceContainer.register_instance("vector_memory", engine)

    logger.info("VectorMemoryEngine registered as primary memory system")
    return engine
