"""core/runtime/lockdep.py — runtime lock-order validation.

Clean-room adoption of the Linux kernel's `CONFIG_PROVE_LOCKING`
("lockdep") discipline.

The idea that makes lockdep worth more than every deadlock post-mortem
combined: **you do not have to observe the deadlock.** Lockdep watches the
*order* in which locks are taken and builds a dependency graph across the
whole process lifetime. The moment any execution takes lock B while
holding lock A, and any other execution has ever taken A while holding B,
it reports — even though the two orderings never actually raced. A latent
ABBA deadlock that needs a one-in-a-million interleaving is found on the
first run that exercises both paths in any order.

Aura needs this specifically. The runtime mixes `threading.Lock` (service
container, registries, caches), `asyncio.Lock` (lane admission, model
lifecycle), and cross-thread handoffs (`asyncio.to_thread`, the MLX
worker). The recorded incidents — a welfare deadlock, a 20-minute event
loop freeze on an on-loop fsync — are exactly the class lockdep catches
before it bites.

Four hazard classes are checked, all live, all cheap:

1. **Order inversion** (the classic): the acquisition-order graph would
   gain a cycle. Reported at the acquire that would close the cycle,
   naming the other call site that established the opposing edge.
2. **Sync lock held across an await**: a `threading.Lock` is held while
   the same task awaits an async primitive. On a single-threaded event
   loop this is a self-deadlock waiting for a second task to want the
   same lock — and, even when it does not deadlock, it blocks the loop.
3. **Self-deadlock**: a non-reentrant lock re-acquired by the same
   execution context.
4. **Loop-blocking hold**: a sync lock held past a deadline while the
   event loop thread owns it, which is the freeze signature.

Overhead is roughly 1.8µs per acquire/release against 90ns for a bare
``threading.Lock`` — about 20x. That number is stated because it decides
where this can be used: it is nothing for a lock taken thousands of times
a second, and it is real for one taken in a per-token inner loop. It was
97x until the call-site naming stopped going through
``traceback.extract_stack``, which resolved each frame's source line
through linecache to build a string that is discarded unless a splat
happens.

It is on by default and stays on in production — a validator that only
runs in test builds only finds the bugs tests already reach.

Usage
-----
Prefer the wrappers, which are drop-in for the stdlib primitives::

    from core.runtime.lockdep import checked_lock, checked_async_lock

    _CACHE_LOCK = checked_lock("probe_cache", rank=LockRank.LEAF)

    async def refresh():
        async with checked_async_lock("model_lane", rank=LockRank.LANE):
            ...

An already-constructed lock is adopted with :func:`instrument`. Code that
must run with no locks held (fsync, subprocess spawn, a blocking join)
asserts it with :func:`assert_no_locks_held`.
"""

from __future__ import annotations

import asyncio
import logging
import math
import sys
import threading
import time
import traceback
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any

from core.runtime.taint import TaintFlag, taint

logger = logging.getLogger("Aura.Lockdep")

#: The machine's wall clock, taken when this module loads. A splat is stamped
#: while the validator holds its own lock, and `time.time` is replaceable: the
#: Subject Core installs an experiment clock over it for a whole campaign. An
#: installed clock that takes a checked lock sent the stamp back into this
#: module under its own lock, and every thread that asked the time parked
#: behind it. Nothing that can install a clock loads before this module does,
#: because installing one needs a lock from here.
_wall_time = time.time

#: Basename of this module, for skipping our own frames when naming a call
#: site. Computed once; ``_site`` runs on every acquire.
_THIS_FILE = __file__.rsplit("/", 1)[-1]

#: Returns the running loop or None, where the public accessor raises.
#: Bound once because it is called on every acquire.
_get_running_loop = asyncio.events._get_running_loop

#: A sync lock held longer than this while the event loop thread owns it is
#: reported as a loop-blocking hold. 50ms is well past any legitimate
#: in-memory critical section and well under a user-perceptible stall.
LOOP_BLOCKING_HOLD_S = 0.05
# A hold whose thread CPU time is under this fraction of its wall time was
# spent waiting, not working. It is reported, at warning rather than error.
LOOP_HOLD_STARVED_FRACTION = 0.1
#: Below this share of a core a thread accrued nothing but the cost of the
#: call it is blocked in. A runnable thread the kernel is not scheduling
#: still gets its slice, a few percent at the least; a thread waiting on a
#: lock or a syscall gets microseconds. Between the two fractions a thread
#: is starved; under this one it is blocked.
LOOP_BLOCKED_CEILING_FRACTION = 0.01

#: Max distinct splats retained. Deadlock reports are deduplicated by
#: signature, so this bounds pathological churn, not real findings.
MAX_SPLATS = 256

#: How long an async lock acquisition may take before it is reported as a
#: splat and the wait gives up. Generous — a legitimate critical section
#: is milliseconds — but finite, because an unbounded acquire is exactly
#: the wedge this module exists to find.
ACQUIRE_BUDGET_S = 30.0

#: Locks where a blocking call inside the critical section is the design,
#: not an accident — mapped to the reason that was established before the
#: entry was made. Keyed by the name passed to :func:`checked_lock`.
#:
#: Two rules keep this from becoming a place to file inconvenient reports:
#:
#: 1. An entry suppresses only :func:`assert_no_locks_held`, which asks
#:    "should this blocking call be under *any* lock?". It does NOT
#:    suppress the loop-blocking-hold check, which measures what actually
#:    happened on the event loop thread. A sanction is a claim about
#:    intent; it is not a promise about latency, so the check that
#:    measures latency has to survive it. If a sanctioned lock is ever
#:    genuinely held past the budget on the loop thread, lockdep still
#:    reports it.
#: 2. The reason has to name the invariant that requires the hold. "It has
#:    always been this way" is not one. Every entry below was traced to
#:    the call sites that reach it before it was written down.
SANCTIONED_BLOCKING_LOCKS: dict[str, str] = {
    "audit_chain.lock": (
        "The fsync IS the commit step of a hash-chained append: read the "
        "predecessor hash, compute the entry hash, write the line, make it "
        "durable, then publish the new head. Moving the fsync outside the "
        "lock would let append() hand back an entry it calls committed "
        "while the serialising lock is already released and the next "
        "writer is assigning seq+1 against an undurable predecessor. Kept "
        "off the event loop by GhostLine.advance_async and, for receipts, "
        "by the emit path's own thread hop."
    ),
    "agency.projects.writes": (
        "Held from before one of her projects is changed until the line that "
        "keeps the change is written, which is its commit step. Released "
        "before that, two changes could be kept in the other order, and the "
        "last line for a project is what it is read back from. Where the line "
        "cannot be written, the change is put back before anybody else "
        "changes it. Only what changes a project takes it. What reads takes "
        "agency.projects, which is never held for a write, so no reader "
        "waits for the disk. Changes made from async code go through "
        "asyncio.to_thread (her_objectives.py, bettering_herself.py)."
    ),
    "agency.what_she_does_next.writer": (
        "Orders one decision journal from snapshot through durable replacement "
        "so the own-time and foreground workers cannot publish stale choices. "
        "Readers use a separate state lock, released before writing. The save "
        "entry point rejects a running event loop and both callers use workers."
    ),
    "agency.as_she_is_now.writer": (
        "Orders the snapshots and durable replacements of the shared state "
        "history. Foreground and own-time observations update under a separate "
        "state lock that is released before writes. Both live paths use workers "
        "and the save entry point rejects a running event loop."
    ),
    "agency.what_she_imagines.journal": (
        "Serializes the imagination workers' read-modify-write updates. A "
        "trial must durably keep its own prediction before it runs and update "
        "that same prediction afterward. Both callers run in worker threads. "
        "The journal lock is released during the trial."
    ),
    "core.autonomy.research_history": (
        "The same commit step as audit_chain.lock, for the research cycle's "
        "hash-chained history: read the head, compute the record's digest "
        "over its predecessor, append the line, make it durable, then publish "
        "the new head. Releasing before the fsync lets the next cycle chain "
        "onto a predecessor that is not yet on disk, and a history whose file "
        "order differs from its chain order fails its own reader. Off the "
        "loop on its one live path: ResearchCycle awaits the append through "
        "asyncio.to_thread (research_cycle.py, the cycle's completion)."
    ),
    "memory.session_pin_ledger": (
        "Held across one read, change and replace of the encrypted pin "
        "ledger, and the replace fsyncs: that is its commit step. Released "
        "before the write, a second pin could read the ledger without the "
        "first and replace the file over it, losing something a person "
        "asked her to keep. Off the loop on every path that reaches it: the "
        "chat route appends through asyncio.to_thread and recalls through "
        "its bounded executor call (interface/routes/chat_memory_state.py), "
        "and her recall by meaning reads the ledger without taking the lock "
        "(core/memory/what_she_was_asked_to_keep.py). LIVE 17 to 19 November "
        "2026 every pin tainted her runtime as a lock-order violation."
    ),
    "ghost_line.advance_lock": (
        "Wraps audit_chain.append_with_body for one frame, so it inherits "
        "the same commit point. It exists because the frame body and its "
        "chain entry must be assigned one sequence together — a periodic "
        "tick racing a substrate-change event is the case that desyncs "
        "bodies from the chain. Ghost._schedule_advance calls the "
        "synchronous path only when there is no running loop; with a loop "
        "it goes through advance_async, which hops to a thread."
    ),
    "vector_memory_engine.lifecycle_lock": (
        "Held across model-lane admission, which writes its ledger through "
        "the atomic writer and therefore fsyncs. The hold is what stops two "
        "threads each admitting a 0.5 GB embedding lane for the same "
        "engine, so it cannot be narrowed to exclude admission without "
        "reintroducing double admission. Off-loop on every path that "
        "reaches it: the async API goes through asyncio.to_thread, the RAG "
        "bridge through asyncio.to_thread(search, ...), the cache warm "
        "through its own SemanticRagWarm thread, and the lane "
        "evict/compensate callbacks through asyncio.to_thread."
    ),
    "core.persistence.a_versioned_store.self._io_lane": (
        "The lane exists to order one file's writes. A flush takes what is "
        "held, writes it atomically and makes it durable; releasing the lane "
        "before the fsync lets an older flush finish after a newer one and "
        "leave the older body on disk. State is under a separate lock that "
        "is never held across the write, so hold() never waits on the disk. "
        "The one live caller, what_she_invented.keep, runs through "
        "asyncio.to_thread from the autonomy conductor and from the end of a "
        "screen run, never on the loop."
    ),
    "voice.asr.lane": (
        "The same admission as vector_memory_engine.lifecycle_lock, for her "
        "voice mode's speech recognizer: held across model-lane admission, "
        "whose ledger write fsyncs, so two decodes cannot each admit the "
        "recognizer's lane. Off the loop on every path: decodes and warm-up "
        "run on executor threads (StreamingAsr), eviction and compensation "
        "through asyncio.to_thread."
    ),
    "voice.asr.usage": (
        "Held for a whole decode so the recognizer's weights cannot be evicted "
        "while it reads them; the lane's preemptible flag is set inside it, "
        "and that ledger write fsyncs. Released between them, an eviction "
        "could free the weights a decode is still using. Every decode runs on "
        "an executor thread, and eviction takes it without blocking."
    ),
    "voice.asr.warm": (
        "Makes warm-up single-flight: a warm decodes a second of silence, "
        "which admits the lane (voice.asr.lane) and fsyncs its ledger. "
        "Released early, two sessions opening together would each warm and "
        "admit. Warm-up runs on an executor thread (StreamingAsr.warm_up) or "
        "through asyncio.to_thread when the lane is compensated."
    ),
    "endogenous_pair_recorder.store": (
        "Rotation and append form one bounded corpus commit: releasing the lock "
        "between them lets concurrent turns rotate the same generation or append "
        "to the file another turn just retired. The live response hook awaits "
        "record_response_async, which moves the complete durable transaction to "
        "a worker thread; synchronous entry points mechanically refuse a running "
        "event loop."
    ),
}


class LockRank(IntEnum):
    """Optional declared nesting levels, mirroring lockdep's subclasses.

    When two locks both declare a rank, acquiring a lower-or-equal rank
    while holding a higher one is a violation *even if no cycle has been
    observed yet* — declared order is stronger evidence than observed
    order. Locks with rank UNRANKED fall back to pure cycle detection.
    """

    UNRANKED = 0
    #: Process-wide singletons and registries — taken first, held briefly.
    REGISTRY = 10
    #: Subsystem-level coordination (lanes, schedulers, supervisors).
    LANE = 20
    #: Per-resource state (a model handle, a connection, a session).
    RESOURCE = 30
    #: Innermost data structures. Nothing may be taken while holding one.
    LEAF = 40


@dataclass(frozen=True)
class Splat:
    """One lockdep report. Named after the kernel's term for the dump."""

    kind: str
    signature: str
    message: str
    held: tuple[str, ...]
    acquiring: str
    at: float
    stack: tuple[str, ...]
    context: str
    starved: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "signature": self.signature,
            "message": self.message,
            "held": list(self.held),
            "acquiring": self.acquiring,
            "at": self.at,
            "stack": list(self.stack),
            "context": self.context,
            "starved": self.starved,
        }


@dataclass(slots=True)
class _HeldLock:
    name: str
    rank: LockRank
    is_async: bool
    acquired_at: float
    thread_ident: int
    site: str
    acquired_cpu: float = 0.0
    #: The coroutine whose step reached this lock, when one did. The lock's
    #: own site names the line that takes it; a fix for a hold on the loop
    #: goes where the await is, which is usually several plain calls above.
    reached_from: str = ""
    #: The plain calls between that coroutine and the line that takes the
    #: lock, outermost first, as (file, line, function). Kept raw and named
    #: only when a hold is reported. LIVE 2026-11-06: "vector_memory_engine.encode
    #: ... reached from the coroutine inference_gate.py:10055" held the loop
    #: 57ms with 38ms on CPU, and nothing said which of the calls under that
    #: line encoded; it had happened before (387ms, 531ms, 20 September).
    chain: tuple[tuple[str, int, str], ...] = ()


#: How many plain calls a hold report names between its coroutine and its lock.
_CHAIN_DEPTH = 8
#: Of those, how many are the calls next to the coroutine; the rest are the calls next to the lock.
_CHAIN_OUTER = 3


@dataclass(slots=True)
class _ContextState:
    """Per-execution-context held-lock stack."""

    label: str
    held: list[_HeldLock] = field(default_factory=list)


class LockdepValidator:
    """The dependency graph and the four checks over it."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        # class -> set of classes that have been acquired while holding it
        self._edges: dict[str, set[str]] = {}
        # (before, after) -> the site that first established the edge
        self._edge_site: dict[tuple[str, str], str] = {}
        self._ranks: dict[str, LockRank] = {}
        self._contexts: dict[tuple[str, int], _ContextState] = {}
        self._splats: dict[str, Splat] = {}
        self._splat_counts: dict[str, int] = {}
        #: "operation@site" -> times a blocking call ran on the loop thread.
        self._blocking_on_loop: dict[str, int] = {}
        self._acquires = 0
        self._loop_thread_ident: int | None = None
        # Per-thread "already reporting" flag. Reporting logs, and a log
        # handler may acquire a checked lock; without this, that acquisition
        # would report again from inside the report.
        self._reporting = threading.local()

    # ── execution context identity ────────────────────────────────────
    @staticmethod
    def _context_key() -> tuple[str, int]:
        """Identify the execution context.

        Two coroutines interleave on one thread, so a task is its own
        context; plain threads key on their ident.

        ``asyncio.current_task()`` raises outside a loop, and raising plus
        catching costs more than the rest of this function — on every
        acquire, for the very common case of a plain worker thread. The
        private ``_get_running_loop`` returns None instead; it is the same
        C accessor ``get_running_loop`` raises on top of.
        """
        loop = _get_running_loop()
        if loop is not None:
            task = asyncio.current_task(loop)
            if task is not None:
                return ("task", id(task))
        return ("thread", threading.get_ident())

    @staticmethod
    def _context_label(key: tuple[str, int]) -> str:
        """Human name for a context. Only needed when a state is created or
        a splat is written, so it is not on the per-acquire path."""
        if key[0] == "task":
            task = asyncio.current_task() if _get_running_loop() is not None else None
            return f"task:{task.get_name()}" if task is not None else "task:<ended>"
        return f"thread:{threading.current_thread().name}"

    def note_loop_thread(self) -> None:
        """Record which thread runs the event loop, for hazard 4."""
        self._loop_thread_ident = threading.get_ident()

    @staticmethod
    def _site() -> str:
        """Nearest caller outside this module, as ``file.py:lineno``.

        This runs on every single acquire, so it walks frames directly
        rather than going through ``traceback.extract_stack``. That helper
        builds FrameSummary objects and resolves each frame's source line
        through linecache — file IO and cache lookups to produce text that
        is thrown away unless a splat happens. Measured at 8.1µs per
        acquire against 84ns for a bare ``threading.Lock``: 97x, which is
        a cost the codebase cannot pay once lockdep covers the hot caches
        and registries. Reading only ``f_lineno`` and ``co_filename``
        touches no source.
        """
        frame = sys._getframe(1)
        while frame is not None and frame.f_code.co_filename.endswith(_THIS_FILE):
            frame = frame.f_back
        if frame is None:
            return "<unknown>"
        return f"{frame.f_code.co_filename.rsplit('/', 1)[-1]}:{frame.f_lineno}"

    @staticmethod
    def _stack(limit: int = 12) -> tuple[str, ...]:
        frames = traceback.extract_stack(limit=limit + 4)
        return tuple(
            f"{f.filename.rsplit('/', 2)[-1]}:{f.lineno} in {f.name}"
            for f in frames
            if "lockdep.py" not in f.filename
        )[-limit:]

    # ── the checks ────────────────────────────────────────────────────
    def register(self, name: str, rank: LockRank) -> None:
        if rank is LockRank.UNRANKED:
            return
        with self._lock:
            prior = self._ranks.get(name)
            if prior is not None and prior != rank:
                raise ValueError(
                    f"lock {name!r} already declared with rank {prior.name}; "
                    f"refusing conflicting rank {rank.name} — a lock has one "
                    "position in the order"
                )
            self._ranks[name] = rank

    def _creates_cycle(self, new_edge_from: str, new_edge_to: str) -> list[str] | None:
        """Does adding from→to close a cycle? Returns the offending path."""
        if new_edge_from == new_edge_to:
            return [new_edge_from, new_edge_to]
        # A cycle exists iff `to` already reaches `from`.
        seen: set[str] = set()
        stack: list[tuple[str, list[str]]] = [(new_edge_to, [new_edge_to])]
        while stack:
            node, path = stack.pop()
            if node in seen:
                continue
            seen.add(node)
            for nxt in self._edges.get(node, ()):  # noqa: SIM118 — set default
                if nxt == new_edge_from:
                    return path + [nxt]
                stack.append((nxt, path + [nxt]))
        return None

    def on_acquire(
        self,
        name: str,
        *,
        rank: LockRank,
        is_async: bool,
        reentrant: bool,
    ) -> None:
        key = self._context_key()
        site = self._site()
        on_loop = self.on_the_loop_thread()
        entry = _HeldLock(
            name=name, rank=rank, is_async=is_async, acquired_at=0.0,
            thread_ident=threading.get_ident(), site=site,
            reached_from=_coroutine_above() if on_loop else "",
            chain=_calls_below_the_coroutine() if on_loop else (),
        )
        pending: list[Splat | None] = []

        with self._lock:
            self._acquires += 1
            state = self._contexts.get(key)
            if state is None:
                state = _ContextState(label=self._context_label(key))
                self._contexts[key] = state
            held = state.held
            label = state.label
            owned_reentry = reentrant and any(
                h.name == name and h.thread_ident == threading.get_ident() for h in held
            )

            # 3. self-deadlock on a non-reentrant lock
            if not reentrant and any(h.name == name for h in held):
                splat = self._splat_locked(
                    kind="self_deadlock",
                    signature=f"self:{name}",
                    message=(
                        f"non-reentrant lock {name!r} re-acquired by {label} "
                        f"at {site} while already held"
                    ),
                    held=held,
                    acquiring=name,
                    context=label,
                )
                pending.append(splat)

            # 2. sync lock held across an await
            if is_async:
                sync_held = [h for h in held if not h.is_async]
                if sync_held:
                    names = ", ".join(h.name for h in sync_held)
                    splat = self._splat_locked(
                        kind="sync_held_across_await",
                        signature=f"await:{names}->{name}",
                        message=(
                            f"{label} awaits async lock {name!r} at {site} while "
                            f"holding blocking lock(s) [{names}] taken at "
                            f"[{', '.join(h.site for h in sync_held)}] — the "
                            "blocking lock is held across a suspension point"
                        ),
                        held=held,
                        acquiring=name,
                        context=label,
                    )
                    pending.append(splat)

            for h in held:
                # An owned RLock cannot wait on another thread. Keep its depth
                # below, but do not invent a reverse dependency on inner locks.
                if owned_reentry:
                    break
                # 1a. declared rank inversion
                if (
                    h.rank is not LockRank.UNRANKED
                    and rank is not LockRank.UNRANKED
                    and rank <= h.rank
                    and h.name != name
                ):
                    splat = self._splat_locked(
                        kind="rank_inversion",
                        signature=f"rank:{h.name}->{name}",
                        message=(
                            f"lock {name!r} (rank {rank.name}) acquired at {site} "
                            f"while holding {h.name!r} (rank {h.rank.name}) taken "
                            f"at {h.site} — declared order requires strictly "
                            "increasing rank"
                        ),
                        held=held,
                        acquiring=name,
                        context=label,
                    )
                    pending.append(splat)

                # 1b. observed order inversion
                if h.name == name:
                    continue
                edge = (h.name, name)
                if name in self._edges.get(h.name, ()):  # already known-good order
                    continue
                cycle = self._creates_cycle(h.name, name)
                if cycle is not None:
                    opposing = self._edge_site.get((name, h.name), "<unknown site>")
                    splat = self._splat_locked(
                        kind="order_inversion",
                        signature="cycle:" + "->".join(sorted({*cycle, h.name, name})),
                        message=(
                            f"acquiring {name!r} while holding {h.name!r} at {site} "
                            f"closes the cycle {' -> '.join(cycle)}; the opposing "
                            f"order was established at {opposing}. This is an ABBA "
                            "deadlock that has not happened yet"
                        ),
                        held=held,
                        acquiring=name,
                        context=label,
                    )
                    pending.append(splat)
                self._edges.setdefault(h.name, set()).add(name)
                self._edge_site.setdefault(edge, site)

            held.append(entry)

        # Outside the lock on purpose — see _report_splats.
        self._report_splats(pending)
        # The real acquisition follows this preflight. Frame capture can
        # trigger a collection before the lock has even been attempted.
        entry.acquired_cpu = time.thread_time()
        entry.acquired_at = time.monotonic()

    def on_release(self, name: str, *, is_async: bool) -> None:
        key = self._context_key()
        now = time.monotonic()
        pending: list[Splat | None] = []
        with self._lock:
            state = self._contexts.get(key)
            if state is None:
                return
            label = state.label
            for idx in range(len(state.held) - 1, -1, -1):
                if state.held[idx].name == name:
                    entry = state.held.pop(idx)
                    break
            else:
                return
            if not state.held:
                self._contexts.pop(key, None)

            # 4. loop-blocking hold
            held_for = now - entry.acquired_at
            if (
                not is_async
                and held_for > LOOP_BLOCKING_HOLD_S
                and self._loop_thread_ident is not None
                and entry.thread_ident == self._loop_thread_ident
            ):
                # Wall time is what the loop lost; thread CPU time is what
                # the section itself did with it. A four-line dict read held
                # for 186ms with 1ms on CPU (2026-09-15, load average 33) is
                # the host descheduling the thread, or the GIL, not the
                # section — and the line says which so the two are never
                # chased as one.
                cpu_for = max(0.0, time.thread_time() - entry.acquired_cpu)
                starved = cpu_for < held_for * LOOP_HOLD_STARVED_FRACTION
                splat = self._splat_locked(
                    kind="loop_blocking_hold",
                    signature=f"{'starved_hold' if starved else 'hold'}:{name}@{entry.site}",
                    message=(
                        f"blocking lock {name!r} taken at {entry.site}"
                        + (
                            f", reached from {entry.reached_from},"
                            if entry.reached_from
                            else ""
                        )
                        + (
                            f" through {_chain_names(entry.chain)},"
                            if entry.chain and not starved
                            else ""
                        )
                        + f" was held "
                        f"{held_for * 1000:.0f}ms on the event loop thread "
                        f"({cpu_for * 1000:.0f}ms on CPU; limit "
                        f"{LOOP_BLOCKING_HOLD_S * 1000:.0f}ms) — "
                        + (
                            "the thread was off the CPU for most of the hold: "
                            "the host or the GIL, not the section"
                            if starved
                            else "the loop could not make progress for that window"
                        )
                    ),
                    held=state.held,
                    acquiring=name,
                    context=label,
                    starved=starved,
                )
                pending.append(splat)

        # Outside the lock on purpose — see _report_splats.
        self._report_splats(pending)

    # ── reporting ─────────────────────────────────────────────────────
    def _splat_locked(
        self,
        *,
        kind: str,
        signature: str,
        message: str,
        held: list[_HeldLock],
        acquiring: str,
        context: str,
        starved: bool = False,
    ) -> Splat | None:
        """Record a finding. Caller holds self._lock; nothing here may block.

        Returns the splat to report, or None when it is a duplicate or past
        the retention cap. Reporting is the caller's job, *after* releasing
        the lock — see :meth:`_report_splats`.
        """

        self._splat_counts[signature] = self._splat_counts.get(signature, 0) + 1
        if signature in self._splats:
            return None  # already reported; count is enough
        if len(self._splats) >= MAX_SPLATS:
            return None
        splat = Splat(
            kind=kind,
            signature=signature,
            message=message,
            held=tuple(h.name for h in held),
            acquiring=acquiring,
            at=_wall_time(),
            stack=self._stack(),
            context=context,
            starved=starved,
        )
        self._splats[signature] = splat
        return splat

    def _report_splats(self, pending: list[Splat | None]) -> None:
        """Log, taint, and record findings with ``self._lock`` released.

        This ran under the lock until 2026-08-03, when it wedged a live boot:
        ``logger.error`` reached a handler that lazily imported a module whose
        import took a checked lock, which re-entered ``on_acquire``, which
        waited for the very lock the reporting path was holding. A validator
        that deadlocks the process it is validating is worse than no
        validator, so reporting now happens outside the critical section and
        cannot re-enter it.

        The reentrancy flag covers the remaining hop: reporting may itself
        acquire checked locks, and those acquisitions are still *recorded* —
        they simply do not recurse into reporting.
        """

        findings = [splat for splat in pending if splat is not None]
        if not findings or getattr(self._reporting, "active", False):
            return
        self._reporting.active = True
        try:
            for splat in findings:
                if splat.starved:
                    # The section did nothing with the time; the host or the
                    # GIL took it. Said once, and not recorded as a
                    # degradation: the loop monitor already records the
                    # stall, and a second record for the same starvation
                    # fed the resilience engine's frustration (0.99, 2026-09-15)
                    # for something no subsystem did.
                    #
                    # At info for the same reason. A warning is a thing to fix,
                    # and there is no section here to fix: six of them in one
                    # boot on 2026-09-23, every one at 0 ms on CPU while a test
                    # suite and two other jobs had the host. The stall is the
                    # loop monitor's to report, and the hold stays in report().
                    logger.info("LOCKDEP %s: %s", splat.kind, splat.message)
                    continue
                logger.error("LOCKDEP %s: %s", splat.kind, splat.message)
                try:
                    taint(
                        TaintFlag.LOCK_ORDER,
                        f"{splat.kind}: {splat.message[:200]}",
                        subsystem="lockdep",
                    )
                except Exception:  # noqa: BLE001 — never let reporting break the lock
                    logger.debug("lockdep taint failed", exc_info=True)
                try:
                    from core.runtime.errors import record_degradation

                    record_degradation(
                        "lockdep",
                        RuntimeError(splat.message),
                        severity="warning",
                        action=f"recorded {splat.kind} splat; execution continued",
                        extra={
                            "kind": splat.kind,
                            "signature": splat.signature,
                            "held": list(splat.held),
                        },
                        enforce_failure_policy=False,
                    )
                except Exception:  # noqa: BLE001 — never let reporting break the lock
                    logger.debug("lockdep degradation record failed", exc_info=True)
        finally:
            self._reporting.active = False

    def splats(self) -> list[Splat]:
        with self._lock:
            return sorted(self._splats.values(), key=lambda s: s.at)

    def report(self) -> dict[str, Any]:
        with self._lock:
            edges = {k: sorted(v) for k, v in self._edges.items()}
            splats = [s.to_dict() for s in sorted(self._splats.values(), key=lambda s: s.at)]
            counts = dict(self._splat_counts)
            acquires = self._acquires
            ranks = {k: v.name for k, v in self._ranks.items()}
            live = {
                state.label: [h.name for h in state.held]
                for state in self._contexts.values()
                if state.held
            }
        for entry in splats:
            entry["occurrences"] = counts.get(entry["signature"], 1)
        return {
            # A starved hold stays listed, as evidence of what the host did,
            # and does not make the ordering unclean: the thread was off the
            # CPU and the section did nothing with the time.
            "clean": not [splat for splat in splats if not splat.get("starved")],
            "acquires_checked": acquires,
            "known_locks": sorted(set(edges) | set(ranks)),
            "declared_ranks": ranks,
            "order_edges": edges,
            "splats": splats,
            "currently_held": live,
            "blocking_on_loop": self.blocking_on_loop(),
        }

    def report_external(self, *, kind: str, signature: str, message: str, held: list[str]) -> None:
        """Record a hazard observed by a caller rather than by an acquire.

        Deduplicated by signature exactly like an internally detected splat,
        so a hot path (every fsync, every spawn) reports the first
        occurrence and then only counts.
        """
        key = self._context_key()
        label = self._context_label(key)
        with self._lock:
            self._splat_counts[signature] = self._splat_counts.get(signature, 0) + 1
            if signature in self._splats or len(self._splats) >= MAX_SPLATS:
                return
            self._splats[signature] = Splat(
                kind=kind,
                signature=signature,
                message=message,
                held=tuple(held),
                acquiring="(external)",
                at=_wall_time(),
                stack=self._stack(),
                context=label,
            )
        logger.error("LOCKDEP %s: %s", kind, message)
        taint(TaintFlag.LOCK_ORDER, f"{kind}: {message[:200]}", subsystem="lockdep")

    def note_blocking_on_loop(self, site: str, operation: str) -> bool:
        """Count a blocking call on the loop thread; True the first time for a site.

        Kept apart from the splats. A splat is a lock-order hazard and what
        "lockdep is clean" means; this is a slow thing on the wrong thread.
        """
        key = f"{operation}@{site}"
        with self._lock:
            seen = self._blocking_on_loop.get(key, 0)
            self._blocking_on_loop[key] = seen + 1
        return seen == 0

    def blocking_on_loop(self) -> dict[str, int]:
        with self._lock:
            return dict(self._blocking_on_loop)

    def on_the_loop_thread(self) -> bool:
        return (
            self._loop_thread_ident is not None
            and threading.get_ident() == self._loop_thread_ident
        )

    def already_reported(self, signature: str) -> bool:
        with self._lock:
            return signature in self._splats

    def held_names(self) -> list[str]:
        key = self._context_key()
        with self._lock:
            state = self._contexts.get(key)
            return [h.name for h in state.held] if state else []

    def reset_for_test(self) -> None:
        with self._lock:
            self._edges.clear()
            self._edge_site.clear()
            self._ranks.clear()
            self._contexts.clear()
            self._splats.clear()
            self._splat_counts.clear()
            self._blocking_on_loop.clear()
            self._acquires = 0
            # The loop-thread ident has to go too. A test that calls
            # note_loop_thread() to exercise hazard 4 otherwise leaves the
            # main thread marked as the event loop for the rest of the
            # process, and every later test that holds a checked lock for
            # 50ms on that thread splats for a loop that is not running.
            self._loop_thread_ident = None


_VALIDATOR = LockdepValidator()


def get_validator() -> LockdepValidator:
    return _VALIDATOR


class CheckedLock:
    """Drop-in for ``threading.Lock`` / ``threading.RLock`` with validation."""

    __slots__ = ("_lock", "_name", "_rank", "_reentrant")

    def __init__(self, name: str, *, rank: LockRank = LockRank.UNRANKED, reentrant: bool = False):
        self._name = name
        self._rank = rank
        self._reentrant = reentrant
        self._lock = threading.RLock() if reentrant else threading.Lock()
        _VALIDATOR.register(name, rank)

    @property
    def name(self) -> str:
        return self._name

    def acquire(self, blocking: bool = True, timeout: float = -1) -> bool:
        _VALIDATOR.on_acquire(
            self._name, rank=self._rank, is_async=False, reentrant=self._reentrant
        )
        acquired = self._lock.acquire(blocking, timeout)
        if not acquired:
            _VALIDATOR.on_release(self._name, is_async=False)
        return acquired

    def release(self) -> None:
        self._lock.release()
        _VALIDATOR.on_release(self._name, is_async=False)

    def __enter__(self) -> CheckedLock:
        self.acquire()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.release()

    def locked(self) -> bool:
        held = self._lock.acquire(blocking=False)
        if held:
            self._lock.release()
            return False
        return True

    def _is_owned(self) -> bool:
        # threading.Condition asks its lock this before wait()/notify(). A
        # probe acquire would be recorded by lockdep as an acquisition, so
        # the answer comes from the lock itself (reentrant locks only).
        return self.held_by_current_thread()

    def held_by_current_thread(self) -> bool:
        """True when *this* thread already owns the lock.

        Callers use it to refuse an inverted acquisition before it blocks,
        rather than discovering the inversion as a hang. Only a reentrant
        lock can answer: a plain ``threading.Lock`` records no owner.
        """

        owned = getattr(self._lock, "_is_owned", None)
        if owned is None:
            return False
        return bool(owned())


class CheckedAsyncLock:
    """Drop-in for ``asyncio.Lock`` with validation."""

    __slots__ = ("_budget_s", "_cross_loop", "_lock", "_name", "_rank")

    def __init__(
        self,
        name: str,
        *,
        rank: LockRank = LockRank.UNRANKED,
        budget_s: float = ACQUIRE_BUDGET_S,
        cross_loop: bool = False,
    ):
        self._name = name
        self._rank = rank
        self._budget_s = budget_s
        self._cross_loop = cross_loop
        self._lock = threading.Lock() if cross_loop else asyncio.Lock()
        _VALIDATOR.register(name, rank)

    @property
    def name(self) -> str:
        return self._name

    async def _acquire_shared(self) -> None:
        # The attempt runs on the caller's loop. Cancellation cannot leave a
        # worker waiting to take the mutex after the caller has gone away.
        while not self._lock.acquire(blocking=False):  # noqa: ASYNC110
            await asyncio.sleep(0.01)

    async def _acquire_within_budget(self) -> bool:
        """Acquire, bounded. Exceeding the budget IS the deadlock report.

        An unbounded ``await lock.acquire()`` is the wedge this module
        exists to find, so it would be incoherent for lockdep's own lock
        to contain one. A lock that cannot be taken within the budget is
        reported as a splat — with the holders named — and the timeout
        propagates rather than becoming an invisible stall.
        """
        _VALIDATOR.on_acquire(self._name, rank=self._rank, is_async=True, reentrant=False)
        try:
            acquire = self._acquire_shared() if self._cross_loop else self._lock.acquire()
            await asyncio.wait_for(acquire, timeout=self._budget_s)
        except TimeoutError:
            _VALIDATOR.on_release(self._name, is_async=True)
            held = _VALIDATOR.held_names()
            _VALIDATOR.report_external(
                kind="acquire_timeout",
                signature=f"acquire_timeout:{self._name}",
                message=(
                    f"async lock {self._name!r} could not be acquired within "
                    f"{self._budget_s:.0f}s. Either a holder is wedged, or this is "
                    f"the deadlock the order graph predicted. Held here: {held or 'nothing'}"
                ),
                held=held,
            )
            raise
        except BaseException:  # noqa: BLE001 — release bookkeeping precedes propagation
            _VALIDATOR.on_release(self._name, is_async=True)
            raise
        return True

    async def acquire(self) -> bool:
        return await self._acquire_within_budget()

    def release(self) -> None:
        self._lock.release()
        _VALIDATOR.on_release(self._name, is_async=True)

    async def __aenter__(self) -> CheckedAsyncLock:
        await self._acquire_within_budget()
        return self

    async def __aexit__(self, *exc: Any) -> None:
        self.release()

    def locked(self) -> bool:
        return self._lock.locked()


class CheckedSemaphore:
    """Drop-in for ``asyncio.Semaphore`` with a bounded acquire.

    A counting semaphore is NOT a mutex, and this deliberately does not pretend
    otherwise: it registers no lock ordering, because N simultaneous holders
    have no ordering to violate and feeding them to the ABBA validator would
    manufacture false cycles out of ordinary fan-out.

    What it does give is the property the raw primitive cannot: an acquire that
    is BOUNDED. `await semaphore.acquire()` with no timeout is exactly the
    silent wedge lockdep exists to surface — a fan-out limiter whose permits
    are never returned stalls forever and looks identical to slow work. Here it
    times out, and the timeout is reported rather than swallowed.
    """

    __slots__ = ("_budget_s", "_name", "_semaphore")

    def __init__(self, name: str, value: int = 1, *, budget_s: float = ACQUIRE_BUDGET_S):
        if value < 1:
            raise ValueError("semaphore value must be at least 1")
        self._name = str(name)
        self._budget_s = float(budget_s)
        self._semaphore = asyncio.Semaphore(value)

    @property
    def name(self) -> str:
        return self._name

    async def acquire(self) -> bool:
        try:
            await asyncio.wait_for(self._semaphore.acquire(), timeout=self._budget_s)
        except TimeoutError:
            _VALIDATOR.report_external(
                kind="semaphore_timeout",
                signature=f"semaphore:{self._name}",
                message=(
                    f"semaphore {self._name} not acquired within "
                    f"{self._budget_s:.1f}s; permits are being held longer "
                    "than the budget allows"
                ),
                held=[],
            )
            raise
        return True

    def release(self) -> None:
        self._semaphore.release()

    def locked(self) -> bool:
        return self._semaphore.locked()

    async def __aenter__(self) -> CheckedSemaphore:
        await self.acquire()
        return self

    async def __aexit__(self, *exc: Any) -> None:
        self.release()


class CheckedThreadSemaphore:
    """A ``threading.Semaphore`` whose acquire is bounded, for the same reason.

    The asyncio sibling above says why a counting semaphore registers no lock
    ordering. This one exists because the bounded lanes that run at boot are
    taken from threads, not from the loop: `AVersionedStore` lets four stores
    parse and migrate at once, and `with semaphore:` on the raw primitive waits
    forever if a permit is never returned. A boot that wedges there looks
    exactly like a boot that is merely slow.
    """

    __slots__ = ("_budget_s", "_name", "_semaphore")

    def __init__(self, name: str, value: int = 1, *, budget_s: float = ACQUIRE_BUDGET_S):
        if value < 1:
            raise ValueError("semaphore value must be at least 1")
        self._name = str(name)
        self._budget_s = float(budget_s)
        self._semaphore = threading.Semaphore(value)

    @property
    def name(self) -> str:
        return self._name

    def acquire(self, blocking: bool = True, timeout: float | None = None) -> bool:
        budget = self._budget_s if timeout is None else float(timeout)
        got = self._semaphore.acquire(blocking, budget if blocking else None)
        if not got and blocking:
            _VALIDATOR.report_external(
                kind="semaphore_timeout",
                signature=f"semaphore:{self._name}",
                message=(
                    f"semaphore {self._name} not acquired within "
                    f"{budget:.1f}s; permits are being held longer "
                    "than the budget allows"
                ),
                held=[],
            )
        return bool(got)

    def release(self) -> None:
        self._semaphore.release()

    def __enter__(self) -> CheckedThreadSemaphore:
        self.acquire()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.release()


class CheckedAsyncCondition:
    """An ``asyncio.Condition`` whose mutex is visible to lockdep.

    Condition waiters release and reacquire the same checked mutex, preserving
    lock ordering and the bounded reacquisition budget instead of introducing
    an untracked lock behind an otherwise governed critical section.
    """

    __slots__ = ("_condition", "_lock", "_name")

    def __init__(self, name: str, *, rank: LockRank = LockRank.UNRANKED) -> None:
        self._name = str(name)
        self._lock = CheckedAsyncLock(self._name, rank=rank)
        self._condition = asyncio.Condition(self._lock)

    async def __aenter__(self) -> CheckedAsyncCondition:
        await self._condition.__aenter__()
        return self

    async def __aexit__(self, *exc: Any) -> None:
        await self._condition.__aexit__(*exc)

    async def wait(self, *, timeout_s: float) -> bool:
        """Wait for a notify, with a budget the caller must name.

        The timeout is keyword-only and mandatory rather than defaulted. An
        unbounded `await condition.wait()` is the exact shape that wedges an
        event loop when the notifier dies, and lockdep is the worst place in
        the tree for that: it is the machinery that watches for wedges, and it
        has already wedged a boot once from inside its own reporting path.

        There is no default because any default I picked would be an invented
        constant, and a wrong one silently becomes the wedge budget for every
        future caller. The one production user of this class already wraps
        `wait_for` in an explicit `asyncio.wait_for` with a caller-supplied
        timeout; this makes the plain form obey the same rule instead of
        offering an unbounded alternative beside it.
        """
        budget = float(timeout_s)
        if not math.isfinite(budget) or budget <= 0:
            raise ValueError("timeout_s must be finite and positive")
        try:
            return await asyncio.wait_for(self._condition.wait(), timeout=budget)
        except TimeoutError:
            # Imported here, matching every other degradation site in this
            # module: core.runtime.errors imports back into the lockdep
            # surface, and a module-level import closes the cycle.
            from core.runtime.errors import record_degradation

            record_degradation(
                "lockdep",
                TimeoutError(
                    f"condition {self._name!r} was not notified within {budget}s"
                ),
                severity="warning",
                action="condition wait timed out; caller resumes without the notify",
            )
            raise

    async def wait_for(self, predicate: Callable[[], bool]) -> bool:
        return await self._condition.wait_for(predicate)

    def notify(self, n: int = 1) -> None:
        self._condition.notify(n)

    def notify_all(self) -> None:
        self._condition.notify_all()

    def locked(self) -> bool:
        return self._lock.locked()


def checked_semaphore(
    name: str, value: int = 1, *, budget_s: float = ACQUIRE_BUDGET_S
) -> CheckedSemaphore:
    return CheckedSemaphore(name, value, budget_s=budget_s)


def checked_thread_semaphore(
    name: str, value: int = 1, *, budget_s: float = ACQUIRE_BUDGET_S
) -> CheckedThreadSemaphore:
    return CheckedThreadSemaphore(name, value, budget_s=budget_s)


def checked_lock(
    name: str, *, rank: LockRank = LockRank.UNRANKED, reentrant: bool = False
) -> CheckedLock:
    return CheckedLock(name, rank=rank, reentrant=reentrant)


def checked_async_lock(
    name: str, *, rank: LockRank = LockRank.UNRANKED, cross_loop: bool = False,
) -> CheckedAsyncLock:
    return CheckedAsyncLock(name, rank=rank, cross_loop=cross_loop)


def checked_condition(
    name: str, *, rank: LockRank = LockRank.UNRANKED
) -> threading.Condition:
    """A ``threading.Condition`` whose mutex is a checked lock.

    Waiters release and reacquire the same checked mutex, so the wait shows
    up in lockdep like any other hold on it. The mutex is reentrant, as the
    one ``threading.Condition()`` makes for itself is: the condition asks
    its lock whether the calling thread owns it, and only an RLock knows.
    """
    return threading.Condition(CheckedLock(name, rank=rank, reentrant=True))


def checked_async_condition(
    name: str, *, rank: LockRank = LockRank.UNRANKED
) -> CheckedAsyncCondition:
    return CheckedAsyncCondition(name, rank=rank)


@contextmanager
def instrument(name: str, *, rank: LockRank = LockRank.UNRANKED) -> Iterator[None]:
    """Validate a critical section guarded by a lock this module does not own.

    Wrap the ``with existing_lock:`` body so the ordering is still recorded::

        with existing_lock, instrument("legacy_cache", rank=LockRank.LEAF):
            ...
    """
    _VALIDATOR.on_acquire(name, rank=rank, is_async=False, reentrant=False)
    try:
        yield
    finally:
        _VALIDATOR.on_release(name, is_async=False)


class LockHeldError(RuntimeError):
    """Raised by :func:`assert_no_locks_held` in strict callers."""


def assert_no_locks_held(operation: str, *, strict: bool = False) -> list[str]:
    """Guard a blocking operation that must never run under a lock.

    fsync, subprocess spawn, and thread joins are the recorded offenders.
    Returns the offending lock names (empty when clean); raises in strict
    mode, otherwise reports and lets the caller proceed.

    Locks in :data:`SANCTIONED_BLOCKING_LOCKS` are not offenders — the
    blocking call under them is the stated design — so they are filtered
    out of both the return value and the report. A section holding a
    sanctioned lock *and* an unsanctioned one still reports the
    unsanctioned one, which is the case worth catching: the sanction
    covers a named lock, never everything nested inside it.
    """
    held = _VALIDATOR.held_names()
    if not held:
        return []
    offenders = [name for name in held if name not in SANCTIONED_BLOCKING_LOCKS]
    if not offenders:
        # Every lock held here has a written, checked reason to be held.
        # The loop-blocking-hold check still watches these; see
        # SANCTIONED_BLOCKING_LOCKS.
        return []
    message = (
        f"{operation} attempted while holding {offenders} — a blocking operation "
        "under a lock is how the runtime freezes"
    )
    _VALIDATOR.report_external(
        kind="blocking_op_under_lock",
        signature=f"blocking:{operation}:{','.join(sorted(offenders))}",
        message=message,
        held=offenders,
    )
    if strict:
        raise LockHeldError(message)
    return offenders


#: inspect.CO_COROUTINE, without importing inspect into the lock path.
_CO_COROUTINE = 0x0080

#: Files whose frames are plumbing between a caller and a blocking call, so
#: the site a report names is the caller that chose to block.
_PLUMBING = (
    "core/runtime/atomic_writer.py",
    "core/runtime/file_write_gateway.py",
    "core/runtime/lockdep.py",
    "core/runtime/pressure_stall.py",
    "contextlib.py",
)


def _coroutine_above() -> str:
    """The coroutine whose step reached this call, if one did.

    Named where a fix goes. Lockdep's own site is the line that TAKES the
    lock, and for a hold on the loop that line is usually a plain function
    several calls below the await. LIVE 2026-09-20: 'vector_memory_engine.encode
    taken at vector_memory_engine.py:497' held the loop 387ms with 87ms on
    CPU, and the line said nothing about which turn reached it.
    """
    frame = sys._getframe(2)
    while frame is not None and frame.f_code.co_filename.endswith(_PLUMBING):
        frame = frame.f_back
    coroutine = frame
    while coroutine is not None and not coroutine.f_code.co_flags & _CO_COROUTINE:
        coroutine = coroutine.f_back
    if coroutine is not None:
        return f"the coroutine {_frame_name(coroutine)}"
    # Nothing on the loop thread awaited this. A callback scheduled with
    # call_soon or call_later reaches the same lock with no coroutine over it,
    # and "" left the splat with only the line that takes the lock. LIVE
    # 2026-09-20: 'vector_memory_engine.encode' held the loop for 531ms, five
    # times, and every report named the same leaf and nothing that called it.
    # The caller is the last frame of ours before the loop's own machinery
    # takes over — walking past that reaches whatever started the loop.
    callback = frame
    walk = frame
    while walk is not None and not walk.f_code.co_filename.endswith(_ASYNCIO_PLUMBING):
        callback = walk
        walk = walk.f_back
    if callback is None or callback is frame:
        return ""
    return f"{_frame_name(callback)}, with no coroutine over it"


#: The loop's own machinery. A frame in here is asyncio running somebody
#: else's callback, not the caller a fix belongs to.
_ASYNCIO_PLUMBING = (
    "asyncio/base_events.py",
    "asyncio/events.py",
    "asyncio/runners.py",
    "asyncio/tasks.py",
    "threading.py",
)


def _calls_below_the_coroutine() -> tuple[tuple[str, int, str], ...]:
    """The plain calls from the coroutine down to the lock's site, outermost first.

    Where there are more than _CHAIN_DEPTH, the first _CHAIN_OUTER and the last
    of them are kept, with a ("", n, "") between that says how many were left
    out. The calls next to the lock say who took it. LIVE 28 November 2026 a
    boot held the loop 2290 ms on 'english_grammar.parser', and the report kept
    the eight calls under the coroutine, ending in authorize_belief_update_sync,
    so it did not say who wanted English parsed.

    Raw tuples, not names: this runs on every acquisition on the loop thread,
    and a name is only wanted when a hold is reported.
    """
    frame = sys._getframe(2)
    while frame is not None and frame.f_code.co_filename.endswith(_PLUMBING):
        frame = frame.f_back
    calls: list[tuple[str, int, str]] = []
    while frame is not None and not frame.f_code.co_flags & _CO_COROUTINE:
        code = frame.f_code
        calls.append((code.co_filename, frame.f_lineno, code.co_name))
        frame = frame.f_back
    if frame is None:
        # No coroutine over it; _coroutine_above names the callback instead.
        return ()
    if len(calls) <= 1:
        return ()
    calls.reverse()
    if len(calls) <= _CHAIN_DEPTH:
        return tuple(calls)
    nearest_the_lock = _CHAIN_DEPTH - _CHAIN_OUTER
    left_out = len(calls) - _CHAIN_DEPTH
    return (*calls[:_CHAIN_OUTER], ("", left_out, ""), *calls[-nearest_the_lock:])


def _chain_names(chain: tuple[tuple[str, int, str], ...]) -> str:
    return " → ".join(
        f"({line} calls)" if not path else f"{path.rsplit('/', 1)[-1]}:{line} in {name}"
        for path, line, name in chain
    )


def _frame_name(frame: Any) -> str:
    return (
        f"{frame.f_code.co_filename.rsplit('/', 1)[-1]}:{frame.f_lineno} "
        f"in {frame.f_code.co_name}"
    )


def report_blocking_on_loop(operation: str) -> bool:
    """Name a blocking call made on the event loop thread, once per call site.

    The async-write ratchet reads source and so sees a write only where it
    sits inside an ``async def``. A synchronous save reached from async code
    is invisible to it and shows up only as a stall capture. LIVE
    2026-09-19: a choice was saved with an fsync on the loop thread, from an
    ``async def`` three synchronous calls away. Reports and returns True when
    this is the loop thread; never raises.
    """
    if not _VALIDATOR.on_the_loop_thread() or _get_running_loop() is None:
        # The thread that ran the loop keeps its mark after the loop stops:
        # an atexit save on it waits on nobody.
        return False
    frame = sys._getframe(1)
    while frame is not None and frame.f_code.co_filename.endswith(_PLUMBING):
        frame = frame.f_back
    site = (
        f"{frame.f_code.co_filename.rsplit('/', 1)[-1]}:{frame.f_lineno} in {frame.f_code.co_name}"
        if frame is not None
        else "<unknown>"
    )
    # The coroutine whose step made the call is where a fix usually goes: the
    # writer is often a plain function several calls below it.
    coroutine = frame
    while coroutine is not None and not coroutine.f_code.co_flags & _CO_COROUTINE:
        coroutine = coroutine.f_back
    reached_from = (
        f"{coroutine.f_code.co_filename.rsplit('/', 1)[-1]}:{coroutine.f_lineno} "
        f"in {coroutine.f_code.co_name}"
        if coroutine is not None and coroutine is not frame
        else ""
    )
    if _VALIDATOR.note_blocking_on_loop(site, operation):
        logger.warning(
            "%s on the event loop thread from %s%s — every task waits on the disk "
            "for as long as it takes; said once per place",
            operation,
            site,
            f", reached from the coroutine {reached_from}" if reached_from else "",
        )
    return True


def lockdep_report() -> dict[str, Any]:
    return _VALIDATOR.report()


def lockdep_clean() -> bool:
    """No finding against a section. A starved hold is the host's, not one."""
    return not [splat for splat in _VALIDATOR.splats() if not splat.starved]


def note_event_loop_thread() -> None:
    """Called once from the runtime boot path on the loop thread."""
    _VALIDATOR.note_loop_thread()


def reset_lockdep_for_test() -> None:
    _VALIDATOR.reset_for_test()


__all__ = [
    "LOOP_BLOCKING_HOLD_S",
    "SANCTIONED_BLOCKING_LOCKS",
    "CheckedAsyncCondition",
    "CheckedAsyncLock",
    "CheckedLock",
    "CheckedSemaphore",
    "LockHeldError",
    "LockRank",
    "LockdepValidator",
    "Splat",
    "assert_no_locks_held",
    "checked_async_condition",
    "checked_async_lock",
    "checked_condition",
    "checked_lock",
    "checked_semaphore",
    "checked_thread_semaphore",
    "get_validator",
    "instrument",
    "lockdep_clean",
    "lockdep_report",
    "note_event_loop_thread",
    "report_blocking_on_loop",
    "reset_lockdep_for_test",
]
