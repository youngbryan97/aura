"""Outcome Ledger — long-horizon credit assignment over delayed receipts.

OutcomeLearner already records outcomes, but it records them *at action time*, with the
result already known. Real credit assignment over a long horizon needs the opposite shape:
when the agent acts, it commits an *expectation* and notes which policy / memory / tool
contributed; the true outcome may not be observable until much later (a goal completes, a
reply lands, a tool's effect is verified). Only then can you compare expected vs observed,
measure the delay, and push credit back to the sources that earned it.

This ledger models exactly that lifecycle:

    receipt_id = ledger.open(action, expected, sources=[...])     # commit an expectation
    ...                                                            # (seconds → sessions later)
    ledger.resolve(receipt_id, observed=0.9)                      # the real outcome arrives

On resolve it computes ``delay``, ``prediction_error = observed - expected`` and a
success flag, then distributes credit to each contributing source (weighted by its share)
into the shared CreditAssignmentSystem, and records the outcome in the OutcomeLearner.
Receipts persist in SQLite (WAL), so an action opened in one session can be resolved — or
swept past its horizon — in another. That persistence is what makes the horizon genuinely
long instead of in-process-only.

An expired receipt records that the observation window ended. It remains in the journal
and counts against observation coverage. Only measured outcomes train the learner,
affect source credit, or contribute to calibration statistics.

Sources are the seam the critique asked for: credit flows back to *policy*, *memory*, and
*tool* references, so the systems that produced a good (or bad) action are the ones whose
standing moves.
"""
from __future__ import annotations

import asyncio
import json
import logging
import math
import sqlite3
import threading
import time
import uuid
from dataclasses import dataclass, field, replace
from itertools import islice
from numbers import Real
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from core.config import config
from core.runtime.errors import record_degradation
from core.runtime.executors import submit_blocking_io
from core.runtime.lockdep import LockRank, checked_condition
from core.runtime.sqlite_support import connecting
from core.verify.invariants import invariant

logger = logging.getLogger("Cognition.OutcomeLedger")


def _flush_at_shutdown(flush: Callable[[], Any], *, name: str) -> bool:
    """Ask the shutdown coordinator to run ``flush`` before the process leaves.

    Rows written from the event loop go to a daemon writer thread, and every
    exit path leaves through the finalizer's ``os._exit``, which does not wait
    for daemon threads, so whatever was still queued was lost.
    ``memory_commit`` runs before state is vaulted and actors stop.
    """
    try:
        from core.runtime.shutdown_coordinator import get_shutdown_coordinator

        get_shutdown_coordinator().register(flush, phase="memory_commit", name=name)
        return True
    # not a failure: teardown already started, or there is no coordinator in
    # this process; the writer thread keeps draining either way.
    except (ImportError, RuntimeError, TypeError, ValueError) as exc:
        logger.debug("%s: no shutdown flush registered (%s: %s)", name, type(exc).__name__, exc)
        return False


#: Identical (category, action, context) opens inside this window fold into the still-
#: pending original instead of creating another row. Five minutes is long
#: enough to absorb a stuck loop and short enough that genuinely repeated work
#: an hour apart is still recorded separately.
_DEFAULT_COLLAPSE_WINDOW_S = 300.0


def _clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    if not math.isfinite(x):
        raise ValueError("outcome value must be finite")
    return lo if x < lo else hi if x > hi else x


@dataclass
class CreditSource:
    """A contributor to an action, to receive credit when the outcome lands."""

    kind: str          # "policy" | "memory" | "tool" | "plan" | "strategy" | ...
    ref: str           # identifier: policy name, memory id, tool name, ...
    weight: float = 1.0  # relative contribution share (normalized at resolve time)

    def as_dict(self) -> Dict[str, Any]:
        return {"kind": self.kind, "ref": self.ref, "weight": self.weight}


@dataclass
class OutcomeReceipt:
    receipt_id: str
    action: str
    category: str
    expected: float
    sources: List[CreditSource]
    opened_at: float
    horizon_s: float
    context: Dict[str, Any] = field(default_factory=dict)
    observed: Optional[float] = None
    resolved_at: Optional[float] = None
    status: str = "pending"          # pending | resolved | expired
    prediction_error: Optional[float] = None
    #: How ``observed`` was arrived at. ``"measured"`` means somebody actually
    #: looked. ``"unobserved"`` means the horizon passed. Its placeholder value
    #: remains for older readers.
    observation: str = "measured"
    #: How many identical opens folded into this receipt. This is request
    #: frequency, not the number of independently measured outcomes.
    repeat_count: int = 1

    @property
    def delay(self) -> Optional[float]:
        return None if self.resolved_at is None else self.resolved_at - self.opened_at

    def as_dict(self) -> Dict[str, Any]:
        return {
            "receipt_id": self.receipt_id,
            "action": self.action,
            "category": self.category,
            "expected": self.expected,
            "sources": [s.as_dict() for s in self.sources],
            "opened_at": self.opened_at,
            "horizon_s": self.horizon_s,
            "context": self.context,
            "observed": self.observed,
            "resolved_at": self.resolved_at,
            "status": self.status,
            "prediction_error": self.prediction_error,
            "observation": self.observation,
            "repeat_count": self.repeat_count,
            "delay": self.delay,
        }

    @property
    def is_evidence(self) -> bool:
        """True when this receipt may be used as a training label or a statistic."""
        return (
            self.status == "resolved"
            and self.observation == "measured"
            and isinstance(self.observed, (int, float))
            and math.isfinite(self.observed)
            and 0.0 <= self.observed <= 1.0
        )


@invariant("outcome.measured_learning_evidence", scope="cognition",
           owner="core/cognition/outcome_ledger.py", observational=False)
def _measured_learning_evidence() -> tuple:
    """Expiry and incomplete observations cannot serve as training labels."""
    receipt = OutcomeReceipt("probe", "action", "probe", 0.5, [], 0.0, 1.0)
    assert not receipt.is_evidence
    receipt.observed = 0.0
    receipt.status = "expired"
    receipt.observation = "unobserved"
    assert not receipt.is_evidence
    receipt.status = "resolved"
    receipt.observation = "measured"
    assert receipt.is_evidence
    receipt.observed = float("nan")
    assert not receipt.is_evidence
    return ()


def _on_a_running_loop() -> bool:
    try:
        asyncio.get_running_loop()
    # not a failure: off a loop there is no loop to report.
    except RuntimeError:
        return False
    return True


class OutcomeLedger:
    """Delayed-receipt credit assignment with persistence and expectation calibration."""

    MAX_PENDING_LOAD = 5000

    def __init__(self, db_path: Optional[str] = None, default_horizon_s: float = 3600.0) -> None:
        self._db_path = db_path or str(config.paths.home_dir / "data/outcome_ledger.db")
        Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._default_horizon = default_horizon_s
        self._pending: Dict[str, OutcomeReceipt] = {}
        self._calib_err_sum = 0.0
        self._calib_n = 0
        self._unobserved_n = 0
        self._collapsed_opens = 0
        self._collapse_window = _DEFAULT_COLLAPSE_WINDOW_S
        self._open_index: dict[tuple[str, str, str], tuple[str, float]] = {}
        self._resolution_observers: List[Callable[[OutcomeReceipt], None]] = []
        self._pending_db_count = 0
        self._startup_expired_count = 0
        self._pending_load_truncated = False
        # Rows wait here for the writer thread. A receipt is durable
        # bookkeeping about a decision already taken in memory, so the
        # INSERT does not have to happen on the caller's thread — and on
        # 2026-09-15 it happened on the loop thread for 5.5s (stall dump:
        # initiative arbiter -> preference learner -> open -> _persist).
        self._outstanding_rows: dict[str, tuple[Any, ...]] = {}
        self._writes_cv = checked_condition("outcome_ledger.writes", rank=LockRank.LEAF)
        self._writer: threading.Thread | None = None
        self._init_schema()
        self._load_pending()

    # ── persistence ──────────────────────────────────────────────────────

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self._db_path, timeout=5.0)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        return conn

    def _init_schema(self) -> None:
        try:
            with connecting(self._connect()) as conn:
                conn.execute(
                    """CREATE TABLE IF NOT EXISTS outcome_receipts (
                        receipt_id TEXT PRIMARY KEY,
                        action TEXT NOT NULL,
                        category TEXT NOT NULL,
                        expected REAL NOT NULL,
                        sources_json TEXT NOT NULL,
                        opened_at REAL NOT NULL,
                        horizon_s REAL NOT NULL,
                        context_json TEXT,
                        observed REAL,
                        resolved_at REAL,
                        status TEXT NOT NULL,
                        prediction_error REAL
                    )"""
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_receipts_status ON outcome_receipts(status)"
                )
                columns = {
                    row[1] for row in conn.execute("PRAGMA table_info(outcome_receipts)").fetchall()
                }
                if "repeat_count" not in columns:
                    # repeat_count has been a dataclass field since collapsing
                    # was added, incremented in memory and never persisted, so
                    # every restart forgot how many opens had folded into a
                    # receipt and any query naming the column failed outright.
                    conn.execute(
                        "ALTER TABLE outcome_receipts ADD COLUMN repeat_count "
                        "INTEGER NOT NULL DEFAULT 1"
                    )
                    logger.info("outcome_ledger: added missing repeat_count column")
                if "observation" not in columns:
                    # Backfill honestly: every historical 'expired' row is an
                    # assumed zero, not a measurement, and there are a million
                    # of them. Marking them retroactively is the difference
                    # between a corpus that teaches and one that misleads.
                    conn.execute(
                        "ALTER TABLE outcome_receipts ADD COLUMN observation TEXT "
                        "NOT NULL DEFAULT 'measured'"
                    )
                    migrated = conn.execute(
                        "UPDATE outcome_receipts SET observation = 'unobserved' "
                        "WHERE status = 'expired'"
                    ).rowcount
                    logger.info(
                        "[OutcomeLedger] marked %d expired receipts as unobserved "
                        "(assumed zeros, not measurements)", int(migrated or 0),
                    )
                conn.commit()
        except (sqlite3.Error, OSError) as e:
            record_degradation("outcome_ledger", e)

    _INSERT_SQL = (
        "INSERT INTO outcome_receipts "
        "(receipt_id, action, category, expected, sources_json, opened_at, "
        "horizon_s, context_json, observed, resolved_at, status, "
        "prediction_error, observation, repeat_count) "
        "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?) "
        "ON CONFLICT(receipt_id) DO UPDATE SET "
        "repeat_count = MAX(outcome_receipts.repeat_count, excluded.repeat_count) "
        "WHERE outcome_receipts.status = 'pending' AND excluded.status = 'pending'"
    )

    @staticmethod
    def _row_of(r: OutcomeReceipt) -> tuple[Any, ...]:
        return (
            r.receipt_id, r.action, r.category, r.expected,
            json.dumps([s.as_dict() for s in r.sources]),
            r.opened_at, r.horizon_s, json.dumps(r.context or {}),
            r.observed, r.resolved_at, r.status, r.prediction_error,
            r.observation, r.repeat_count,
        )

    def _persist(self, r: OutcomeReceipt) -> None:
        """Give the writer the receipt's latest pending snapshot."""
        with self._lock:
            row = self._row_of(r)
            with self._writes_cv:
                self._outstanding_rows[r.receipt_id] = row
                self._writes_cv.notify_all()
        self._ensure_writer()
        if not _on_a_running_loop():
            self._flush_writes(receipt_id=r.receipt_id)

    def _write_rows(self, rows: list[tuple[Any, ...]]) -> None:
        with connecting(self._connect()) as conn:
            conn.executemany(self._INSERT_SQL, rows)
            conn.commit()

    def _ensure_writer(self) -> None:
        with self._writes_cv:
            if self._writer is not None and self._writer.is_alive():
                return
            self._writer = threading.Thread(
                target=self._drain_writes, name="outcome-ledger-writer", daemon=True
            )
            self._writer.start()
            register = not getattr(self, "_flush_registered", False)
            self._flush_registered = True
        if register:
            _flush_at_shutdown(self._flush_writes, name="outcome_ledger")

    def _drain_writes(self) -> None:
        previously_failed = False
        while True:
            with self._writes_cv:
                if not self._writes_cv.wait_for(lambda: self._outstanding_rows, timeout=30.0):
                    self._writer = None
                    return
                batch = list(islice(self._outstanding_rows.items(), 256))
            try:
                self._write_rows([row for _, row in batch])
            except (sqlite3.Error, OSError) as exc:
                if not previously_failed:
                    record_degradation(
                        "outcome_ledger", exc, action="retained pending receipt writes for another attempt",
                    )
                previously_failed = True
                time.sleep(0.25)
                continue
            previously_failed = False
            with self._writes_cv:
                for key, row in batch:
                    if self._outstanding_rows.get(key) is row:
                        del self._outstanding_rows[key]
                self._writes_cv.notify_all()

    def _flush_writes(self, timeout_s: float = 10.0, *, receipt_id: str | None = None) -> bool:
        """Wait for durable publication within the caller's wait budget."""
        def drained() -> bool:
            rows = self._outstanding_rows
            return not rows if receipt_id is None else receipt_id not in rows

        with self._writes_cv:
            if drained():
                return True
            if threading.current_thread() is self._writer:
                return False
        self._ensure_writer()
        with self._writes_cv:
            return self._writes_cv.wait_for(drained, timeout=timeout_s)

    def _load_pending(self) -> None:
        try:
            now = time.time()
            with connecting(self._connect()) as conn:
                conn.execute("BEGIN IMMEDIATE")
                expired = conn.execute(
                    "UPDATE outcome_receipts "
                    "SET observed = 0.0, resolved_at = ?, status = 'expired', "
                    "prediction_error = NULL, observation = 'unobserved' "
                    "WHERE status = 'pending' AND (? - opened_at) >= horizon_s",
                    (now, now),
                ).rowcount
                # Reload evidence from the same snapshot that retired the
                # expired receipts. Restarting does not erase the measured
                # errors or turn an unobserved outcome into a negative label.
                measured, absolute_error = conn.execute(
                    "SELECT COUNT(*), COALESCE(SUM(ABS(observed - expected)), 0.0) "
                    "FROM outcome_receipts WHERE status = 'resolved' AND observation = 'measured' "
                    "AND observed BETWEEN 0 AND 1 AND expected BETWEEN 0 AND 1",
                ).fetchone()
                unobserved = conn.execute(
                    "SELECT COUNT(*) FROM outcome_receipts WHERE status = 'expired'",
                ).fetchone()[0]
                pending_count = int(
                    conn.execute(
                        "SELECT COUNT(*) FROM outcome_receipts WHERE status = 'pending'"
                    ).fetchone()[0]
                    or 0
                )
                limit = max(1, int(self.MAX_PENDING_LOAD))
                rows = conn.execute(
                    "SELECT receipt_id, action, category, expected, sources_json, opened_at, "
                    "horizon_s, context_json, repeat_count FROM outcome_receipts "
                    "WHERE status = 'pending' ORDER BY opened_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
                conn.commit()
            self._startup_expired_count = int(expired or 0)
            self._calib_n, self._calib_err_sum = measured, absolute_error
            self._unobserved_n = unobserved
            self._pending_db_count = pending_count
            self._pending_load_truncated = self._pending_db_count > len(rows)
            for rid, action, cat, exp, sj, opened, horizon, cj, repeat_count in rows:
                sources = [CreditSource(**s) for s in json.loads(sj or "[]")]
                receipt = OutcomeReceipt(
                    receipt_id=rid, action=action, category=cat, expected=exp,
                    sources=sources, opened_at=opened, horizon_s=horizon,
                    context=json.loads(cj or "{}"), repeat_count=max(1, int(repeat_count or 1)),
                )
                self._pending[rid] = receipt
                self._open_index[
                    (cat, action, self._collapse_context_key(receipt.context))
                ] = (rid, opened)
            if self._startup_expired_count:
                logger.info(
                    "[OutcomeLedger] expired %d stale pending receipts during startup compaction",
                    self._startup_expired_count,
                )
            if self._pending:
                suffix = (
                    f" (loaded newest {len(self._pending)} of {self._pending_db_count})"
                    if self._pending_load_truncated
                    else ""
                )
                logger.info("[OutcomeLedger] recovered %d pending receipts%s", len(self._pending), suffix)
        except (sqlite3.Error, OSError, ValueError) as e:
            record_degradation("outcome_ledger", e)

    def _hydrate_receipt_row(self, row: tuple[Any, ...]) -> OutcomeReceipt:
        rid, action, cat, exp, sj, opened, horizon, cj, repeat_count = row
        sources = [CreditSource(**s) for s in json.loads(sj or "[]")]
        return OutcomeReceipt(
            receipt_id=rid,
            action=action,
            category=cat,
            expected=exp,
            sources=sources,
            opened_at=opened,
            horizon_s=horizon,
            context=json.loads(cj or "{}"),
            repeat_count=max(1, int(repeat_count or 1)),
        )

    def _close(
        self,
        pending: dict[str, OutcomeReceipt | None],
        *,
        observed: float | None,
        now: float,
        note: str = "",
        expected_subject: tuple[str, str] | None = None,
        expected_source: tuple[str, str] | None = None,
    ) -> list[OutcomeReceipt]:
        """Commit terminal state before assigning credit. SQLite arbitrates across instances."""
        if not pending:
            return []
        if not self._flush_writes():
            record_degradation("outcome_ledger", TimeoutError("pending writes did not drain before settlement"))
            return []
        measured = observed is not None
        closed = []
        retired = set()
        try:
            with connecting(self._connect()) as conn:
                conn.execute("BEGIN IMMEDIATE")
                for receipt_id, cached in pending.items():
                    if cached is not None:
                        # Reapply a pending snapshot if the earlier write failed.
                        # An existing terminal row ignores this upsert.
                        conn.execute(self._INSERT_SQL, self._row_of(cached))
                    row = conn.execute(
                        "SELECT receipt_id, action, category, expected, sources_json, opened_at, "
                        "horizon_s, context_json, repeat_count FROM outcome_receipts "
                        "WHERE status = 'pending' AND receipt_id = ?",
                        (receipt_id,),
                    ).fetchone()
                    if row is None:
                        retired.add(receipt_id)
                        continue
                    receipt = self._hydrate_receipt_row(row)
                    if (now < receipt.opened_at or expected_subject is not None
                            and expected_subject != (receipt.category, receipt.action) or expected_source is not None
                            and all(expected_source != (source.kind, source.ref) for source in receipt.sources)):
                        continue
                    if not measured and now - receipt.opened_at < receipt.horizon_s:
                        continue
                    receipt.observed = observed if observed is not None else 0.0
                    receipt.resolved_at = now
                    receipt.prediction_error = observed - receipt.expected if observed is not None else None
                    receipt.status = "resolved" if measured else "expired"
                    receipt.observation = "measured" if measured else "unobserved"
                    if note:
                        notes = receipt.context.get("notes")
                        if notes is None:
                            notes = []
                        elif not isinstance(notes, list):
                            notes = [notes]
                        receipt.context["notes"] = [*notes, note]
                    updated = conn.execute(
                        "UPDATE outcome_receipts SET context_json = ?, observed = ?, resolved_at = ?, "
                        "status = ?, prediction_error = ?, observation = ? "
                        "WHERE receipt_id = ? AND status = 'pending'",
                        (json.dumps(receipt.context), receipt.observed, now, receipt.status,
                         receipt.prediction_error, receipt.observation, receipt_id),
                    )
                    if updated.rowcount == 1:
                        retired.add(receipt_id)
                        closed.append(receipt)
                conn.commit()
        except (sqlite3.Error, OSError, TypeError, ValueError) as exc:
            record_degradation(
                "outcome_ledger", exc, action="settlement rolled back and pending receipts retained",
            )
            return []
        with self._lock:
            removed = sum(self._pending.pop(receipt_id, None) is not None for receipt_id in retired)
            cold = sum(pending[receipt.receipt_id] is None for receipt in closed)
            self._pending_db_count = max(0, self._pending_db_count - removed - cold)
            if measured:
                self._calib_err_sum += sum(abs(receipt.prediction_error) for receipt in closed)
                self._calib_n += len(closed)
            else:
                self._unobserved_n += len(closed)
        for receipt in closed:
            self._distribute_credit(receipt)
            if measured:
                self._notify_resolution(receipt)
        return closed

    # ── lifecycle ────────────────────────────────────────────────────────

    def open(
        self,
        action: str,
        expected: float,
        *,
        sources: Optional[List[CreditSource]] = None,
        category: str = "action",
        horizon_s: Optional[float] = None,
        context: Optional[Dict[str, Any]] = None,
        now: Optional[float] = None,
        collapse_window_s: float | None = None,
    ) -> str:
        """Commit an action with its *expected* outcome; returns a receipt_id to resolve later.

        An identical action re-opened while an identical receipt is still
        pending folds into that receipt rather than creating another row. A
        stuck reflex is one fact about the world, not a million; on this
        machine one intrusion reflex had opened 990,653 receipts, which was 96%
        of the entire ledger and would have drowned every real signal in it.
        The returned id is still a valid, resolvable receipt — callers do not
        have to know this happened.
        """
        expected = _clamp(float(expected))
        now = time.time() if now is None else now
        window = self._collapse_window if collapse_window_s is None else float(collapse_window_s)
        if window > 0:
            collapsed = self._collapse_open(action, category, context or {}, now, window)
            if collapsed is not None:
                return collapsed
        receipt = OutcomeReceipt(
            receipt_id=f"rcpt-{uuid.uuid4().hex[:12]}",
            action=action,
            category=category,
            expected=expected,
            sources=list(sources or []),
            opened_at=now,
            horizon_s=float(horizon_s if horizon_s is not None else self._default_horizon),
            context=dict(context or {}),
        )
        with self._lock:
            self._pending[receipt.receipt_id] = receipt
            self._open_index[
                (category, action, self._collapse_context_key(receipt.context))
            ] = (receipt.receipt_id, now)
            self._pending_db_count += 1
        self._persist(receipt)
        return receipt.receipt_id

    async def open_async(
        self,
        action: str,
        expected: float,
        *,
        category: str,
        context: Dict[str, Any],
        collapse_window_s: float | None = None,
    ) -> str:
        """Open a receipt from an async caller without doing persistence work on its loop."""
        import asyncio

        return await asyncio.to_thread(
            self.open, action, expected, category=category, context=context,
            collapse_window_s=collapse_window_s,
        )

    def _collapse_open(
        self,
        action: str,
        category: str,
        context: Dict[str, Any],
        now: float,
        window: float,
    ) -> str | None:
        """Fold a repeat into its still-pending original, if there is one."""
        key = (category, action, self._collapse_context_key(context))
        with self._lock:
            seen = self._open_index.get(key)
            if seen is None:
                return None
            receipt_id, opened_at = seen
            if now - opened_at > window:
                self._open_index.pop(key, None)
                return None
            receipt = self._pending.get(receipt_id)
            if receipt is None:
                # Already resolved or swept: the next call opens a fresh one.
                self._open_index.pop(key, None)
                return None
            receipt.repeat_count += 1
            self._collapsed_opens += 1
            needs_checkpoint = receipt.repeat_count % 100 == 0
        if needs_checkpoint:
            self._persist(receipt)
        return receipt_id

    @staticmethod
    def _collapse_context_key(context: Dict[str, Any]) -> str:
        """Stable identity for deduplication without retaining another raw copy."""
        import hashlib

        try:
            canonical = json.dumps(context or {}, sort_keys=True, separators=(",", ":"), default=str)
        except (TypeError, ValueError):
            canonical = repr(context)
        return hashlib.blake2s(canonical.encode("utf-8"), digest_size=8).hexdigest()

    def resolve(
        self,
        receipt_id: str,
        observed: float,
        *,
        note: str = "",
        now: Optional[float] = None,
        expected_subject: tuple[str, str] | None = None,
        expected_source: tuple[str, str] | None = None,
    ) -> Optional[OutcomeReceipt]:
        """Close a receipt with the observed outcome; assign credit to its sources.

        A caller may also bind the observation to its category, action, and source.
        """
        if isinstance(observed, bool) or not isinstance(observed, Real) or not 0 <= observed <= 1:
            raise ValueError("outcome observation must be a number in [0, 1]")
        observed = float(observed)
        now = time.time() if now is None else now
        if not math.isfinite(now):
            raise ValueError("outcome time must be finite")
        with self._lock:
            cached = self._pending.get(receipt_id)
            batch = {receipt_id: replace(cached) if cached is not None else None}
        closed = self._close(batch, observed=observed, note=note, now=now,
                             expected_subject=expected_subject, expected_source=expected_source)
        return closed[0] if closed else None

    def measured_observation(
        self, receipt_id: str, *, expected_subject: tuple[str, str], expected_source: tuple[str, str],
    ) -> OutcomeReceipt | None:
        """Reopen a committed measurement under its exact subject and contributor."""
        with connecting(self._connect()) as conn:
            row = conn.execute(
                "SELECT receipt_id, action, category, expected, sources_json, opened_at, "
                "horizon_s, context_json, repeat_count, observed, resolved_at, prediction_error "
                "FROM outcome_receipts WHERE receipt_id = ? AND category = ? AND action = ? "
                "AND status = 'resolved' AND observation = 'measured'",
                (receipt_id, *expected_subject),
            ).fetchone()
        if row is None:
            return None
        receipt = self._hydrate_receipt_row(row[:9])
        receipt.observed, receipt.resolved_at, receipt.prediction_error = row[9:]
        receipt.status = "resolved"
        if receipt.is_evidence and any(expected_source == (source.kind, source.ref) for source in receipt.sources):
            return receipt
        return None

    def receipt_status(self, receipt_id: str) -> str | None:
        """Read the settlement state without resolving the receipt."""
        with self._lock:
            if receipt_id in self._pending:
                return "pending"
        with connecting(self._connect()) as conn:
            row = conn.execute(
                "SELECT status FROM outcome_receipts WHERE receipt_id=?", (receipt_id,),
            ).fetchone()
        return str(row[0]) if row is not None else None

    def add_resolution_observer(
        self, observer: "Callable[[OutcomeReceipt], None]"
    ) -> None:
        """Call ``observer`` whenever a receipt closes with a MEASURED outcome.

        This is the seam that lets learners be updated by evidence arriving
        rather than by a timer. A model refreshed on a schedule is stale for
        the whole interval and does redundant work when nothing happened; one
        refreshed on resolution is exactly as current as the evidence.

        Only ``resolve`` notifies. ``sweep`` deliberately does not: an expired
        receipt's zero is an accountability convention, and waking a learner to
        tell it that nobody looked would teach it that the action failed.
        """
        with self._lock:
            if observer not in self._resolution_observers:
                self._resolution_observers.append(observer)

    def _notify_resolution(self, receipt: OutcomeReceipt) -> None:
        with self._lock:
            observers = list(self._resolution_observers)
        for observer in observers:
            try:
                observer(receipt)
            except (RuntimeError, TypeError, ValueError, AttributeError, KeyError) as exc:
                record_degradation(
                    "outcome_ledger",
                    exc,
                    severity="warning",
                    action="resolution observer failed; the receipt is still "
                    "resolved and credit was still assigned",
                )

    def sweep(self, *, now: Optional[float] = None) -> List[OutcomeReceipt]:
        """Expire pending receipts and record that the outcome was unobserved."""
        now = time.time() if now is None else now
        with self._lock:
            due = {
                rid: replace(receipt)
                for rid, receipt in self._pending.items()
                if now - receipt.opened_at >= receipt.horizon_s
            }
        return self._close(due, observed=None, now=now)

    # ── credit ───────────────────────────────────────────────────────────

    def _distribute_credit(self, receipt: OutcomeReceipt) -> None:
        """Push credit to each contributing source, weighted by its share.

        Credit maps observed∈[0,1] to a reward∈[-1,1] (0.5 is neutral), scaled by each
        source's normalized weight. Feeds the shared CreditAssignmentSystem (per-source
        kind as the domain) and the OutcomeLearner.
        """
        if not receipt.is_evidence or receipt.observed is None:
            return
        observed = receipt.observed
        reward = 2.0 * observed - 1.0  # [0,1] → [-1,1]

        total_w = sum(max(0.0, s.weight) for s in receipt.sources) or 1.0
        try:
            from core.consciousness.credit_assignment import get_credit_assignment_system
            credit_system = get_credit_assignment_system()
            for s in receipt.sources:
                share = max(0.0, s.weight) / total_w
                action_id = f"{s.kind}:{s.ref}"
                credit_system.assign_credit(action_id, reward * share, domain=s.kind)
        except (ImportError, AttributeError, RuntimeError, OSError, ValueError, TypeError) as e:
            record_degradation("outcome_ledger", e, severity="debug",
                               action="skipped credit-assignment feed")

        try:
            from core.cognition.mattering import get_mattering_model
            get_mattering_model().note_mattered(receipt.action, weight=0.5 * abs(reward))
        except (ImportError, AttributeError, RuntimeError, TypeError, ValueError) as exc:
            record_degradation("outcome_ledger", exc, severity="debug",
                               action="skipped measured mattering feed")

        try:
            from core.cognition.outcome_learner import get_outcome_learner
            duration_ms = (receipt.delay or 0.0) * 1000.0
            get_outcome_learner().record_outcome(
                category=receipt.category,
                action=receipt.action,
                success=observed >= 0.5,
                confidence_before=receipt.expected,
                duration_ms=duration_ms,
                context={
                    "expected": receipt.expected,
                    "observed": observed,
                    "prediction_error": receipt.prediction_error,
                    "status": receipt.status,
                    "observation": receipt.observation,
                    "receipt_id": receipt.receipt_id,
                    "sources": [s.as_dict() for s in receipt.sources],
                },
            )
        except (ImportError, AttributeError, RuntimeError, OSError, ValueError, TypeError) as e:
            record_degradation("outcome_ledger", e, severity="debug",
                               action="skipped outcome-learner feed")

    # ── readout ──────────────────────────────────────────────────────────

    def expectation_calibration(self) -> float:
        """Mean absolute prediction error across *measured* receipts.

        Deliberately excludes receipts that expired unobserved. Grading an
        expectation against an outcome nobody looked at measures the observer,
        not the expectation.
        """
        with self._lock:
            if self._calib_n == 0:
                return 0.0
            return self._calib_err_sum / self._calib_n

    def observation_rate(self) -> float:
        """Share of closed receipts whose outcome was actually seen.

        The number worth watching. A ledger that closes thousands of receipts
        and measures a handful of them is not doing credit assignment, it is
        doing bookkeeping — and this makes that visible instead of letting it
        hide inside a healthy-looking resolved count.
        """
        with self._lock:
            closed = self._calib_n + self._unobserved_n
            return (self._calib_n / closed) if closed else 0.0

    def pending(self) -> List[Dict[str, Any]]:
        with self._lock:
            return [r.as_dict() for r in self._pending.values()]

    def credit_by_source(self, *, hours: int = 24, now: Optional[float] = None) -> Dict[str, float]:
        """Net reward by source ref over measured receipts in the window."""
        cutoff = (time.time() if now is None else now) - hours * 3600
        out: Dict[str, float] = {}
        self._flush_writes()
        try:
            with connecting(self._connect()) as conn:
                rows = conn.execute(
                    "SELECT sources_json, observed FROM outcome_receipts "
                    "WHERE status = 'resolved' AND observation = 'measured' "
                    "AND typeof(observed) IN ('integer', 'real') AND observed BETWEEN 0 AND 1 AND resolved_at > ?",
                    (cutoff,),
                ).fetchall()
            for sj, observed in rows:
                reward = 2.0 * (observed or 0.0) - 1.0
                sources = json.loads(sj or "[]")
                total_w = sum(max(0.0, s.get("weight", 1.0)) for s in sources) or 1.0
                for s in sources:
                    share = max(0.0, s.get("weight", 1.0)) / total_w
                    out[s["ref"]] = out.get(s["ref"], 0.0) + reward * share
        except (sqlite3.Error, OSError, ValueError) as e:
            record_degradation("outcome_ledger", e, severity="debug")
        return {k: round(v, 4) for k, v in out.items()}

    def measured_action_stats(
        self, *, limit: int = 20000, by_state: bool = False, category: str | None = None
    ) -> Dict[str, Dict[str, float]]:
        """Per-action outcome statistics over MEASURED receipts only.

        The evidence base for any learned action value. ``observation`` must be
        ``'measured'``: an expired receipt's 0.0 is an accountability
        convention, not an observation of the world, and folding those into a
        mean would teach that every unwatched action failed.

        Each resolved receipt contributes one observation. ``repeat_count``
        counts requests folded into the same pending observation, not separate
        measurements. Weighting by it would let an unobserved retry loop
        dominate the mean and inflate the learner's sample size.

        Returns ``{action: {"n": count, "mean": .., "m2": ..}}`` where ``m2``
        is the sum of squared deviations, so a caller can compute
        within-group variance without a second pass over the table.

        ``by_state=True`` keys on ``"<state>|<action>"`` instead, using the
        ``state`` field a caller stored in the receipt context. That is the
        difference between learning "opening Notes tends to succeed" and
        "opening Notes succeeds in this situation and not that one" — V(a)
        versus Q(s,a). Contextual buckets are necessarily thinner, which is
        exactly why the consumer backs off to the marginal estimate rather
        than trusting a bucket of one.
        """
        out: Dict[str, Dict[str, float]] = {}
        columns = "action, observed" + (", context_json" if by_state else "")
        where = "status = 'resolved' AND observation = 'measured' AND observed IS NOT NULL"
        parameters = (int(limit),)
        if category is not None:
            where += " AND category = ?"
            parameters = (category, int(limit))
        self._flush_writes()
        try:
            with connecting(self._connect()) as conn:
                rows = conn.execute(
                    f"SELECT {columns} FROM outcome_receipts WHERE {where} "  # noqa: S608 - fixed predicates
                    "ORDER BY resolved_at DESC LIMIT ?", parameters,
                ).fetchall()
        except (sqlite3.Error, OSError, ValueError) as e:
            # Not debug. An empty return here is indistinguishable from "no
            # evidence exists", so every learned action value silently becomes
            # a prior — which is exactly how this method spent its first hours
            # returning nothing at all against a schema with no repeat_count
            # column.
            record_degradation(
                "outcome_ledger",
                e,
                severity="warning",
                action="action-value statistics unavailable; learned values "
                "degrade to the global prior",
            )
            return out

        for row in rows:
            action, observed = row[0], row[1]
            if not isinstance(observed, (int, float)) or not math.isfinite(observed) or not 0.0 <= observed <= 1.0:
                continue
            key = str(action)
            if by_state:
                state = ""
                try:
                    ctx = json.loads(row[2] or "{}")
                    if not isinstance(ctx, dict):
                        continue
                    state = str(ctx.get("state") or "")
                except (ValueError, TypeError) as exc:
                    # The row is dropped to the marginal table below, so a
                    # state that exists and will not parse silently changes
                    # which table an outcome is counted in.
                    logger.debug(
                        "outcome context did not parse (%s: %s); counting the "
                        "row as stateless",
                        type(exc).__name__,
                        exc,
                    )
                    state = ""
                if not state:
                    continue  # no state recorded: it belongs in the marginal table
                key = f"{state}|{key}"
            value = float(observed)
            bucket = out.setdefault(key, {"n": 0.0, "mean": 0.0, "m2": 0.0})
            # Welford keeps the variance stable for the shrinkage estimator.
            total = bucket["n"] + 1.0
            delta = value - bucket["mean"]
            bucket["mean"] += delta / total
            bucket["m2"] += delta * (value - bucket["mean"])
            bucket["n"] = total
        return out

    def stats(self) -> Dict[str, Any]:
        with self._writes_cv:
            pending_writes = len(self._outstanding_rows)
        with self._lock:
            return {
                "pending": len(self._pending),
                "pending_write_count": pending_writes,
                "pending_db_count": self._pending_db_count,
                "startup_expired_count": self._startup_expired_count,
                "pending_load_truncated": self._pending_load_truncated,
                "measured_count": self._calib_n,
                "unobserved_count": self._unobserved_n,
                "observation_rate": round(self.observation_rate(), 4),
                "collapsed_opens": self._collapsed_opens,
                "expectation_calibration": round(self.expectation_calibration(), 4) if self._calib_n else None,
                "db_path": self._db_path,
            }


_ledger: Optional[OutcomeLedger] = None
_ledger_lock = threading.Lock()


def get_outcome_ledger() -> OutcomeLedger:
    global _ledger
    if _ledger is None:
        with _ledger_lock:
            if _ledger is None:
                _ledger = OutcomeLedger()
    return _ledger


def record_measured_outcome(receipt_id: str, observed: float, *, note: str = "") -> None:
    """Submit an observation from callers that do not consume a settlement result."""
    # Capture observation time before the write queues, including on a busy loop.
    now = time.time()

    def settle() -> None:
        try:
            get_outcome_ledger().resolve(receipt_id, observed, note=note, now=now)
        except (RuntimeError, OSError, TypeError, ValueError) as exc:
            record_degradation("outcome_ledger", exc, action="the observation could not be recorded")

    if _on_a_running_loop():
        submit_blocking_io(settle, label="outcome_ledger.settle")
    else:
        settle()
