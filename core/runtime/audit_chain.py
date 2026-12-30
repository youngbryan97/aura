"""Append-only Merkle/hash chain over receipts for tamper-evident audit.

Receipts in ``core/runtime/receipts.py`` are stored per-kind, per-id as
discrete JSON envelopes.  That format is good for queryability but does
not let an auditor detect after-the-fact tampering: an attacker with
write access to ``~/.aura/receipts/`` could edit a receipt or delete one
without anyone noticing.

This module adds a sidecar append-only chain that records, for every
receipt the ``ReceiptStore`` emits, a tamper-evident link:

    seq:           monotonically increasing per-store
    receipt_id:    receipt id this entry covers
    kind:          receipt kind (turn, governance, ...)
    content_hash:  SHA-256 of the canonical JSON of the receipt body
    timestamp:     wall-clock time when the entry was appended
    prev_hash:     entry_hash of the previous entry (genesis is all zeros)
    entry_hash:    SHA-256 over the canonical concatenation of the above

Verification walks the chain from genesis, recomputing entry hashes and
re-hashing the on-disk receipt bodies; any mismatch identifies the
tampered entry.  Deletion shows up as a seq gap; insertion shows up as
a broken link because entry_hash is over prev_hash.

The chain is sidecar (not invasive): existing receipt callers see no
change.  Only ``ReceiptStore.emit`` is extended to call ``append`` once
the underlying file is durable on disk.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
import weakref
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from core.runtime.descriptor_owner import OwnsDescriptors
from core.runtime.lockdep import checked_lock
from core.runtime.service_registry import runtime_write_bytes, runtime_write_text

logger = logging.getLogger("core.runtime.audit_chain")

GENESIS_PREV_HASH = "sha256:" + "0" * 64
SCHEMA_VERSION = 1

#: Where a line of the log carries the body it vouches for (`append_with_body`).
BODY = "body"


_CANONICAL_ENCODER = json.JSONEncoder(
    sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str,
)


def canonical_json(obj: Any) -> bytes:
    """Encode the audit format with a fixed, reusable JSON configuration."""
    return _CANONICAL_ENCODER.encode(obj).encode("utf-8")


def sha256_hex(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


def hash_receipt_body(body: dict[str, Any]) -> str:
    """Hash a receipt dict (as returned by ``_ReceiptBase.to_dict``)."""
    return sha256_hex(canonical_json(body))


@dataclass
class ChainEntry:
    seq: int
    receipt_id: str
    kind: str
    content_hash: str
    timestamp: float
    prev_hash: str
    entry_hash: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_record(cls, record: dict[str, Any]) -> ChainEntry:
        """The entry in one line of the log. A line can carry the body it vouches for, which is no field of the entry."""
        return cls(**{name: value for name, value in record.items() if name != BODY})

    @staticmethod
    def compute_entry_hash(
        seq: int,
        receipt_id: str,
        kind: str,
        content_hash: str,
        timestamp: float,
        prev_hash: str,
    ) -> str:
        payload = {
            "seq": seq,
            "receipt_id": receipt_id,
            "kind": kind,
            "content_hash": content_hash,
            "timestamp": timestamp,
            "prev_hash": prev_hash,
        }
        return sha256_hex(canonical_json(payload))


class ChainTamperError(RuntimeError):
    """Raised when chain verification finds a corrupted or tampered entry."""

    def __init__(self, message: str, *, seq: int | None = None, kind: str | None = None):
        super().__init__(message)
        self.seq = seq
        self.kind = kind


class AuditChain(OwnsDescriptors):
    """Append-only chain stored as JSONL at ``root/_chain.jsonl``.

    The chain is its own thread-safe writer.  ``append`` is called from
    ``ReceiptStore.emit`` after the receipt body has been durably written.
    ``verify`` walks the chain and re-hashes receipt bodies to detect
    tampering.  ``export`` produces a portable bundle (chain.jsonl +
    MANIFEST.txt) suitable for offline auditing.
    """

    #: Opened again on the next append when None, so a chain read in another
    #: process starts with its own descriptors. See core/runtime/descriptor_owner.py.
    DESCRIPTORS = ("_append_fd", "_lock_fd")

    CHAIN_FILENAME = "_chain.jsonl"

    def __init__(self, root: Path):
        self.root = Path(root)
        self.path = self.root / self.CHAIN_FILENAME
        self.lock_path = self.root / ".chain.lock"
        # Registered so teardown can find a chain still holding fds.
        # Weakly: this must not be what keeps a chain alive.
        _LIVE_CHAINS.add(self)
        self._lock = checked_lock("audit_chain.lock", reentrant=True)
        self._head_hash: str = GENESIS_PREV_HASH
        self._next_seq: int = 0
        self._unsynced_entries: int = 0
        self._known_chain_signature: tuple[int, int, int] | None = None
        #: The last drift reported, so a rewind that stays rewound is said once.
        self._reported_drift: tuple[int, int] | None = None
        self._append_fd: int | None = None
        self._lock_fd: int | None = None
        self._root_ready = False
        self._sync_policy = os.environ.get("AURA_AUDIT_CHAIN_SYNC", "batch").strip().lower()
        try:
            self._sync_every = max(1, int(os.environ.get("AURA_AUDIT_CHAIN_FSYNC_EVERY", "32")))
        except (TypeError, ValueError):
            self._sync_every = 32
        # Best-effort load of existing chain head so a restarted process
        # extends rather than forks.  If the file is malformed, callers
        # are expected to invoke verify() and decide how to recover.
        self._load_head()

    # ------------------------------------------------------------------
    # construction-time helpers
    # ------------------------------------------------------------------
    def _load_head(self) -> None:
        with self._lock:
            self._refresh_head_from_disk_locked()

    def refresh_from_disk(self) -> int:
        """Re-read the head from the file and return the next sequence.

        A writer whose in-memory head has drifted from the file — because a
        durable append did not land, or because something else rewound the
        chain underneath it — otherwise stays wrong forever: every later append
        is assigned a sequence the file does not agree with. Re-reading is the
        recovery path that was missing.
        """
        with self._lock:
            self._refresh_head_from_disk_locked()
            return int(self._next_seq)

    def _refresh_head_from_disk_locked(self) -> None:
        last_record = self._read_last_record()
        if last_record is not None:
            self._head_hash = last_record["entry_hash"]
            self._next_seq = int(last_record["seq"]) + 1
        elif not self.path.exists() or self.path.stat().st_size == 0:
            self._head_hash = GENESIS_PREV_HASH
            self._next_seq = 0
        self._known_chain_signature = self._chain_signature()

    def _chain_signature(self) -> tuple[int, int, int] | None:
        """Return a cheap signature for detecting external chain writes."""
        try:
            st = self.path.stat()
            return (
                int(getattr(st, "st_ino", 0) or 0),
                int(st.st_size),
                int(getattr(st, "st_mtime_ns", int(st.st_mtime * 1_000_000_000))),
            )
        except OSError as exc:
            logger.debug(
                "chain signature unavailable for %s (%s: %s); "
                "treating the chain as unseen",
                self.path,
                type(exc).__name__,
                exc,
            )
            return None

    def _reconcile_next_seq_locked(self) -> int | None:
        """Confirm the cached next sequence against the durable tail.

        The signature above is a stat, and a rewind that puts the old size and
        modification time back is invisible to it. The counter then runs ahead
        of the file, and the next append is assigned a sequence with a hole
        under it: the ghost line saw "assigned seq 43, chain head 41" on every
        arm of a campaign and recovered each one by re-reading afterwards.

        The file is the authority. Returns the sequence the cache was holding
        when the two disagreed, and None when they agreed.
        """
        record = self._read_last_record()
        durable = int(record["seq"]) + 1 if record is not None else 0
        if durable == self._next_seq:
            return None
        stale = int(self._next_seq)
        self._head_hash = record["entry_hash"] if record is not None else GENESIS_PREV_HASH
        self._next_seq = durable
        self._known_chain_signature = self._chain_signature()
        if (stale, durable) != self._reported_drift:
            self._reported_drift = (stale, durable)
            logger.warning(
                "audit chain %s had drifted from its file: holding %d, file ends at %d",
                self.path, stale, durable - 1,
            )
        return stale

    def _refresh_head_if_disk_changed_locked(self) -> None:
        signature = self._chain_signature()
        if signature == self._known_chain_signature:
            return
        self._refresh_head_from_disk_locked()

    def _read_last_record(self) -> dict[str, Any] | None:
        records = self._read_last_records(1)
        return records[-1] if records else None

    def _read_last_records(self, count: int) -> list[dict[str, Any]]:
        """The last lines of the log, oldest first, read from its end."""
        if count <= 0 or not self.path.exists():
            return []
        try:
            with open(self.path, "rb") as fh:
                fh.seek(0, os.SEEK_END)
                end = fh.tell()
                if end <= 0:
                    return []
                chunk_size = 4096
                buffer = b""
                pos = end
                while pos > 0:
                    read_size = min(chunk_size, pos)
                    pos -= read_size
                    fh.seek(pos)
                    buffer = fh.read(read_size) + buffer
                    lines = [line for line in buffer.splitlines() if line.strip()]
                    if len(lines) > count or pos == 0:
                        return [json.loads(line.decode("utf-8")) for line in lines[-count:]]
        except (OSError, json.JSONDecodeError, IndexError, KeyError, ValueError):
            # Fall back to the slower full iterator so malformed tails still
            # surface through the existing ChainTamperError path when possible.
            return list(self._iter_entries())[-count:]
        return []

    @contextmanager
    def _process_append_lock(self):
        fd = self._lock_fd_for_append_locked()
        try:
            try:
                import fcntl

                fcntl.flock(fd, fcntl.LOCK_EX)
            except (ImportError, OSError) as _exc:
                logger.debug("Suppressed %s in core.runtime.audit_chain: %s", type(_exc).__name__, _exc)
            yield
        finally:
            try:
                import fcntl

                fcntl.flock(fd, fcntl.LOCK_UN)
            except (ImportError, OSError) as _exc:
                logger.debug("Suppressed %s in core.runtime.audit_chain: %s", type(_exc).__name__, _exc)

    def _ensure_root_ready_locked(self) -> None:
        if not self._root_ready:
            self.root.mkdir(parents=True, exist_ok=True)
            self._root_ready = True

    def _lock_fd_for_append_locked(self) -> int:
        self._ensure_root_ready_locked()
        if self._lock_fd is None:
            self._lock_fd = os.open(str(self.lock_path), os.O_CREAT | os.O_RDWR, 0o600)
        return self._lock_fd

    def _append_fd_locked(self) -> tuple[int, bool]:
        self._ensure_root_ready_locked()
        created = not self.path.exists()
        if self._append_fd is None:
            flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND
            self._append_fd = os.open(str(self.path), flags, 0o600)
        return self._append_fd, created

    def _iter_entries(self) -> Iterator[dict[str, Any]]:
        """Yield raw records from the chain file. Avoids dataclass overhead."""
        if not self.path.exists():
            return
        with open(self.path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    raise ChainTamperError(
                        f"chain entry is not valid JSON: {line[:120]!r}"
                    ) from None

    # ------------------------------------------------------------------
    # public API
    # ------------------------------------------------------------------
    def append(
        self,
        *,
        receipt_id: str,
        kind: str,
        body: dict[str, Any],
        timestamp: float,
    ) -> ChainEntry:
        """Append one entry to the chain.  Thread-safe and durable."""
        if not receipt_id:
            raise ValueError("receipt_id is required")
        if not kind:
            raise ValueError("kind is required")

        with self._lock:
            with self._process_append_lock():
                self._refresh_head_if_disk_changed_locked()
                self._reconcile_next_seq_locked()
                content_hash = hash_receipt_body(body)
                seq = self._next_seq
                prev_hash = self._head_hash
                entry_hash = ChainEntry.compute_entry_hash(
                    seq=seq,
                    receipt_id=receipt_id,
                    kind=kind,
                    content_hash=content_hash,
                    timestamp=timestamp,
                    prev_hash=prev_hash,
                )
                entry = ChainEntry(
                    seq=seq,
                    receipt_id=receipt_id,
                    kind=kind,
                    content_hash=content_hash,
                    timestamp=timestamp,
                    prev_hash=prev_hash,
                    entry_hash=entry_hash,
                )
                self._durable_append(entry)
                self._head_hash = entry_hash
                self._next_seq = seq + 1
                return entry

    def append_with_body(
        self,
        *,
        receipt_id: str,
        kind: str,
        timestamp: float,
        body_factory: Callable[[int], dict[str, Any]],
    ) -> tuple[ChainEntry, dict[str, Any]]:
        """Assign a sequence and write the entry with its body in the same line, under one process lock.

        Until 29 December 2026 the body had a file of its own in a folder beside the log. Losing one file left an entry
        with nothing under it, and a writer that reads the last body before it adds the next could never add another.
        """
        if not receipt_id:
            raise ValueError("receipt_id is required")
        if not kind:
            raise ValueError("kind is required")

        with self._lock:
            with self._process_append_lock():
                self._refresh_head_if_disk_changed_locked()
                self._reconcile_next_seq_locked()
                seq = self._next_seq
                body = body_factory(seq)
                if not isinstance(body, dict):
                    raise TypeError("body_factory must return a dictionary")
                if "seq" in body and int(body["seq"]) != seq:
                    raise ValueError(
                        f"body sequence mismatch: assigned {seq}, body has {body['seq']}"
                    )

                content_hash = hash_receipt_body(body)
                prev_hash = self._head_hash
                entry_hash = ChainEntry.compute_entry_hash(
                    seq=seq,
                    receipt_id=receipt_id,
                    kind=kind,
                    content_hash=content_hash,
                    timestamp=timestamp,
                    prev_hash=prev_hash,
                )
                entry = ChainEntry(
                    seq=seq,
                    receipt_id=receipt_id,
                    kind=kind,
                    content_hash=content_hash,
                    timestamp=timestamp,
                    prev_hash=prev_hash,
                    entry_hash=entry_hash,
                )

                self._durable_append(entry, force_sync=True, body=body)
                self._head_hash = entry_hash
                self._next_seq = seq + 1
                return entry, body

    def _durable_append(
        self, entry: ChainEntry, *, force_sync: bool = False, body: dict[str, Any] | None = None,
    ) -> None:
        record = entry.to_dict() if body is None else {**entry.to_dict(), BODY: body}
        line = json.dumps(record, sort_keys=True, ensure_ascii=False, default=str) + "\n"
        # O_APPEND on POSIX guarantees the append is atomic for writes
        # under PIPE_BUF; one JSON line is well under that on every Unix.
        fd, created = self._append_fd_locked()
        os.write(fd, line.encode("utf-8"))
        self._unsynced_entries += 1
        synced_now = False
        if force_sync or self._should_fsync_now():
            self._fsync_fd(fd)
            self._unsynced_entries = 0
            synced_now = True
        if created and (self._sync_policy == "always" or synced_now):
            self._fsync_dir()
        self._known_chain_signature = self._chain_signature()

    def close(self) -> None:
        for attr in ("_append_fd", "_lock_fd"):
            fd = getattr(self, attr, None)
            if fd is not None:
                try:
                    os.close(fd)
                except OSError as _exc:
                    logger.debug("Suppressed %s in core.runtime.audit_chain: %s", type(_exc).__name__, _exc)
                setattr(self, attr, None)

    def __del__(self) -> None:
        try:
            self.close()
        except (RuntimeError, AttributeError, TypeError, ValueError) as _exc:
            logger.debug("Suppressed %s in core.runtime.audit_chain: %s", type(_exc).__name__, _exc)

    def _should_fsync_now(self) -> bool:
        if self._sync_policy in {"0", "false", "off", "none", "never"}:
            return False
        if self._sync_policy in {"1", "true", "on", "always", "sync"}:
            return True
        return self._unsynced_entries >= self._sync_every

    @staticmethod
    def _fsync_fd(fd: int) -> None:
        try:
            os.fsync(fd)
        except OSError as _exc:
            logger.debug("Suppressed %s in core.runtime.audit_chain: %s", type(_exc).__name__, _exc)

    def _fsync_dir(self) -> None:
        # Best-effort dir fsync so newly-created chain files survive a crash.
        if hasattr(os, "O_DIRECTORY"):
            try:
                dir_fd = os.open(str(self.root), os.O_DIRECTORY)
            except OSError as _exc:
                logger.debug(
                    "Suppressed %s in core.runtime.audit_chain: %s",
                    type(_exc).__name__,
                    _exc,
                )
                return
            try:
                try:
                    os.fsync(dir_fd)
                except OSError as _exc:
                    logger.debug("Suppressed %s in core.runtime.audit_chain: %s", type(_exc).__name__, _exc)
            finally:
                os.close(dir_fd)

    def flush(self) -> None:
        """Force pending batched audit-chain bytes to stable storage."""
        with self._lock:
            if self._unsynced_entries <= 0 or not self.path.exists():
                return
            fd = os.open(str(self.path), os.O_RDONLY)
            try:
                self._fsync_fd(fd)
                self._unsynced_entries = 0
            finally:
                os.close(fd)
            self._fsync_dir()

    def head_hash(self) -> str:
        with self._lock:
            self._refresh_head_if_disk_changed_locked()
            return self._head_hash

    def length(self) -> int:
        with self._lock:
            self._refresh_head_if_disk_changed_locked()
            return self._next_seq

    def entries(self) -> list[ChainEntry]:
        with self._lock:
            return [ChainEntry.from_record(r) for r in self._iter_entries()]

    def last_entry(self) -> ChainEntry | None:
        """Return the current durable tail after observing external writers."""
        with self._lock:
            self._refresh_head_if_disk_changed_locked()
            record = self._read_last_record()
            return ChainEntry.from_record(record) if record is not None else None

    def last_records(self, count: int) -> list[dict[str, Any]]:
        """The last lines of the log as they stand, oldest first, each with its body where it carries one."""
        with self._lock:
            return self._read_last_records(count)

    def verify(
        self,
        *,
        body_loader: callable | None = None,
    ) -> tuple[bool, list[dict[str, Any]]]:
        """Walk the chain, recompute entry hashes, and (optionally)
        re-hash receipt bodies.

        ``body_loader`` is a callable ``(receipt_id, kind) -> dict | None``
        that returns the on-disk body for a receipt.  When supplied, the
        verifier compares the recomputed body hash against the chain's
        ``content_hash``; mismatches are reported. A body that stands in
        its own line is always compared.

        Returns ``(ok, problems)``.  ``problems`` is a list of dicts each
        with ``seq``, ``kind``, ``receipt_id``, ``reason``.
        """
        problems: list[dict[str, Any]] = []
        prev_hash = GENESIS_PREV_HASH
        expected_seq = 0

        with self._lock:
            for record in self._iter_entries():
                r_seq = record["seq"]
                r_kind = record["kind"]
                r_id = record["receipt_id"]
                r_prev = record["prev_hash"]
                r_entry_hash = record["entry_hash"]
                r_content_hash = record["content_hash"]
                r_ts = record["timestamp"]

                if r_seq != expected_seq:
                    problems.append(
                        {
                            "seq": r_seq,
                            "kind": r_kind,
                            "receipt_id": r_id,
                            "reason": (
                                f"out-of-order or missing seq: expected "
                                f"{expected_seq}, got {r_seq}"
                            ),
                        }
                    )
                if r_prev != prev_hash:
                    problems.append(
                        {
                            "seq": r_seq,
                            "kind": r_kind,
                            "receipt_id": r_id,
                            "reason": "broken chain link (prev_hash mismatch)",
                        }
                    )
                recomputed = ChainEntry.compute_entry_hash(
                    seq=r_seq,
                    receipt_id=r_id,
                    kind=r_kind,
                    content_hash=r_content_hash,
                    timestamp=r_ts,
                    prev_hash=r_prev,
                )
                if recomputed != r_entry_hash:
                    problems.append(
                        {
                            "seq": r_seq,
                            "kind": r_kind,
                            "receipt_id": r_id,
                            "reason": "entry_hash mismatch (entry tampered)",
                        }
                    )
                if body_loader is not None or BODY in record:
                    body = record[BODY] if BODY in record else body_loader(r_id, r_kind)
                    if body is None:
                        problems.append(
                            {
                                "seq": r_seq,
                                "kind": r_kind,
                                "receipt_id": r_id,
                                "reason": "receipt body missing on disk",
                            }
                        )
                    else:
                        actual = hash_receipt_body(body)
                        if actual != r_content_hash:
                            problems.append(
                                {
                                    "seq": r_seq,
                                    "kind": r_kind,
                                    "receipt_id": r_id,
                                    "reason": (
                                        "content_hash mismatch (receipt "
                                        "body modified)"
                                    ),
                                }
                            )
                prev_hash = r_entry_hash
                expected_seq = r_seq + 1

        return (len(problems) == 0, problems)

    def export(self, dest_dir: Path) -> dict[str, Any]:
        """Write a portable copy of the chain plus a MANIFEST.

        The export is suitable for handing to an external auditor: the
        chain file is byte-identical to what's in the live store, and
        the MANIFEST records head hash, length, schema version, and
        the source path.
        """
        dest_dir = Path(dest_dir)
        dest_dir.mkdir(parents=True, exist_ok=True)
        chain_dst = dest_dir / "chain.jsonl"
        manifest_dst = dest_dir / "MANIFEST.txt"

        with self._lock:
            self.flush()
            head = self._head_hash
            length = self._next_seq
            if self.path.exists():
                with open(self.path, "rb") as src:
                    chain_payload = src.read()
            else:
                chain_payload = b""

        manifest = (
            f"audit_chain_export\n"
            f"schema_version={SCHEMA_VERSION}\n"
            f"length={length}\n"
            f"head_hash={head}\n"
            f"source_path={self.path}\n"
        )
        runtime_write_bytes(
            chain_dst,
            chain_payload,
            source="core.runtime.audit_chain.export_chain",
        )
        runtime_write_text(
            manifest_dst,
            manifest,
            encoding="utf-8",
            source="core.runtime.audit_chain.export_manifest",
        )
        return {
            "chain_path": str(chain_dst),
            "manifest_path": str(manifest_dst),
            "length": length,
            "head_hash": head,
        }


# ── Live chains ───────────────────────────────────────────────────────────
#
# Every AuditChain holds an append fd and a lock fd for its lifetime, and five
# modules construct one. `__del__` closes them, which means they are released
# when the garbage collector next runs — inside some later, unrelated piece of
# work. The descriptors come back; they come back blamed on the wrong owner.
#
# A WeakSet keeps nothing alive and lets teardown ask the question nobody could
# ask before: which chains are still open right now?
_LIVE_CHAINS: "weakref.WeakSet[AuditChain]" = weakref.WeakSet()


def close_all_chains() -> dict[str, int]:
    """Close every live chain's descriptors. Returns a small report.

    Safe against live components: `AuditChain.close()` sets both fds to None
    and the append/lock paths reopen when None, so a chain closed underneath
    its owner reopens on next use rather than failing.

    Never raises — this runs in teardown and shutdown paths.
    """
    chains = list(_LIVE_CHAINS)
    closed = failed = 0
    for chain in chains:
        try:
            chain.close()
            closed += 1
        except (OSError, RuntimeError, AttributeError, TypeError, ValueError):
            failed += 1
    return {"closed": closed, "failed": failed}
