"""core/runtime/post_action_receipt.py — Post-Action Receipts.

Enforces proof that every governed action creates a corresponding post-action receipt.
"""
from __future__ import annotations

import asyncio
import json
import logging
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from core.runtime.atomic_writer import (
    AppendExtent,
    AppendOutcomeUnknownError,
    AtomicWriteError,
    atomic_append_line,
    confirm_appended_line,
    durable_unlink,
    ensure_private_directory,
)
from core.runtime.errors import record_degradation
from core.runtime.flags import FlagKind, declare
from core.runtime.hardening import read_bounded_line_tail
from core.runtime.lockdep import ACQUIRE_BUDGET_S, checked_condition

logger = logging.getLogger("Aura.PostActionReceipt")
_HOT_LIMIT_FLAG = declare(
    "AURA_POST_ACTION_RECEIPT_HOT_LIMIT",
    kind=FlagKind.INT,
    default=2048,
    description="Maximum post-action receipts retained in the process hot index",
    owner="core.runtime.post_action_receipt",
)
_MAX_BYTES_FLAG = declare(
    "AURA_POST_ACTION_RECEIPT_MAX_BYTES",
    kind=FlagKind.INT,
    default=262_144,
    description="Maximum serialized size of one post-action receipt",
    owner="core.runtime.post_action_receipt",
)
_HOT_LOAD_MAX_BYTES = 32 * 1024 * 1024
_RECEIPT_LOAD_ERRORS = (
    json.JSONDecodeError,
    TypeError,
    ValueError,
)


@dataclass
class PostActionReceipt:
    """Receipt proving the outcome and consequences of an executed action."""
    receipt_id: str
    will_receipt_id: str
    executor_name: str
    actual_outcome: str  # success / failure / partial / timeout
    output_hash: str
    error_status: str
    welfare_transaction_id: str
    body_delta: dict[str, float] = field(default_factory=dict)
    memory_delta: dict[str, Any] = field(default_factory=dict)
    rollback_target: str | None = None
    status: str = ""
    effect_verified: bool = False
    action_expectation: dict[str, Any] = field(default_factory=dict)
    verification_evidence: dict[str, Any] = field(default_factory=dict)
    action_id: str = ""
    domain: str = ""
    source: str = ""
    request_digest: str = ""
    transport_succeeded: bool = False
    retry_safe: bool = False
    manual_reconciliation_required: bool = False
    welfare_transaction_completed: bool = True
    timestamp: float = field(default_factory=lambda: time.time())

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class PostActionReceiptStore:
    """Thread-safe persistent store for post-action receipts."""

    _instance: PostActionReceiptStore | None = None
    _instance_lock = threading.Lock()

    def __init__(self, persist_path: Path | None = None) -> None:
        from core.config import config
        self.persist_path = Path(
            persist_path or config.paths.data_dir / "receipts" / "post_action_receipts.jsonl"
        )
        ensure_private_directory(self.persist_path.parent)
        self._receipts: dict[str, PostActionReceipt] = {}
        self._lock = threading.RLock()
        # Serialize journal mutations while readers continue to see committed receipts.
        self._writer_ready = checked_condition("runtime.post_action_receipt.writer_ready")
        self._writer_active = False
        self._unsynced: dict[str, AppendExtent] = {}
        self._load()

    @classmethod
    def get(cls) -> PostActionReceiptStore:
        if cls._instance is None:
            with cls._instance_lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    @property
    def hot_limit(self) -> int:
        return max(64, int(_HOT_LIMIT_FLAG.value()))

    @property
    def max_receipt_bytes(self) -> int:
        return max(16_384, int(_MAX_BYTES_FLAG.value()))

    def _prune_locked(self) -> None:
        while len(self._receipts) > self.hot_limit:
            oldest_id = next(iter(self._receipts))
            self._receipts.pop(oldest_id, None)

    def _load(self) -> None:
        if not self.persist_path.exists():
            return
        try:
            lines = read_bounded_line_tail(
                self.persist_path,
                max_lines=self.hot_limit,
                max_bytes=_HOT_LOAD_MAX_BYTES,
                complete_lines_only=True,
            )
            for tail_index, line in enumerate(lines, start=1):
                if not line.strip():
                    continue
                try:
                    data = json.loads(line)
                    receipt = PostActionReceipt(**data)
                    self._receipts[receipt.receipt_id] = _receipt_snapshot(receipt)
                    self._prune_locked()
                except _RECEIPT_LOAD_ERRORS as exc:
                    record_degradation(
                        "post_action_receipt",
                        exc,
                        action=f"skipped invalid receipt ledger tail item {tail_index}",
                    )
                    logger.warning(
                        "Skipped invalid post-action receipt tail item %s: %s",
                        tail_index,
                        exc,
                    )
        except OSError as exc:
            record_degradation("post_action_receipt", exc)
            logger.warning("Failed to read post-action receipts: %s", exc)

    @contextmanager
    def _journal_write(self) -> Iterator[None]:
        """Reserve the writer slot without holding a lock during journal I/O."""
        with self._writer_ready:
            if not self._writer_ready.wait_for(lambda: not self._writer_active, timeout=ACQUIRE_BUDGET_S):
                raise TimeoutError("Timed out waiting for the post-action receipt writer")
            self._writer_active = True
        try:
            yield
        finally:
            with self._writer_ready:
                self._writer_active = False
                self._writer_ready.notify()

    def record(self, receipt: PostActionReceipt) -> None:
        """Record and persist a new post-action receipt."""
        stored = _receipt_snapshot(receipt)
        _validate_receipt(stored)
        line = json.dumps(
            stored.to_dict(),
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        )
        byte_count = len(line.encode("utf-8")) + 1
        if byte_count > self.max_receipt_bytes:
            raise ValueError(
                "post-action receipt exceeds maximum serialized size: "
                f"{byte_count} > {self.max_receipt_bytes}"
            )
        try:
            with self._journal_write():
                with self._lock:
                    if stored.receipt_id in self._receipts:
                        raise ValueError(f"duplicate post-action receipt_id: {stored.receipt_id}")
                self._append_or_confirm(stored.receipt_id, line)
                with self._lock:
                    self._receipts[stored.receipt_id] = stored
                    self._prune_locked()
        except (AtomicWriteError, OSError) as exc:
            record_degradation("post_action_receipt", exc)
            logger.warning("Failed to confirm post-action receipt: %s", exc)
            raise

    def _append_or_confirm(self, receipt_id: str, line: str) -> None:
        pending = self._unsynced.get(receipt_id)
        if pending is not None:
            confirm_appended_line(self.persist_path, line, pending)
            del self._unsynced[receipt_id]
            return
        try:
            atomic_append_line(self.persist_path, line)
        except AppendOutcomeUnknownError as exc:
            if exc.extent is not None:
                self._unsynced[receipt_id] = exc.extent
            raise

    async def record_async(self, receipt: PostActionReceipt) -> None:
        await asyncio.to_thread(self.record, receipt)

    def get_receipt(self, receipt_id: str) -> PostActionReceipt | None:
        with self._lock:
            receipt = self._receipts.get(receipt_id)
        return _receipt_snapshot(receipt) if receipt is not None else None

    def get_by_will_id(self, will_receipt_id: str) -> list[PostActionReceipt]:
        with self._lock:
            matches = [receipt for receipt in self._receipts.values() if receipt.will_receipt_id == will_receipt_id]
        return [_receipt_snapshot(receipt) for receipt in matches]

    def list_receipts(self) -> list[PostActionReceipt]:
        with self._lock:
            receipts = tuple(self._receipts.values())
        return [_receipt_snapshot(receipt) for receipt in receipts]

    def clear(self) -> None:
        with self._journal_write():
            durable_unlink(self.persist_path, missing_ok=True)
            self._unsynced.clear()
            with self._lock:
                self._receipts.clear()


def _receipt_snapshot(receipt: PostActionReceipt) -> PostActionReceipt:
    if not isinstance(receipt, PostActionReceipt):
        raise TypeError("receipt must be a PostActionReceipt")
    return PostActionReceipt(**receipt.to_dict())


def _validate_receipt(receipt: PostActionReceipt) -> None:
    required = {
        "receipt_id": receipt.receipt_id,
        "will_receipt_id": receipt.will_receipt_id,
        "executor_name": receipt.executor_name,
        "welfare_transaction_id": receipt.welfare_transaction_id,
        "output_hash": receipt.output_hash,
    }
    missing = [name for name, value in required.items() if not str(value or "").strip()]
    if missing:
        raise ValueError("post-action receipt missing required fields: " + ", ".join(missing))
    if not receipt.output_hash.startswith("sha256:"):
        raise ValueError("post-action receipt output_hash must use sha256")


def get_post_action_receipt_store() -> PostActionReceiptStore:
    return PostActionReceiptStore.get()


__all__ = [
    "PostActionReceipt",
    "PostActionReceiptStore",
    "get_post_action_receipt_store",
]
