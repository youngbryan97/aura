"""Concrete MemoryWriteGateway adapter.

Implements the abstract `core.runtime.gateways.MemoryWriteGateway` and
routes every memory write through:

  1. governance check (fail-closed if no authority is wired)
  2. durable staging of a schema-versioned record
  3. durable receipt for the exact staged bytes
  4. atomic publication followed by recall indexing

Concrete and load-bearing — flagship modules (BryanModelEngine,
AbstractionEngine, EnhancedMemorySystem) should call this gateway
instead of writing JSON to disk directly.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
import time
import uuid
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from core.memory.gateway_record_format import (
    MEMORY_RECORD_SCHEMA_VERSION,
    memory_record_identity,
    read_committed_memory_payload,
)
from core.memory.gateway_record_index import get_gateway_record_index
from core.runtime.atomic_writer import (
    DEFAULT_TEMP_PREFIX,
    async_atomic_write_json,
    async_durable_replace,
    async_durable_unlink,
    ensure_private_directory,
)
from core.runtime.errors import record_degradation
from core.runtime.file_read_gateway import StableFileIdentity
from core.runtime.gateways import (
    MemoryWriteGateway as MemoryWriteGatewayBase,
)
from core.runtime.gateways import (
    MemoryWriteReceipt as MemoryWriteReceiptDC,
)
from core.runtime.gateways import (
    MemoryWriteRequest,
)
from core.runtime.receipts import (
    MemoryWriteReceipt,
    get_receipt_store,
)
from core.runtime.state_ownership import state_root
from core.runtime.task_ownership import drain_owned_awaitable

logger = logging.getLogger("Aura.MemoryWriteGateway")
_SAFE_COMPONENT = re.compile(r"^[A-Za-z0-9_.-]{1,160}$")
_GOVERNANCE_DECISION_ERRORS = (
    AttributeError,
    LookupError,
    RuntimeError,
    TimeoutError,
    TypeError,
    ValueError,
)


def _default_memory_root() -> Path:
    test_runtime_root = str(os.environ.get("AURA_TEST_RUNTIME_ROOT") or "").strip()
    if test_runtime_root:
        return Path(test_runtime_root) / "memory"
    return state_root() / "memory"


def prepare_recall_projection(root: Path) -> Path:
    """Prepare the memory owner's fixed, rebuildable recall namespace."""
    directory = root / "_recall"
    database = directory / "records.sqlite3"
    if directory.is_symlink() or database.is_symlink():
        raise OSError("gateway recall projection has an unexpected symbolic link")
    ensure_private_directory(directory, durable=False)
    return database


class ConcreteMemoryWriteGateway(MemoryWriteGatewayBase):
    """Single canonical memory write authority.

    Each write is staged through atomic_writer and recorded as a
    MemoryWriteReceipt in the central receipt store. A governance
    authority must approve before persistence.
    """

    def __init__(
        self,
        *,
        root: Path | None = None,
        governance_decide: Callable[..., Any] | None = None,
    ):
        self.root = Path(root) if root else _default_memory_root()
        self.root.mkdir(parents=True, exist_ok=True)
        self._governance = governance_decide
        self._mutation_lock = asyncio.Lock()
        self._quarantine_dir = self.root / "_quarantine"
        self._quarantine_dir.mkdir(exist_ok=True)

    def is_ready(self) -> bool:
        """Health-contract liveness probe for the canonical memory write path."""
        return bool(
            self.root.exists()
            and self.root.is_dir()
            and self._quarantine_dir.exists()
            and self._quarantine_dir.is_dir()
            and callable(self._governance)
        )

    async def write(self, request: MemoryWriteRequest) -> MemoryWriteReceiptDC:
        # Authorize and persist the same JSON-compatible snapshot. A caller
        # can change its mapping while governance or another admitted write waits.
        snapshot = await asyncio.to_thread(_snapshot_write_request, request)
        family = _safe_component((snapshot.metadata or {}).get("family", "episodic"), "family")
        record_id = _safe_component(
            (snapshot.metadata or {}).get("record_id") or f"mem-{uuid.uuid4()}",
            "record_id",
        )
        approved, gov_receipt_id = await self._authorize(family, snapshot)
        if not approved:
            raise PermissionError(
                f"MemoryWriteGateway: governance denied write to family '{family}'"
            )
        target = self.root / family / f"{record_id}.json"
        receipt_id = f"memwr-{uuid.uuid4()}"
        staged = target.with_name(f"{DEFAULT_TEMP_PREFIX}{receipt_id}.pending")
        payload = {
            "content": snapshot.content,
            "metadata": snapshot.metadata or {},
            "cause": snapshot.cause,
            "governance_receipt_id": gov_receipt_id or snapshot.receipt_id,
            "memory_write_receipt_id": receipt_id,
            "written_at": time.time(),
        }

        async def persist() -> MemoryWriteReceiptDC:
            if await asyncio.to_thread(target.parent.is_symlink):
                raise PermissionError("a memory family must be a real directory")
            try:
                await async_atomic_write_json(
                    staged,
                    payload,
                    schema_version=MEMORY_RECORD_SCHEMA_VERSION,
                    schema_name=f"memory.{family}",
                )
                bytes_written, digest = await asyncio.to_thread(_record_fingerprint, staged)
                receipt_store = await asyncio.to_thread(get_receipt_store)
                emitted_receipt = await asyncio.to_thread(
                    receipt_store.emit,
                    MemoryWriteReceipt(
                        receipt_id=receipt_id,
                        cause=snapshot.cause,
                        family=family,
                        record_id=record_id,
                        bytes_written=bytes_written,
                        schema_version=MEMORY_RECORD_SCHEMA_VERSION,
                        governance_receipt_id=gov_receipt_id or snapshot.receipt_id,
                        metadata={"path": str(target), "staged_path": str(staged), "record_sha256": digest},
                    ),
                )
                await async_durable_replace(staged, target)
            except (OSError, RuntimeError, TypeError, ValueError) as exc:
                try:
                    await async_durable_unlink(staged, missing_ok=True)
                except (OSError, RuntimeError, ValueError) as cleanup_exc:
                    record_degradation(
                        "memory_write_gateway",
                        cleanup_exc,
                        severity="warning",
                        action="a failed memory publication left an unpublished staged record",
                        enforce_failure_policy=False,
                        extra={"family": family, "record_id": record_id},
                    )
                raise RuntimeError("memory_write_publication_failed") from exc
            return MemoryWriteReceiptDC(
                record_id=record_id,
                receipt_id=emitted_receipt.receipt_id,
                bytes_written=bytes_written,
                schema_version=MEMORY_RECORD_SCHEMA_VERSION,
            )

        return await self._commit_in_recall_order(target, persist)

    async def _commit_in_recall_order[T](self, path: Path, mutate: Callable[[], Awaitable[T]]) -> T:
        """Drain admitted persistence before the record is released to recall."""
        async def finish() -> T:
            index = get_gateway_record_index(self.root)
            index.begin_gateway_change(path)
            try:
                return await mutate()
            finally:
                await asyncio.to_thread(index.note_change, path, completes_gateway_change=True)

        async with self._mutation_lock:
            drained = await drain_owned_awaitable(finish(), name="memory_gateway.commit", owner="memory_write_gateway")
            result = drained.task.result()
        if drained.cancellation is not None:
            raise drained.cancellation
        return result

    async def read_record(self, *, family: str, record_id: str) -> dict[str, Any] | None:
        """Read a named record after any in-flight write or rollback finishes."""
        family = _safe_component(family, "family")
        record_id = _safe_component(record_id, "record_id")
        if family.startswith("_"):
            return None
        target = self.root / family / f"{record_id}.json"
        async with self._mutation_lock:
            return await asyncio.to_thread(read_committed_memory_payload, target)

    async def quarantine(self, record_id: str, reason: str) -> None:
        record_id = _safe_component(record_id, "record_id")
        located = await asyncio.to_thread(_find_memory_record, self.root, record_id)
        if located is None:
            return
        family, candidate, revision = located
        request = MemoryWriteRequest(
            content="",
            metadata={
                "family": family,
                "record_id": record_id,
                "source": "memory_quarantine",
                "quarantine": True,
            },
            cause="memory_write_gateway.quarantine",
        )
        approved, gov_receipt_id = await self._authorize(family, request)
        if not approved:
            raise PermissionError(
                f"MemoryWriteGateway: governance denied quarantine of '{family}/{record_id}'"
            )
        target = self._quarantine_dir / f"{family}_{record_id}.json"

        async def persist() -> None:
            if await asyncio.to_thread(memory_record_identity, candidate) != revision:
                raise RuntimeError("memory_quarantine_source_changed")
            if await asyncio.to_thread(target.parent.is_symlink):
                raise PermissionError("memory quarantine must be a real directory")
            if await asyncio.to_thread(target.exists):
                raise FileExistsError(f"quarantine target already exists: {target}")
            try:
                await async_durable_replace(candidate, target)
                bytes_written = await asyncio.to_thread(lambda: target.stat().st_size)
                await asyncio.to_thread(
                    get_receipt_store().emit,
                    MemoryWriteReceipt(
                        receipt_id=f"memwr-{uuid.uuid4()}",
                        cause=request.cause,
                        family="_quarantine",
                        record_id=f"{family}.{record_id}",
                        bytes_written=bytes_written,
                        schema_version=1,
                        governance_receipt_id=gov_receipt_id,
                        metadata={
                            "path": str(target),
                            "operation": "quarantine",
                            "source_family": family,
                            "reason": str(reason or "")[:500],
                        },
                    ),
                )
            except (OSError, RuntimeError, TypeError, ValueError) as exc:
                try:
                    if await asyncio.to_thread(target.exists):
                        await async_durable_replace(target, candidate)
                except (OSError, RuntimeError, TypeError, ValueError) as rollback_exc:
                    record_degradation(
                        "memory_write_gateway",
                        rollback_exc,
                        severity="critical",
                        action="memory quarantine receipt failed and rollback also failed",
                        enforce_failure_policy=False,
                        extra={"source": str(candidate), "target": str(target)},
                    )
                    raise RuntimeError(
                        "memory_quarantine_receipt_failed_and_rollback_failed:"
                        f"{exc}; rollback={rollback_exc}"
                    ) from rollback_exc
                raise RuntimeError(f"memory_quarantine_receipt_failed_rolled_back:{exc}") from exc

        await self._commit_in_recall_order(candidate, persist)
        logger.warning(
            "MemoryWriteGateway quarantined record %s/%s: %s",
            family,
            record_id,
            str(reason or "")[:500],
        )

    async def _authorize(
        self,
        family: str,
        request: MemoryWriteRequest,
    ) -> tuple[bool, str | None]:
        from core.governance_context import get_active_governance, require_governance

        active = get_active_governance()
        if active is not None:
            token = require_governance(
                "memory_write_gateway.write",
                strict=True,
                allowed_domains={"memory_write"},
            )
            return True, token.receipt_id
        if self._governance is None:
            logger.warning(
                "MemoryWriteGateway has no governance authority; denying write to family '%s' (fail-closed).",
                family,
            )
            return False, None
        try:
            decision = self._governance(
                domain="memory_write",
                action=family,
                cause=request.cause,
                context={
                    "family": family,
                    "record_id": (request.metadata or {}).get("record_id"),
                    "memory_type": str(family or "").strip().lower(),
                    "memory_source": str((request.metadata or {}).get("source") or "").strip().lower().replace("-", "_"),
                    "memory_metadata": _safe_memory_metadata(request.metadata or {}),
                    "explicit_observational_memory_write": bool(
                        (request.metadata or {}).get("explicit_memory_request")
                        or (request.metadata or {}).get("session_memory_pin")
                    ),
                    "user_facing_memory_write": bool(
                        (request.metadata or {}).get("explicit_memory_request")
                        or (request.metadata or {}).get("session_memory_pin")
                        or (request.metadata or {}).get("source") in {"user", "chat_api", "desktop_ui", "session_memory_pin"}
                    ),
                    "high_risk_memory_write": bool(
                        (request.metadata or {}).get("belief_update")
                        or (request.metadata or {}).get("identity_rewrite")
                        or (request.metadata or {}).get("self_model_write")
                    ),
                    "content_length": len(str(request.content or "")),
                    "content_sha256": hashlib.sha256(
                        str(request.content or "").encode("utf-8", errors="replace")
                    ).hexdigest(),
                },
            )
            if asyncio.iscoroutine(decision):
                decision = await decision
        except _GOVERNANCE_DECISION_ERRORS as exc:
            record_degradation('memory_write_gateway', exc)
            logger.warning(
                "MemoryWriteGateway governance call failed; denying write (fail-closed): %s",
                exc,
            )
            return False, None
        if isinstance(decision, dict):
            receipt_id = decision.get("receipt_id")
            return bool(decision.get("approved")), str(receipt_id) if receipt_id else None
        approved = getattr(decision, "is_approved", None)
        if callable(approved):
            receipt_id = getattr(decision, "receipt_id", None)
            return bool(approved()), str(receipt_id) if receipt_id else None
        return bool(decision), None


def _snapshot_write_request(request: MemoryWriteRequest) -> MemoryWriteRequest:
    content, metadata = json.loads(json.dumps((request.content, request.metadata), default=str))
    return MemoryWriteRequest(content, metadata, request.receipt_id, request.cause)


def _safe_component(value: Any, label: str) -> str:
    text = str(value or "").strip()
    if text in {".", ".."} or not _SAFE_COMPONENT.fullmatch(text):
        raise ValueError(
            f"memory {label} must be 1-160 letters, digits, dot, dash, or underscore"
        )
    return text


def _safe_memory_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    sensitive_markers = (
        "authorization",
        "cookie",
        "credential",
        "password",
        "secret",
        "token",
    )
    safe: dict[str, Any] = {}
    for key, value in list(metadata.items())[:64]:
        label = str(key)[:160]
        if any(marker in label.casefold() for marker in sensitive_markers):
            safe[label] = "[REDACTED]"
        elif isinstance(value, (bool, int, float)) or value is None:
            safe[label] = value
        elif isinstance(value, str):
            safe[label] = value[:240]
        elif isinstance(value, (list, tuple, set, frozenset)):
            safe[label] = [str(item)[:120] for item in list(value)[:16]]
        elif isinstance(value, dict):
            safe[label] = f"<mapping:{len(value)}>"
        else:
            safe[label] = f"<{type(value).__qualname__}>"
    return safe


def _record_fingerprint(path: Path) -> tuple[int, str]:
    with path.open("rb") as record:
        return os.fstat(record.fileno()).st_size, hashlib.file_digest(record, "sha256").hexdigest()


def _find_memory_record(root: Path, record_id: str) -> tuple[str, Path, StableFileIdentity] | None:
    match = None
    for family_dir in root.iterdir():
        if not family_dir.is_dir() or family_dir.name.startswith("_"):
            continue
        candidate = family_dir / f"{record_id}.json"
        revision = memory_record_identity(candidate)
        if revision is None:
            continue
        if match is not None:
            raise ValueError("memory record ID matches more than one family")
        match = family_dir.name, candidate, revision
    return match


_global: ConcreteMemoryWriteGateway | None = None


async def _default_memory_governance_decide(**kwargs: Any) -> dict[str, Any]:
    from core.governance.will_client import WillClient, WillRequest

    decision = await WillClient().decide_async(
        WillRequest(
            content=f"memory write:{kwargs.get('action', 'unknown')}",
            source="memory_write_gateway",
            domain="memory_write",
            priority=0.7,
            context=dict(kwargs),
        )
    )
    return {
        "approved": WillClient.is_approved(decision),
        "receipt_id": getattr(decision, "receipt_id", None),
    }


def get_memory_write_gateway(*, root: Path | None = None) -> ConcreteMemoryWriteGateway:
    """Return the process gateway, honoring explicit roots as contracts.

    A caller passing an explicit root (proof scenarios, sandboxes) must
    get a gateway bound to THAT root — the old accessor silently
    returned the pre-existing singleton, so a unified-scenario write
    'succeeded' into ~/.aura/memory while the scenario's continuity
    check correctly found its own root empty (fake-pass shape). Explicit
    -root callers now get a dedicated instance; the global singleton
    stays reserved for default-root callers and is never hijacked.
    """
    global _global
    if root is not None:
        resolved = Path(root)
        if _global is not None and Path(_global.root) == resolved:
            return _global
        return ConcreteMemoryWriteGateway(
            root=resolved, governance_decide=_default_memory_governance_decide
        )
    if _global is None:
        _global = ConcreteMemoryWriteGateway(root=None, governance_decide=_default_memory_governance_decide)
    return _global


def reset_memory_write_gateway() -> None:
    global _global
    _global = None
