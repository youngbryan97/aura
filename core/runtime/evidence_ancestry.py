"""Observed evidence dependencies shared across faculty calls and retained state."""
from __future__ import annotations

import hashlib
import json
from _thread import LockType
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from threading import Lock
from typing import Any

MODEL_ROOT = "her model"
UNKNOWN_ROOT = "unverified evidence ancestry"
_MAX_ROOTS = 64


@dataclass
class EvidenceReads:
    """The dependencies observed in one operation, including its child calls."""

    _roots: set[str] = field(default_factory=set)
    _closed: bool = False
    _lock: LockType = field(default_factory=Lock)

    def add(self, roots: frozenset[str]) -> None:
        with self._lock:
            if not self._closed:
                self._roots.update(roots)
                if len(self._roots) > _MAX_ROOTS:
                    self._roots = {UNKNOWN_ROOT} | (self._roots & {MODEL_ROOT})

    def snapshot(self) -> frozenset[str]:
        with self._lock:
            return frozenset(self._roots)

    def close(self) -> frozenset[str]:
        with self._lock:
            self._closed = True
            return frozenset(self._roots)


_ACTIVE: ContextVar[EvidenceReads | None] = ContextVar("aura_evidence_reads", default=None)


@contextmanager
def observe_evidence(*, propagate: bool = True) -> Iterator[EvidenceReads]:
    """Give each computation its own witness, with optional propagation on exit."""
    parent = _ACTIVE.get()
    reads = EvidenceReads()
    token = _ACTIVE.set(reads)
    try:
        yield reads
    finally:
        found = reads.close()
        _ACTIVE.reset(token)
        if propagate and parent is not None:
            parent.add(found)


def note_evidence(roots: frozenset[str]) -> None:
    reads = _ACTIVE.get()
    if reads is not None:
        reads.add(roots)


def note_model_evidence() -> None:
    note_evidence(frozenset({MODEL_ROOT}))


def observed_roots() -> frozenset[str]:
    reads = _ACTIVE.get()
    return reads.snapshot() if reads is not None else frozenset()


def _digest(payload: Mapping[str, Any] | bytes) -> str:
    encoded = payload if isinstance(payload, bytes) else json.dumps(payload, separators=(",", ":"), ensure_ascii=True).encode()
    return hashlib.sha256(encoded).hexdigest()


def retained_ancestry(payload: Mapping[str, Any] | bytes) -> dict[str, Any] | None:
    roots = observed_roots()
    return {"sha256": _digest(payload), "roots": sorted(roots)} if roots else None


def retained_roots(payload: Mapping[str, Any] | bytes, ancestry: Any, *, record: str) -> frozenset[str]:
    if not payload:
        return frozenset()
    root = f"retained:{record}"
    if ancestry is None:
        # Legacy records and writes made outside an observation scope carry
        # identity but no evidence of what produced the value.
        return frozenset({root, UNKNOWN_ROOT})
    if not isinstance(ancestry, dict):
        return frozenset({root, UNKNOWN_ROOT})
    roots = ancestry.get("roots")
    if (
        not isinstance(roots, list) or not 0 < len(roots) <= _MAX_ROOTS
        or any(not isinstance(item, str) or not item for item in roots)
        or ancestry.get("sha256") != _digest(payload)
    ):
        return frozenset({root, UNKNOWN_ROOT})
    return frozenset({root, *roots})
