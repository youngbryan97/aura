"""Reuse build-authored document vectors across restarts in one verified vector space."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from hashlib import sha256
from typing import Any

import numpy as np

from core.config import config
from core.runtime.chat_delivery_journal import canonical_request_hash

logger = logging.getLogger("Aura.StaticMeaningCache")
_SCHEMA = "aura.static_meaning_cache.v1"
_MAX_BYTES = 16 * 1024 * 1024
_CACHE_FILES = {
    "evidence_anchors": "evidence-anchor-vectors-v1.json",
    "core_capabilities": "core-capability-vectors-v1.json",
}


def _checked_rows(rows: Any, shape: tuple[int, int]) -> np.ndarray | None:
    try:
        vectors = np.asarray(rows, dtype=np.float32)
    except (TypeError, ValueError, OverflowError):
        return None
    if vectors.shape != shape or not np.isfinite(vectors).all():
        return None
    norms = np.linalg.norm(vectors, axis=1)
    return vectors if np.all((0.99 <= norms) & (norms <= 1.01)) else None


def measure_static_evidence(
    texts: tuple[str, ...], engine: Any, measure: Callable[[], list[Any | None]],
    *, cache_kind: str = "evidence_anchors",
) -> tuple[list[Any | None], Callable[[], None] | None]:
    """Read vectors and return a separate publication to run once the warm lock is released."""
    space_key = getattr(engine, "static_embedding_space", None)
    identity = space_key() if callable(space_key) else None
    width = getattr(engine, "VECTOR_DIM", None)
    if not identity or type(width) is not int or not 0 < width <= 2048:
        return measure(), None
    shape = len(texts), width
    key = canonical_request_hash({
        "vector_space": identity,
        "documents": [sha256(text.encode()).hexdigest() for text in texts],
    })
    path = config.paths.data_dir / _CACHE_FILES[cache_kind]
    try:
        with path.open("rb") as cache:
            content = cache.read(_MAX_BYTES + 1)
        if len(content) <= _MAX_BYTES:
            value = json.loads(content)
            if isinstance(value, dict) and value.get("schema") == _SCHEMA and value.get("key") == key:
                rows = value.get("rows")
                if canonical_request_hash(rows) == value.get("rows_sha256"):
                    restored = _checked_rows(rows, shape)
                    if restored is not None and space_key() == identity:
                        logger.info("Restored %d static vectors for %s.", len(restored), cache_kind)
                        return list(restored), None
    except FileNotFoundError:
        pass
    except (OSError, ValueError, TypeError, RecursionError) as exc:
        logger.info("Rebuilding static vectors for %s after a read failed (%s).", cache_kind, type(exc).__name__)

    measured = measure()
    vectors = _checked_rows(measured, shape)
    if vectors is None or space_key() != identity:
        return measured, None
    rows = vectors.tolist()
    payload = json.dumps({"schema": _SCHEMA, "key": key, "rows": rows,
                          "rows_sha256": canonical_request_hash(rows)}, separators=(",", ":"), allow_nan=False)
    if len(payload) > _MAX_BYTES:
        return measured, None

    def publish() -> None:
        from core.governance_context import local_internal_governed_scope
        from core.runtime.file_write_gateway import write_text_behind

        try:
            with local_internal_governed_scope(
                "static_meaning_cache.save", domain="state_mutation", receipt_prefix="static-evidence",
                constraints={"artifact": _SCHEMA, "operation": "replace"},
            ):
                write_text_behind(path, payload, source="static_meaning_cache.save")
        except (OSError, RuntimeError, ValueError) as exc:
            logger.info("Keeping the current evidence vectors after cache persistence failed (%s).", type(exc).__name__)

    return measured, publish
