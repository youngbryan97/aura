"""Local SQLite vector store with binary embeddings.

Aura's long-term memory should not keep high-dimensional vectors as JSON
float arrays. This module stores vectors as contiguous ``float32`` BLOBs and
streams rows during search, so legacy JSON is only read during explicit
migration.
"""
from __future__ import annotations

import heapq
import json
import logging
import sqlite3
import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from core.runtime.errors import record_degradation

logger = logging.getLogger("Aura.Memory.SQLiteVectorStore")


@dataclass(frozen=True)
class VectorRecord:
    id: str
    content: str
    metadata: dict[str, Any]
    score: float
    distance: float
    updated_at: float = 0.0


class SQLiteVectorStore:
    """Embedded local vector store backed by SQLite BLOB columns.

    This is deliberately dependency-light. If an operator installs sqlite-vec
    later, this schema can be mirrored into a virtual table, but the baseline
    runtime already avoids JSON vector bloat and cloud vector databases.
    """

    SCHEMA_VERSION = 1

    def __init__(self, db_path: str | Path, *, collection_name: str = "default") -> None:
        self.db_path = Path(db_path)
        self.collection_name = collection_name
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._ensure_schema()

    # ------------------------------------------------------------------
    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA busy_timeout=30000;")
        conn.execute("PRAGMA cache_size=-16000;")
        return conn

    def _ensure_schema(self) -> None:
        conn = self._connect()
        try:
            with conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS vector_records (
                        id TEXT PRIMARY KEY,
                        collection TEXT NOT NULL,
                        content TEXT NOT NULL,
                        metadata TEXT NOT NULL DEFAULT '{}',
                        embedding BLOB NOT NULL,
                        dim INTEGER NOT NULL,
                        dtype TEXT NOT NULL DEFAULT 'float32',
                        timestamp REAL NOT NULL,
                        updated_at REAL NOT NULL
                    )
                    """
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_vector_records_collection "
                    "ON vector_records(collection)"
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_vector_records_time "
                    "ON vector_records(collection, timestamp DESC)"
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS vector_store_meta (
                        key TEXT PRIMARY KEY,
                        value TEXT NOT NULL
                    )
                    """
                )
                conn.execute(
                    "INSERT OR REPLACE INTO vector_store_meta(key, value) VALUES (?, ?)",
                    ("schema_version", str(self.SCHEMA_VERSION)),
                )
        finally:
            conn.close()

    # ------------------------------------------------------------------
    @staticmethod
    def _as_float32(vector: Iterable[float] | np.ndarray) -> np.ndarray:
        arr = np.asarray(vector, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            raise ValueError("embedding vector is empty")
        arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)
        return np.ascontiguousarray(arr, dtype=np.float32)

    @staticmethod
    def _metadata_json(metadata: dict[str, Any] | None) -> str:
        return json.dumps(dict(metadata or {}), sort_keys=True, default=str)

    def upsert(
        self,
        record_id: str,
        content: str,
        embedding: Iterable[float] | np.ndarray,
        *,
        metadata: dict[str, Any] | None = None,
        collection: str | None = None,
    ) -> None:
        vector = self._as_float32(embedding)
        now = time.time()
        meta = dict(metadata or {})
        timestamp = float(meta.get("timestamp") or now)
        coll = collection or self.collection_name
        conn = self._connect()
        try:
            with conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO vector_records
                    (id, collection, content, metadata, embedding, dim, dtype, timestamp, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, 'float32', ?, ?)
                    """,
                    (
                        str(record_id),
                        coll,
                        str(content or ""),
                        self._metadata_json(meta),
                        sqlite3.Binary(vector.tobytes(order="C")),
                        int(vector.size),
                        timestamp,
                        now,
                    ),
                )
        finally:
            conn.close()

    def upsert_many(
        self,
        records: Iterable[tuple[str, str, Iterable[float] | np.ndarray, dict[str, Any]]],
        *,
        collection: str | None = None,
    ) -> int:
        rows: list[tuple[Any, ...]] = []
        coll = collection or self.collection_name
        now = time.time()
        for record_id, content, embedding, metadata in records:
            vector = self._as_float32(embedding)
            meta = dict(metadata or {})
            rows.append(
                (
                    str(record_id),
                    coll,
                    str(content or ""),
                    self._metadata_json(meta),
                    sqlite3.Binary(vector.tobytes(order="C")),
                    int(vector.size),
                    float(meta.get("timestamp") or now),
                    now,
                )
            )
        if not rows:
            return 0
        conn = self._connect()
        try:
            with conn:
                conn.executemany(
                    """
                    INSERT OR REPLACE INTO vector_records
                    (id, collection, content, metadata, embedding, dim, dtype, timestamp, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, 'float32', ?, ?)
                    """,
                    rows,
                )
            return len(rows)
        finally:
            conn.close()

    # ------------------------------------------------------------------
    def count(self, *, collection: str | None = None) -> int:
        coll = collection or self.collection_name
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT COUNT(*) AS n FROM vector_records WHERE collection = ?",
                (coll,),
            ).fetchone()
            return int(row["n"] if row else 0)
        finally:
            conn.close()

    def iter_records(self, *, collection: str | None = None, batch_size: int = 512) -> Iterator[dict[str, Any]]:
        coll = collection or self.collection_name
        conn = self._connect()
        try:
            cursor = conn.execute(
                """
                SELECT id, content, metadata, embedding, dim, timestamp, updated_at
                FROM vector_records
                WHERE collection = ?
                ORDER BY timestamp DESC
                """,
                (coll,),
            )
            for rows in iter(lambda: cursor.fetchmany(batch_size), []):
                for row in rows:
                    yield {
                        "id": row["id"],
                        "content": row["content"],
                        "metadata": _safe_json(row["metadata"]),
                        "embedding": row["embedding"],
                        "dim": int(row["dim"]),
                        "timestamp": float(row["timestamp"]),
                        "updated_at": float(row["updated_at"]),
                    }
        finally:
            conn.close()

    def list_records(self, *, collection: str | None = None, limit: int | None = None) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        for row in self.iter_records(collection=collection):
            records.append(
                {
                    "id": row["id"],
                    "content": row["content"],
                    "metadata": row["metadata"],
                }
            )
            if limit is not None and len(records) >= limit:
                break
        return records

    def query(
        self,
        embedding: Iterable[float] | np.ndarray,
        *,
        limit: int = 5,
        collection: str | None = None,
        min_score: float = -1.0,
        matches_metadata: Callable[[dict[str, Any]], bool] | None = None,
    ) -> list[VectorRecord]:
        limit = max(0, int(limit))
        if not limit:
            return []
        query = self._as_float32(embedding)
        q_norm = float(np.linalg.norm(query))
        if q_norm <= 1e-12:
            return []

        def scored_records() -> Iterator[VectorRecord]:
            for row in self.iter_records(collection=collection):
                metadata = row["metadata"]
                if row["dim"] != query.size:
                    continue
                if matches_metadata is not None and not matches_metadata(metadata):
                    continue
                vector = np.frombuffer(row["embedding"], dtype=np.float32)
                if vector.size != query.size:
                    continue
                denom = q_norm * float(np.linalg.norm(vector))
                if denom <= 1e-12:
                    continue
                score = float(np.dot(query, vector) / denom)
                if np.isfinite(score) and score >= min_score:
                    yield VectorRecord(
                        id=row["id"],
                        content=row["content"],
                        metadata=metadata,
                        score=score,
                        distance=1.0 - score,
                        updated_at=row["updated_at"],
                    )

        return heapq.nlargest(limit, scored_records(), key=lambda item: item.score)

    def touch_search_results(
        self, records: Iterable[VectorRecord], *, accessed_at: float,
    ) -> set[str]:
        """Refresh access on the exact versions read by a search."""
        conn = self._connect()
        updated: set[str] = set()
        try:
            with conn:
                for record in records:
                    metadata = {**record.metadata, "last_accessed": accessed_at}
                    if conn.execute(
                        """
                        UPDATE vector_records SET metadata = ?, updated_at = ?
                        WHERE collection = ? AND id = ? AND updated_at = ?
                        """,
                        (self._metadata_json(metadata), accessed_at, self.collection_name,
                         record.id, record.updated_at),
                    ).rowcount == 1:
                        updated.add(record.id)
            return updated
        finally:
            conn.close()

    def prune_where(
        self, matches_metadata: Callable[[dict[str, Any]], bool], *, batch_size: int = 256,
    ) -> int:
        """Delete matching metadata rows in one transaction with bounded reads."""
        if batch_size < 1:
            raise ValueError("prune batch size must be positive")
        conn = self._connect()
        removed = 0
        try:
            with conn:
                conn.execute("BEGIN IMMEDIATE")
                # Use keyset pagination because deleting shifts offset-based pages.
                last_rowid = None
                while True:
                    if last_rowid is None:
                        rows = conn.execute(
                            """
                            SELECT rowid, metadata FROM vector_records
                            WHERE collection = ? ORDER BY rowid LIMIT ?
                            """,
                            (self.collection_name, batch_size),
                        ).fetchall()
                    else:
                        rows = conn.execute(
                            """
                            SELECT rowid, metadata FROM vector_records
                            WHERE collection = ? AND rowid > ? ORDER BY rowid LIMIT ?
                            """,
                            (self.collection_name, last_rowid, batch_size),
                        ).fetchall()
                    if not rows:
                        return removed
                    last_rowid = rows[-1]["rowid"]
                    removed += conn.executemany(
                        "DELETE FROM vector_records WHERE rowid = ?",
                        ((row["rowid"],) for row in rows if matches_metadata(_safe_json(row["metadata"]))),
                    ).rowcount
        finally:
            conn.close()

    def clear(self, *, collection: str | None = None) -> None:
        coll = collection or self.collection_name
        conn = self._connect()
        try:
            with conn:
                conn.execute("DELETE FROM vector_records WHERE collection = ?", (coll,))
        finally:
            conn.close()

    def merge_records_atomic(
        self,
        *,
        winner_id: str,
        loser_ids: Iterable[str],
        content: str,
        embedding: Iterable[float] | np.ndarray,
        metadata: dict[str, Any],
        expected_updated_at: dict[str, float],
        collection: str | None = None,
    ) -> dict[str, Any]:
        """Compare-and-swap one consolidation cluster in a single SQLite transaction."""
        coll = collection or self.collection_name
        winner = str(winner_id)
        losers = sorted({str(item) for item in loser_ids if str(item) != winner})
        ids = [winner, *losers]
        if not losers:
            raise ValueError("atomic merge requires at least one loser")
        if set(expected_updated_at) != set(ids):
            raise ValueError("atomic merge revision set does not match cluster")

        vector = self._as_float32(embedding)
        now = time.time()
        placeholders = ",".join("?" for _ in ids)
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            rows = conn.execute(
                f"SELECT id, updated_at FROM vector_records "
                f"WHERE collection = ? AND id IN ({placeholders})",
                (coll, *ids),
            ).fetchall()
            observed = {str(row["id"]): float(row["updated_at"]) for row in rows}
            if set(observed) != set(ids):
                raise RuntimeError("memory cluster changed before atomic merge")
            for record_id, expected in expected_updated_at.items():
                if observed[record_id] != float(expected):
                    raise RuntimeError(f"memory revision changed before merge: {record_id}")

            winner_timestamp = float(metadata.get("timestamp") or now)
            updated = conn.execute(
                """
                UPDATE vector_records
                SET content = ?, metadata = ?, embedding = ?, dim = ?, dtype = 'float32',
                    timestamp = ?, updated_at = ?
                WHERE collection = ? AND id = ?
                """,
                (
                    str(content),
                    self._metadata_json(metadata),
                    sqlite3.Binary(vector.tobytes(order="C")),
                    int(vector.size),
                    winner_timestamp,
                    now,
                    coll,
                    winner,
                ),
            ).rowcount
            deleted = conn.execute(
                f"DELETE FROM vector_records WHERE collection = ? AND id IN "
                f"({','.join('?' for _ in losers)})",
                (coll, *losers),
            ).rowcount
            if updated != 1 or deleted != len(losers):
                raise RuntimeError(
                    f"atomic merge postcondition failed: updated={updated} deleted={deleted}"
                )
            remaining = conn.execute(
                f"SELECT id FROM vector_records WHERE collection = ? AND id IN ({placeholders})",
                (coll, *ids),
            ).fetchall()
            if [str(row["id"]) for row in remaining] != [winner]:
                raise RuntimeError("atomic merge verification did not leave exactly the winner")
            conn.commit()
            return {
                "winner_id": winner,
                "loser_ids": losers,
                "updated_at": now,
                "deleted": deleted,
            }
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def delete_records_atomic(
        self,
        *,
        record_ids: Iterable[str],
        expected_updated_at: dict[str, float],
        collection: str | None = None,
    ) -> int:
        """Delete an exact, revision-bound record set in one transaction."""
        coll = collection or self.collection_name
        ids = sorted({str(item) for item in record_ids})
        if not ids:
            return 0
        if set(expected_updated_at) != set(ids):
            raise ValueError("atomic delete revision set does not match record set")

        placeholders = ",".join("?" for _ in ids)
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            rows = conn.execute(
                f"SELECT id, updated_at FROM vector_records "
                f"WHERE collection = ? AND id IN ({placeholders})",
                (coll, *ids),
            ).fetchall()
            observed = {str(row["id"]): float(row["updated_at"]) for row in rows}
            if set(observed) != set(ids):
                raise RuntimeError("memory record set changed before atomic delete")
            for record_id, expected in expected_updated_at.items():
                if observed[record_id] != float(expected):
                    raise RuntimeError(f"memory revision changed before delete: {record_id}")

            deleted = conn.execute(
                f"DELETE FROM vector_records WHERE collection = ? AND id IN ({placeholders})",
                (coll, *ids),
            ).rowcount
            remaining = conn.execute(
                f"SELECT COUNT(*) AS n FROM vector_records "
                f"WHERE collection = ? AND id IN ({placeholders})",
                (coll, *ids),
            ).fetchone()
            if deleted != len(ids) or int(remaining["n"] if remaining else -1) != 0:
                raise RuntimeError(
                    f"atomic delete postcondition failed: expected={len(ids)} deleted={deleted}"
                )
            conn.commit()
            return deleted
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    # ------------------------------------------------------------------
    def migrate_legacy_json(
        self,
        json_path: str | Path,
        *,
        collection: str | None = None,
        remove_source: bool = False,
    ) -> int:
        """Migrate legacy ``[{id,text,vector,...}]`` JSON into BLOB storage."""
        path = Path(json_path)
        if not path.exists():
            return 0
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(raw, list):
                raise ValueError("legacy vector JSON must be a list of records")
            migrated: list[tuple[str, str, np.ndarray, dict[str, Any]]] = []
            for idx, item in enumerate(raw):
                if not isinstance(item, dict) or "vector" not in item:
                    continue
                metadata = dict(item.get("metadata") or {})
                if "timestamp" in item and "timestamp" not in metadata:
                    metadata["timestamp"] = item["timestamp"]
                metadata["legacy_json_source"] = str(path)
                migrated.append(
                    (
                        str(item.get("id") or f"legacy-{idx}"),
                        str(item.get("text") or item.get("content") or ""),
                        self._as_float32(item["vector"]),
                        metadata,
                    )
                )
            count = self.upsert_many(migrated, collection=collection)
            if remove_source and count:
                path.unlink()
            return count
        except (OSError, json.JSONDecodeError, sqlite3.Error, TypeError, ValueError) as exc:
            record_degradation("sqlite_vector_store", exc)
            logger.error("Legacy vector JSON migration failed for %s: %s", path, exc)
            raise


def _safe_json(value: str | bytes | None) -> dict[str, Any]:
    if not value:
        return {}
    try:
        if isinstance(value, bytes):
            value = value.decode("utf-8")
        parsed = json.loads(value)
        return parsed if isinstance(parsed, dict) else {}
    except (UnicodeDecodeError, json.JSONDecodeError, TypeError, ValueError):
        return {}


__all__ = ["SQLiteVectorStore", "VectorRecord"]
