"""Bounded durable cold tier for memories that outlive hot indexes.

The memory facade has advertised a ``cold_store`` since its inventory became
measurable, but no service implemented that contract. This store is deliberately
small: SQLite durability, bounded lexical retrieval, and no model dependency.
It is the final archival fallback, not a second semantic authority.
"""

from __future__ import annotations

import json
import sqlite3
import time
import uuid
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from core.runtime.lockdep import checked_lock
from core.runtime.sqlite_search import literal_fts_query, sqlite_read_budget
from core.runtime.sqlite_support import connecting
from core.runtime.what_is_not_to_be_read import in_a_time_not_to_be_read

_MAX_CONTENT_BYTES = 2 * 1024 * 1024
_MAX_METADATA_BYTES = 256 * 1024
_QUERY_BUDGET_S = 0.15

_INDEX_SCHEMA = (
    """CREATE VIRTUAL TABLE cold_memory_text USING fts5(
        content, content='cold_memories', content_rowid='rowid', tokenize='porter unicode61'
    )""",
    """CREATE TRIGGER cold_memory_added AFTER INSERT ON cold_memories BEGIN
        INSERT INTO cold_memory_text(rowid, content) VALUES (new.rowid, new.content);
    END""",
    """CREATE TRIGGER cold_memory_removed AFTER DELETE ON cold_memories BEGIN
        INSERT INTO cold_memory_text(cold_memory_text, rowid, content) VALUES ('delete', old.rowid, old.content);
    END""",
    """CREATE TRIGGER cold_memory_changed AFTER UPDATE OF content ON cold_memories BEGIN
        INSERT INTO cold_memory_text(cold_memory_text, rowid, content) VALUES ('delete', old.rowid, old.content);
        INSERT INTO cold_memory_text(rowid, content) VALUES (new.rowid, new.content);
    END""",
    "INSERT INTO cold_memory_text(cold_memory_text) VALUES ('rebuild')",
)


def _metadata(value: str) -> dict[str, Any] | None:
    try:
        result = json.loads(value)
    except (TypeError, ValueError):
        return None
    return result if isinstance(result, dict) else None


class ColdMemoryStore:
    """Append-only archival memory with cheap bounded lexical recall."""

    backend_name = "sqlite-cold-memory"

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path).expanduser()
        self._lock = checked_lock("core.memory.cold_store", reentrant=True)
        self._ready = False
        self._item_count = 0
        self._initialize()

    def _connect(self, *, timeout: float = 10.0) -> sqlite3.Connection:
        connection = sqlite3.connect(str(self.db_path), timeout=timeout)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA synchronous=NORMAL")
        return connection

    def _initialize(self) -> None:
        from core.governance_context import local_internal_governed_scope
        from core.runtime.file_write_gateway import get_file_write_gateway

        with local_internal_governed_scope(
            "cold_store.initialize",
            domain="file_write",
            constraints={"artifact": "cold_memory_database"},
        ):
            get_file_write_gateway().ensure_directory(
                self.db_path.parent,
                source="cold_store.initialize",
            )
        with self._lock, connecting(self._connect()) as connection:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS cold_memories (
                    id TEXT PRIMARY KEY,
                    content TEXT NOT NULL,
                    metadata_json TEXT NOT NULL,
                    created_at REAL NOT NULL
                )
                """
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_cold_memories_created "
                "ON cold_memories(created_at DESC)"
            )
            connection.commit()
            # A reserved writer rechecks the schema so two initializers
            # cannot rebuild over one another or miss a new row.
            with connection:
                connection.execute("BEGIN IMMEDIATE")
                exists = connection.execute(
                    "SELECT 1 FROM sqlite_schema WHERE name='cold_memory_text' AND type='table'",
                ).fetchone()
                if exists is None:
                    for statement in _INDEX_SCHEMA:
                        connection.execute(statement)
            row = connection.execute(
                "SELECT COUNT(*) AS total FROM cold_memories"
            ).fetchone()
            self._item_count = int(row["total"] if row is not None else 0)
        self._ready = True

    def is_ready(self) -> bool:
        return self._ready and self.db_path.exists()

    def count(self) -> int:
        return self._item_count

    @property
    def health_item_count(self) -> int:
        """Exact committed count without reopening SQLite from health probes."""
        return self._item_count

    def add_memory(
        self,
        content: str,
        metadata: dict[str, Any] | None = None,
    ) -> bool:
        text = str(content or "").strip()
        if not text:
            return False
        if len(text.encode("utf-8")) > _MAX_CONTENT_BYTES:
            raise ValueError("cold memory content exceeds bounded record size")
        encoded_metadata = json.dumps(
            dict(metadata or {}),
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        )
        if len(encoded_metadata.encode("utf-8")) > _MAX_METADATA_BYTES:
            raise ValueError("cold memory metadata exceeds bounded record size")
        with self._lock, connecting(self._connect()) as connection:
            connection.execute(
                "INSERT INTO cold_memories(id, content, metadata_json, created_at) "
                "VALUES (?, ?, ?, ?)",
                (uuid.uuid4().hex, text, encoded_metadata, time.time()),
            )
            connection.commit()
            self._item_count += 1
        return True

    remember = add_memory
    store = add_memory
    write = add_memory

    def search(self, query: str, limit: int = 5) -> list[dict[str, Any]]:
        return self.search_admitted(query, limit, admits=None)

    def search_admitted(
        self, query: str, limit: int, *, admits: Callable[[str, Mapping[str, Any]], bool] | None,
    ) -> list[dict[str, Any]]:
        """Apply the caller's custody boundary before taking the top matches."""
        bounded_limit = max(0, min(int(limit), 50))
        if bounded_limit == 0:
            return []
        expression = literal_fts_query(str(query or ""))
        if query and not expression:
            return []
        unreadable, blocked = in_a_time_not_to_be_read("m.created_at")
        where = f"NOT ({unreadable})"
        with connecting(self._connect(timeout=_QUERY_BUDGET_S)) as connection, sqlite_read_budget(connection, _QUERY_BUDGET_S):
            if admits is not None:
                def admit(text: str, raw: str) -> bool:
                    metadata = _metadata(raw)
                    return metadata is not None and admits(text, metadata)

                connection.create_function("memory_admitted", 2, admit, deterministic=True)
                where += " AND memory_admitted(m.content, m.metadata_json)"
            if expression:
                rows = connection.execute(
                    "SELECT m.*, rank FROM cold_memory_text CROSS JOIN cold_memories m ON m.rowid = cold_memory_text.rowid "
                    f"WHERE cold_memory_text MATCH ? AND {where} ORDER BY rank LIMIT ?",
                    (expression, *blocked, bounded_limit),
                ).fetchall()
            else:
                rows = connection.execute(
                    f"SELECT m.*, 0.0 AS rank FROM cold_memories m WHERE {where} ORDER BY m.created_at DESC, m.id LIMIT ?",
                    (*blocked, bounded_limit),
                ).fetchall()

        results: list[dict[str, Any]] = []
        for row in rows:
            metadata = _metadata(row["metadata_json"]) or {}
            metadata.setdefault("timestamp", row["created_at"])
            relevance = -float(row["rank"])
            results.append(
                {
                    "id": str(row["id"]),
                    "content": str(row["content"]),
                    "metadata": metadata,
                    "created_at": float(row["created_at"]),
                    "score": relevance / (1 + relevance),
                    "source": "cold_store",
                }
            )
        return results

    retrieve = search
    get = search


__all__ = ["ColdMemoryStore"]
