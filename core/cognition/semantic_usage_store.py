"""Durable, bounded rows for contextual usage and subsequent interpretations."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from core.language.contextual_usage import MeaningFeedback, UsageEvent
from core.runtime.sqlite_support import connecting
from core.runtime.state_ownership import assert_state_path_allowed


class SemanticUsageStore:
    """Persist an accepted exposure without serializing the hypothesis graph."""

    def __init__(self, path: Path) -> None:
        from core.governance_context import local_internal_governed_scope
        from core.runtime.file_write_gateway import get_file_write_gateway

        assert_state_path_allowed(path, source="semantic_usage")
        self.path = path
        self._revision = 0
        with local_internal_governed_scope("semantic_usage", domain="state_mutation"):
            gateway = get_file_write_gateway()
            gateway.ensure_directory(path.parent, source="semantic_usage")
            if not path.exists():
                gateway.write_bytes_if_absent(path, b"", source="semantic_usage")
        with connecting(self._connect()) as conn:
            conn.execute("""CREATE TABLE IF NOT EXISTS usage (
                source_id TEXT PRIMARY KEY, payload TEXT NOT NULL
            )""")
            conn.execute("""CREATE TABLE IF NOT EXISTS meaning (
                source_id TEXT PRIMARY KEY, usage_id TEXT NOT NULL, payload TEXT NOT NULL,
                FOREIGN KEY (usage_id) REFERENCES usage(source_id) ON DELETE CASCADE
            )""")
            conn.execute("CREATE INDEX IF NOT EXISTS meaning_usage ON meaning(usage_id)")
            conn.execute("""CREATE TABLE IF NOT EXISTS counters (
                name TEXT PRIMARY KEY, value INTEGER NOT NULL
            )""")

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path, timeout=5.0)
        conn.execute("PRAGMA foreign_keys=ON")
        return conn

    @staticmethod
    def _usage_row(event: UsageEvent) -> tuple[str, str]:
        return event.source_id, json.dumps(event.to_dict(), allow_nan=False)

    @staticmethod
    def _meaning_row(event: MeaningFeedback) -> tuple[str, str, str]:
        return event.source_id, event.usage_source_id, json.dumps(event.to_dict(), allow_nan=False)

    def restore(
        self, *, legacy_events: dict[str, UsageEvent],
        legacy_feedback: dict[str, MeaningFeedback], legacy_count: int,
    ) -> tuple[dict[str, UsageEvent], dict[str, MeaningFeedback], int]:
        """Import an older verified snapshot once, then read the retained rows."""
        with connecting(self._connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            counters = dict(conn.execute("SELECT name, value FROM counters"))
            count = counters.get("usage")
            self._revision = counters.get("revision", 0)
            conn.execute("INSERT OR IGNORE INTO counters VALUES ('revision', 0)")
            if count is None:
                conn.executemany("INSERT INTO usage VALUES (?, ?)",
                                 (self._usage_row(event) for event in legacy_events.values()))
                conn.executemany("INSERT INTO meaning VALUES (?, ?, ?)",
                                 (self._meaning_row(event) for event in legacy_feedback.values()))
                conn.execute("INSERT INTO counters VALUES ('usage', ?)", (legacy_count,))
                return legacy_events, legacy_feedback, legacy_count
            events = {
                event.source_id: event for payload, in conn.execute("SELECT payload FROM usage ORDER BY rowid")
                for event in (UsageEvent.from_dict(json.loads(payload)),)
            }
            feedback = {
                event.source_id: event for payload, in conn.execute("SELECT payload FROM meaning ORDER BY rowid")
                for event in (MeaningFeedback(**json.loads(payload)),)
            }
            return events, feedback, int(count)

    def _begin_write(self, conn: sqlite3.Connection) -> None:
        changed = conn.execute(
            "UPDATE counters SET value=value+1 WHERE name='revision' AND value=?",
            (self._revision,),
        )
        if changed.rowcount != 1:
            raise RuntimeError("contextual usage has a different active writer")

    def add_usage(self, event: UsageEvent, *, evict: str | None) -> None:
        with connecting(self._connect()) as conn:
            self._begin_write(conn)
            if evict is not None:
                conn.execute("DELETE FROM usage WHERE source_id=?", (evict,))
            conn.execute("INSERT INTO usage VALUES (?, ?)", self._usage_row(event))
            conn.execute("UPDATE counters SET value=value+1 WHERE name='usage'")
        self._revision += 1

    def add_feedback(self, event: MeaningFeedback, *, evict: str | None) -> None:
        with connecting(self._connect()) as conn:
            self._begin_write(conn)
            if evict is not None:
                conn.execute("DELETE FROM meaning WHERE source_id=?", (evict,))
            conn.execute("INSERT INTO meaning VALUES (?, ?, ?)", self._meaning_row(event))
        self._revision += 1
