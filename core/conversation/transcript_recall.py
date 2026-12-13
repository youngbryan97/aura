"""Searchable, source-bound user statements from the durable transcript."""

from __future__ import annotations

import re
import sqlite3
import time
import unicodedata
from dataclasses import dataclass

from core.runtime.what_is_not_to_be_read import in_a_time_not_to_be_read

# Keep postings on disk and read passages from the canonical turn, with no
# second copy of the speech. The ledger distinguishes indexed rows from turns
# still awaiting backfill, including when an old turn is removed mid-migration.
SCHEMA = """
CREATE VIRTUAL TABLE IF NOT EXISTS transcript_speech USING fts5(
    content, content='turns', content_rowid='rowid', tokenize='porter unicode61'
);
CREATE TABLE IF NOT EXISTS indexed_speech (rowid INTEGER PRIMARY KEY);
CREATE TABLE IF NOT EXISTS speech_index_progress (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    indexed_through INTEGER NOT NULL,
    backfill_through INTEGER NOT NULL
);
INSERT OR IGNORE INTO speech_index_progress
    SELECT 1, 0, COALESCE(MAX(rowid), 0) FROM turns;
CREATE TRIGGER IF NOT EXISTS speech_added AFTER INSERT ON turns WHEN new.role = 'user' BEGIN
    INSERT INTO transcript_speech(rowid, content) VALUES (new.rowid, new.content);
    INSERT INTO indexed_speech(rowid) VALUES (new.rowid);
END;
CREATE TRIGGER IF NOT EXISTS speech_removed AFTER DELETE ON turns BEGIN
    INSERT INTO transcript_speech(transcript_speech, rowid, content)
        SELECT 'delete', old.rowid, old.content FROM indexed_speech WHERE rowid = old.rowid;
    DELETE FROM indexed_speech WHERE rowid = old.rowid;
END;
CREATE TRIGGER IF NOT EXISTS speech_changed AFTER UPDATE OF role, content ON turns BEGIN
    INSERT INTO transcript_speech(transcript_speech, rowid, content)
        SELECT 'delete', old.rowid, old.content FROM indexed_speech WHERE rowid = old.rowid;
    DELETE FROM indexed_speech WHERE rowid = old.rowid;
    INSERT INTO transcript_speech(rowid, content) SELECT new.rowid, new.content WHERE new.role = 'user';
    INSERT INTO indexed_speech(rowid) SELECT new.rowid WHERE new.role = 'user';
END;
"""

BACKFILL_TURNS = 128
CUE_CHARS = 1024
CUE_TERMS = 32
QUERY_BUDGET_S = 0.15


@dataclass(frozen=True, slots=True)
class PriorStatement:
    turn_id: str
    session_id: str
    created_at: float
    passage: str


def needs_backfill(con: sqlite3.Connection) -> bool:
    return bool(con.execute(
        "SELECT indexed_through < backfill_through FROM speech_index_progress WHERE id = 1",
    ).fetchone()[0])


def backfill(con: sqlite3.Connection) -> bool:
    """Index one bounded page of older speech in the caller's write transaction."""
    start, target = con.execute(
        "SELECT indexed_through, backfill_through FROM speech_index_progress WHERE id = 1",
    ).fetchone()
    if start >= target:
        return False
    page = con.execute(
        "SELECT rowid FROM turns WHERE rowid > ? AND rowid <= ? ORDER BY rowid LIMIT ?",
        (start, target, BACKFILL_TURNS),
    ).fetchall()
    end = page[-1][0] if len(page) == BACKFILL_TURNS else target
    unreadable, blocked = in_a_time_not_to_be_read("t.created_at")
    # Bookkeeping changes after the insert, in the same transaction.
    where = (" t.rowid > ? AND t.rowid <= ? AND t.role = 'user'"
             f" AND NOT ({unreadable}) AND NOT EXISTS"
             " (SELECT 1 FROM indexed_speech i WHERE i.rowid = t.rowid)")
    params = (start, end, *blocked)
    con.execute("INSERT INTO transcript_speech(rowid, content) SELECT t.rowid, t.content FROM turns t WHERE" + where,
                params)
    con.execute("INSERT INTO indexed_speech(rowid) SELECT t.rowid FROM turns t WHERE" + where, params)
    con.execute("UPDATE speech_index_progress SET indexed_through = ? WHERE id = 1", (end,))
    return end < target


def cue_expression(cue: str) -> str:
    """Compile literal words into FTS syntax. Operators in speech stay words."""
    words = re.findall(r"[^\W_]+", unicodedata.normalize("NFC", cue[:CUE_CHARS]).casefold())
    return " OR ".join(f'"{word}"' for word in list(dict.fromkeys(words))[:CUE_TERMS])


def read_statements(
    con: sqlite3.Connection, *, scope_filter: str, scope_args: tuple[str, ...],
    before: float, limit: int, cue: str | None,
) -> list[PriorStatement]:
    """Apply custody and the read boundary before selecting any passages."""
    unreadable, blocked = in_a_time_not_to_be_read("t.created_at")
    where = f"{scope_filter} AND t.role = 'user' AND t.created_at < ? AND NOT ({unreadable})"
    args = (*scope_args, before, *blocked, limit)
    if cue is None:
        rows = con.execute(
            "SELECT t.id, t.session_id, t.created_at, substr(t.content, 1, 401) "
            "FROM turns t JOIN sessions s ON s.id = t.session_id "
            f"WHERE {where} AND t.content <> '' ORDER BY t.created_at DESC, t.rowid DESC LIMIT ?", args,
        )
    else:
        expression = cue_expression(cue)
        if not expression:
            return []
        deadline = time.monotonic() + QUERY_BUDGET_S
        con.set_progress_handler(lambda: int(time.monotonic() >= deadline), 1000)
        try:
            rows = con.execute(
                "SELECT t.id, t.session_id, t.created_at, snippet(transcript_speech, 0, '', '', ' … ', 32) "
                "FROM transcript_speech JOIN turns t ON t.rowid = transcript_speech.rowid "
                "JOIN sessions s ON s.id = t.session_id "
                f"WHERE transcript_speech MATCH ? AND {where} ORDER BY rank, t.created_at DESC, t.rowid DESC LIMIT ?",
                (expression, *args),
            ).fetchall()
        finally:
            con.set_progress_handler(None, 0)
    return [PriorStatement(*row) for row in rows]
