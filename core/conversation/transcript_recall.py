"""Searchable, source-bound user statements from the durable transcript."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass

from core.runtime.sqlite_search import fts_disjunction, literal_fts_terms, sqlite_read_budget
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
QUERY_BUDGET_S = 0.15
EXACT_QUERY_FIRST_BUDGET_S = 0.01
# The unit-weight FTS5 BM25 contribution of one ubiquitous term is below
# (1 + 1.2) × 10⁻⁶. Round the bound up to allow for floating point sums.
COMMON_TERM_UPPER_BOUND = 3e-6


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


def _separate_common_terms(con: sqlite3.Connection, terms: tuple[str, ...]) -> tuple[str, float] | None:
    """Read document frequencies in the same tokenization as the speech index."""
    if len(terms) < 2:
        return None
    con.execute("CREATE VIRTUAL TABLE temp.cue_terms USING fts5(content, tokenize='porter unicode61')")
    con.execute("CREATE VIRTUAL TABLE temp.cue_vocabulary USING fts5vocab(temp, cue_terms, 'instance')")
    con.execute("CREATE VIRTUAL TABLE temp.speech_vocabulary USING fts5vocab(main, transcript_speech, 'row')")
    con.executemany("INSERT INTO cue_terms(rowid, content) VALUES (?, ?)", enumerate(terms, 1))
    frequencies = con.execute(
        "SELECT v.doc, coalesce(s.doc, 0) FROM cue_vocabulary v "
        "LEFT JOIN speech_vocabulary s ON s.term = v.term ORDER BY v.doc",
    ).fetchall()
    if [row[0] for row in frequencies] != list(range(1, len(terms) + 1)):
        return None
    count = con.execute("SELECT COUNT(*) FROM indexed_speech").fetchone()[0]
    common = sum(2 * frequency >= count for _, frequency in frequencies)
    rare = tuple(terms[index - 1] for index, frequency in frequencies if 0 < 2 * frequency < count)
    return (fts_disjunction(rare), common * COMMON_TERM_UPPER_BOUND) if common and rare else None


def _certified_prefix(rows: list[sqlite3.Row], limit: int, omitted_score: float) -> list[sqlite3.Row]:
    """Return passages whose membership is invariant under the omitted contributions."""
    for count in range(min(len(rows), limit), 0, -1):
        best_outside = rows[count][-1] if count < len(rows) else 0.0
        if rows[count - 1][-1] > best_outside + omitted_score:
            return rows[:count]
    return []


def read_statements(
    con: sqlite3.Connection, *, scope_filter: str, scope_args: tuple[str, ...],
    before: float, limit: int, cue: str | None, earliest: bool,
) -> list[PriorStatement]:
    """Apply custody and the read boundary before selecting any passages."""
    unreadable, blocked = in_a_time_not_to_be_read("t.created_at")
    where = f"{scope_filter} AND t.role = 'user' AND t.created_at < ? AND NOT ({unreadable})"
    args = (*scope_args, before, *blocked, limit)
    if cue is None:
        direction = "ASC" if earliest else "DESC"
        rows = con.execute(
            "SELECT t.id, t.session_id, t.created_at, substr(t.content, 1, 401) "
            "FROM turns t JOIN sessions s ON s.id = t.session_id "
            f"WHERE {where} AND t.content <> '' ORDER BY t.created_at {direction}, t.rowid {direction} LIMIT ?", args,
        )
    else:
        terms = literal_fts_terms(cue)
        if not terms:
            return []
        query = (
            "SELECT t.id, t.session_id, t.created_at, snippet(transcript_speech, 0, '', '', ' … ', 32), -rank "
            "FROM transcript_speech CROSS JOIN turns t ON t.rowid = transcript_speech.rowid "
            "CROSS JOIN sessions s ON s.id = t.session_id "
            f"WHERE transcript_speech MATCH ? AND rank MATCH 'bm25()' AND {where} ORDER BY rank LIMIT ?"
        )
        con.execute("BEGIN")
        expression = fts_disjunction(terms)
        try:
            with sqlite_read_budget(con, EXACT_QUERY_FIRST_BUDGET_S):
                rows = con.execute(query, (expression, *args)).fetchall()
            return [PriorStatement(*row[:4]) for row in rows]
        except sqlite3.OperationalError as exc:
            if exc.sqlite_errorcode != sqlite3.SQLITE_INTERRUPT:
                raise
        with sqlite_read_budget(con, QUERY_BUDGET_S - EXACT_QUERY_FIRST_BUDGET_S):
            plan = _separate_common_terms(con, terms)
            if plan is not None:
                rare_query, omitted_score = plan
                matches = con.execute(query, (rare_query, *args[:-1], limit + 1)).fetchall()
                certified = _certified_prefix(matches, limit, omitted_score)
                if certified:
                    return [PriorStatement(*row[:4]) for row in certified]
            rows = con.execute(query, (expression, *args)).fetchall()
    return [PriorStatement(*row[:4]) for row in rows]
