"""Searchable, source-bound user statements from the durable transcript."""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass

from core.runtime.sqlite_search import (
    SQLiteReadBudgetExceeded,
    fts_disjunction,
    literal_fts_terms,
    sqlite_read_budget,
)
from core.runtime.what_is_not_to_be_read import in_a_time_not_to_be_read

# Keep postings on disk and read passages from the canonical turn, with no
# second copy of the speech. The ledger distinguishes indexed rows from turns
# still awaiting backfill, including when an old turn is removed mid-migration.
SCHEMA = """
CREATE TABLE IF NOT EXISTS indexed_speech (
    id INTEGER PRIMARY KEY,
    turn_id TEXT NOT NULL UNIQUE
);
CREATE VIEW IF NOT EXISTS transcript_speech_content AS
    SELECT i.id, t.content FROM indexed_speech i JOIN turns t ON t.id = i.turn_id;
CREATE VIRTUAL TABLE IF NOT EXISTS transcript_speech USING fts5(
    content, content='transcript_speech_content', content_rowid='id', tokenize='porter unicode61'
);
CREATE TABLE IF NOT EXISTS speech_index_progress (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    after_turn_id TEXT NOT NULL,
    pending INTEGER NOT NULL CHECK (pending IN (0, 1))
);
INSERT OR IGNORE INTO speech_index_progress
    SELECT 1, '', EXISTS(SELECT 1 FROM turns);
CREATE TRIGGER IF NOT EXISTS speech_added AFTER INSERT ON turns WHEN new.role = 'user' BEGIN
    INSERT INTO indexed_speech(turn_id) VALUES (new.id);
    INSERT INTO transcript_speech(rowid, content)
        SELECT id, new.content FROM indexed_speech WHERE turn_id = new.id;
END;
CREATE TRIGGER IF NOT EXISTS speech_removed AFTER DELETE ON turns BEGIN
    INSERT INTO transcript_speech(transcript_speech, rowid, content)
        SELECT 'delete', id, old.content FROM indexed_speech WHERE turn_id = old.id;
    DELETE FROM indexed_speech WHERE turn_id = old.id;
END;
CREATE TRIGGER IF NOT EXISTS speech_changed AFTER UPDATE OF role, content, id ON turns BEGIN
    INSERT INTO transcript_speech(transcript_speech, rowid, content)
        SELECT 'delete', id, old.content FROM indexed_speech WHERE turn_id = old.id;
    DELETE FROM indexed_speech WHERE turn_id = old.id;
    INSERT INTO indexed_speech(turn_id) SELECT new.id WHERE new.role = 'user';
    INSERT INTO transcript_speech(rowid, content)
        SELECT id, new.content FROM indexed_speech WHERE turn_id = new.id;
END;
"""

_DROP_ROWID_INDEX = """
DROP TRIGGER IF EXISTS speech_added;
DROP TRIGGER IF EXISTS speech_removed;
DROP TRIGGER IF EXISTS speech_changed;
DROP TABLE IF EXISTS transcript_speech;
DROP TABLE IF EXISTS indexed_speech;
DROP TABLE IF EXISTS speech_index_progress;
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
        "SELECT pending FROM speech_index_progress WHERE id = 1",
    ).fetchone()[0])


def initialize_index(con: sqlite3.Connection) -> None:
    """Replace any index whose pointers could change during SQLite VACUUM."""
    with con:
        con.execute("BEGIN IMMEDIATE")
        columns = {row[1] for row in con.execute("PRAGMA table_info(indexed_speech)")}
        migration = _DROP_ROWID_INDEX if columns and "turn_id" not in columns else ""
        statement = ""
        for line in (migration + SCHEMA).splitlines(keepends=True):
            statement += line
            if sqlite3.complete_statement(statement):
                con.execute(statement)
                statement = ""


def backfill(con: sqlite3.Connection) -> bool:
    """Index one bounded page of older speech in the caller's write transaction."""
    start, remaining = con.execute(
        "SELECT after_turn_id, pending FROM speech_index_progress WHERE id = 1",
    ).fetchone()
    if not remaining:
        return False
    page = con.execute(
        "SELECT id FROM turns WHERE id > ? ORDER BY id LIMIT ?",
        (start, BACKFILL_TURNS),
    ).fetchall()
    unreadable, blocked = in_a_time_not_to_be_read("t.created_at")
    end = page[-1][0] if page else start
    matches = con.execute(
        "SELECT t.id, t.content FROM turns t WHERE t.id > ? AND t.id <= ? AND t.role = 'user' "
        f"AND NOT ({unreadable}) AND NOT EXISTS (SELECT 1 FROM indexed_speech i WHERE i.turn_id = t.id)",
        (start, end, *blocked),
    )
    for turn_id, content in matches:
        mapped = con.execute("INSERT INTO indexed_speech(turn_id) VALUES (?)", (turn_id,))
        con.execute("INSERT INTO transcript_speech(rowid, content) VALUES (?, ?)", (mapped.lastrowid, content))
    pending = len(page) == BACKFILL_TURNS
    con.execute("UPDATE speech_index_progress SET after_turn_id = ?, pending = ? WHERE id = 1", (end, pending))
    return pending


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
    before: float, limit: int, cue: str | None, earliest: bool, exact: str | None = None,
    mentions: str | None = None,
) -> list[PriorStatement]:
    """Apply custody and the read boundary before selecting any passages."""
    unreadable, blocked = in_a_time_not_to_be_read("t.created_at")
    where = f"{scope_filter} AND t.role = 'user' AND t.created_at < ? AND NOT ({unreadable})"
    args = (*scope_args, before, *blocked, limit)
    if exact is not None:
        def normalized(text: str) -> str:
            return " ".join(text.split()).lower()

        wanted = normalized(exact)
        if not wanted:
            return []
        con.create_function("normalized_statement", 1, normalized, deterministic=True)
        with sqlite_read_budget(con, QUERY_BUDGET_S):
            rows = con.execute(
                "SELECT t.id, t.session_id, t.created_at, substr(t.content, 1, 401) "
                "FROM turns t JOIN sessions s ON s.id = t.session_id "
                f"WHERE {where} AND normalized_statement(t.content) = ? LIMIT ?",
                (*args[:-1], wanted, limit),
            ).fetchall()
    elif mentions is not None:
        phrase = " ".join(mentions.casefold().split())
        if not 1 <= len(phrase) <= 80:
            return []
        target = re.compile(r"(?<![\w'’-])" + re.escape(phrase) + r"(?![\w'’-])")

        def mentions_name(text: str) -> bool:
            return bool(target.search(" ".join(text.casefold().split())))

        con.create_function("mentions_name", 1, mentions_name, deterministic=True)
        with sqlite_read_budget(con, QUERY_BUDGET_S):
            rows = con.execute(
                "SELECT t.id, t.session_id, t.created_at, substr(t.content, 1, 401) "
                "FROM turns t JOIN sessions s ON s.id = t.session_id "
                f"WHERE {where} AND mentions_name(substr(t.content, 1, 401)) "
                "ORDER BY t.created_at DESC, t.rowid DESC LIMIT ?", args,
            ).fetchall()
    elif cue is None:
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
            "FROM transcript_speech CROSS JOIN indexed_speech i ON i.id = transcript_speech.rowid "
            "CROSS JOIN turns t ON t.id = i.turn_id "
            "CROSS JOIN sessions s ON s.id = t.session_id "
            f"WHERE transcript_speech MATCH ? AND rank MATCH 'bm25()' AND {where} ORDER BY rank LIMIT ?"
        )
        con.execute("BEGIN")
        expression = fts_disjunction(terms)
        try:
            with sqlite_read_budget(con, EXACT_QUERY_FIRST_BUDGET_S):
                rows = con.execute(query, (expression, *args)).fetchall()
            return [PriorStatement(*row[:4]) for row in rows]
        except SQLiteReadBudgetExceeded:
            # The first pass is exploratory. There is a separate budget
            # below for proving a prefix from the less common terms.
            pass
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
