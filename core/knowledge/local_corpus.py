"""core/knowledge/local_corpus.py
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Local reference-knowledge substrate: offline corpora behind SQLite FTS5.

Why this exists: the serving model's weights cannot contain facts absent
from its training data, and a local system cannot call out to patch the
gap. This store gives the intentional-retrieval seam a REFERENCE lane —
grounded lookup over locally ingested corpora (Wikipedia, textbooks,
manuals) so base semantic gaps are answered by retrieval with provenance
instead of confabulation.

Design:
- SQLite FTS5 (BM25 ranking, porter stemming) — stdlib, offline, no model
  needed, scales to tens of GB on this hardware
- reads open short-lived read-only connections (URI mode=ro) so retrieval
  never contends with ingestion; writes serialize behind one lock
- FTS query strings are NEVER passed raw: user text is tokenized to plain
  terms (implicit AND, OR fallback) so FTS5 syntax cannot be injected
- honest misses: an empty result is an empty result; the caller's
  epistemic layer says "not in my corpus" rather than inventing

The bulk ingester lives in tools/knowledge_substrate/ingest_wikipedia.py.
"""
from __future__ import annotations

import json
import logging
import os
import re
import sqlite3
import threading
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from core.runtime.state_ownership import state_root
from core.utils.readable_text import source_text_digest

logger = logging.getLogger("Aura.Knowledge.LocalCorpus")

_SCHEMA_VERSION = 1
#: The index that finds a document by its title, in any case.
TITLE_INDEX = "docs_title_nocase"

# Terms: words of 2+ chars, plus standalone single digits/letters —
# dropping them loses real discriminators ("Apollo 11" retrieval
# regression pinned by tests; "vitamin C" is the same class). Letters are
# any script's: an ASCII-only class cut "Dalí" to "Dal" and "al-Rifāʽī" to
# "al-Rif", and the index (unicode61, diacritics removed) holds "dali".
_TERM_RE = re.compile(r"[\w'-]{2,}|\b\w\b")


def default_corpus_db_path() -> Path:
    override = os.environ.get("AURA_KNOWLEDGE_DB", "").strip()
    if override:
        return Path(override).expanduser()
    return state_root() / "knowledge" / "corpus.db"


#: The ceiling on any single corpus search. A backstop, not a budget.
#:
#: Generous on purpose: a legitimate any-term fallback over a 7M-page index is
#: genuinely slow, and an offline retrieval that a caller is willing to wait
#: for must not be cut off just because another caller is not. This only stops
#: a search running unboundedly.
SEARCH_DEADLINE_S = 5.0

#: What a caller answering a person in conversation should pass instead.
#:
#: A real topic resolves in 8-80ms. The any-term fallback on ordinary words
#: does not — "thanks, that helps" spent 3.0 SECONDS returning nothing —
#: so a turn that needed no reference at all was the slowest turn on the lane.
#: A conversation lane cannot spend longer looking for context than the answer
#: takes to produce, and the right ceiling is a property of the LANE rather
#: than of the index: an ingress pass building deep context legitimately waits
#: where a chat turn cannot.
CONVERSATION_SEARCH_DEADLINE_S = 0.25

#: The source of what her own web searches kept (core/search/research_pipeline.py).
RETAINED_SOURCE = "web_retained"
DOCUMENT_READ_CHARS = 20_000
_COLLECTION_META_PREFIX = "inquiry_collection:"
_MAX_INQUIRY_COLLECTIONS = 512


@dataclass(frozen=True)
class CorpusHit:
    """One retrieval hit with provenance."""
    title: str
    snippet: str
    source: str
    rank: float          # BM25: lower is better
    doc_id: int
    #: When the document entered the corpus (epoch seconds): the dump's
    #: ingest for an encyclopedia page, the day she read it for one she kept.
    ingested_at: float = 0.0
    document_digest: str = ""

    def source_result(self) -> dict[str, Any]:
        """Return a result whose document can be read back by its evidence."""
        return {
            "title": self.title, "snippet": self.snippet, "source": self.source, "provenance": "local_corpus",
            "doc_id": self.doc_id, "document_digest": self.document_digest,
        }

    def to_memory_dict(self) -> dict[str, Any]:
        """Shape consumed by the intentional-retrieval REFERENCE adapter."""
        return {
            "content": f"{self.title}: {self.snippet}",
            "metadata": {
                "store": "reference",
                "title": self.title,
                "source": self.source,
                "doc_id": self.doc_id,
                "provenance": "local_corpus",
            },
        }


@dataclass(frozen=True, slots=True)
class PublishedPassage:
    """Text observed at a publisher, with the identity of the full material."""

    text: str
    url: str
    material_digest: str
    fetched_at: float
    canonical_url: str = ""
    requested_url: str = ""

    def __post_init__(self) -> None:
        if (not isinstance(self.text, str) or not self.text.strip()
                or not all(isinstance(value, str) for value in (self.url, self.canonical_url, self.requested_url))
                or not isinstance(self.material_digest, str) or not re.fullmatch(r"[0-9a-f]{64}", self.material_digest)
                or type(self.fetched_at) not in (int, float) or not 0 < self.fetched_at < float("inf")):
            raise ValueError("a publication passage requires observed text, origin and fetch evidence")


class LocalCorpusStore:
    """FTS5-backed reference corpus. Thread-safe; writes serialized."""

    def __init__(self, db_path: Path | str | None = None) -> None:
        self.db_path = Path(db_path) if db_path else default_corpus_db_path()
        self._write_lock = threading.Lock()
        self._ensure_schema()

    # ── schema ───────────────────────────────────────────────────────

    def _connect_rw(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        return conn

    def _connect_ro(self, *, timeout_s: float = 10.0) -> sqlite3.Connection:
        return sqlite3.connect(
            f"file:{self.db_path}?mode=ro", uri=True, timeout=timeout_s,
        )

    def _ensure_schema(self) -> None:
        if not self.db_path.parent.exists() and not self.db_path.exists():
            # Defer directory creation to first write; a read-only host
            # (tests probing absence) must not grow directories.
            return
        if not self.db_path.exists():
            return
        # Existing DB: nothing to do; schema created at first ingest.

    def _create_schema(self, conn: sqlite3.Connection) -> None:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS docs (
                id INTEGER PRIMARY KEY,
                title TEXT NOT NULL,
                source TEXT NOT NULL,
                ingested_at REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS published_passages (
                doc_id INTEGER PRIMARY KEY REFERENCES docs(id) ON DELETE CASCADE,
                fetched_at REAL NOT NULL,
                observation TEXT NOT NULL
            );
            CREATE VIRTUAL TABLE IF NOT EXISTS docs_fts USING fts5(
                title, body, tokenize='porter unicode61'
            );
            """
        )
        # What a name names is found by its title (titled): kept as documents come, so a new library never needs it
        # built. One made before it was kept has it built once by tools/index_corpus_titles.py, never on a lane of hers.
        conn.execute(f"CREATE INDEX IF NOT EXISTS {TITLE_INDEX} ON docs(title COLLATE NOCASE)")
        conn.execute(
            "INSERT OR REPLACE INTO meta(key, value) VALUES('schema_version', ?)",
            (str(_SCHEMA_VERSION),),
        )

    # ── ingestion ────────────────────────────────────────────────────

    def add_documents(self, docs: list[tuple[str, str, str]]) -> int:
        """Bulk-insert (title, body, source) rows in one transaction.

        Returns the number of rows written.
        """
        if not docs:
            return 0
        now = time.time()
        with self._write_lock:
            conn = self._connect_rw()
            try:
                self._create_schema(conn)
                written = 0
                collections = set()
                for title, body, source in docs:
                    if self._insert_document(conn, title, body, source, now) is not None:
                        written += 1
                        if source and source == source.strip() and len(source) <= 256 and source != RETAINED_SOURCE:
                            collections.add(source)
                conn.executemany(
                    "INSERT OR IGNORE INTO meta(key, value) VALUES(?, ?)",
                    [(_COLLECTION_META_PREFIX + source, source) for source in sorted(collections)],
                )
                conn.commit()
                return written
            finally:
                conn.close()

    @staticmethod
    def _insert_document(
        conn: sqlite3.Connection, title: str, body: str, source: str, when: float,
    ) -> int | None:
        title, body = (title or "").strip(), (body or "").strip()
        if not title or not body:
            return None
        cursor = conn.execute("INSERT INTO docs(title, source, ingested_at) VALUES(?,?,?)", (title, source, when))
        doc_id = cursor.lastrowid
        conn.execute("INSERT INTO docs_fts(rowid, title, body) VALUES(?,?,?)", (doc_id, title, body))
        return doc_id

    def add_retained_document(
        self, title: str, body: str, *, artifact_id: str,
        source: str = RETAINED_SOURCE, publication: PublishedPassage | None = None,
    ) -> bool:
        """Keep a document and its optional original observation in one transaction."""
        namespace = "publication" if publication is not None else "retained"
        artifact_key = f"{namespace}:{artifact_id}"
        observation = ""
        if publication is not None:
            fields = asdict(publication)
            del fields["fetched_at"]
            observation = json.dumps(fields, ensure_ascii=False)
        with self._write_lock:
            conn = self._connect_rw()
            try:
                self._create_schema(conn)
                conn.commit()
                conn.execute("BEGIN IMMEDIATE")
                kept = conn.execute("SELECT value FROM meta WHERE key = ?", (artifact_key,)).fetchone()
                if kept is not None:
                    # The same material can be observed again. A replay of an
                    # older observation must never refresh its applicability.
                    if publication is not None:
                        conn.execute(
                            "UPDATE published_passages SET fetched_at = ? "
                            "WHERE doc_id = ? AND observation = ? AND fetched_at < ?",
                            (publication.fetched_at, kept[0], observation, publication.fetched_at),
                        )
                    conn.commit()
                    return False
                doc_id = self._insert_document(conn, title, body, source, time.time())
                if doc_id is None:
                    return False
                if publication is not None:
                    conn.execute("INSERT INTO published_passages VALUES(?,?,?)",
                                 (doc_id, publication.fetched_at, observation))
                # Legacy marker values are "1". The versioned publication keys
                # are disjoint and own the linked row before any refresh.
                conn.execute("INSERT INTO meta(key, value) VALUES(?,?)", (artifact_key, str(doc_id)))
                conn.commit()
                return True
            finally:
                conn.close()

    def published_passage(self, doc_id: int) -> tuple[PublishedPassage, str] | None:
        """Read a publication observation and its indexed note in one snapshot."""
        if not self.db_path.exists():
            return None
        try:
            conn = self._connect_ro()
        except sqlite3.OperationalError:
            return None
        try:
            row = conn.execute(
                "SELECT observation, fetched_at, substr(f.body, 1, ?) "
                "FROM published_passages AS p JOIN docs_fts AS f ON f.rowid = p.doc_id WHERE p.doc_id = ?",
                (DOCUMENT_READ_CHARS, doc_id),
            ).fetchone()
            return (PublishedPassage(**json.loads(row[0]), fetched_at=row[1]), row[2]) if row else None
        except (sqlite3.OperationalError, TypeError, ValueError) as exc:
            logger.debug("The corpus document has no readable publication observation: %s", exc)
            return None
        finally:
            conn.close()

    def set_meta(self, key: str, value: str) -> None:
        with self._write_lock:
            conn = self._connect_rw()
            try:
                self._create_schema(conn)
                conn.execute(
                    "INSERT OR REPLACE INTO meta(key, value) VALUES(?,?)",
                    (key, value),
                )
                conn.commit()
            finally:
                conn.close()

    def get_meta(self, key: str, default: str = "") -> str:
        if not self.db_path.exists():
            return default
        try:
            conn = self._connect_ro()
        except sqlite3.OperationalError:
            return default
        try:
            row = conn.execute(
                "SELECT value FROM meta WHERE key = ?", (key,)
            ).fetchone()
            return row[0] if row else default
        except sqlite3.OperationalError:
            return default
        finally:
            conn.close()

    def snapshot_date(self) -> str:
        """When this copy was taken, as an ISO date, or empty when nothing records it.

        A stored ``snapshot`` value wins. The corpus built on 3 July 2026 stored
        none, and the ingest log written beside it starts with the date it ran;
        nothing in a copy can be newer than that. Read only: the live database
        is not written to find this out.
        """
        stored = self.get_meta("snapshot", "")
        if stored:
            return stored
        log = self.db_path.parent / "ingest.log"
        try:
            with log.open("r", encoding="utf-8", errors="replace") as handle:
                first = handle.readline()
        except OSError:
            return ""
        match = re.match(r"(\d{4}-\d{2}-\d{2})\b", first)
        return match.group(1) if match else ""

    # ── retrieval ────────────────────────────────────────────────────

    @staticmethod
    def _fts_query(text: str, *, any_term: bool = False, as_written: bool = False) -> str:
        """Sanitize free text into an FTS5 match expression.

        Terms are extracted and double-quoted so FTS5 operators/syntax in
        the input cannot be injected; joined with implicit AND (or OR for
        the fallback pass).
        """
        terms = _TERM_RE.findall(text or "")
        if not terms:
            return ""
        if as_written:
            return '"' + " ".join(terms) + '"'
        quoted = [f'"{t}"' for t in terms[:16]]
        return " OR ".join(quoted) if any_term else " ".join(quoted)

    def search(
        self, query: str, limit: int = 5, *, deadline_s: float = SEARCH_DEADLINE_S,
        source: str = "", not_source: str = "", require_complete: bool = False, as_written: bool = False,
        witness_documents: bool = False, opening_chars: int | None = None, prefer_phrase: bool = False,
    ) -> list[CorpusHit]:
        """BM25 search; AND semantics with an OR fallback pass. ``as_written`` finds only the documents that hold the
        query's words in its order, with no fallback.

        Never raises on malformed input; missing/empty corpus returns [].
        ``source`` keeps only documents from that source and ``not_source``
        leaves one out, so one shelf of the corpus cannot crowd out another.

        Pass ``opening_chars`` to return the document opening as the snippet in
        the same ranked read. With ``prefer_phrase``, keep contiguous matches
        ahead of documents that contain the terms separately. Both passes use
        the same word tokenizer, source limits, and deadline.

        Bounded in TIME, not just in rows. The any-term fallback exists so a
        query that shares no single document still returns something, and over
        a 7M-page index its posting lists for ordinary words are enormous:
        "thanks that helps" took 3.0 SECONDS to return nothing, while a real
        topic answers in 8-80ms. Any caller on a conversation lane pays that,
        so a turn that needed no reference at all was the slowest turn there
        was.

        Callers collecting coverage can set ``require_complete`` to receive
        TimeoutError for an interrupted search or LookupError for an
        unavailable index. A completed query with no matches returns [].
        """
        match = self._fts_query(query, as_written=as_written)
        if not match:
            return []
        limit = max(1, int(limit))
        phrase = self._fts_query(query, as_written=True) if prefer_phrase and not as_written else ""
        preferred: list[CorpusHit] = []
        budget = max(0.01, float(deadline_s))
        try:
            conn = self._connect_ro(timeout_s=budget)
        except sqlite3.DatabaseError as exc:
            if require_complete:
                raise LookupError("local corpus could not be opened") from exc
            return []
        expires_at = time.monotonic() + budget
        # Checked every N VM instructions; small enough to be responsive, large
        # enough that the callback is not itself the cost.
        conn.set_progress_handler(lambda: 1 if time.monotonic() > expires_at else 0, 2000)
        try:
            if phrase and phrase != match:
                preferred = self._search_conn(conn, phrase, limit, source=source, not_source=not_source,
                                              witness_documents=witness_documents, opening_chars=opening_chars)
                if len(preferred) >= limit:
                    return preferred
                remaining = expires_at - time.monotonic()
                if remaining <= 0.0:
                    if require_complete:
                        raise TimeoutError("corpus search ended before the all-terms query")
                    return preferred
                conn.execute(f"PRAGMA busy_timeout = {int(remaining * 1000)}")
            rows = self._search_conn(conn, match, limit, source=source, not_source=not_source,
                                     witness_documents=witness_documents, opening_chars=opening_chars)
            if preferred:
                already_read = {hit.doc_id for hit in preferred}
                return (preferred + [hit for hit in rows if hit.doc_id not in already_read])[:limit]
            if not rows and not as_written:
                fallback = self._fts_query(query, any_term=True)
                if fallback and fallback != match:
                    remaining = expires_at - time.monotonic()
                    if remaining <= 0.0:
                        if require_complete:
                            raise TimeoutError("corpus search ended before the fallback query")
                        return []
                    conn.execute(f"PRAGMA busy_timeout = {int(remaining * 1000)}")
                    rows = self._search_conn(conn, fallback, limit, source=source, not_source=not_source,
                                             witness_documents=witness_documents, opening_chars=opening_chars)
            return rows
        except sqlite3.DatabaseError as exc:
            if require_complete:
                code = getattr(exc, "sqlite_errorcode", 0) & 0xFF
                if code in (sqlite3.SQLITE_INTERRUPT, sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
                    raise TimeoutError("corpus search did not finish") from exc
                raise LookupError("local corpus index could not be read") from exc
            logger.debug("Corpus search unavailable: %s", exc)
            return preferred
        finally:
            conn.set_progress_handler(None, 0)
            conn.close()

    def holding(self, phrase: str, *, up_to: int, deadline_s: float = SEARCH_DEADLINE_S) -> int | None:
        """How many documents hold ``phrase``, its words in that order, counted no further than ``up_to``. None where
        the count did not finish in time or the library cannot be read: how common it is, is then not known."""
        match = self._fts_query(phrase, as_written=True)
        if not match:
            return None
        if up_to <= 0:
            return 0
        budget = max(0.01, float(deadline_s))
        try:
            conn = self._connect_ro(timeout_s=budget)
        except sqlite3.DatabaseError:
            return None
        expires_at = time.monotonic() + budget
        conn.set_progress_handler(lambda: 1 if time.monotonic() > expires_at else 0, 2000)
        try:
            row = conn.execute(
                "SELECT count(*) FROM (SELECT rowid FROM docs_fts WHERE docs_fts MATCH ? LIMIT ?)",
                (match, int(up_to)),
            ).fetchone()
            return int(row[0]) if row else 0
        except sqlite3.DatabaseError as exc:
            logger.debug("a count in the corpus did not finish (%s)", exc)
            return None
        finally:
            conn.set_progress_handler(None, 0)
            conn.close()

    def holding_every(self, phrases: Sequence[str], *, deadline_s: float = SEARCH_DEADLINE_S) -> int | None:
        """How many documents hold every one of ``phrases``, each with its words in that order. None where a phrase has
        no words, the count did not finish in time, or the library cannot be read."""
        matches = [self._fts_query(phrase, as_written=True) for phrase in phrases]
        if not matches or not all(matches):
            return None
        budget = max(0.01, float(deadline_s))
        try:
            conn = self._connect_ro(timeout_s=budget)
        except sqlite3.DatabaseError:
            return None
        expires_at = time.monotonic() + budget
        conn.set_progress_handler(lambda: 1 if time.monotonic() > expires_at else 0, 2000)
        try:
            row = conn.execute("SELECT count(*) FROM docs_fts WHERE docs_fts MATCH ?", (" AND ".join(matches),)).fetchone()
            return int(row[0]) if row else 0
        except sqlite3.DatabaseError as exc:
            logger.debug("a count in the corpus did not finish (%s)", exc)
            return None
        finally:
            conn.set_progress_handler(None, 0)
            conn.close()

    def _search_conn(
        self, conn: sqlite3.Connection, match: str, limit: int,
        *, source: str = "", not_source: str = "", witness_documents: bool = False, opening_chars: int | None = None,
    ) -> list[CorpusHit]:
        # FTS5 can serve its rank order directly and stop after LIMIT.
        # Specify BM25 explicitly because a database can override its default ranker.
        opening = max(1, int(opening_chars)) if opening_chars is not None else None
        cursor = conn.execute(
            """
            SELECT f.rowid,
                   d.title,
                   d.source,
                   CASE WHEN ? IS NOT NULL THEN substr(f.body, 1, ?)
                        ELSE snippet(docs_fts, 1, '', '', ' … ', 40) END,
                   f.rank,
                   d.ingested_at,
                   CASE WHEN ? THEN substr(f.body, 1, ?) ELSE '' END
            FROM docs_fts AS f
            JOIN docs AS d ON d.id = f.rowid
            WHERE docs_fts MATCH ?
              AND f.rank MATCH 'bm25()'
              AND (? = '' OR d.source = ?)
              AND (? = '' OR d.source != ?)
            ORDER BY f.rank
            LIMIT ?
            """,
            (opening, opening, witness_documents, DOCUMENT_READ_CHARS, match,
             source, source, not_source, not_source, max(1, int(limit))),
        )
        return [
            CorpusHit(
                doc_id=int(row[0]),
                title=str(row[1]),
                source=str(row[2]),
                snippet=str(row[3]),
                rank=float(row[4]),
                ingested_at=float(row[5] or 0.0),
                document_digest=source_text_digest(row[6]) if row[6] else "",
            )
            for row in cursor.fetchall()
        ]

    def search_titles(self, name: str, limit: int = 5, *, deadline_s: float = SEARCH_DEADLINE_S,
                      about: Sequence[str] = ()) -> list[CorpusHit]:
        """Documents whose TITLE holds every term of ``name``, best BM25 first; [] when none or unreadable.

        For finding the article a name refers to: the full-text search ranks
        by the whole body, where "Cities Skylines" ranks "Skylines" above the
        game's own page, "Cities: Skylines". With ``about`` (the words around
        the name), only documents holding one of them count, ranked by them:
        "Kobe" beside "81 point game" is the player, not the city.
        """
        terms = _TERM_RE.findall(name or "")[:16]
        if not terms or not self.db_path.exists():
            return []
        try:
            conn = self._connect_ro()
        except sqlite3.OperationalError:
            return []
        expires_at = time.monotonic() + max(0.01, float(deadline_s))
        conn.set_progress_handler(lambda: 1 if time.monotonic() > expires_at else 0, 2000)
        match = "title:(" + " ".join('"' + t.replace('"', '""') + '"' for t in terms) + ")"
        around = [t for t in dict.fromkeys(w for word in about for w in _TERM_RE.findall(word))
                  if t.lower() not in {term.lower() for term in terms}][:16]
        if around:
            match += " AND (" + " OR ".join('"' + t.replace('"', '""') + '"' for t in around) + ")"
        try:
            return self._search_conn(conn, match, limit)
        except sqlite3.DatabaseError as exc:
            logger.debug("Corpus title search unavailable: %s", exc)
            return []
        finally:
            conn.set_progress_handler(None, 0)
            conn.close()

    def has_title_index(self) -> bool:
        """Whether this library can find a document by its title without reading every title."""
        if not self.db_path.exists():
            return False
        try:
            conn = self._connect_ro()
        except sqlite3.OperationalError:
            return False
        try:
            return conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'index' AND name = ?", (TITLE_INDEX,)).fetchone() is not None
        except sqlite3.OperationalError:
            return False
        finally:
            conn.close()

    def titled(self, name: str, *, limit: int = 32) -> list[CorpusHit]:
        """The documents titled ``name``, in any case, and those titled by it with what tells one sense of it from
        another ("Parameter (computer programming)", "Monterey, California"); [] without the title index, which
        reading every title instead would take seconds (9.9 s for one title on 28 November 2026)."""
        return self.titled_many((name,), limit=limit).get(name, [])

    def titled_many(
        self, names: Sequence[str], *, limit: int = 32, passage_chars: int | None = None,
    ) -> dict[str, list[CorpusHit]]:
        """Read title families and optional opening passages from one corpus snapshot."""
        requested = {name: " ".join(str(name or "").split()) for name in names}
        requested = {name: title for name, title in requested.items() if title}
        if not requested or not self.db_path.exists():
            return {}
        try:
            conn = self._connect_ro()
        except sqlite3.OperationalError:
            return {}
        try:
            conn.execute("BEGIN")
            if conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'index' AND name = ?", (TITLE_INDEX,),
            ).fetchone() is None:
                return {}
            # Indexed ranges keep punctuation in a title literal.
            title_sql = (
                "SELECT id, title, source, ingested_at FROM docs WHERE title = ? COLLATE NOCASE "
                "OR (title >= ? COLLATE NOCASE AND title < ? COLLATE NOCASE) "
                "OR (title >= ? COLLATE NOCASE AND title < ? COLLATE NOCASE) LIMIT ?"
            )
            families = {}
            for title in dict.fromkeys(requested.values()):
                families[title] = conn.execute(
                    title_sql, (title, title + " (", title + " )", title + ", ", title + ",!", max(1, int(limit))),
                ).fetchall()
            passages = {}
            if passage_chars is not None:
                length = max(1, int(passage_chars))
                ids = {int(row[0]) for family in families.values() for row in family}
                for doc_id in ids:
                    row = conn.execute("SELECT substr(body, 1, ?) FROM docs_fts WHERE rowid = ?",
                                       (length, doc_id)).fetchone()
                    if row and row[0]:
                        passages[doc_id] = str(row[0])
            return {
                name: [CorpusHit(title=str(row[1]), snippet=passages.get(int(row[0]), ""), source=str(row[2]),
                                 rank=0.0, doc_id=int(row[0]), ingested_at=float(row[3] or 0.0))
                       for row in families[title]]
                for name, title in requested.items()
            }
        except sqlite3.OperationalError as exc:
            logger.debug("Corpus title lookup degraded to none: %s", exc)
            return {}
        finally:
            conn.close()

    def largest_id(self) -> int:
        """The largest document id there is; 0 where there are none or they cannot be read."""
        if not self.db_path.exists():
            return 0
        try:
            conn = self._connect_ro()
        except sqlite3.OperationalError:
            return 0
        try:
            return int(conn.execute("SELECT max(id) FROM docs").fetchone()[0] or 0)
        except sqlite3.OperationalError:
            return 0
        finally:
            conn.close()

    def index_titles(self) -> bool:
        """Build the title index where this library has none; whether it has one now. Reads every title once: run
        by tools/index_corpus_titles.py, never on a lane of hers."""
        if not self.db_path.exists():
            return False
        with self._write_lock:
            conn = self._connect_rw()
            try:
                conn.execute(f"CREATE INDEX IF NOT EXISTS {TITLE_INDEX} ON docs(title COLLATE NOCASE)")
                conn.commit()
            finally:
                conn.close()
        return self.has_title_index()

    def documents(self, doc_ids: Sequence[int], *, passage_chars: int | None = None) -> list[CorpusHit]:
        """Read ordered, possibly repeated ids and optional openings from one snapshot."""
        ids = [int(i) for i in doc_ids]
        if not ids or not self.db_path.exists():
            return []
        try:
            conn = self._connect_ro()
        except sqlite3.OperationalError:
            return []
        try:
            marks = ",".join("?" * len(ids))
            opening = "''"
            parameters = ids
            if passage_chars is not None:
                opening = "(SELECT substr(body, 1, ?) FROM docs_fts WHERE rowid = docs.id)"
                parameters = [max(1, int(passage_chars)), *ids]
            rows = {int(r[0]): r for r in conn.execute(
                f"SELECT id, title, source, ingested_at, {opening} FROM docs WHERE id IN ({marks})", parameters)}
        except sqlite3.OperationalError as exc:
            logger.debug("Corpus document lookup degraded to none: %s", exc)
            return []
        finally:
            conn.close()
        return [CorpusHit(title=str(rows[i][1]), snippet=str(rows[i][4] or ""), source=str(rows[i][2]), rank=0.0, doc_id=i,
                          ingested_at=float(rows[i][3] or 0.0)) for i in ids if i in rows]

    def body(self, doc_id: int, *, max_chars: int = DOCUMENT_READ_CHARS) -> str:
        """The text of one document, or "" when it cannot be read."""
        if not self.db_path.exists():
            return ""
        try:
            conn = self._connect_ro()
        except sqlite3.OperationalError:
            return ""
        try:
            row = conn.execute(
                "SELECT substr(body, 1, ?) FROM docs_fts WHERE rowid = ?",
                (max(1, int(max_chars)), int(doc_id)),
            ).fetchone()
            return str(row[0]) if row and row[0] else ""
        except sqlite3.OperationalError as exc:
            logger.debug("Corpus body read degraded to empty: %s", exc)
            return ""
        finally:
            conn.close()

    def by_title(self, title: str, *, deadline_s: float = SEARCH_DEADLINE_S) -> CorpusHit | None:
        """The document with exactly this title, when there is one, found within ``deadline_s``."""
        wanted = " ".join(str(title or "").split())
        if not wanted or not self.db_path.exists():
            return None
        try:
            conn = self._connect_ro()
        except sqlite3.OperationalError as exc:
            logger.info("No title found: the corpus at %s could not be opened (%s).", self.db_path, exc)
            return None
        # docs.title has no index, and a scan of it took 6.5s; the title
        # column of the full-text index answers in under 100ms, and the exact
        # comparison keeps a phrase match from standing in for the title.
        phrase = '"' + wanted.replace('"', '""') + '"'
        expires_at = time.monotonic() + max(0.01, float(deadline_s))
        conn.set_progress_handler(lambda: 1 if time.monotonic() > expires_at else 0, 2000)
        try:
            row = conn.execute(
                "SELECT d.id, d.title, d.source, d.ingested_at FROM docs_fts AS f JOIN docs AS d ON d.id = f.rowid "
                "WHERE docs_fts MATCH ? AND d.title = ? LIMIT 1",
                (f"title:{phrase}", wanted),
            ).fetchone()
        except sqlite3.OperationalError as exc:
            logger.debug("Corpus title lookup degraded to none: %s", exc)
            return None
        finally:
            conn.close()
        if not row:
            return None
        return CorpusHit(
            title=str(row[1]), snippet="", source=str(row[2]), rank=0.0, doc_id=int(row[0]),
            ingested_at=float(row[3] or 0.0),
        )

    # ── status ───────────────────────────────────────────────────────

    def document_count(self) -> int:
        if not self.db_path.exists():
            return 0
        try:
            conn = self._connect_ro()
        # not a failure: a database that will not open or has no such table holds nothing
        # to count, which is the answer this returns.
        except sqlite3.OperationalError:
            return 0
        try:
            row = conn.execute("SELECT COUNT(*) FROM docs").fetchone()
            return int(row[0]) if row else 0
        # not a failure: a database that will not open or has no such table holds nothing
        # to count, which is the answer this returns.
        except sqlite3.OperationalError:
            return 0
        finally:
            conn.close()

    def has_documents(self) -> bool:
        """O(1) populated check. ``document_count()`` is a full table scan —
        at corpus scale it held the event loop for 5s when a hot path used
        it as a mere existence guard; this is the guard those paths want."""
        if not self.db_path.exists():
            return False
        try:
            conn = self._connect_ro()
        # not a failure: a database that will not open or has no such table holds nothing
        # to count, which is the answer this returns.
        except sqlite3.OperationalError:
            return False
        try:
            return conn.execute("SELECT 1 FROM docs LIMIT 1").fetchone() is not None
        except sqlite3.OperationalError as exc:
            logger.debug("the corpus has no docs table to count (%s: %s)", type(exc).__name__, exc)
            return False
        finally:
            conn.close()

    def inquiry_catalog(self) -> tuple[bool, tuple[str, ...]]:
        """Observe the ingested shelves through their indexed catalog records."""
        if not self.db_path.exists():
            return False, ()
        try:
            conn = self._connect_ro(timeout_s=CONVERSATION_SEARCH_DEADLINE_S)
        except sqlite3.OperationalError:
            return False, ()
        try:
            conn.execute("BEGIN")
            row = conn.execute(
                "SELECT EXISTS(SELECT 1 FROM docs LIMIT 1), "
                "COALESCE((SELECT value FROM meta WHERE key = 'sources'), '')"
            ).fetchone()
            registered = conn.execute(
                "SELECT value FROM meta WHERE key >= ? AND key < ? ORDER BY key LIMIT ?",
                (_COLLECTION_META_PREFIX, _COLLECTION_META_PREFIX[:-1] + ";", _MAX_INQUIRY_COLLECTIONS + 1),
            ).fetchall()
            populated = row is not None and bool(row[0])
            if len(registered) > _MAX_INQUIRY_COLLECTIONS:
                logger.warning("The inquiry collection catalog exceeded its read budget")
                return populated, ()
            names = {str(item[0]) for item in registered}
            # Existing indexes recorded their last imported shelf here.
            if populated and row[1] and len(str(row[1])) <= 256:
                names.add(str(row[1]))
            return populated, tuple(sorted(names))
        except sqlite3.OperationalError as exc:
            logger.debug("The corpus inquiry catalog was unreadable: %s", exc)
            return False, ()
        finally:
            conn.close()

    def status(self) -> dict[str, Any]:
        exists = self.db_path.exists()
        return {
            "db_path": str(self.db_path),
            "exists": exists,
            "documents": self.document_count() if exists else 0,
            "size_mb": round(self.db_path.stat().st_size / 1_048_576, 1) if exists else 0.0,
            "sources": self.get_meta("sources", ""),
        }


# ── Module singleton ─────────────────────────────────────────────────

_store: LocalCorpusStore | None = None
_store_lock = threading.Lock()


def get_local_corpus_store(db_path: Path | str | None = None) -> LocalCorpusStore:
    """Process-wide corpus store; first caller binds the path."""
    global _store
    if _store is None:
        with _store_lock:
            if _store is None:
                _store = LocalCorpusStore(db_path)
    return _store
