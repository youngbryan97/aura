"""Disk-backed cue postings for committed records outside the hot recall window.

Only the canonical gateway files supply content, ownership and receipts to a
reader. This projection keeps posting lists and file revisions so it can find
older candidates without opening every record for every cue.
"""
from __future__ import annotations

import sqlite3
import time
from collections import Counter
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import TYPE_CHECKING

from core.runtime.sqlite_search import fts_disjunction, sqlite_read_budget
from core.runtime.sqlite_support import connecting
from core.runtime.what_is_not_to_be_read import in_a_time_not_to_be_read

if TYPE_CHECKING:
    from core.memory.gateway_record_index import GatewayRecordEntry
    from core.runtime.file_read_gateway import StableFileIdentity


class GatewayRecordArchive:
    """A rebuildable projection of the overflow of one gateway root."""

    SUPPORTED = sqlite3.sqlite_version_info >= (3, 43)
    READ_SECONDS = 0.15

    def __init__(self, root: Path) -> None:
        self.root = root
        self.path = root / "_recall" / "records.sqlite3"

    def _connect_writer(self) -> sqlite3.Connection:
        # Postings and SQLite sidecars stay inside the same private directory.
        from core.memory.memory_write_gateway import prepare_recall_projection

        return sqlite3.connect(prepare_recall_projection(self.root), timeout=0.05)

    def reconcile(
        self,
        files: list[tuple[StableFileIdentity, Path]],
        parse: Callable[[Path, StableFileIdentity], GatewayRecordEntry | None],
        *,
        limit: int,
    ) -> bool:
        """Advance a bounded index backfill. Return whether candidates remain."""
        if not self.SUPPORTED or (not files and not self.path.exists()):
            return False
        with connecting(self._connect_writer()) as con:
            con.execute("PRAGMA synchronous=NORMAL")
            con.execute("PRAGMA secure_delete=ON")
            con.execute("""CREATE TABLE IF NOT EXISTS records (
                id INTEGER PRIMARY KEY, name TEXT UNIQUE NOT NULL,
                mtime INTEGER NOT NULL, ctime INTEGER NOT NULL, device INTEGER NOT NULL,
                inode INTEGER NOT NULL, size INTEGER NOT NULL, recorded_at REAL, written_at REAL,
                cause TEXT, pinned INTEGER
            )""")
            con.execute("""CREATE VIRTUAL TABLE IF NOT EXISTS cues USING fts5(
                text, content='', contentless_delete=1, tokenize='trigram case_sensitive 1'
            )""")
            con.execute("INSERT INTO cues(cues, rank) VALUES('secure-delete', 1)")
            indexed = {name: (row_id, (mtime, ctime, device, inode, size))
                       for row_id, name, mtime, ctime, device, inode, size in con.execute(
                "SELECT id, name, mtime, ctime, device, inode, size FROM records"
            )}
            pending = False
            parsed = 0
            for revision, path in files:
                name = str(path.relative_to(self.root))
                key = (revision.modified_ns, revision.changed_ns, revision.device, revision.inode, revision.size)
                existing = indexed.pop(name, None)
                if existing is not None and existing[1] == key:
                    continue
                if parsed >= limit:
                    pending = True
                    continue
                if existing is not None:
                    con.execute("DELETE FROM cues WHERE rowid=?", (existing[0],))
                    con.execute("DELETE FROM records WHERE id=?", (existing[0],))
                entry = parse(path, revision)
                parsed += 1
                row_id = con.execute(
                    """INSERT INTO records(name, mtime, ctime, device, inode, size,
                       recorded_at, written_at, cause, pinned) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (name, *key, entry.recorded_at if entry else None,
                     entry.written_at if entry else None, entry.cause if entry else None,
                     int(entry.pin_boost) if entry else None),
                ).lastrowid
                if entry is not None:
                    con.execute("INSERT INTO cues(rowid, text) VALUES (?, ?)",
                                (row_id, entry.haystack.replace("\x00", " ")))
                if parsed % 25 == 0:
                    time.sleep(0.002)  # yield between batches of canonical receipt reads
            # A file may have been promoted to the hot window or quarantined.
            removed = [(row_id,) for row_id, _revision in indexed.values()]
            con.executemany("DELETE FROM cues WHERE rowid=?", removed)
            con.executemany("DELETE FROM records WHERE id=?", removed)
        return pending

    def candidates(
        self, terms: list[str], *, cause: str | None, times: tuple[tuple[float, float], ...],
    ) -> Iterator[tuple[Path, tuple[int, ...]]]:
        """Yield cue candidates under the same score ordering as the hot index."""
        if (not terms or not self.SUPPORTED or self.path.parent.is_symlink()
                or self.path.is_symlink() or not self.path.is_file()):
            return
        withheld, parameters_for_times = in_a_time_not_to_be_read("records.recorded_at", times=times)
        counts = Counter(terms)
        hits = " UNION ALL ".join("SELECT rowid, ? AS votes FROM cues WHERE cues MATCH ?" for _ in counts)
        parameters = [value for term, count in counts.items() for value in (count, fts_disjunction((term,)))]
        uri = f"{self.path.absolute().as_uri()}?mode=ro"
        with connecting(sqlite3.connect(uri, uri=True, timeout=0.05)) as con:
            with sqlite_read_budget(con, self.READ_SECONDS):
                rows = con.execute(
                    f"""WITH hits AS ({hits}), tally AS (
                        SELECT rowid, SUM(votes) AS matches FROM hits GROUP BY rowid
                    )
                    SELECT records.name, mtime, ctime, device, inode, size FROM tally
                    JOIN records ON records.id=tally.rowid
                    WHERE NOT ({withheld}) AND (? IS NULL OR cause=?)
                    ORDER BY MIN(1.0, 1.0*matches/? + 0.25*pinned) DESC,
                             written_at DESC, name DESC""",
                    (*parameters, *parameters_for_times, cause, cause, len(terms)),
                )
                for name, *revision in rows:
                    yield self.root / name, tuple(revision)
