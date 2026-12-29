"""In-memory index over MemoryWriteGateway JSON records.

Why this exists: strict-runtime recall includes the gateway record store
(``~/.aura/memory/*/*.json``). The original implementation re-read and
re-parsed up to 2,000 JSON files on every query — and ``Will.decide()`` calls
that path synchronously from the event loop on every governed tool execution,
which produced multi-second event-loop stalls in live use (the stall-report
storm in ``data/error_logs/stalls``).

This index makes the hot path pure in-memory scoring:

- a daemon thread performs the heavy directory scan / JSON parsing, keeping the
  newest ``MAX_ENTRIES`` records; searches never block on a full refresh
- writers publish completed writes to the view immediately, including while
  it is warming
- a refresh retains the previous indexed version of any record whose
  gateway mutation has yet to finish
- a caller that rewrote the store behind the index can resync it from disk
- asynchronous text recall can also resolve older candidates through a bounded
  disk projection, without putting archive reads on Will's event loop
"""
from __future__ import annotations

import json
import logging
import sqlite3
import threading
import time
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import closing
from copy import deepcopy
from dataclasses import dataclass, replace
from heapq import merge, nlargest
from math import isfinite
from pathlib import Path
from types import MappingProxyType
from typing import Any

from core.memory.gateway_record_archive import GatewayRecordArchive
from core.memory.gateway_record_format import memory_record_identity, read_committed_memory_payload
from core.runtime.file_read_gateway import StableFileIdentity
from core.runtime.what_is_not_to_be_read import (
    CannotTellError,
    may_be_read_during,
    times_not_to_be_read,
)

logger = logging.getLogger("Aura.Memory.GatewayIndex")

_STOP_TERMS = {"what", "that", "this", "with", "from", "about", "memory", "remember"}


#: Set while a paired experiment is running. The view refreshes on a fifteen
#: second staleness of the machine's monotonic clock and whenever a store's mtime
#: moves, neither of which a snapshot rewinds, so two arms forked from one anchor
#: hours apart read different records through no act of hers. Held, they read the
#: same ones. See `core.subject.driver.quiesce_organism`.
_HELD = threading.Event()


def hold_the_view() -> list[str]:
    """Stop the index refreshing, and say so. Idempotent."""
    if _HELD.is_set():
        return []
    _HELD.set()
    return ["gateway_record_index.refresh"]


def release_the_view() -> None:
    """Let it refresh again, once the arms are done."""
    _HELD.clear()


@dataclass(frozen=True)
class GatewayRecordEntry:
    path: str
    revision: StableFileIdentity
    written_at: float
    memory_id: str
    content: str
    haystack: str
    metadata: dict[str, Any]
    pin_boost: bool
    cause: str = ""
    receipt_id: str = ""
    cues: frozenset[str] = frozenset()
    recorded_at: float | None = None
    #: The words in what is kept about the memory, each whole. See `_words_about`.
    words_about: frozenset[str] = frozenset()

    def admitted(
        self, *, cause: str | None, times: tuple[tuple[float, float], ...],
        admits: Callable[[str, Mapping[str, Any]], bool] | None,
    ) -> bool:
        if (cause is not None and self.cause != cause) or not may_be_read_during(self.recorded_at, times):
            return False
        if admits is None:
            return True
        metadata = {**self.metadata, "timestamp": self.recorded_at} if times else self.metadata
        return admits(self.content, MappingProxyType(metadata))

    def detached(self) -> GatewayRecordEntry:
        return replace(self, metadata=deepcopy(self.metadata))


def _words_about(metadata: Mapping[str, Any]) -> frozenset[str]:
    """The words in a record's metadata, whole, and the parts of a name joined by underscores.

    A word of the question counts here only when it is one of these. The
    metadata holds identifiers and long decimals beside its words, and a
    question used to match any run of letters inside them. Asked about "turn
    140", recall ranked a memory higher because its random id was
    ``unity_9c1400b54469``, so which memories came back went by chance about
    once in 400 turns (28 December 2026).
    """
    import re

    text = json.dumps(metadata, sort_keys=True, default=str, ensure_ascii=False).lower()
    whole = set(re.findall(r"[a-z0-9_'-]+", text))
    return frozenset(whole | {part for word in whole if "_" in word for part in word.split("_") if part})


def _parse_record(path: Path, revision: StableFileIdentity) -> GatewayRecordEntry | None:
    try:
        payload = read_committed_memory_payload(path, expected=revision)
    # not a failure: text that is not the JSON this expects is not a record it can
    # read back.
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return None
    if payload is None:
        return None
    content = str(payload.get("content") or "").strip()
    if not content:
        return None
    metadata = payload.get("metadata")
    if not isinstance(metadata, dict):
        metadata = {}
    haystack = f"{content}\n{json.dumps(metadata, sort_keys=True, default=str)}".lower()
    mtime = revision.modified_ns / 1_000_000_000
    try:
        at = float(payload.get("written_at"))
        recorded_at = at if isfinite(at) and at > 0 else None
    except (TypeError, ValueError, OverflowError):
        recorded_at = None
    from core.memory.hippocampus import HippocampalIndex

    episode = [metadata.get(key) for key in ("context", "action", "outcome")]
    cues = HippocampalIndex.extract_cues(*episode) if all(isinstance(value, str) for value in episode) else []
    return GatewayRecordEntry(
        path=str(path),
        revision=revision,
        written_at=recorded_at if recorded_at is not None else mtime,
        recorded_at=recorded_at,
        memory_id=path.stem,
        content=content,
        haystack=haystack,
        metadata=metadata,
        cause=str(payload.get("cause") or ""),
        receipt_id=str(payload.get("memory_write_receipt_id") or ""),
        cues=frozenset(cues),
        words_about=_words_about(metadata),
        pin_boost=bool(
            metadata.get("session_memory_pin") or metadata.get("explicit_memory_request")
        ),
    )


class GatewayRecordIndex:
    """Thread-safe, incrementally refreshed view of the gateway record store."""

    REFRESH_INTERVAL_S = 15.0
    MAX_ENTRIES = 2000
    WRITE_HINT_MIN_INTERVAL_S = 2.0

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self._archive = GatewayRecordArchive(self.root)
        self._entries: dict[str, GatewayRecordEntry] = {}
        self._built = False
        self._refresh_pending = False
        self._unreadable_in_pass: dict[str, StableFileIdentity] = {}
        self._last_refresh = 0.0
        self._last_write_hint_scan = 0.0
        self._refresh_running = threading.Lock()  # held only by the refresher
        self._swap_lock = threading.Lock()
        # Records the gateway reported since a refresh began, each with the
        # order it arrived in. A refresh lists the directory before it swaps,
        # so without these a record written in between was lost from the view
        # until the next pass, and one removed in between came back.
        self._refresh_notes: dict[str, GatewayRecordEntry | None] | None = None
        self._mutating: set[str] = set()

    # ── refresh machinery ───────────────────────────────────────────────

    def _stat_mtime(self, path: Path) -> float:
        try:
            return float(path.stat().st_mtime)
        # not a failure: a path with no readable mtime has none, and 0.0 forces the
        # refresh below rather than trusting a cache.
        except OSError:
            return 0.0

    @staticmethod
    def _file_revision(path: Path) -> StableFileIdentity | None:
        try:
            return memory_record_identity(path)
        except OSError:
            return None

    def _list_record_files(self) -> list[tuple[StableFileIdentity, Path]]:
        files = []
        try:
            for child in self.root.iterdir():
                if not self._is_family(child):
                    continue
                for record in child.glob("*.json"):
                    if (revision := self._file_revision(record)) is not None:
                        files.append((revision, record))
        except FileNotFoundError:
            return []
        files.sort(key=lambda item: (item[0].modified_ns, item[1]), reverse=True)
        return files

    # GIL discipline for the refresher thread: a cold pass used to parse up
    # to MAX_ENTRIES JSON files back-to-back — a pure-Python burst that
    # monopolizes the GIL and lags the event loop (top stall fingerprint in
    # the Jul 8 triage: 73 co-occurrences in 3 days). Parse in bounded slices
    # with explicit yields; the cache carries across passes, and searches
    # serve from whatever is built so far (the module's own contract).
    MAX_PARSE_PER_PASS = 300
    PARSE_YIELD_EVERY = 25
    PARSE_YIELD_S = 0.002

    @staticmethod
    def _is_family(child: Path) -> bool:
        """A directory of records. ``_quarantine`` and its kind are not.

        The gateway's own lookup has always skipped them; the index listed
        them, so a quarantined record stayed recallable.
        """
        return not child.name.startswith("_") and not child.is_symlink() and child.is_dir()

    def _is_record(self, path: Path) -> bool:
        return (
            path.suffix == ".json"
            and path.parent.parent == self.root
            and not path.parent.name.startswith("_")
        )

    def _do_refresh(self, *, whole: bool = False) -> None:
        try:
            with self._swap_lock:
                notes = self._refresh_notes = {}
                previous = self._entries
            files = self._list_record_files()
            archived = files[self.MAX_ENTRIES:]
            fresh: dict[str, GatewayRecordEntry] = {}
            unreadable: dict[str, StableFileIdentity] = {}
            pending = False
            parsed = 0
            for revision, path in files[: self.MAX_ENTRIES]:
                key = str(path)
                cached = previous.get(key)
                if not whole and cached is not None and cached.revision == revision:
                    fresh[key] = cached
                    continue
                if not whole and self._unreadable_in_pass.get(key) == revision:
                    unreadable[key] = revision
                    continue
                if not whole and parsed >= self.MAX_PARSE_PER_PASS:
                    pending = True
                    continue
                entry = _parse_record(path, revision)
                parsed += 1
                if entry is not None:
                    fresh[key] = entry
                else:
                    unreadable[key] = revision
                if not whole and parsed % self.PARSE_YIELD_EVERY == 0:
                    time.sleep(self.PARSE_YIELD_S)  # hand the GIL to the loop
            with self._swap_lock:
                for key in self._mutating:
                    notes[key] = self._entries.get(key)
                for key, noted in notes.items():
                    if noted is None:
                        fresh.pop(key, None)
                    else:
                        fresh[key] = noted
                if len(fresh) > self.MAX_ENTRIES:
                    kept = sorted(fresh.values(), key=lambda item: item.revision.modified_ns, reverse=True)[:self.MAX_ENTRIES]
                    fresh = {entry.path: entry for entry in kept}
                self._entries = fresh
                self._built = True
                self._refresh_pending = pending
                self._unreadable_in_pass = unreadable if pending else {}
                self._last_refresh = time.monotonic()
                self._last_write_hint_scan = self._last_refresh
            if not _HELD.is_set():
                try:
                    pending_archive = self._archive.reconcile(archived, _parse_record, limit=self.MAX_PARSE_PER_PASS)
                except (OSError, sqlite3.Error) as exc:
                    logger.warning("Gateway archive indexing unavailable: %s", exc)
                else:
                    self._refresh_pending = pending or pending_archive
        except (OSError, RuntimeError, ValueError, TypeError, MemoryError) as exc:
            # The refresher must never die loudly; the next search re-kicks it.
            logger.warning("Gateway record index refresh failed: %s", exc)
        finally:
            with self._swap_lock:
                self._refresh_notes = None
            self._refresh_running.release()

    def resync(self) -> None:
        """Read the whole store again on this thread, and return when done.

        For a caller that rewrote the store behind the index, which is what
        the subject harness's fork does between arms. Waits for a background
        pass already running, since that pass listed the old disk.
        """
        self._refresh_running.acquire()
        self._do_refresh(whole=True)

    def begin_gateway_change(self, path: Path) -> None:
        """Fence one record against refresh until persistence and its receipt finish."""
        key = str(path)
        with self._swap_lock:
            if key in self._mutating:
                raise RuntimeError("a gateway mutation is already pending for this record")
            self._mutating.add(key)

    def note_change(self, path: Path, *, completes_gateway_change: bool = False) -> None:
        """Bring one record in line with the disk now.

        The gateway calls this after it writes or moves a record. Before, a
        fresh record reached the view only when a directory's mtime tripped
        the write hint and a background pass ran, so whether the next turn
        could recall it depended on how much time had passed.
        """
        path = Path(path)
        key = str(path)
        try:
            revision = self._file_revision(path) if self._is_record(path) else None
            entry = _parse_record(path, revision) if revision is not None else None
        except (OSError, RecursionError, ValueError, TypeError) as exc:
            logger.warning("Could not read the recorded memory into its index: %s", type(exc).__name__)
            entry = None
        with self._swap_lock:
            if completes_gateway_change:
                self._mutating.remove(key)
            elif key in self._mutating:
                return
            if self._refresh_notes is not None:
                self._refresh_notes[key] = entry
            entries = dict(self._entries)
            if entry is None:
                entries.pop(key, None)
            else:
                entries[key] = entry
                if len(entries) > self.MAX_ENTRIES:
                    oldest = min(entries.values(), key=lambda item: item.revision.modified_ns)
                    entries.pop(oldest.path, None)
            self._entries = entries

    def _kick_refresh(self) -> None:
        """Start a background refresh if one is not already running."""
        if _HELD.is_set():
            return
        if (self._built and not self._refresh_pending and not self._stale()
                and time.monotonic() - self._last_write_hint_scan < self.WRITE_HINT_MIN_INTERVAL_S):
            return
        if not self._refresh_running.acquire(blocking=False):
            return
        thread = threading.Thread(
            target=self._refresh_if_due,
            name="gateway-record-index-refresh",
            daemon=True,
        )
        try:
            thread.start()
        except RuntimeError as exc:
            self._refresh_running.release()
            logger.warning("Gateway record index could not start a refresh: %s", exc)

    def _refresh_if_due(self) -> None:
        if _HELD.is_set() or (self._built and not self._refresh_pending
                               and not self._stale() and not self._write_hint_due()):
            self._refresh_running.release()
            return
        self._do_refresh()

    def _stale(self) -> bool:
        if _HELD.is_set():
            return False
        return (time.monotonic() - self._last_refresh) > self.REFRESH_INTERVAL_S

    def _write_hint_due(self) -> bool:
        """Check for changed directories on the refresh worker.

        The previous implementation globbed every *.json in any
        recently-touched subdirectory ON THE CALLER THREAD — inside
        Will.decide on the live event loop, that scan ran 5.8s under load
        (stall dump 2026-07-03 00:51) and killed a user's chat turn.
        Even directory stats can stall. Callers only schedule this work.
        """
        if not self._built:
            return False
        now = time.monotonic()
        if (now - self._last_write_hint_scan) < self.WRITE_HINT_MIN_INTERVAL_S:
            return False
        self._last_write_hint_scan = now
        try:
            wall_last_refresh = time.time() - (time.monotonic() - self._last_refresh)
            for child in self.root.iterdir():
                if self._is_family(child) and self._stat_mtime(child) >= wall_last_refresh - 1.0:
                    return True
        except FileNotFoundError:
            # A removed store also invalidates the previous snapshot.
            return True
        except OSError as exc:
            logger.debug("Gateway record write-hint stat skipped: %s", exc)
        return False

    # ── search ──────────────────────────────────────────────────────────

    def _read_view(self) -> dict[str, GatewayRecordEntry]:
        with self._swap_lock:
            current, writing = self._entries, self._mutating.copy()
        return {path: entry for path, entry in current.items() if path not in writing} if writing else current

    @staticmethod
    def extract_terms(query_text: str) -> list[str]:
        import re

        return [
            term
            for term in re.findall(r"[a-z0-9_'-]{3,}", query_text.lower())
            if term not in _STOP_TERMS
        ][:12]

    @staticmethod
    def _score(entry: GatewayRecordEntry, terms: list[str]) -> float:
        """The share of the question's words found in the memory's text, or whole in what is kept about it.

        The archive proposes candidates from the text of both, so it can
        propose one for a piece of an identifier. It is scored here all the same.
        """
        if terms:
            said = entry.content.lower()
            hits = sum(1 for term in terms if term in said or term in entry.words_about)
            if hits <= 0:
                return 0.0
            score = hits / max(1, len(terms))
        else:
            score = 0.1
        if entry.pin_boost:
            score += 0.25
        return min(1.0, score)

    def recent(self, *, cause: str) -> list[GatewayRecordEntry]:
        """Read the current projection of a single canonical producer."""
        snapshot = self._read_view()
        self._kick_refresh()
        return sorted((entry.detached() for entry in snapshot.values() if entry.cause == cause),
                      key=lambda entry: (entry.written_at, entry.memory_id), reverse=True)

    def stamped(
        self, key: str | tuple[str, ...], *, times: tuple[tuple[float, float], ...] = (),
        admits: Callable[[str, Mapping[str, Any]], bool] | None = None, include_archive: bool = False,
    ) -> list[GatewayRecordEntry]:
        """Read admitted memory encodings. The archive option runs off-loop.

        The archive supplies candidates; the stamp and custody are read from the original record.
        """
        snapshot = self._read_view()
        self._kick_refresh()
        keys = (key,) if isinstance(key, str) else key
        def stamp_admitted(content: str, metadata: Mapping[str, Any]) -> bool:
            return any(metadata.get(k) for k in keys) and (admits is None or admits(content, metadata))

        hot = [entry for entry in snapshot.values() if entry.admitted(cause=None, times=times, admits=stamp_admitted)]
        earlier = []
        if include_archive and not _HELD.is_set():
            candidates = self._archive.stamped_candidates(keys, times=times)
            earlier = self._current_archive(self._read_archive(
                candidates, snapshot, cause=None, times=times, admits=stamp_admitted,
            ))
        current = self._read_view()
        return [entry.detached() for entry in (*(entry for entry in hot if current.get(entry.path) is entry), *earlier)]

    def recent_matching(
        self, limit: int, *, admits: Callable[[str, Mapping[str, Any]], bool], cause: str | None = None,
        times: tuple[tuple[float, float], ...] = (),
        admits_record: Callable[[GatewayRecordEntry], bool] | None = None,
    ) -> list[GatewayRecordEntry]:
        """Return the newest admitted records across both windows. Call off-loop."""
        if limit <= 0:
            return []
        snapshot = self._read_view()
        self._kick_refresh()
        hot = [entry for entry in snapshot.values()
             if entry.admitted(cause=cause, times=times, admits=admits)
             and (admits_record is None or admits_record(entry))]
        candidates = self._archive.candidates(None, cause=cause, times=times)
        with closing(self._read_archive(candidates, snapshot, cause=cause, times=times, admits=admits)) as archive:
            older = []
            for entry in archive:
                if admits_record is None or admits_record(entry):
                    older.append(entry)
                    if len(older) >= limit:
                        break
        older = self._current_archive(older)
        current = self._read_view()
        found = nlargest(limit, (*older, *(entry for entry in hot if current.get(entry.path) is entry)),
                         key=lambda entry: (entry.written_at, entry.memory_id, entry.path))
        return [entry.detached() for entry in found]

    def search(
        self, query: str, limit: int = 5, *,
        admits: Callable[[str, Mapping[str, Any]], bool] | None = None, cause: str | None = None,
        times: tuple[tuple[float, float], ...] = (),
    ) -> list[tuple[float, GatewayRecordEntry]]:
        """Score records against the query; returns (score, entry) best-first.

        The current in-memory snapshot includes any completed live writes.
        A cold reader schedules a refresh for older records.
        """
        query_text = str(query or "").strip()
        if not query_text:
            return []
        terms = self.extract_terms(query_text)
        snapshot = self._read_view()
        self._kick_refresh()

        candidates = self._score_snapshot(snapshot, terms, admits=admits, cause=cause, times=times)
        current = self._read_view()
        ranked = nlargest(limit, (match for match in candidates if current.get(match[1].path) is match[1]),
                          key=self._rank_key)
        return [(score, entry.detached()) for score, entry in ranked]

    def _score_snapshot(
        self, snapshot: dict[str, GatewayRecordEntry], terms: list[str], *,
        admits: Callable[[str, Mapping[str, Any]], bool] | None,
        cause: str | None,
        times: tuple[tuple[float, float], ...] = (),
        admits_record: Callable[[GatewayRecordEntry], bool] | None = None,
    ) -> list[tuple[float, GatewayRecordEntry]]:
        scored: list[tuple[float, GatewayRecordEntry]] = []
        for entry in snapshot.values():
            if not entry.admitted(cause=cause, times=times, admits=admits):
                continue
            score = self._score(entry, terms)
            if score > 0.0 and (admits_record is None or admits_record(entry)):
                scored.append((score, entry))
        return scored

    @staticmethod
    def _rank_key(match: tuple[float, GatewayRecordEntry]) -> tuple[float, float, str]:
        score, entry = match
        return score, entry.written_at, entry.path

    def search_all_retained(
        self, query: str, limit: int, *,
        admits: Callable[[str, Mapping[str, Any]], bool] | None = None, cause: str | None = None,
        times: tuple[tuple[float, float], ...] | None = None,
        admits_record: Callable[[GatewayRecordEntry], bool] | None = None,
    ) -> list[tuple[float, GatewayRecordEntry]]:
        """Off-loop recall over both indexed windows, checking canonical sources."""
        if limit <= 0 or not query.strip():
            return []
        if times is None:
            try:
                times = times_not_to_be_read()
            except CannotTellError:
                return []
        terms = self.extract_terms(query)
        snapshot = self._read_view()
        self._kick_refresh()
        hot = self._score_snapshot(snapshot, terms, admits=admits, cause=cause, times=times,
                                   admits_record=admits_record)
        archive_hits: list[tuple[float, GatewayRecordEntry]] = []
        candidates = self._archive.candidates(terms, cause=cause, times=times)
        with closing(self._read_archive(candidates, snapshot, cause=cause, times=times, admits=admits)) as archive:
            for entry in archive:
                score = self._score(entry, terms)
                if score > 0.0 and (admits_record is None or admits_record(entry)):
                    archive_hits.append((score, entry))
                    if len(archive_hits) >= limit:
                        break
        valid_archive = {entry.path for entry in self._current_archive(entry for _, entry in archive_hits)}
        current = self._read_view()
        hits = [match for match in hot if current.get(match[1].path) is match[1]]
        hits.extend(match for match in archive_hits if match[1].path in valid_archive)
        return [(score, entry.detached()) for score, entry in nlargest(limit, hits, key=self._rank_key)]

    def _read_archive(
        self, candidates: Iterator[tuple[Path, tuple[int, ...]]], snapshot: dict[str, GatewayRecordEntry], *,
        cause: str | None, times: tuple[tuple[float, float], ...],
        admits: Callable[[str, Mapping[str, Any]], bool] | None,
    ) -> Iterator[GatewayRecordEntry]:
        if _HELD.is_set():
            return
        deadline = time.monotonic() + self._archive.READ_SECONDS
        try:
            with closing(candidates) as rows:
                for path, expected in rows:
                    if time.monotonic() >= deadline:
                        logger.debug("Gateway archive recall reached its read budget")
                        break
                    entry = self._read_archive_candidate(path, expected, snapshot, cause=cause, times=times,
                                                         admits=admits)
                    if entry is not None:
                        yield entry
        except (OSError, sqlite3.Error) as exc:
            logger.debug("Gateway archive recall unavailable: %s", exc)

    def _current_archive(self, entries: Iterable[GatewayRecordEntry]) -> list[GatewayRecordEntry]:
        checked = [entry for entry in entries if self._file_revision(Path(entry.path)) == entry.revision]
        with self._swap_lock:
            return [entry for entry in checked if entry.path not in self._mutating]

    def _read_archive_candidate(
        self, path: Path, expected: tuple[int, ...], snapshot: dict[str, GatewayRecordEntry], *,
        cause: str | None, times: tuple[tuple[float, float], ...],
        admits: Callable[[str, Mapping[str, Any]], bool] | None,
    ) -> GatewayRecordEntry | None:
        key = str(path)
        if key in snapshot or not self._is_record(path) or ".." in path.relative_to(self.root).parts:
            return None
        with self._swap_lock:
            if key in self._mutating:
                return None
        revision = self._file_revision(path)
        if (revision is None or expected != (revision.modified_ns, revision.changed_ns,
                                             revision.device, revision.inode, revision.size)):
            return None
        entry = _parse_record(path, revision)
        if (entry is None or not entry.admitted(cause=cause, times=times, admits=admits)
                or revision != self._file_revision(path)):
            return None
        with self._swap_lock:
            return None if key in self._mutating else entry

    def associated(
        self, cues: frozenset[str], *, admits: Callable[[str, Mapping[str, Any]], bool], cause: str,
        times: tuple[tuple[float, float], ...] = (),
    ) -> Iterator[tuple[float, GatewayRecordEntry]]:
        """Read canonical records in decreasing associative overlap across both windows."""
        if not cues:
            return
        snapshot = self._read_view()
        self._kick_refresh()
        scores = [
            (overlap, entry) for entry in snapshot.values()
            if (overlap := len(cues & entry.cues)) and entry.admitted(cause=cause, times=times, admits=admits)
        ]

        def key(item: tuple[int, GatewayRecordEntry]) -> tuple[int, float, str]:
            overlap, entry = item
            return overlap, entry.written_at, entry.path

        recent = sorted(scores, key=key, reverse=True)

        def archived() -> Iterator[tuple[int, GatewayRecordEntry]]:
            if _HELD.is_set():
                return
            deadline = time.monotonic() + self._archive.READ_SECONDS
            try:
                with closing(self._archive.associated_candidates(cues, cause=cause, times=times)) as candidates:
                    for path, expected, overlap in candidates:
                        if time.monotonic() >= deadline:
                            logger.debug("Gateway association recall reached its read budget")
                            break
                        entry = self._read_archive_candidate(path, expected, snapshot, cause=cause, times=times,
                                                             admits=admits)
                        if entry is not None and len(cues & entry.cues) == overlap:
                            yield overlap, entry
            except (OSError, sqlite3.Error) as exc:
                logger.debug("Gateway archive association unavailable: %s", exc)

        with closing(archived()) as history:
            for overlap, entry in merge(recent, history, key=key, reverse=True):
                if entry.path not in snapshot and self._file_revision(Path(entry.path)) != entry.revision:
                    continue
                with self._swap_lock:
                    if entry.path in self._mutating or (
                        entry.path in snapshot and self._entries.get(entry.path) is not entry
                    ):
                        continue
                yield overlap / len(cues), entry.detached()


_INDEX_LOCK = threading.Lock()
_INDEX: GatewayRecordIndex | None = None


def get_gateway_record_index(root: Path) -> GatewayRecordIndex:
    """Process-wide index for the given gateway root (root changes rebuild it)."""
    global _INDEX
    with _INDEX_LOCK:
        if _INDEX is None or _INDEX.root != Path(root):
            _INDEX = GatewayRecordIndex(Path(root))
        return _INDEX


def resync_gateway_record_index(put_back: Callable[[], None] | None = None) -> None:
    """Rebuild the process's index from the disk, if it has one.

    `put_back` is for a caller that puts a saved moment back, and restores what the index held in that moment. The index
    then holds that again, in the order it had, and each record that reads the same stands in its file as it is now. A
    file written anew has another number on the disk, and under the old one the record would be passed over.
    """
    if _INDEX is not None:
        _INDEX.resync()
    if put_back is None:
        return
    # A copy, for what is put back is written into the same table.
    read = dict(_INDEX._entries) if _INDEX is not None else {}
    put_back()
    if (index := _INDEX) is not None:
        with index._swap_lock:
            index._entries = {path: _standing_in(entry, read.get(path)) for path, entry in index._entries.items()}


def _standing_in(entry: GatewayRecordEntry, read: GatewayRecordEntry | None) -> GatewayRecordEntry:
    if read is None or replace(read, revision=entry.revision, written_at=entry.written_at) != entry:
        return entry
    return replace(entry, revision=read.revision)
