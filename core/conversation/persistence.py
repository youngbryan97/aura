"""
Durable conversation state.
Persists every turn to SQLite so any crash can be recovered from.
"""
from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import logging
import math
import re
import sqlite3
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from core.config import config
from core.conversation import transcript_recall
from core.runtime.errors import FallbackClassification, Severity, record_degradation
from core.runtime.sqlite_support import connecting
from core.utils.task_tracker import get_task_tracker

logger = logging.getLogger("Aura.ConvPersistence")
SECONDS_PER_DAY = 86400
DEFAULT_CONVERSATION_RETENTION_DAYS = 30
DEFAULT_CONVERSATION_PRUNE_INTERVAL_S = 86400.0
MAX_ROLE_CHARS = 32
MAX_ORIGIN_CHARS = 64
MAX_CID_CHARS = 128
MAX_CONTENT_CHARS = 2_000_000
MAX_TURN_METADATA_CHARS = 32_768
MAX_QUERY_LIMIT = 1000
CONVERSATION_DB_BUSY_TIMEOUT_MS = 1000
MAX_PRINCIPAL_CHARS = 160
MAX_PRINCIPAL_SURFACE_CHARS = 32
MEMORY_LOG_OUTBOX_LEASE_S = 60.0
MEMORY_LOG_OUTBOX_MAX_ATTEMPTS = 8
_WORK_RESULT_NOTICE = "work_result_notice"

_PERSISTENCE_ERRORS = (
    AttributeError,
    ImportError,
    LookupError,
    OSError,
    RuntimeError,
    TimeoutError,
    TypeError,
    ValueError,
    sqlite3.Error,
)

_DB_PATH = config.paths.data_dir / "conversations.db"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id          TEXT PRIMARY KEY,
    started_at  REAL NOT NULL,
    last_active REAL NOT NULL,
    metadata    TEXT DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS turns (
    id          TEXT PRIMARY KEY,
    session_id  TEXT NOT NULL REFERENCES sessions(id),
    role        TEXT NOT NULL,      -- 'user' | 'aura' | 'tool' | 'system'
    content     TEXT NOT NULL,
    origin      TEXT,               -- 'voice' | 'text' | 'autonomous' | etc.
    created_at  REAL NOT NULL,
    cid         TEXT,               -- correlation ID
    metadata_json TEXT NOT NULL DEFAULT '{}',
    FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_turns_session ON turns(session_id, created_at);
CREATE INDEX IF NOT EXISTS idx_turns_created ON turns(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_turns_session_cid ON turns(session_id, cid);
CREATE INDEX IF NOT EXISTS idx_sessions_active ON sessions(last_active DESC);

CREATE TABLE IF NOT EXISTS conversation_terminal_notices (
    user_turn_id TEXT PRIMARY KEY REFERENCES turns(id) ON DELETE CASCADE,
    notice       TEXT NOT NULL,
    binding_reply_to TEXT NOT NULL DEFAULT '',
    work_subject_id TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS turn_revisions (
    turn_id         TEXT NOT NULL REFERENCES turns(id) ON DELETE CASCADE,
    revision        INTEGER NOT NULL CHECK (revision >= 1),
    content         TEXT NOT NULL,
    previous_content_sha256 TEXT NOT NULL,
    content_sha256  TEXT NOT NULL,
    origin          TEXT NOT NULL,
    actor_principal_id TEXT NOT NULL,
    actor_principal_surface TEXT NOT NULL,
    updated_at      REAL NOT NULL,
    PRIMARY KEY (turn_id, revision)
);

CREATE TABLE IF NOT EXISTS conversation_memory_outbox (
    operation_id    TEXT PRIMARY KEY,
    session_id      TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    exchange_id     TEXT NOT NULL,
    revision        INTEGER NOT NULL CHECK (revision >= 1),
    user_content    TEXT NOT NULL,
    aura_content    TEXT NOT NULL,
    origin          TEXT NOT NULL,
    principal_id    TEXT NOT NULL,
    principal_surface TEXT NOT NULL,
    payload_sha256  TEXT NOT NULL,
    state           TEXT NOT NULL CHECK (
        state IN ('pending','processing','completed','rejected','failed')
    ),
    attempts        INTEGER NOT NULL DEFAULT 0,
    available_at    REAL NOT NULL,
    claimed_at      REAL,
    completed_at    REAL,
    episodic_logged INTEGER NOT NULL DEFAULT 0 CHECK (episodic_logged IN (0,1)),
    experience_recorded INTEGER NOT NULL DEFAULT 0 CHECK (experience_recorded IN (0,1)),
    consciousness_updated INTEGER NOT NULL DEFAULT 0 CHECK (consciousness_updated IN (0,1)),
    last_error      TEXT NOT NULL DEFAULT '',
    created_at      REAL NOT NULL,
    updated_at      REAL NOT NULL,
    tool_receipts_json TEXT NOT NULL DEFAULT ''
);

CREATE INDEX IF NOT EXISTS idx_memory_outbox_ready
ON conversation_memory_outbox(state, available_at, created_at);
"""


def _record_persistence_degradation(
    error: BaseException,
    *,
    action: str,
    severity: Severity = "degraded",
    extra: dict[str, object] | None = None,
) -> None:
    try:
        record_degradation(
            "persistence",
            error,
            severity=severity,
            action=action,
            classification=FallbackClassification.SAFE_FALLBACK,
            receipt_required=True,
            extra=extra,
        )
    except TypeError as signature_exc:
        try:
            record_degradation(
                "persistence",
                error,
                severity=severity,
                action=action or "conversation persistence degraded",
            )
        except TypeError:
            logger.warning(
                "Conversation persistence degradation could not be recorded: %s",
                signature_exc,
            )


def _safe_text(value: object, *, default: str = "", max_chars: int = 4096) -> str:
    try:
        text = str(value if value is not None else default)
    except (RuntimeError, TypeError, ValueError):
        text = default
    text = text.replace("\x00", "")
    return text[:max_chars]


def _safe_limit(value: object, default: int) -> int:
    try:
        limit = int(value)
    except (TypeError, ValueError, OverflowError):
        limit = default
    return max(1, min(MAX_QUERY_LIMIT, limit))


def _principal_binding(
    principal_id: object = "",
    principal_surface: object = "",
) -> tuple[str, str]:
    principal = " ".join(
        _safe_text(principal_id, max_chars=MAX_PRINCIPAL_CHARS).strip().split()
    )
    surface = _safe_text(
        principal_surface,
        max_chars=MAX_PRINCIPAL_SURFACE_CHARS,
    ).strip().casefold()
    if bool(principal) != bool(surface):
        raise ValueError("conversation principal binding requires id and surface")
    return principal, surface


def _session_metadata(value: object) -> dict[str, Any]:
    if isinstance(value, dict):
        return dict(value)
    try:
        decoded = json.loads(str(value or "{}"))
    except (TypeError, ValueError, json.JSONDecodeError):
        return {}
    return dict(decoded) if isinstance(decoded, dict) else {}


def _turn_metadata_json(value: object) -> str:
    if value is None:
        return "{}"
    if not isinstance(value, dict):
        raise TypeError("conversation turn metadata must be a mapping")
    payload = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    if len(payload) > MAX_TURN_METADATA_CHARS:
        raise ValueError("conversation turn metadata exceeds its durable bound")
    return payload


def _turn_metadata(value: object) -> dict[str, Any]:
    try:
        decoded = json.loads(str(value or "{}"))
    except (TypeError, ValueError, json.JSONDecodeError):
        return {}
    return dict(decoded) if isinstance(decoded, dict) else {}


def _reconcile_existing_turn_metadata(
    con: sqlite3.Connection,
    *,
    turn_id: str,
    existing_json: object,
    expected_json: str,
    missing_marker: str = "",
) -> None:
    """Fill missing metadata on an idempotent turn and reject conflicts."""

    if expected_json == "{}":
        return
    existing = _turn_metadata(existing_json)
    expected = _turn_metadata(expected_json)
    marker_added = (
        bool(missing_marker) and missing_marker not in existing and expected == {**existing, missing_marker: True}
    )
    if not existing or marker_added:
        con.execute(
            "UPDATE turns SET metadata_json = ? WHERE id = ?",
            (expected_json, turn_id),
        )
        return
    if existing != expected:
        raise ValueError(f"conversation turn metadata conflict: {turn_id}")


def _metadata_principal_binding(metadata: object) -> tuple[str, str]:
    payload = _session_metadata(metadata)
    return _principal_binding(
        payload.get("principal_id") or "",
        payload.get("principal_surface") or "",
    )


def _validated_existing_turn_id(
    row: sqlite3.Row | None,
    *,
    expected_role: str,
    expected_content: str,
    cid: str,
) -> str | None:
    """Return an idempotent match, rejecting identity/content collisions."""

    if row is None:
        return None
    if (
        str(row["role"] or "") != expected_role
        or str(row["content"] or "") != expected_content
    ):
        raise ValueError(f"conversation turn cid conflict: {cid}")
    return str(row["id"])


def _content_sha256(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


class ConversationRevisionConflictError(RuntimeError):
    """The durable answer changed after regeneration selected its source."""


# Compatibility for callers compiled against CP358's pre-lint public name.
ConversationRevisionConflict = ConversationRevisionConflictError


@dataclass(frozen=True, slots=True)
class DeliveredExchange:
    exchange_id: str
    revision: int
    user: str
    reply: str
    appraisal: dict[str, Any] | None = None


class ConversationPersistence:

    def __init__(self, db_path: str | Path | None = None):
        self._db = str(db_path or _DB_PATH)
        Path(self._db).parent.mkdir(parents=True, exist_ok=True)
        self._write_lock = threading.RLock()
        self._history_revision = 0
        self._init()
        self._current_session_id: str | None = None
        self._retention_keep_days = DEFAULT_CONVERSATION_RETENTION_DAYS
        self._prune_interval_s = DEFAULT_CONVERSATION_PRUNE_INTERVAL_S
        self._maintenance_registered = False
        self._last_prune_at: float = 0.0
        self._last_persist_error_at: float = 0.0

    @property
    def history_revision(self) -> int:
        """The revision of committed transcript content for this store instance."""
        return self._history_revision

    def _commit_history(self, con: sqlite3.Connection) -> None:
        """Commit under the write lock before publishing the new read revision."""
        con.commit()
        self._history_revision += 1

    def _connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(
            self._db,
            timeout=CONVERSATION_DB_BUSY_TIMEOUT_MS / 1000.0,
        )
        con.row_factory = sqlite3.Row
        con.execute(f"PRAGMA busy_timeout={CONVERSATION_DB_BUSY_TIMEOUT_MS}")
        con.execute("PRAGMA synchronous=NORMAL")
        con.execute("PRAGMA foreign_keys=ON")
        return con

    def _init(self):
        with self._write_lock, connecting(self._connect()) as con:
            con.execute("PRAGMA journal_mode=WAL")
            con.executescript(_SCHEMA)
            notice_columns = {str(row[1]) for row in con.execute("PRAGMA table_info(conversation_terminal_notices)")}
            if "binding_reply_to" not in notice_columns:
                con.execute("ALTER TABLE conversation_terminal_notices ADD COLUMN binding_reply_to TEXT NOT NULL DEFAULT ''")
            if "work_subject_id" not in notice_columns:
                con.execute("ALTER TABLE conversation_terminal_notices ADD COLUMN work_subject_id TEXT NOT NULL DEFAULT ''")
            existing_columns = {
                str(row[1])
                for row in con.execute("PRAGMA table_info(conversation_memory_outbox)")
            }
            for column in (
                "episodic_logged",
                "experience_recorded",
                "consciousness_updated",
            ):
                if column not in existing_columns:
                    con.execute(
                        f"ALTER TABLE conversation_memory_outbox ADD COLUMN {column} "
                        "INTEGER NOT NULL DEFAULT 0 CHECK ("
                        f"{column} IN (0,1))"
                    )
            if "tool_receipts_json" not in existing_columns:  # the turn's receipts, for its post-reply judge
                con.execute("ALTER TABLE conversation_memory_outbox ADD COLUMN tool_receipts_json TEXT NOT NULL DEFAULT ''")
            turn_columns = {
                str(row[1]) for row in con.execute("PRAGMA table_info(turns)")
            }
            if "metadata_json" not in turn_columns:
                con.execute(
                    "ALTER TABLE turns ADD COLUMN metadata_json "
                    "TEXT NOT NULL DEFAULT '{}'"
                )
            con.commit()
            transcript_recall.initialize_index(con)

    def prior_statements(
        self, session_id: str, *, principal_id: str, principal_surface: str, before: float,
        limit: int, cue: str | None = None, desktop_host: str | None = None, earliest: bool = False,
        exact: str | None = None, mentions: str | None = None,
    ) -> list[transcript_recall.PriorStatement]:
        """Read dated speech strictly within the admitted transcript."""
        from core.conversation.transcript_scope import desktop_transcript_host

        sid = _safe_text(session_id, max_chars=64)
        principal, surface = _principal_binding(principal_id, principal_surface)
        if not sid or not principal or not math.isfinite(before):
            raise ValueError("speech recall needs an authenticated transcript and a read cutoff")
        if desktop_host is not None and (surface != "owner" or desktop_transcript_host(sid) != desktop_host):
            raise ValueError("desktop continuity does not belong to this conversation")
        if mentions is not None and (cue is not None or exact is not None or desktop_host is not None):
            raise ValueError("a referenced name must be read directly from one conversation")
        with connecting(self._connect()) as con:
            where = self._transcript_filter(con, principal, surface, desktop_host)
            scope_args: tuple[str, ...] = ()
            if desktop_host is None:
                where += " AND s.id = ?"
                scope_args = (sid,)
            return transcript_recall.read_statements(
                con, scope_filter=where, scope_args=scope_args, before=before,
                limit=_safe_limit(limit, 1), cue=cue, earliest=earliest, exact=exact, mentions=mentions,
            )

    def _backfill_speech_page(self) -> bool:
        with connecting(self._connect()) as con, con:
            if not transcript_recall.needs_backfill(con):
                return False
            con.execute("BEGIN IMMEDIATE")
            return transcript_recall.backfill(con)

    def reply_to_statement(
        self, turn_id: str, *, session_id: str, principal_id: str, principal_surface: str, before: float,
    ) -> str | None:
        """Read the reply to one utterance by its exchange identity and admitted revision."""
        principal, surface = _principal_binding(principal_id, principal_surface)
        if not turn_id or not session_id or not principal or not math.isfinite(before):
            return None
        with connecting(self._connect()) as con:
            owner = self._transcript_filter(con, principal, surface, None)
            where = (
                f"{owner} AND t.session_id = ? AND t.role = 'aura' AND t.created_at < ? "
                "AND EXISTS (SELECT 1 FROM turns u WHERE u.id = ? AND u.session_id = t.session_id "
                "AND u.role = 'user' AND u.created_at < ? AND u.rowid < t.rowid "
                "AND substr(u.cid, -5) = ':user' AND length(u.cid) > 5 "
                "AND t.cid = substr(u.cid, 1, length(u.cid) - 5) || ':aura')"
            )
            rows = self._read_turn_history(
                con, where, (session_id, before, turn_id, before), limit=2, before=before, for_recall=True,
            )
        if len(rows) != 1:
            return None
        return str(rows[0]["content"]).strip() or None

    async def _index_retained_speech(self) -> None:
        try:
            for attempt in range(3):
                try:
                    while await asyncio.to_thread(self._backfill_speech_page):
                        # Each worker page yields the loop and releases the SQLite writer.
                        continue
                    return
                except sqlite3.OperationalError as exc:
                    code = getattr(exc, "sqlite_errorcode", 0) & 0xff
                    if code not in {sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED} or attempt == 2:
                        raise
                    await asyncio.sleep(0.05 * 2**attempt)
        except _PERSISTENCE_ERRORS as exc:
            _record_persistence_degradation(
                exc, action="kept transcript recall available while the historical index awaits another pass",
                severity="warning",
            )

    def start_session(self, metadata: dict[str, Any] | None = None) -> str:
        session_id = str(uuid.uuid4())[:16]
        now = time.time()
        try:
            metadata_json = json.dumps(metadata or {}, ensure_ascii=False, default=str)
        except (TypeError, ValueError) as exc:
            _record_persistence_degradation(
                exc,
                action="started conversation session with sanitized metadata",
                severity="warning",
            )
            metadata_json = "{}"
        with self._write_lock, connecting(self._connect()) as con:
            con.execute(
                "INSERT INTO sessions VALUES (?,?,?,?)",
                (session_id, now, now, metadata_json),
            )
            con.commit()
        self._current_session_id = session_id
        logger.debug("Conversation session started: %s", session_id)
        return session_id

    @staticmethod
    def _ensure_session_row(
        con: sqlite3.Connection,
        session_id: str,
        now: float,
        *,
        principal_id: str = "",
        principal_surface: str = "",
    ) -> None:
        """Create an explicit UI session row before inserting turns.

        Desktop clients may send stable session ids that were not produced by
        ``start_session()``. The transcript store must treat those as real
        sessions instead of falling through to the boot singleton session or
        failing a foreign-key insert.
        """

        principal, surface = _principal_binding(principal_id, principal_surface)
        metadata = (
            {"principal_id": principal, "principal_surface": surface}
            if principal
            else {}
        )
        con.execute(
            "INSERT OR IGNORE INTO sessions VALUES (?,?,?,?)",
            (session_id, now, now, json.dumps(metadata, sort_keys=True)),
        )

        if not principal:
            return
        row = con.execute(
            "SELECT metadata FROM sessions WHERE id = ?",
            (session_id,),
        ).fetchone()
        existing_principal, existing_surface = _metadata_principal_binding(
            row["metadata"] if row is not None else "{}"
        )
        if existing_principal:
            if (existing_principal, existing_surface) != (principal, surface):
                raise PermissionError("conversation session principal mismatch")
            return

        turn_count = int(
            con.execute(
                "SELECT COUNT(*) AS count FROM turns WHERE session_id = ?",
                (session_id,),
            ).fetchone()["count"]
        )
        if turn_count and surface != "owner":
            raise PermissionError(
                "unbound conversation history may only be adopted by the owner surface"
            )
        payload = _session_metadata(row["metadata"] if row is not None else "{}")
        payload.update({"principal_id": principal, "principal_surface": surface})
        con.execute(
            "UPDATE sessions SET metadata = ? WHERE id = ?",
            (json.dumps(payload, ensure_ascii=False, sort_keys=True), session_id),
        )

    def record_turn(
        self,
        role: str,
        content: str,
        origin: str = "",
        cid: str | None = None,
        session_id: str | None = None,
        principal_id: str = "",
        principal_surface: str = "",
        metadata: dict[str, Any] | None = None,
        *,
        _exchange_anchor: tuple[str, str, str | None] | None = None,
    ) -> str:
        sid = _safe_text(session_id or self._current_session_id, max_chars=64)
        if not sid:
            sid = self.start_session()

        turn_id = str(uuid.uuid4())[:12]
        now = time.time()
        role = _safe_text(role, default="system", max_chars=MAX_ROLE_CHARS) or "system"
        content = _safe_text(content, max_chars=MAX_CONTENT_CHARS)
        origin = _safe_text(origin, max_chars=MAX_ORIGIN_CHARS)
        cid = _safe_text(cid, max_chars=MAX_CID_CHARS)
        metadata_json = _turn_metadata_json(metadata)
        inserted = False
        with self._write_lock, connecting(self._connect()) as con:
            con.execute("BEGIN IMMEDIATE")
            if _exchange_anchor is not None:
                exchange_id, principal_digest, work_id = _exchange_anchor
                owner = self._owner_of_completed_exchange(con, sid, exchange_id, principal_digest, work_id)
                if owner is None:
                    return ""
                principal_id, principal_surface = owner, "owner"
            else:
                self._ensure_session_row(
                    con,
                    sid,
                    now,
                    principal_id=principal_id,
                    principal_surface=principal_surface,
                )
            if cid:
                existing = con.execute(
                    "SELECT id, role, content, origin, metadata_json FROM turns "
                    "WHERE session_id = ? AND cid = ? "
                    "ORDER BY created_at ASC, rowid ASC LIMIT 1",
                    (sid, cid),
                ).fetchone()
                if existing is not None:
                    existing_id = _validated_existing_turn_id(
                        existing,
                        expected_role=role,
                        expected_content=content,
                        cid=cid,
                    )
                    if _exchange_anchor is not None:
                        if existing["origin"] != origin:
                            raise ValueError(f"conversation remark origin conflict: {cid}")
                        # A retry may have a later acknowledgement timestamp. The first
                        # recorded occurrence owns its time, including legacy rows.
                        proposed = _turn_metadata(metadata_json)
                        if "remark_at" in proposed:
                            proposed.pop("remark_at")
                            saved = _turn_metadata(existing["metadata_json"])
                            if "remark_at" in saved:
                                proposed["remark_at"] = saved["remark_at"]
                            metadata_json = _turn_metadata_json(proposed)
                    _reconcile_existing_turn_metadata(
                        con,
                        turn_id=str(existing_id),
                        existing_json=existing["metadata_json"],
                        expected_json=metadata_json,
                        missing_marker=_WORK_RESULT_NOTICE if _exchange_anchor is not None and work_id is not None else "",
                    )
                    if _exchange_anchor is None:
                        con.execute(
                            "UPDATE sessions SET last_active = ? WHERE id = ?",
                            (now, sid),
                        )
                    self._commit_history(con)
                    return str(existing_id)
            con.execute(
                "INSERT INTO turns "
                "(id, session_id, role, content, origin, created_at, cid, metadata_json) "
                "VALUES (?,?,?,?,?,?,?,?)",
                (turn_id, sid, role, content, origin, now, cid, metadata_json),
            )
            if _exchange_anchor is None:
                con.execute("UPDATE sessions SET last_active = ? WHERE id = ?", (now, sid))
            self._commit_history(con)
            inserted = True

        if inserted:
            self._publish_turn_recorded(
                role=role,
                content=content,
                origin=origin,
                cid=cid,
                session_id=sid,
                turn_id=turn_id,
                principal=_principal_binding(principal_id, principal_surface),
            )
        return turn_id

    def record_exchange(
        self,
        user_content: str,
        aura_content: str,
        *,
        origin: str = "",
        cid: str | None = None,
        session_id: str | None = None,
        principal_id: str = "",
        principal_surface: str = "",
        enqueue_memory_log: bool = False,
        exchange_metadata: dict[str, Any] | None = None,
        tool_receipts: list[dict[str, Any]] | None = None,
    ) -> tuple[str, str]:
        """Atomically persist a completed user/Aura exchange; ``tool_receipts`` go to its post-reply step."""

        sid = _safe_text(session_id or self._current_session_id, max_chars=64)
        if not sid:
            sid = self.start_session()

        user_turn_id = str(uuid.uuid4())[:12]
        aura_turn_id = str(uuid.uuid4())[:12]
        now = time.time()
        safe_user_content = _safe_text(user_content, max_chars=MAX_CONTENT_CHARS)
        safe_aura_content = _safe_text(aura_content, max_chars=MAX_CONTENT_CHARS)
        safe_origin = _safe_text(origin, max_chars=MAX_ORIGIN_CHARS)
        safe_cid = _safe_text(cid, max_chars=MAX_CID_CHARS)
        aura_metadata_json = _turn_metadata_json(exchange_metadata)
        user_cid = (
            _safe_text(f"{safe_cid}:user", max_chars=MAX_CID_CHARS)
            if safe_cid
            else ""
        )
        aura_cid = (
            _safe_text(f"{safe_cid}:aura", max_chars=MAX_CID_CHARS)
            if safe_cid
            else ""
        )
        publish_user = False
        publish_aura = False

        with self._write_lock, connecting(self._connect()) as con:
            con.execute("BEGIN IMMEDIATE")
            self._ensure_session_row(
                con,
                sid,
                now,
                principal_id=principal_id,
                principal_surface=principal_surface,
            )
            existing_user = (
                con.execute(
                    "SELECT id, role, content, metadata_json FROM turns "
                    "WHERE session_id = ? AND cid = ? "
                    "ORDER BY created_at ASC, rowid ASC LIMIT 1",
                    (sid, user_cid),
                ).fetchone()
                if user_cid
                else None
            )
            if existing_user is not None:
                user_turn_id = str(
                    _validated_existing_turn_id(
                        existing_user,
                        expected_role="user",
                        expected_content=safe_user_content,
                        cid=user_cid,
                    )
                )
            else:
                con.execute(
                    "INSERT INTO turns "
                    "(id, session_id, role, content, origin, created_at, cid, metadata_json) "
                    "VALUES (?,?,?,?,?,?,?,?)",
                    (
                        user_turn_id,
                        sid,
                        "user",
                        safe_user_content,
                        safe_origin,
                        now,
                        user_cid,
                        "{}",
                    ),
                )
                publish_user = True

            existing_aura = (
                con.execute(
                    "SELECT id, role, content, metadata_json FROM turns "
                    "WHERE session_id = ? AND cid = ? "
                    "ORDER BY created_at ASC, rowid ASC LIMIT 1",
                    (sid, aura_cid),
                ).fetchone()
                if aura_cid
                else None
            )
            if existing_aura is not None:
                aura_turn_id = str(
                    _validated_existing_turn_id(
                        existing_aura,
                        expected_role="aura",
                        expected_content=safe_aura_content,
                        cid=aura_cid,
                    )
                )
                _reconcile_existing_turn_metadata(
                    con,
                    turn_id=aura_turn_id,
                    existing_json=existing_aura["metadata_json"],
                    expected_json=aura_metadata_json,
                )
            else:
                con.execute(
                    "INSERT INTO turns "
                    "(id, session_id, role, content, origin, created_at, cid, metadata_json) "
                    "VALUES (?,?,?,?,?,?,?,?)",
                    (
                        aura_turn_id,
                        sid,
                        "aura",
                        safe_aura_content,
                        safe_origin,
                        now + 1e-6,
                        aura_cid,
                        aura_metadata_json,
                    ),
                )
                publish_aura = True
            con.execute(
                "UPDATE sessions SET last_active = ? WHERE id = ?",
                (now + 1e-6, sid),
            )
            if enqueue_memory_log:
                self._enqueue_memory_log_locked(
                    con,
                    session_id=sid,
                    exchange_id=safe_cid or aura_turn_id,
                    revision=1,
                    user_content=safe_user_content,
                    aura_content=safe_aura_content,
                    origin=safe_origin,
                    principal_id=principal_id,
                    principal_surface=principal_surface,
                    now=now + 1e-6,
                    tool_receipts=tool_receipts,
                )
            self._commit_history(con)

        if publish_user:
            self._publish_turn_recorded(
                role="user",
                content=safe_user_content,
                origin=safe_origin,
                cid=user_cid,
                session_id=sid,
                turn_id=user_turn_id,
                principal=_principal_binding(principal_id, principal_surface),
            )
        if publish_aura:
            self._publish_turn_recorded(
                role="aura",
                content=safe_aura_content,
                origin=safe_origin,
                cid=aura_cid,
                session_id=sid,
                turn_id=aura_turn_id,
            )
        return user_turn_id, aura_turn_id

    def replace_aura_turn(
        self,
        *,
        exchange_id: str,
        replacement_content: str,
        expected_revision: int,
        expected_content_sha256: str,
        session_id: str | None = None,
        principal_id: str = "",
        principal_surface: str = "",
        origin: str = "regenerate",
    ) -> dict[str, Any]:
        """Atomically replace one Aura turn if its selected revision is current.

        Original turns have logical revision 1 without requiring a migration
        rewrite. The first successful replacement creates the revision row at
        2; subsequent replacements advance it transactionally.
        """

        safe_exchange_id = _safe_text(exchange_id, max_chars=64).strip()
        if not safe_exchange_id:
            raise ValueError("conversation regeneration requires an exchange id")
        aura_cid = _safe_text(
            f"{safe_exchange_id}:aura",
            max_chars=MAX_CID_CHARS,
        )
        safe_session_id = _safe_text(session_id, max_chars=64).strip()
        safe_replacement = _safe_text(
            replacement_content,
            max_chars=MAX_CONTENT_CHARS,
        )
        if not safe_replacement:
            raise ValueError("conversation regeneration requires replacement content")
        try:
            expected_revision_value = int(expected_revision)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("conversation regeneration revision must be an integer") from exc
        if expected_revision_value < 1:
            raise ValueError("conversation regeneration revision must be positive")
        expected_sha = _safe_text(
            expected_content_sha256,
            max_chars=64,
        ).strip().lower()
        if len(expected_sha) != 64 or any(
            char not in "0123456789abcdef" for char in expected_sha
        ):
            raise ValueError("conversation regeneration requires a SHA-256 content identity")
        principal, surface = _principal_binding(principal_id, principal_surface)
        safe_origin = _safe_text(origin, max_chars=MAX_ORIGIN_CHARS)
        now = time.time()

        with self._write_lock, connecting(self._connect()) as con:
            con.execute("BEGIN IMMEDIATE")
            if safe_session_id:
                rows = con.execute(
                    "SELECT t.id, t.session_id, t.role, t.content, t.cid, t.created_at, "
                    "s.metadata, r.revision, r.content_sha256 "
                    "FROM turns t JOIN sessions s ON s.id = t.session_id "
                    "LEFT JOIN turn_revisions r ON r.turn_id = t.id AND "
                    "r.revision = (SELECT MAX(r2.revision) FROM turn_revisions r2 "
                    "WHERE r2.turn_id = t.id) "
                    "WHERE t.session_id = ? AND t.cid = ? "
                    "ORDER BY t.created_at ASC, t.rowid ASC",
                    (safe_session_id, aura_cid),
                ).fetchall()
            else:
                rows = con.execute(
                    "SELECT t.id, t.session_id, t.role, t.content, t.cid, t.created_at, "
                    "s.metadata, r.revision, r.content_sha256 "
                    "FROM turns t JOIN sessions s ON s.id = t.session_id "
                    "LEFT JOIN turn_revisions r ON r.turn_id = t.id AND "
                    "r.revision = (SELECT MAX(r2.revision) FROM turn_revisions r2 "
                    "WHERE r2.turn_id = t.id) "
                    "WHERE t.cid = ? ORDER BY t.created_at ASC, t.rowid ASC",
                    (aura_cid,),
                ).fetchall()
            if len(rows) != 1:
                raise ConversationRevisionConflictError(
                    "conversation regeneration target is missing or ambiguous"
                )
            row = rows[0]
            if str(row["role"] or "") != "aura":
                raise ConversationRevisionConflictError(
                    "conversation regeneration target is not an Aura turn"
                )
            if principal:
                bound_principal, bound_surface = _metadata_principal_binding(
                    row["metadata"]
                )
                if bound_principal:
                    if (bound_principal, bound_surface) != (principal, surface):
                        raise PermissionError("conversation session principal mismatch")
                elif surface != "owner":
                    raise PermissionError(
                        "unbound conversation history may only be regenerated by the owner surface"
                    )

            current_content = str(row["content"] or "")
            current_sha = _content_sha256(current_content)
            current_revision = int(row["revision"] or 1)
            ledger_sha = str(row["content_sha256"] or "")
            if ledger_sha and not hmac.compare_digest(ledger_sha, current_sha):
                raise RuntimeError("conversation revision ledger/content drift")
            if current_revision != expected_revision_value or not hmac.compare_digest(
                current_sha,
                expected_sha,
            ):
                raise ConversationRevisionConflictError(
                    "conversation regeneration source revision changed"
                )

            replacement_sha = _content_sha256(safe_replacement)
            next_revision = current_revision + 1
            if current_revision == 1 and not ledger_sha:
                con.execute(
                    "INSERT INTO turn_revisions("
                    "turn_id, revision, content, previous_content_sha256, "
                    "content_sha256, origin, actor_principal_id, "
                    "actor_principal_surface, updated_at) VALUES(?,?,?,?,?,?,?,?,?)",
                    (
                        str(row["id"]),
                        1,
                        current_content,
                        "",
                        current_sha,
                        "initial_delivery",
                        "",
                        "",
                        float(row["created_at"]),
                    ),
                )
            updated = con.execute(
                "UPDATE turns SET content = ? WHERE id = ? AND content = ?",
                (safe_replacement, str(row["id"]), current_content),
            )
            if int(updated.rowcount or 0) != 1:
                raise ConversationRevisionConflictError(
                    "conversation regeneration lost its durable compare-and-swap"
                )
            con.execute(
                "INSERT INTO turn_revisions("
                "turn_id, revision, content, previous_content_sha256, "
                "content_sha256, origin, actor_principal_id, "
                "actor_principal_surface, updated_at) VALUES(?,?,?,?,?,?,?,?,?)",
                (
                    str(row["id"]),
                    next_revision,
                    safe_replacement,
                    current_sha,
                    replacement_sha,
                    safe_origin,
                    principal,
                    surface,
                    now,
                ),
            )
            con.execute(
                "UPDATE sessions SET last_active = ? WHERE id = ?",
                (now, str(row["session_id"])),
            )
            self._enqueue_memory_log_locked(
                con,
                session_id=str(row["session_id"]),
                exchange_id=safe_exchange_id,
                revision=next_revision,
                user_content=self._exchange_user_content_locked(
                    con,
                    session_id=str(row["session_id"]),
                    exchange_id=safe_exchange_id,
                ),
                aura_content=safe_replacement,
                origin=safe_origin,
                principal_id=principal,
                principal_surface=surface,
                now=now,
            )
            self._commit_history(con)

        self._publish_turn_regenerated(
            exchange_id=safe_exchange_id,
            session_id=str(row["session_id"]),
            turn_id=str(row["id"]),
            previous_revision=current_revision,
            revision=next_revision,
            previous_content_sha256=current_sha,
            content_sha256=replacement_sha,
            origin=safe_origin,
            actor_principal_id=principal,
            actor_principal_surface=surface,
        )

        return {
            "exchange_id": safe_exchange_id,
            "session_id": str(row["session_id"]),
            "turn_id": str(row["id"]),
            "previous_revision": current_revision,
            "revision": next_revision,
            "previous_content_sha256": current_sha,
            "previous_content": current_content,
            "content_sha256": replacement_sha,
            "applied": True,
        }

    @staticmethod
    def _exchange_user_content_locked(
        con: sqlite3.Connection,
        *,
        session_id: str,
        exchange_id: str,
    ) -> str:
        row = con.execute(
            "SELECT content FROM turns WHERE session_id = ? AND cid = ? "
            "ORDER BY created_at ASC, rowid ASC LIMIT 1",
            (session_id, f"{exchange_id}:user"),
        ).fetchone()
        if row is None:
            raise ConversationRevisionConflictError(
                "conversation regeneration user turn is missing"
            )
        return str(row["content"] or "")

    @staticmethod
    def _enqueue_memory_log_locked(
        con: sqlite3.Connection,
        *,
        session_id: str,
        exchange_id: str,
        revision: int,
        user_content: str,
        aura_content: str,
        origin: str,
        principal_id: str,
        principal_surface: str,
        now: float,
        tool_receipts: list[dict[str, Any]] | None = None,
    ) -> str:
        safe_exchange_id = _safe_text(exchange_id, max_chars=64)
        operation_id = f"{session_id}:{safe_exchange_id}:r{int(revision)}"
        payload = {
            "session_id": session_id,
            "exchange_id": safe_exchange_id,
            "revision": int(revision),
            "user_content": user_content,
            "aura_content": aura_content,
            "origin": origin,
            "principal_id": principal_id,
            "principal_surface": principal_surface,
        }
        if tool_receipts:  # absent otherwise, so an item queued without them keeps its identity
            payload["tool_receipts"] = list(tool_receipts)
        payload_sha256 = hashlib.sha256(
            json.dumps(
                payload,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
        existing = con.execute(
            "SELECT payload_sha256 FROM conversation_memory_outbox "
            "WHERE operation_id = ?",
            (operation_id,),
        ).fetchone()
        if existing is not None:
            if not hmac.compare_digest(
                str(existing["payload_sha256"] or ""),
                payload_sha256,
            ):
                raise ValueError(
                    f"conversation memory outbox identity conflict: {operation_id}"
                )
            return operation_id
        con.execute(
            "INSERT INTO conversation_memory_outbox("
            "operation_id, session_id, exchange_id, revision, user_content, "
            "aura_content, origin, principal_id, principal_surface, payload_sha256, "
            "state, attempts, available_at, claimed_at, completed_at, last_error, "
            "created_at, updated_at, tool_receipts_json) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                operation_id,
                session_id,
                safe_exchange_id,
                int(revision),
                user_content,
                aura_content,
                origin,
                principal_id,
                principal_surface,
                payload_sha256,
                "pending",
                0,
                now,
                None,
                None,
                "",
                now,
                now,
                json.dumps(payload["tool_receipts"]) if "tool_receipts" in payload else "",
            ),
        )
        return operation_id

    def claim_memory_log_batch(
        self,
        *,
        limit: int = 16,
        lease_s: float = MEMORY_LOG_OUTBOX_LEASE_S,
        exclusive: bool = False,
    ) -> list[dict[str, Any]]:
        """Lease durable memory-log work; expired claims become eligible again."""

        safe_limit = max(1, min(128, int(limit)))
        safe_lease_s = max(1.0, float(lease_s))
        now = time.time()
        with self._write_lock, connecting(self._connect()) as con:
            con.execute("BEGIN IMMEDIATE")
            con.execute(
                "UPDATE conversation_memory_outbox SET state='pending', "
                "claimed_at=NULL, updated_at=?, last_error=CASE "
                "WHEN last_error='' THEN 'expired_processing_lease' ELSE last_error END "
                "WHERE state='processing' AND claimed_at IS NOT NULL AND claimed_at < ?",
                (now, now - safe_lease_s),
            )
            if exclusive and con.execute(
                "SELECT 1 FROM conversation_memory_outbox WHERE state='processing' LIMIT 1"
            ).fetchone() is not None:
                con.commit()
                return []
            rows = con.execute(
                "SELECT * FROM conversation_memory_outbox "
                "WHERE state='pending' AND available_at <= ? "
                "ORDER BY created_at ASC, operation_id ASC LIMIT ?",
                (now, safe_limit),
            ).fetchall()
            operation_ids = [str(row["operation_id"]) for row in rows]
            for operation_id in operation_ids:
                con.execute(
                    "UPDATE conversation_memory_outbox SET state='processing', "
                    "attempts=attempts+1, claimed_at=?, updated_at=? "
                    "WHERE operation_id=? AND state='pending'",
                    (now, now, operation_id),
                )
            con.commit()
        claimed = []
        for row in rows:
            item = dict(row)
            item["state"] = "processing"
            item["attempts"] = int(item.get("attempts") or 0) + 1
            item["claimed_at"] = now
            claimed.append(item)
        return claimed

    def release_unstarted_memory_log_item(self, operation_id: str, *, claimed_at: float) -> None:
        """Return the same lease without spending an attempt on unstarted work."""
        with self._write_lock, connecting(self._connect()) as con:
            con.execute(
                "UPDATE conversation_memory_outbox SET state='pending', claimed_at=NULL, "
                "attempts=attempts-1, updated_at=? "
                "WHERE operation_id=? AND state='processing' AND claimed_at=?",
                (time.time(), operation_id, claimed_at),
            )
            con.commit()

    def settle_memory_log_item(
        self,
        operation_id: str,
        *,
        outcome: str,
        error: str = "",
        retry_delay_s: float = 0.0,
        claimed_at: float | None = None,
    ) -> str:
        """Complete, reject, or durably retry one leased outbox item."""

        safe_operation_id = _safe_text(operation_id, max_chars=160)
        safe_outcome = str(outcome or "").strip().casefold()
        if safe_outcome not in {"completed", "rejected", "retry", "failed"}:
            raise ValueError("invalid conversation memory outbox outcome")
        now = time.time()
        with self._write_lock, connecting(self._connect()) as con:
            con.execute("BEGIN IMMEDIATE")
            row = con.execute(
                "SELECT state, attempts, claimed_at FROM conversation_memory_outbox "
                "WHERE operation_id=?",
                (safe_operation_id,),
            ).fetchone()
            if row is None:
                raise KeyError(f"unknown conversation memory outbox item: {safe_operation_id}")
            if claimed_at is not None and row["claimed_at"] != claimed_at:
                raise RuntimeError("conversation memory outbox lease changed")
            if str(row["state"] or "") in {"completed", "rejected", "failed"}:
                con.commit()
                return str(row["state"])
            if str(row["state"] or "") != "processing":
                raise RuntimeError("conversation memory outbox item is not leased")
            attempts = int(row["attempts"] or 0)
            if safe_outcome == "retry" and attempts >= MEMORY_LOG_OUTBOX_MAX_ATTEMPTS:
                terminal_state = "failed"
            elif safe_outcome == "retry":
                terminal_state = "pending"
            else:
                terminal_state = safe_outcome
            completed_at = now if terminal_state in {"completed", "rejected", "failed"} else None
            available_at = (
                now + max(0.0, float(retry_delay_s))
                if terminal_state == "pending"
                else now
            )
            con.execute(
                "UPDATE conversation_memory_outbox SET state=?, available_at=?, "
                "claimed_at=NULL, completed_at=?, last_error=?, updated_at=? "
                "WHERE operation_id=?",
                (
                    terminal_state,
                    available_at,
                    completed_at,
                    _safe_text(error, max_chars=1000),
                    now,
                    safe_operation_id,
                ),
            )
            con.commit()
        return terminal_state

    def mark_memory_log_stage(
        self, operation_id: str, *, stage: str, claimed_at: float | None = None,
    ) -> bool:
        """Durably checkpoint one idempotent outbox stage before settlement.

        A leased item can be replayed after process death or a settlement
        failure. Persisting each completed stage keeps that replay from
        reapplying profile, memory, relationship, or consciousness effects.
        """

        safe_operation_id = _safe_text(operation_id, max_chars=160)
        column = {
            "episodic": "episodic_logged",
            "experience": "experience_recorded",
            "consciousness": "consciousness_updated",
        }.get(str(stage or "").strip().casefold())
        if column is None:
            raise ValueError("invalid conversation memory outbox stage")
        now = time.time()
        with self._write_lock, connecting(self._connect()) as con:
            con.execute("BEGIN IMMEDIATE")
            row = con.execute(
                f"SELECT state, claimed_at, {column} FROM conversation_memory_outbox "
                "WHERE operation_id=?",
                (safe_operation_id,),
            ).fetchone()
            if row is None:
                raise KeyError(f"unknown conversation memory outbox item: {safe_operation_id}")
            if claimed_at is not None and row["claimed_at"] != claimed_at:
                raise RuntimeError("conversation memory outbox lease changed")
            if int(row[column] or 0) == 1:
                con.commit()
                return False
            if str(row["state"] or "") != "processing":
                raise RuntimeError("conversation memory outbox item is not leased")
            con.execute(
                f"UPDATE conversation_memory_outbox SET {column}=1, updated_at=? "
                "WHERE operation_id=? AND state='processing'",
                (now, safe_operation_id),
            )
            con.commit()
        return True

    def memory_log_outbox_status(self) -> dict[str, int]:
        with connecting(self._connect()) as con:
            rows = con.execute(
                "SELECT state, COUNT(*) AS count FROM conversation_memory_outbox "
                "GROUP BY state"
            ).fetchall()
        counts = {str(row["state"]): int(row["count"] or 0) for row in rows}
        return {
            state: counts.get(state, 0)
            for state in ("pending", "processing", "completed", "rejected", "failed")
        }

    def memory_log_next_eligible_in(self) -> float | None:
        """Return when the exclusive consumer can next lease an operation."""
        with connecting(self._connect()) as con:
            row = con.execute(
                "SELECT COALESCE("
                " (SELECT MIN(claimed_at) + ? FROM conversation_memory_outbox WHERE state='processing'),"
                " (SELECT MIN(available_at) FROM conversation_memory_outbox WHERE state='pending')"
                ") AS due_at",
                (MEMORY_LOG_OUTBOX_LEASE_S,),
            ).fetchone()
        due = row["due_at"]
        return None if due is None else max(0.0, due - time.time())

    def _publish_turn_regenerated(
        self,
        **payload: object,
    ) -> None:
        try:
            from core.event_bus import get_event_bus

            bus = get_event_bus()
            publish_threadsafe = getattr(bus, "publish_threadsafe", None)
            if callable(publish_threadsafe):
                publish_threadsafe("turn_regenerated", dict(payload))
                return
            publish_result = bus.publish("turn_regenerated", dict(payload))
            if asyncio.iscoroutine(publish_result):
                try:
                    get_task_tracker().create_task(
                        publish_result,
                        name="conversation.turn_regenerated.publish",
                    )
                except _PERSISTENCE_ERRORS as schedule_exc:
                    publish_result.close()
                    raise schedule_exc
        except _PERSISTENCE_ERRORS as exc:
            self._last_persist_error_at = time.time()
            _record_persistence_degradation(
                exc,
                action="persisted regeneration while event publication failed",
                severity="warning",
                extra={
                    "exchange_id": payload.get("exchange_id", ""),
                    "revision": payload.get("revision", 0),
                },
            )

    @staticmethod
    def _appraise_turn(content: str, *, session_id: str, cid: str, principal: tuple[str, str]) -> None:
        """Run the interiority layer on a turn that actually happened.

        Every turn is recorded here, whichever lane produced it, which is
        why the hook is here rather than in the context builder. Six live
        turns produced two appraisals when the layer was reached only
        through the per-turn context bridge: the repair and protected
        lanes never build one, and a conversation ran past forty-three
        faculties that never saw it.

        Synchronous and about three milliseconds. Failures are recorded
        and swallowed, because an interior that can fail a turn is worse
        than one that occasionally misses it.
        """
        try:
            from core.interiority.service import get_interiority

            exchange_id, _, role = cid.rpartition(":")
            owner = (session_id, principal[0], principal[1], exchange_id)
            exchange = owner if role == "user" and all(owner) else None
            get_interiority().attune(
                content,
                subject=principal[0] or session_id or "user",
                conversation_exchange=exchange,
            )
        except Exception as exc:  # noqa: BLE001 — a turn must not fail for this
            from core.runtime.errors import record_degradation

            record_degradation(
                "conversation.persistence",
                exc,
                action="turn recorded without an interior appraisal",
            )

    def _publish_turn_recorded(
        self,
        *,
        role: str,
        content: str,
        origin: str,
        cid: str,
        session_id: str,
        turn_id: str,
        principal: tuple[str, str] = ("", ""),
    ) -> None:
        if role == "user":
            self._appraise_turn(content, session_id=session_id, cid=cid, principal=principal)
        try:
            from core.event_bus import get_event_bus

            bus = get_event_bus()
            payload = {
                "role": role,
                "content": content,
                "origin": origin,
                "cid": cid,
                "session_id": session_id,
                "turn_id": turn_id,
                "content_chars": len(content),
            }
            publish_threadsafe = getattr(bus, "publish_threadsafe", None)
            if callable(publish_threadsafe):
                publish_threadsafe("turn_recorded", payload)
                return
            publish_result = bus.publish("turn_recorded", payload)
            if asyncio.iscoroutine(publish_result):
                try:
                    get_task_tracker().create_task(
                        publish_result,
                        name="conversation.turn_recorded.publish",
                    )
                except _PERSISTENCE_ERRORS as schedule_exc:
                    publish_result.close()
                    raise schedule_exc
        except _PERSISTENCE_ERRORS as exc:
            self._last_persist_error_at = time.time()
            _record_persistence_degradation(
                exc,
                action="persisted turn while turn_recorded event publication failed",
                severity="warning",
            )
            logger.debug("Turn recorded but event bus failed to publish: %s", exc)

    def record_terminal_notice(
        self, *, session_id: str, exchange_id: str, user: str, notice: str,
        principal_id: str, principal_surface: str,
        binding_reply_to: str = "", work_subject_id: str = "",
    ) -> None:
        """Attach a sealed runtime outcome to its exact authorized user turn."""
        principal, surface = _principal_binding(principal_id, principal_surface)
        user = _safe_text(user, max_chars=MAX_CONTENT_CHARS)
        notice = _safe_text(notice, max_chars=MAX_TURN_METADATA_CHARS).strip()
        if not all((principal, surface, session_id, exchange_id, user, notice)):
            raise ValueError("a terminal notice needs an exact conversation and user turn")
        if work_subject_id and (surface != "owner" or not re.fullmatch(r"desktop:[0-9a-f]{12}", work_subject_id)):
            raise ValueError("a screen Work notice needs an exact owner and Work identity")
        with self._write_lock, connecting(self._connect()) as con:
            con.execute("BEGIN IMMEDIATE")
            session = con.execute("SELECT metadata FROM sessions WHERE id = ?", (session_id,)).fetchone()
            if session is None or _metadata_principal_binding(session["metadata"]) != (principal, surface):
                raise ValueError("the terminal notice belongs to a different conversation scope")
            rows = con.execute(
                "SELECT id, content FROM turns WHERE session_id = ? AND cid = ? AND role = 'user' LIMIT 2",
                (session_id, f"{exchange_id}:user"),
            ).fetchall()
            if len(rows) != 1 or rows[0]["content"] != user:
                raise ValueError("the terminal notice has no matching durable user turn")
            answered = con.execute(
                "SELECT 1 FROM turns WHERE session_id = ? AND cid = ? AND role = 'aura' AND content <> '' LIMIT 1",
                (session_id, f"{exchange_id}:aura"),
            ).fetchone()
            if answered is not None:
                return
            turn_id = rows[0]["id"]
            existing = con.execute(
                "SELECT notice, binding_reply_to, work_subject_id FROM conversation_terminal_notices WHERE user_turn_id = ?",
                (turn_id,),
            ).fetchone()
            if existing is not None:
                if existing["notice"] != notice:
                    raise ValueError("terminal notice differs from the original outcome")
                previous_binding, previous_work = existing["binding_reply_to"], existing["work_subject_id"]
                if binding_reply_to and previous_binding and binding_reply_to != previous_binding:
                    raise ValueError("terminal notice belongs to a different binding")
                if work_subject_id and previous_work and work_subject_id != previous_work:
                    raise ValueError("terminal notice belongs to different Work")
                binding, work = previous_binding or binding_reply_to, previous_work or work_subject_id
                if (binding, work) != (previous_binding, previous_work):
                    con.execute(
                        "UPDATE conversation_terminal_notices SET binding_reply_to = ?, work_subject_id = ? WHERE user_turn_id = ?",
                        (binding, work, turn_id),
                    )
                    self._commit_history(con)
                return
            con.execute(
                "INSERT INTO conversation_terminal_notices (user_turn_id, notice, binding_reply_to, work_subject_id) "
                "VALUES (?, ?, ?, ?)", (turn_id, notice, binding_reply_to, work_subject_id),
            )
            self._commit_history(con)

    def get_session_history(
        self,
        session_id: str | None = None,
        limit: int = 100,
        *,
        principal_id: str = "",
        principal_surface: str = "",
        before: float | None = None,
        role: str | None = None,
        earliest: bool = False,
        since: float | None = None,
        include_terminal_notices: bool = False,
        include_work_notices: bool = True,
        for_recall: bool = False,
    ) -> list[dict[str, Any]]:
        """Read one transcript, with the withholding policy for cognitive recall."""
        sid = _safe_text(session_id or self._current_session_id, max_chars=64)
        if not sid:
            return []
        limit = _safe_limit(limit, 100)
        principal, surface = _principal_binding(principal_id, principal_surface)
        with connecting(self._connect()) as con:
            if principal:
                session = con.execute(
                    "SELECT metadata FROM sessions WHERE id = ?",
                    (sid,),
                ).fetchone()
                if session is None:
                    return []
                bound_principal, bound_surface = _metadata_principal_binding(
                    session["metadata"]
                )
                if bound_principal:
                    if (bound_principal, bound_surface) != (principal, surface):
                        return []
                elif surface != "owner":
                    return []
            where = ["t.session_id = ?"]
            parameters: list[Any] = [sid]
            if before is not None:
                where.append("t.created_at < ?")
                parameters.append(before)
            if role is not None:
                where.append("t.role = ?")
                parameters.append(role)
            return self._read_turn_history(
                con, " AND ".join(where), tuple(parameters), limit, earliest=earliest, before=before, since=since,
                include_terminal_notices=bool(principal and include_terminal_notices),
                include_work_notices=include_work_notices,
                for_recall=for_recall,
            )

    def record_work_notice(
        self, *, session_id: str, exchange_id: str, principal_digest: str, work_id: str,
        occurrence_id: str, text: str, action_episode: dict[str, Any] | None = None,
        generated_images: list[str] | None = None,
    ) -> bool:
        """Append a result under its exact owner exchange, idempotently."""
        from core.conversation.generated_images import image_metadata
        from core.conversation.said_unasked import is_remark_id
        from core.runtime.work_somebody_asked_for import WORK_ORIGIN

        if (not is_remark_id(occurrence_id) or not text.strip()
                or not all(isinstance(value, str) and value for value in (
                    session_id, exchange_id, principal_digest, work_id,
                ))
                or len(session_id) > 64 or len(exchange_id) > 64):
            return False
        return bool(self.record_turn(
            "aura", text, WORK_ORIGIN, f"{exchange_id}:after:{occurrence_id}", session_id,
            metadata={"unasked": True, "work_subject_id": work_id, _WORK_RESULT_NOTICE: True,
                      **image_metadata(generated_images),
                      **({"action_episode": action_episode} if action_episode else {})},
            _exchange_anchor=(exchange_id, principal_digest, work_id),
        ))

    def has_work_result(self, *, session_id: str, exchange_id: str, principal_digest: str, work_id: str) -> bool:
        """Check whether a result is available under this Work's owner acknowledgement."""
        from core.conversation.said_unasked import is_remark_id
        from core.runtime.work_somebody_asked_for import WORK_ORIGIN

        prefix = f"{exchange_id}:after:"
        with connecting(self._connect()) as con:
            con.execute("BEGIN")
            if self._owner_of_completed_exchange(con, session_id, exchange_id, principal_digest, work_id) is None:
                return False
            recorded = con.execute(
                "SELECT cid, metadata_json FROM turns WHERE session_id = ? AND cid >= ? AND cid < ? "
                "AND origin = ? AND role = 'aura' AND content <> ''",
                (session_id, prefix, f"{exchange_id}:after;", WORK_ORIGIN),
            )
            for row in recorded:
                if not is_remark_id(row["cid"].removeprefix(prefix)):
                    continue
                metadata = _turn_metadata(row["metadata_json"])
                if metadata.get("work_subject_id") == work_id and metadata.get(_WORK_RESULT_NOTICE) is True:
                    return True
        return False

    def record_delivered_remark(
        self, *, session_id: str, principal_id: str, exchange_id: str,
        occurrence_id: str, text: str, origin: str, shown_at: float,
    ) -> bool:
        """Keep one observed occurrence under the exact completed owner exchange."""
        from core.conversation.said_unasked import is_remark_id
        from core.runtime.work_somebody_asked_for import WORK_ORIGIN

        if (not is_remark_id(occurrence_id) or not text.strip() or not origin or origin == WORK_ORIGIN
                or not math.isfinite(shown_at) or shown_at <= 0
                or not all(isinstance(value, str) and value and "\x00" not in value
                           for value in (session_id, principal_id, exchange_id))
                or len(session_id) > 64 or len(exchange_id) > 64):
            return False
        principal, _surface = _principal_binding(principal_id, "owner")
        digest = hashlib.sha256(principal.encode()).hexdigest()
        return bool(self.record_turn(
            "aura", text, origin, f"{exchange_id}:after:{occurrence_id}", session_id,
            metadata={"unasked": True, "remark_at": shown_at},
            _exchange_anchor=(exchange_id, digest, None),
        ))

    @staticmethod
    def _owner_of_completed_exchange(
        con: sqlite3.Connection, session_id: str, exchange_id: str, principal_digest: str, work_id: str | None,
    ) -> str | None:
        rows = con.execute(
            "SELECT s.metadata AS session_metadata, a.metadata_json AS answer_metadata "
            "FROM sessions s JOIN turns a ON a.session_id = s.id AND a.cid = ? AND a.role = 'aura' "
            "JOIN turns u ON u.session_id = s.id AND u.cid = ? AND u.role = 'user' "
            "WHERE s.id = ? AND u.rowid < a.rowid AND a.content <> '' LIMIT 2",
            (f"{exchange_id}:aura", f"{exchange_id}:user", session_id),
        ).fetchall()
        if not rows and work_id is not None:
            rows = con.execute(
                "SELECT s.metadata AS session_metadata, NULL AS answer_metadata "
                "FROM sessions s JOIN turns u ON u.session_id = s.id AND u.cid = ? AND u.role = 'user' "
                "JOIN conversation_terminal_notices n ON n.user_turn_id = u.id "
                "WHERE s.id = ? AND n.work_subject_id = ? LIMIT 2",
                (f"{exchange_id}:user", session_id, work_id),
            ).fetchall()
        if (len(rows) != 1 or (work_id is not None and rows[0]["answer_metadata"] is not None
                               and _turn_metadata(rows[0]["answer_metadata"]).get("work_subject_id") != work_id)):
            return None
        principal, surface = _metadata_principal_binding(rows[0]["session_metadata"])
        digest = hashlib.sha256(" ".join(principal.split()).encode()).hexdigest()
        return principal if principal and surface == "owner" and digest == principal_digest else None

    def get_delivered_exchange_window(
        self,
        *,
        session_id: str,
        principal_id: str,
        principal_surface: str,
        exchange_id: str,
        revision: int,
        user: str,
        reply: str,
        limit: int,
        max_context_chars: int | None = None,
    ) -> tuple[DeliveredExchange, ...]:
        """Read completed pairs through the exact exchange that owns a delayed observation.

        Keep the suffix the user could have seen before asking, in the
        revisions then delivered. The verified anchor is always returned,
        when readable, even if it alone exceeds the context budget.
        """
        from core.runtime.what_is_not_to_be_read import (
            CannotTellError,
            may_be_read_during,
            may_read_exchange,
            readable_suffix_start,
            times_not_to_be_read,
        )

        principal, surface = _principal_binding(principal_id, principal_surface)
        if not all((principal, surface, session_id, exchange_id, user, reply)) or revision < 1:
            return ()
        try:
            policy = times_not_to_be_read()
        except CannotTellError:
            return ()
        limit = _safe_limit(limit, 8)
        with connecting(self._connect()) as con:
            con.execute("BEGIN")
            session = con.execute("SELECT metadata FROM sessions WHERE id = ?", (session_id,)).fetchone()
            if session is None or _metadata_principal_binding(session["metadata"]) != (principal, surface):
                return ()
            anchor = con.execute(
                "SELECT a.rowid AS answer_position, u.rowid AS question_position, "
                "u.created_at AS asked_at, a.created_at AS answered_at, a.metadata_json AS answer_metadata, "
                "(a.content = ? AND u.content = ?) AS matches, "
                "COALESCE(r.revision, 1) AS revision, COALESCE(r.updated_at, a.created_at) AS revised_at "
                "FROM turns a JOIN turns u ON u.session_id = a.session_id AND u.cid = ? AND u.role = 'user' "
                "LEFT JOIN turn_revisions r ON r.turn_id = a.id AND r.revision = "
                "(SELECT MAX(revision) FROM turn_revisions WHERE turn_id = a.id) "
                "WHERE a.session_id = ? AND a.cid = ? AND a.role = 'aura' LIMIT 2",
                (reply, user, f"{exchange_id}:user", session_id, f"{exchange_id}:aura"),
            ).fetchall()
            if len(anchor) != 1:
                return ()
            current = anchor[0]
            position = current["answer_position"]
            if not current["matches"] or current["revision"] != revision or current["question_position"] >= position:
                return ()
            if not (may_read_exchange(current["asked_at"], current["answered_at"], policy)
                    and may_be_read_during(current["revised_at"], policy)):
                return ()
            appraisal = _turn_metadata(current["answer_metadata"]).get("delivered_appraisal")
            if not isinstance(appraisal, dict) or appraisal.get("reply_sha256") != _content_sha256(reply):
                appraisal = None
            else:
                # Timings for shared activity come from the stored reply revision.
                appraisal["delivered_at"] = current["revised_at"]
            if limit == 1 or (max_context_chars is not None and len(user) + len(reply) >= max_context_chars):
                return (DeliveredExchange(exchange_id, revision, user, reply, appraisal),)
            # A deliberately withheld period is a boundary for a contiguous
            # context window. Do not join episodes across it as one interaction.
            boundary = readable_suffix_start(current["asked_at"], policy)
            if boundary is None:
                boundary = -math.inf
            rows = con.execute(
                "WITH recent AS ("
                "SELECT a.rowid AS answer_position, substr(a.cid, 1, length(a.cid) - 5) AS exchange_id, "
                "COALESCE(r.revision, 1) AS revision, u.content AS user, COALESCE(r.content, a.content) AS reply "
                "FROM turns a JOIN turns u ON u.session_id = a.session_id AND u.role = 'user' "
                "AND u.cid = substr(a.cid, 1, length(a.cid) - 5) || ':user' "
                "LEFT JOIN turn_revisions r ON r.turn_id = a.id AND r.revision = "
                "CASE WHEN a.rowid = ? THEN ? ELSE "
                "(SELECT MAX(pr.revision) FROM turn_revisions pr WHERE pr.turn_id = a.id AND pr.updated_at <= ?) END "
                "WHERE a.session_id = ? AND (a.rowid = ? OR ("
                "a.rowid < ? AND a.created_at <= ? AND u.created_at >= ? "
                "AND a.created_at >= ? AND COALESCE(r.updated_at, a.created_at) >= ?)) "
                "AND a.role = 'aura' AND a.cid GLOB '*:aura' AND u.rowid < a.rowid "
                "AND a.content <> '' AND u.content <> '' "
                "ORDER BY a.rowid DESC LIMIT ?"
                "), bounded AS ("
                "SELECT *, CASE WHEN ? IS NULL THEN 0 ELSE "
                "sum(length(user) + length(reply)) OVER (ORDER BY answer_position DESC ROWS UNBOUNDED PRECEDING) "
                "END AS total FROM recent"
                ") "
                "SELECT exchange_id, revision, user, reply FROM bounded "
                "WHERE ? IS NULL OR total <= ? ORDER BY answer_position DESC",
                (
                    position, revision, current["asked_at"], session_id, position,
                    current["question_position"], current["asked_at"], boundary, boundary, boundary, limit,
                    max_context_chars, max_context_chars, max_context_chars,
                ),
            ).fetchall()
        if not rows or rows[0]["exchange_id"] != exchange_id:
            return ()
        keys = {row["exchange_id"] for row in rows}
        if len(keys) != len(rows):
            return ()
        return tuple(
            DeliveredExchange(**dict(row), appraisal=appraisal if row["exchange_id"] == exchange_id else None)
            for row in reversed(rows)
        )

    def get_recent_history(
        self,
        limit: int = 100,
        *,
        principal_id: str = "",
        principal_surface: str = "",
        desktop_host: str | None = None,
        before: float | None = None,
        since: float | None = None,
        include_terminal_notices: bool = False,
        include_work_notices: bool = True,
        for_recall: bool = False,
    ) -> list[dict[str, Any]]:
        """Read recent authorized turns, independent of session boundaries."""
        limit = _safe_limit(limit, 100)
        principal, surface = _principal_binding(principal_id, principal_surface)
        with connecting(self._connect()) as con:
            where = self._transcript_filter(con, principal, surface, desktop_host)
            parameters = ()
            if before is not None:
                where += " AND t.created_at < ?"
                parameters = (before,)
            return self._read_turn_history(
                con, where, parameters, limit, before=before, since=since,
                include_terminal_notices=bool(principal and include_terminal_notices),
                include_work_notices=include_work_notices,
                for_recall=for_recall,
            )

    @staticmethod
    def _transcript_filter(
        con: sqlite3.Connection, principal: str, surface: str, desktop_host: str | None,
    ) -> str:
        clauses = []
        if principal:
            def authorized(metadata: str) -> bool:
                bound = _metadata_principal_binding(metadata)
                return bound == (principal, surface) if bound[0] else surface == "owner"

            con.create_function("history_authorized", 1, authorized, deterministic=True)
            clauses.append("history_authorized(s.metadata)")
        if desktop_host is not None:
            from core.conversation.transcript_scope import desktop_transcript_host

            con.create_function(
                "in_desktop_transcript", 1,
                lambda sid: desktop_transcript_host(sid) == desktop_host,
                deterministic=True,
            )
            clauses.append("in_desktop_transcript(s.id)")
        return " AND ".join(clauses) or "1"

    def has_transcript_history(
        self, session_id: str, *, principal_id: str, principal_surface: str,
        before: float, desktop_host: str | None = None,
    ) -> bool:
        """Observe whether earlier authorized conversation exists without returning its text."""
        from core.conversation.transcript_scope import desktop_transcript_host

        sid = _safe_text(session_id, max_chars=64)
        principal, surface = _principal_binding(principal_id, principal_surface)
        if not sid or not principal or not surface:
            raise ValueError("a transcript observation needs its conversation and principal")
        if desktop_host is not None and (surface != "owner" or desktop_transcript_host(sid) != desktop_host):
            raise ValueError("desktop continuity does not belong to this conversation")
        with connecting(self._connect()) as con:
            where = self._transcript_filter(con, principal, surface, desktop_host)
            parameters: tuple[Any, ...] = ()
            if desktop_host is None:
                where += " AND s.id = ?"
                parameters = (sid,)
            return con.execute(
                "SELECT 1 FROM sessions s WHERE " + where
                + " AND EXISTS (SELECT 1 FROM turns t WHERE t.session_id = s.id "
                "AND t.created_at < ? AND t.role IN ('user', 'aura') AND t.content <> '') LIMIT 1",
                (*parameters, before),
            ).fetchone() is not None

    @staticmethod
    def _read_turn_history(
        con: sqlite3.Connection,
        where: str,
        parameters: tuple[Any, ...],
        limit: int,
        *,
        earliest: bool = False,
        before: float | None = None,
        since: float | None = None,
        include_terminal_notices: bool = False,
        include_work_notices: bool = True,
        for_recall: bool = False,
    ) -> list[dict[str, Any]]:
        if for_recall:
            from core.runtime.what_is_not_to_be_read import (
                in_a_time_not_to_be_read,
                may_read_exchange,
                times_not_to_be_read,
            )

            policy = times_not_to_be_read()
            if policy:
                denied_turn, turn_times = in_a_time_not_to_be_read("t.created_at", times=policy)
                denied_revision, revision_times = in_a_time_not_to_be_read(
                    "COALESCE(r.updated_at, t.created_at)", times=policy,
                )
                con.create_function(
                    "history_exchange_readable", 2,
                    lambda asked, answered: may_read_exchange(asked, answered, policy), deterministic=True,
                )
                where += (
                    f" AND NOT ({denied_turn}) AND NOT ({denied_revision})"
                    " AND NOT (t.role = 'aura' AND substr(t.cid, -5) = ':aura' AND EXISTS ("
                    "SELECT 1 FROM turns u WHERE u.session_id = t.session_id AND u.role = 'user'"
                    " AND u.cid = substr(t.cid, 1, length(t.cid) - 5) || ':user'"
                    " AND NOT history_exchange_readable(u.created_at, t.created_at)))"
                )
                parameters = (*parameters, *turn_times, *revision_times)
        if not include_work_notices:
            from core.runtime.work_somebody_asked_for import WORK_ORIGIN

            where += " AND t.origin IS NOT ?"
            parameters = (*parameters, WORK_ORIGIN)
        if since is not None:
            # A contiguous context window must own both the original turn and
            # the version being returned. Filter them before applying LIMIT.
            where += " AND t.created_at > 0 AND t.created_at >= ? AND COALESCE(r.updated_at, t.created_at) >= ?"
            parameters = (*parameters, since, since)
        direction = "ASC" if earliest else "DESC"
        notice_column = (", n.notice AS terminal_notice, n.binding_reply_to, n.work_subject_id AS terminal_work_subject_id "
                         if include_terminal_notices else " ")
        notice_join = ("LEFT JOIN conversation_terminal_notices n ON n.user_turn_id = t.id "
                       if include_terminal_notices else "")
        revision_text = "r.content AS revision_content, " if before is not None else ""
        revision_cutoff = " AND r2.updated_at < ?" if before is not None else ""
        revision_parameters = (before,) if before is not None else ()
        rows = con.execute(
            "SELECT * FROM ("
            "SELECT t.*, t.rowid AS history_position, r.revision AS revision, "
            f"{revision_text}r.content_sha256 AS revision_content_sha256{notice_column}"
            "FROM turns t JOIN sessions s ON s.id = t.session_id "
            f"{notice_join}"
            "LEFT JOIN turn_revisions r "
            "ON r.turn_id = t.id AND r.revision = ("
            "SELECT MAX(r2.revision) FROM turn_revisions r2 "
            f"WHERE r2.turn_id = t.id{revision_cutoff}) "
            f"WHERE {where} "
            f"ORDER BY t.created_at {direction}, t.rowid {direction} LIMIT ?"
            ") ORDER BY created_at ASC, history_position ASC",
            (*revision_parameters, *parameters, limit),
        ).fetchall()
        history: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            item.pop("history_position")
            if item.get("terminal_notice") is None:
                item.pop("terminal_notice", None)
            if not item.get("binding_reply_to"):
                item.pop("binding_reply_to", None)
            if not item.get("terminal_work_subject_id"):
                item.pop("terminal_work_subject_id", None)
            item["metadata"] = _turn_metadata(item.pop("metadata_json", "{}"))
            revision_content = item.pop("revision_content", None)
            if revision_content is not None:
                item["content"] = revision_content
            item["revision"] = int(item.get("revision") or 1)
            item["content_sha256"] = str(
                item.pop("revision_content_sha256", "")
                or _content_sha256(str(item.get("content") or ""))
            )
            history.append(item)
        return history

    def get_recent_sessions(
        self,
        limit: int = 10,
        *,
        with_turns_only: bool = False,
        principal_id: str = "",
        principal_surface: str = "",
    ) -> list[dict[str, Any]]:
        """Most recently active sessions, newest first.

        ``with_turns_only`` drops sessions that hold no turns. Every boot opens
        a session row before anything is said in it, so the unfiltered list is
        mostly boot artifacts — see :meth:`recover_last_session` for what that
        cost in practice.
        """
        limit = _safe_limit(limit, 10)
        principal, surface = _principal_binding(principal_id, principal_surface)
        having = "HAVING COUNT(t.id) > 0 " if with_turns_only else ""
        with connecting(self._connect()) as con:
            rows = con.execute(
                "SELECT s.*, COUNT(t.id) as turn_count "
                "FROM sessions s LEFT JOIN turns t ON t.session_id = s.id "
                f"GROUP BY s.id {having}ORDER BY s.last_active DESC LIMIT ?",
                (MAX_QUERY_LIMIT if principal else limit,),
            ).fetchall()
        sessions = [dict(r) for r in rows]
        if principal:
            authorized: list[dict[str, Any]] = []
            for session in sessions:
                bound_principal, bound_surface = _metadata_principal_binding(
                    session.get("metadata")
                )
                if bound_principal:
                    if (bound_principal, bound_surface) != (principal, surface):
                        continue
                elif surface != "owner":
                    continue
                authorized.append(session)
                if len(authorized) >= limit:
                    break
            return authorized
        return sessions[:limit]

    def recover_last_session(self) -> str | None:
        """Return the most recent session that actually holds turns.

        LIVE DEFECT, 2026-08-10. Asked "we talked earlier today and then I
        restarted you — do you remember what we were talking about?", she
        answered "my state was reset and I have no memory of it" while all 34
        turns of that conversation sat in this table.

        Every boot calls :meth:`start_session`, which writes a session row
        before a word is spoken in it. Ordering by ``last_active`` alone made
        the newest empty boot row the "last session", so recovery resumed a
        conversation with nothing in it, and the bounded scan that feeds
        durable recall spent its slots on empty rows — five were created on the
        day this was found. A session with no turns is a boot artifact, not a
        conversation to resume.
        """
        with connecting(self._connect()) as con:
            row = con.execute(
                "SELECT s.id FROM sessions s "
                "JOIN turns t ON t.session_id = s.id "
                "GROUP BY s.id ORDER BY s.last_active DESC LIMIT 1"
            ).fetchone()
        if row:
            self._current_session_id = row["id"]
            logger.info("Recovered session: %s", row["id"])
            return row["id"]
        return None

    def prune_old_sessions(self, keep_days: int = DEFAULT_CONVERSATION_RETENTION_DAYS, *, preserve_owner: bool = False):
        """Remove idle sessions, optionally keeping the authenticated owner's history."""
        try:
            keep_days = int(keep_days)
        except (TypeError, ValueError, OverflowError):
            keep_days = DEFAULT_CONVERSATION_RETENTION_DAYS
        keep_days = max(1, min(3650, keep_days))
        cutoff = time.time() - (keep_days * SECONDS_PER_DAY)
        with self._write_lock, connecting(self._connect()) as con:
            eligible = "last_active < ?"
            if preserve_owner:
                def is_owner(metadata: str) -> bool:
                    try:
                        principal, surface = _metadata_principal_binding(metadata)
                    except ValueError:
                        # An unreadable binding does not authorize deleting its source.
                        return True
                    return bool(principal and surface == "owner")

                con.create_function("retain_bound_owner", 1, is_owner, deterministic=True)
                eligible += " AND NOT retain_bound_owner(metadata)"
            # Manually cascade to be absolutely sure (Audit-33 fix)
            con.execute(
                f"DELETE FROM turns WHERE session_id IN (SELECT id FROM sessions WHERE {eligible})",
                (cutoff,),
            )
            deleted = con.execute(
                f"DELETE FROM sessions WHERE {eligible}", (cutoff,)
            ).rowcount
            if deleted:
                self._commit_history(con)
            else:
                con.commit()
        self._last_prune_at = time.time()
        if deleted:
            logger.info("Pruned %d old conversation sessions.", deleted)
        return deleted

    async def _prune_inactive_transcripts(self) -> None:
        await asyncio.to_thread(self.prune_old_sessions, self._retention_keep_days, preserve_owner=True)

    async def on_start_async(self) -> None:
        if self._maintenance_registered:
            return
        try:
            from core.scheduler import TaskSpec, scheduler

            await scheduler.register(
                TaskSpec(
                    name="periodic_conversation_prune",
                    coro=self._prune_inactive_transcripts,
                    tick_interval=self._prune_interval_s,
                    metadata={"keep_days": self._retention_keep_days, "preserve_owner": True},
                )
            )
            self._maintenance_registered = True
        except _PERSISTENCE_ERRORS as exc:
            self._last_persist_error_at = time.time()
            _record_persistence_degradation(
                exc,
                action="continued without scheduled conversation pruning after scheduler registration failed",
                severity="warning",
            )
            logger.warning(
                "ConversationPersistence maintenance registration failed: %s",
                exc,
            )
            return
        indexing = self._index_retained_speech()
        try:
            get_task_tracker().create_task(indexing, name="ConversationTranscriptRecallBackfill")
        except _PERSISTENCE_ERRORS as exc:
            indexing.close()
            self._last_persist_error_at = time.time()
            _record_persistence_degradation(exc, action="kept transcript writes available without starting index backfill",
                                            severity="warning")

    def get_retention_status(self) -> dict[str, float | bool]:
        return {
            "keep_days": float(self._retention_keep_days),
            "preserve_owner": True,
            "prune_interval_s": float(self._prune_interval_s),
            "last_prune_at": float(self._last_prune_at or 0.0),
            "last_persist_error_at": float(self._last_persist_error_at or 0.0),
        }


_persistence: ConversationPersistence | None = None


def get_persistence() -> ConversationPersistence:
    global _persistence
    if _persistence is None:
        _persistence = ConversationPersistence()
    return _persistence
