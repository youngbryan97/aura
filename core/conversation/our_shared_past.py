"""What she and the person really have behind them, as evidence a reply may draw on when it speaks of a shared past.

The check for an invented shared past (core/dialogue/shared_history.py) holds a reply's talk of "we" and "last time"
against the words of the turn and whatever grounding its caller hands it. Handed only the turn, it refuses her true
memories as inventions. LIVE 7 November 2026: asked to find a cooking video and watch it together, her answer was refused
twice for "fabricated_shared_history" against the 93 characters of the request alone, though she has watched with him
before, and "I lost the reply lane" went out in its place.

What is handed over here is what the record shows they share, from sources her own words cannot have written:
- what the person said to her in their conversations of the last weeks;
- what they watched together: each watching's title and who made it (data/watched).
Her own past replies are left out on purpose: an invention of hers in one turn must not become the ground that licenses
the next (LIVE 2026-08, "each fabrication became the context that licensed the next").
"""

from __future__ import annotations

import json
import logging
import re
import sqlite3
import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from core.conversation.transcript_recall import PriorStatement
from core.conversation.transcript_scope import desktop_transcript_host
from core.runtime.errors import record_degradation
from core.runtime.lockdep import checked_lock
from core.runtime.sqlite_search import SQLiteReadBudgetExceeded

if TYPE_CHECKING:
    from core.conversation.persistence import ConversationPersistence

logger = logging.getLogger("Aura.Conversation.OurSharedPast")

__all__ = [
    "SharedPastScope", "bind_shared_past_scope", "current_shared_past_scope",
    "may_read_local_watch_history", "our_shared_past", "read_our_shared_past", "the_same_thing", "when_we_watched",
]

#: Recent context window. Cued recall can reach older retained statements.
SAID_WITHIN_S = 28 * 24 * 3600.0
#: The most of the person's turns read, newest first, and the most of each kept.
MOST_TURNS, MOST_OF_A_TURN = 200, 400
#: The most watchings read, newest first.
MOST_WATCHINGS = 100
#: How long what was read stands before it is read again, in seconds.
READ_AGAIN_AFTER_S = 60.0

_LOCK = checked_lock("our_shared_past.store")


@dataclass(frozen=True, slots=True)
class SharedPastScope:
    """Conversation identity authorized by the caller before retrieving evidence."""

    session_id: str
    principal_id: str
    principal_surface: str
    desktop_continuity: bool = False
    admitted_at: float = field(default_factory=lambda: time.time())
    exchange_id: str = ""
    delivered_appraisal: bool = False

    @property
    def desktop_host(self) -> str | None:
        if self.desktop_continuity and self.principal_surface == "owner":
            return desktop_transcript_host(self.session_id)
        return None

    @property
    def includes_local_watch_history(self) -> bool:
        return bool(self.principal_id and self.desktop_host is not None)


_SCOPE: ContextVar[SharedPastScope | None] = ContextVar("aura_shared_past_scope", default=None)


@contextmanager
def bind_shared_past_scope(scope: SharedPastScope) -> Iterator[None]:
    token = _SCOPE.set(scope)
    try:
        yield
    finally:
        _SCOPE.reset(token)


def current_shared_past_scope() -> SharedPastScope | None:
    return _SCOPE.get()


def owner_profile_available() -> bool:
    """Keep the owner profile within the owner surface when a conversation is bound."""
    scope = current_shared_past_scope()
    return scope is None or bool(scope.principal_id and scope.principal_surface == "owner")


def may_read_local_watch_history() -> bool:
    """Check access to the desktop watch journal in a bound conversation."""
    scope = current_shared_past_scope()
    return scope is None or scope.includes_local_watch_history


def explicit_shared_reference(
    scope: SharedPastScope, cue: str, *, before: float, store: ConversationPersistence | None = None,
) -> tuple[dict, ...] | None:
    """Read only the speaker's own named correspondences in this conversation."""
    from core.conversation.borrowed_meaning import recall_explicit_reference

    if not scope.session_id or not scope.principal_id or not scope.principal_surface:
        return ()
    before = min(before, scope.admitted_at)
    limit = 40

    def read_mentions(label: str) -> list[PriorStatement]:
        from core.conversation.persistence import get_persistence

        source = store if store is not None else get_persistence()
        return source.prior_statements(scope.session_id, before=before, limit=limit, mentions=label,
                                       principal_id=scope.principal_id, principal_surface=scope.principal_surface)

    try:
        return recall_explicit_reference(cue, read_mentions, before=before, limit=limit)
    except (SQLiteReadBudgetExceeded, sqlite3.Error, OSError, RuntimeError) as exc:
        record_degradation("our_shared_past.reference_read", exc, action="left the earlier reference unresolved")
        return ()


def _what_they_said(
    scope: SharedPastScope, now: float, cue: str,
) -> tuple[list[str], list[str], str, tuple[dict, ...]]:
    try:
        from core.conversation.persistence import get_persistence

        store = get_persistence()
        reader_options = dict(principal_id=scope.principal_id, principal_surface=scope.principal_surface,
                              desktop_host=scope.desktop_host)
        recent = store.prior_statements(scope.session_id, before=now, limit=MOST_TURNS, **reader_options)
    except (ImportError, AttributeError, OSError, RuntimeError, TypeError, ValueError, sqlite3.Error) as exc:
        logger.debug("what the person said could not be read: %s", exc)
        return [], [], "", ()
    # The uncued read uses the same scope and time cutoff. If that index
    # returned nothing, a corpus-wide full-text scan cannot find admissible speech.
    if not recent:
        return [], [], "", ()
    related = []
    earlier_passages_pending = False
    if cue:
        try:
            related = store.prior_statements(scope.session_id, before=now, limit=2 * ITEMS, cue=cue, **reader_options)
        except SQLiteReadBudgetExceeded:
            earlier_passages_pending = True
            logger.info("Related transcript passages exceeded this turn's read budget.")
        except (sqlite3.Error, OSError, RuntimeError) as exc:
            record_degradation("our_shared_past", exc, action="used recent speech without historical passages")
    coverage = ""
    try:
        earliest = store.prior_statements(scope.session_id, before=now, limit=1, earliest=True, **reader_options)
        if earliest and earliest[0].created_at <= recent[0].created_at:
            start = datetime.fromtimestamp(earliest[0].created_at, UTC).date()
            stop = datetime.fromtimestamp(recent[0].created_at, UTC).date()
            coverage = (f"Readable user statements in this transcript begin on {start.isoformat()} "
                        f"and reach {stop.isoformat()} (UTC). These dates describe the available records.")
    except (sqlite3.Error, OSError, RuntimeError, ValueError, OverflowError) as exc:
        record_degradation("our_shared_past", exc, action="returned prior speech without its date bounds")
    if earlier_passages_pending:
        coverage += (" " if coverage else "") + "The budget for this turn expired while searching for related passages."
    related_ids = {turn.turn_id for turn in related}
    dated = [turn for turn in recent if now - SAID_WITHIN_S <= turn.created_at and turn.turn_id not in related_ids]

    def describe(turn: PriorStatement, *, cite: bool) -> str:
        at_utc = datetime.fromtimestamp(turn.created_at, UTC).isoformat(timespec="seconds")
        content = " ".join(turn.passage.split())
        quote = json.dumps(content[:MOST_OF_A_TURN] + ("…" if len(content) > MOST_OF_A_TURN else ""), ensure_ascii=False)
        return f"[{at_utc} · turn {turn.turn_id}] {quote}" if cite else f"[{at_utc}] {quote}"

    from core.conversation.borrowed_meaning import borrowed_readings

    links = explicit_shared_reference(scope, cue, before=now, store=store)
    if links is None:
        links = borrowed_readings(
            cue, [row for row in recent if row.session_id == scope.session_id and row.created_at >= now - SAID_WITHIN_S],
            before=now,
        )
    passages = sorted(related, key=lambda turn: (turn.created_at, turn.turn_id))
    return [describe(turn, cite=False) for turn in dated], [describe(turn, cite=True) for turn in passages], coverage, links


#: What ``describe`` writes for something the person said earlier: when, its turn where it is cited, and their words.
DATED_QUOTATION = re.compile(r'\[\d{4}-\d\d-\d\dT[\d:+.]+(?: · turn [^\]\n]+)?\] "(?:[^"\\\n]|\\.)*"')


def _what_they_watched() -> list[str]:
    try:
        from core.config import config

        folder = Path(config.paths.data_dir) / "watched"
        files = sorted(folder.glob("*.jsonl"), reverse=True)[:MOST_WATCHINGS]
    except (ImportError, AttributeError, OSError) as exc:
        logger.debug("what was watched could not be listed: %s", exc)
        return []
    watched: list[str] = []
    for path in files:
        try:
            with path.open() as lines:
                for line in lines:
                    row = json.loads(line)
                    title = " ".join(str(row.get("title") or "").split())
                    if title:
                        by = " ".join(str(row.get("by") or "").split())
                        watched.append(f"we watched {title}" + (f" by {by}" if by else ""))
                        break
        except (OSError, ValueError) as exc:
            logger.debug("a watching could not be read: %s", exc)
    return watched


#: The most characters one item of evidence carries to her model's worker, and how many items of it are handed over:
#: the worker keeps 16 items of at most 3,200 characters (core/brain/llm/mlx_client.py), the turn's own first.
ITEM_CHARS, ITEMS = 3_200, 3


def _packed(lines: list[str], *, head: str, items: int) -> list[str]:
    """``lines`` joined into at most ``items`` items of at most ``ITEM_CHARS`` characters, newest kept first."""
    packed: list[str] = []
    current = head
    for line in lines:
        if len(current) + len(line) + 2 > ITEM_CHARS:
            packed.append(current)
            if len(packed) >= items:
                return packed
            current = head
        current += line + "; "
    if current != head:
        packed.append(current)
    return packed[:items]


@dataclass(frozen=True, slots=True)
class SharedPastRead:
    grounding: tuple[str, ...] = ()
    transcript_evidence: str = ""
    reference_candidates: tuple[dict, ...] = ()


def read_our_shared_past(scope: SharedPastScope, *, now: float | None = None, cue: str = "") -> SharedPastRead:
    """Read dated user speech and local watch receipts within the authorized scope."""
    if not scope.session_id or not scope.principal_id or not scope.principal_surface:
        return SharedPastRead()
    now = time.time() if now is None else now
    watched = list(dict.fromkeys(_what_they_watched())) if scope.includes_local_watch_history else []
    said, related, coverage, links = _what_they_said(scope, min(now, scope.admitted_at), cue)
    excerpt_heading = "Dated excerpts in chronological order from this transcript: "
    if coverage:
        excerpt_heading = f"{coverage}\n{excerpt_heading}"
    if links:
        data = json.dumps(links, ensure_ascii=True, separators=(",", ":"))
        if len(data) <= ITEM_CHARS // 2:
            heading = "Possible references to the speaker’s earlier words. Intent and permission remain open."
            coverage = f"{heading}\n{data}\n{coverage}".strip()
            excerpt_heading = f"{coverage}\nDated excerpts in chronological order from this transcript: "
    excerpts = _packed(related, head=excerpt_heading, items=1)
    transcript = excerpts[0].strip() if excerpts else coverage
    return SharedPastRead((
        *_packed(watched, head="What we watched together: ", items=1),
        *((transcript,) if transcript else ()),
        *_packed(said, head="Earlier dated statements from this conversation: ", items=ITEMS - 1 - bool(transcript)),
    ), transcript, links)


def our_shared_past(scope: SharedPastScope, *, now: float | None = None, cue: str = "") -> list[str]:
    return list(read_our_shared_past(scope, now=now, cue=cue).grounding)


#: What was watched, as (address, wall time, title), newest first, and when it was read.
_WATCHINGS: dict[str, Any] = {}


def _watchings(now: float) -> list[tuple[str, float, str]]:
    with _LOCK:
        if _WATCHINGS and now - float(_WATCHINGS.get("at", 0.0)) < READ_AGAIN_AFTER_S:
            return list(_WATCHINGS["held"])
    try:
        from core.config import config

        files = sorted((Path(config.paths.data_dir) / "watched").glob("*.jsonl"), reverse=True)[:MOST_WATCHINGS]
    except (ImportError, AttributeError, OSError) as exc:
        logger.debug("what was watched could not be listed: %s", exc)
        return []
    held: list[tuple[str, float, str]] = []
    for path in files:
        url, wall, title = "", 0.0, ""
        try:
            with path.open() as lines:
                for line in lines:
                    row = json.loads(line)
                    wall = wall or float(row.get("wall") or 0.0)
                    title = title or " ".join(str(row.get("title") or "").split())
                    url = url or str(row.get("url") or "")
                    if url and wall:
                        break
        except (OSError, ValueError, TypeError) as exc:
            logger.debug("a watching could not be read: %s", exc)
            continue
        if url:
            held.append((url, wall or path.stat().st_mtime, title))
    with _LOCK:
        _WATCHINGS.update({"at": now, "held": held})
    return held


def the_same_thing(link: str, watched: str) -> bool:
    """Whether two addresses name one thing: one site and path, and the same value for every query field both give.

    Fields only one of them gives (where it was found from, a time to start at, a list it was in) do not tell two
    things apart; a field both give with different values (which video, which page of results) does.
    """
    from urllib.parse import parse_qsl, urlsplit

    try:
        a, b = urlsplit(str(link or "")), urlsplit(str(watched or ""))
    except ValueError:
        return False  # not a failure: a link that does not parse is not the one watched
    if not a.hostname or (a.hostname or "").removeprefix("www.") != (b.hostname or "").removeprefix("www."):
        return False
    if a.path.rstrip("/") != b.path.rstrip("/"):
        return False
    asked, kept = dict(parse_qsl(a.query)), dict(parse_qsl(b.query))
    shared = asked.keys() & kept.keys()
    if not asked and not kept:
        return True
    return bool(shared) and all(asked[field] == kept[field] for field in shared)


def when_we_watched(link: str, *, now: float | None = None) -> str:
    """When she watched what ``link`` leads to, in her words ("I watched this today at 06:02"); '' where she has not.

    LIVE 8 November 2026, rehearsal 10: asked to pick a video from a channel, she chose one she had watched six hours
    before, and spoke of it as new.
    """
    if not may_read_local_watch_history():
        return ""
    now = time.time() if now is None else float(now)
    for url, wall, _title in _watchings(now):
        if the_same_thing(link, url):
            then, today = datetime.fromtimestamp(wall), datetime.fromtimestamp(now)
            days = (today.date() - then.date()).days
            clock = then.strftime("%H:%M")
            if days == 0:
                return f"I watched this today at {clock}"
            if days == 1:
                return f"I watched this yesterday at {clock}"
            return f"I watched this on {then.day} {then.strftime('%B')}"
    return ""
