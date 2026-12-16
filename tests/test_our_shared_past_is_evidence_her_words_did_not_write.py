"""What she and the person share is handed to the shared-past check as evidence, from sources her words did not write.

LIVE 7 November 2026: her answer was refused twice for "fabricated_shared_history" against the 93 characters of the
request alone, though she had watched with him before.
"""

from __future__ import annotations

import json
import sqlite3
import time
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.unit


def test_what_they_watched_and_said_is_evidence_and_her_own_words_are_not(monkeypatch, tmp_path):
    import core.config as config_module
    import core.conversation.our_shared_past as past
    from core.conversation import persistence
    from core.conversation.transcript_recall import PriorStatement

    watched = tmp_path / "watched"
    watched.mkdir()
    (watched / "20261022-201227.jsonl").write_text(
        json.dumps({"kind": "before", "title": "I built a glove that Explodes whatever it Punches"}) + "\n")
    monkeypatch.setattr(config_module, "config", SimpleNamespace(paths=SimpleNamespace(data_dir=tmp_path)))
    now = time.time()
    history = [PriorStatement("recent", "session", now - 3600, "Now let's do Allen Pan."),
               PriorStatement("old", "session", now - 60 * 24 * 3600, "too old to count")]
    monkeypatch.setattr(persistence, "get_persistence",
                        lambda: SimpleNamespace(prior_statements=lambda *args, **kwargs: history))
    scope = past.SharedPastScope("127.0.0.1:01234567:89abcdef", "owner", "owner", desktop_continuity=True)
    shared = past.our_shared_past(scope, now=now)
    text = " ".join(shared)
    assert "I built a glove that Explodes whatever it Punches" in text and "Allen Pan" in text
    assert "Alps" not in text and "too old" not in text and "from the future" not in text
    assert len(shared) <= past.ITEMS and all(len(item) <= past.ITEM_CHARS for item in shared)


def test_dated_speech_uses_exact_transcript_and_principal_boundaries(monkeypatch, tmp_path):
    import core.conversation.our_shared_past as past
    from core.conversation import persistence

    store = persistence.ConversationPersistence(tmp_path / "scoped.db")
    monkeypatch.setattr(persistence, "get_persistence", lambda: store)
    monkeypatch.setattr(past, "_what_they_watched", lambda: ["desktop viewing"])
    desktop = "127.0.0.1:02345678:89abcdef"
    rows = (
        (desktop, "owner-a", "owner", "this desktop"),
        ("127.0.0.1:01234567:89abcdef", "owner-a", "owner", "earlier desktop epoch"),
        ("127.0.0.1:07654321:89abcdef", "owner-b", "owner", "different authenticated principal"),
        ("127.0.0.2:01234567:89abcdef", "owner-a", "owner", "different host"),
        ("a-session", "owner-a", "owner", "arithmetic from a separate conversation"),
        ("paired-session", "device", "paired_device", "paired statement"),
    )
    for session, principal, surface, words in rows:
        store.record_exchange(words, "assistant paraphrase", session_id=session,
                              principal_id=principal, principal_surface=surface)

    native = past.SharedPastScope(desktop, "owner-a", "owner", desktop_continuity=True)
    text = " ".join(past.our_shared_past(native))
    assert "this desktop" in text and "earlier desktop epoch" in text and "desktop viewing" in text
    assert "different authenticated principal" not in text and "different host" not in text
    assert "arithmetic" not in text and "paired statement" not in text and "assistant paraphrase" not in text

    explicit = past.SharedPastScope("a-session", "owner-a", "owner", desktop_continuity=True)
    assert "arithmetic" in " ".join(past.our_shared_past(explicit))
    assert "desktop" not in " ".join(past.our_shared_past(explicit))

    paired = past.SharedPastScope("paired-session", "device", "paired_device", desktop_continuity=True)
    assert "paired statement" in " ".join(past.our_shared_past(paired))
    denied = past.SharedPastScope("paired-session", "another-device", "paired_device")
    assert past.our_shared_past(denied) == []


def test_common_words_cannot_displace_certified_older_passages(monkeypatch, tmp_path):
    from core.conversation import persistence, transcript_recall

    path = tmp_path / "ranked-speech.db"
    store = persistence.ConversationPersistence(path)
    now = time.time()
    binding = {"session_id": "sitting", "principal_id": "owner", "principal_surface": "owner"}
    with monkeypatch.context() as clock:
        clock.setattr(persistence.time, "time", lambda: now - 40 * 365 * 86400)
        older, _ = store.record_exchange("İstanbul has my old nacre recorder", "A reply", **binding)
    other, _ = store.record_exchange("We tested the nacre recorder in the orchard", "A reply", **binding)
    with sqlite3.connect(path) as con:
        con.executemany(
            "INSERT INTO turns(id,session_id,role,content,created_at) VALUES (?, 'sitting', 'user', ?, ?)",
            ((f"ordinary-{index}", "How did we get back to the case we were discussing?", now) for index in range(1000)),
        )
    cue = "How did we get back to the İstanbul nacre recorder?"
    monkeypatch.setattr(transcript_recall, "EXACT_QUERY_FIRST_BUDGET_S", 0)
    rows = store.prior_statements(**binding, before=now + 5, limit=6, cue=cue)
    assert {row.turn_id for row in rows} == {older, other}


def test_empty_scoped_transcript_does_not_start_a_full_text_scan(monkeypatch):
    from core.conversation import our_shared_past as past
    from core.conversation import persistence

    calls = []

    def read(*_args, **kwargs):
        calls.append(kwargs.get("cue"))
        return []

    monkeypatch.setattr(persistence, "get_persistence", lambda: SimpleNamespace(prior_statements=read))
    scope = past.SharedPastScope("new-session", "owner", "owner")
    assert past.our_shared_past(scope, cue="older work") == []
    assert calls == [None]


def test_transcript_deadline_keeps_recent_speech_and_reports_the_unread_passages(monkeypatch):
    from core.conversation import our_shared_past as past
    from core.conversation import persistence
    from core.conversation.transcript_recall import PriorStatement
    from core.runtime.sqlite_search import SQLiteReadBudgetExceeded, sqlite_read_budget

    def read(*_args, **kwargs):
        if kwargs.get("cue"):
            with sqlite3.connect(":memory:") as con, sqlite_read_budget(con, 0):
                con.execute("""
                    WITH RECURSIVE numbers(value) AS (
                        VALUES(1) UNION ALL SELECT value + 1 FROM numbers WHERE value < 10000
                    ) SELECT sum(value) FROM numbers
                """).fetchone()
        return [PriorStatement("recent", "sitting", time.time() - 5, "I kept the repair notes.")]

    monkeypatch.setattr(persistence, "get_persistence", lambda: SimpleNamespace(prior_statements=read))
    monkeypatch.setattr(past, "record_degradation", lambda *_args, **_kwargs: pytest.fail("expected read deadline"))
    scope = past.SharedPastScope("sitting", "owner", "owner")
    evidence = past.read_our_shared_past(scope, cue="notes")
    assert "budget for this turn expired" in evidence.transcript_evidence
    assert "I kept the repair notes" in " ".join(evidence.grounding)
    with sqlite3.connect(":memory:") as con, pytest.raises(sqlite3.OperationalError) as missing:
        with sqlite_read_budget(con, 5):
            con.execute("SELECT * FROM nonexistent_table")
    assert not isinstance(missing.value, SQLiteReadBudgetExceeded)


def test_transcript_projection_survives_database_vacuum(tmp_path):
    from core.conversation import persistence

    path = tmp_path / "speech-vacuum.db"
    store = persistence.ConversationPersistence(path)
    binding = {"session_id": "mine", "principal_id": "owner", "principal_surface": "owner"}
    removed, _ = store.record_exchange("The disposable memory", "A reply", **binding)
    saved, _ = store.record_exchange("A violet lake", "A reply", **binding)
    store.record_exchange("A granite ridge", "A reply", **binding)
    with sqlite3.connect(path) as con:
        con.execute("DELETE FROM turns WHERE id = ?", (removed,))
        con.commit()
        con.execute("VACUUM")
    reopened = persistence.ConversationPersistence(path)
    [kept] = reopened.prior_statements(**binding, before=time.time(), limit=3, cue="violet")
    assert kept.turn_id == saved and kept.passage == "A violet lake"
    assert reopened.prior_statements(**binding, before=time.time(), limit=3, cue="disposable") == []


def test_transcript_rebuilds_legacy_index_from_turns(tmp_path):
    from core.conversation import persistence

    path = tmp_path / "legacy-index.db"
    store = persistence.ConversationPersistence(path)
    binding = {"session_id": "mine", "principal_id": "owner", "principal_surface": "owner"}
    saved, _ = store.record_exchange("The violin case had brass corners", "A reply", **binding)
    with sqlite3.connect(path) as con:
        con.executescript(
            "DROP TRIGGER speech_added; DROP TRIGGER speech_removed; DROP TRIGGER speech_changed;"
            "DROP TABLE transcript_speech; DROP TABLE indexed_speech; DROP TABLE speech_index_progress;"
            "CREATE TABLE indexed_speech(rowid INTEGER PRIMARY KEY);"
            "CREATE TABLE speech_index_progress(id INTEGER PRIMARY KEY, indexed_through, backfill_through);"
            "CREATE VIRTUAL TABLE transcript_speech USING fts5(content, content='turns', content_rowid='rowid');"
            "INSERT INTO transcript_speech(rowid, content) VALUES (400, 'Violin from a stale index');"
        )
    migrated = persistence.ConversationPersistence(path)
    while migrated._backfill_speech_page():
        continue
    [kept] = migrated.prior_statements(**binding, before=time.time(), limit=3, cue="violin")
    assert kept.turn_id == saved and kept.passage == "The violin case had brass corners"


@pytest.mark.asyncio
async def test_dated_recall_recovers_the_path_after_inactivity_and_reopen(monkeypatch, tmp_path):
    from core.conversation import our_shared_past as past
    from core.conversation import persistence, transcript_recall
    from core.runtime import what_is_not_to_be_read as read_boundary

    path = tmp_path / "continuity.db"
    store = persistence.ConversationPersistence(path)
    now = time.time()
    first_epoch = "127.0.0.1:01234567:89abcdef"
    second_epoch = "127.0.0.1:12345678:89abcdef"
    third_epoch = "127.0.0.1:23456789:89abcdef"
    rows = (
        (first_epoch, "owner-a", "owner", "Nacre first sketch in the attic", 4 * 365),
        (second_epoch, "owner-a", "owner", "Nacre went from sketch to prototype", 3 * 365),
        (first_epoch, "owner-a", "owner", "Nacre off-limits journal", 2 * 365),
        ("127.0.0.1:88888888:89abcdef", "owner-b", "owner", "Nacre private to another person", 365),
        ("127.0.0.2:01234567:89abcdef", "owner-a", "owner", "Nacre private to another transcript", 365),
        ("paired-session", "device", "paired_device", "Nacre aged-out paired conversation", 365),
        (third_epoch, "owner-a", "owner", "Nacre during the question", -1),
    )
    for session, principal, surface, words, age in rows:
        monkeypatch.setattr(persistence.time, "time", lambda age=age: now - age * 86400)
        store.record_exchange(words, "Nacre was a fictional story of mine", session_id=session,
                              principal_id=principal, principal_surface=surface)
    monkeypatch.setattr(persistence.time, "time", lambda: now)
    # Simulate a pre-index database and one-row migration pages. A fresh write
    # during migration must remain visible and index exactly once.
    with sqlite3.connect(path) as con:
        con.executescript("DROP TRIGGER speech_added; DROP TRIGGER speech_removed; DROP TRIGGER speech_changed;"
                          "DROP TABLE transcript_speech; DROP TABLE indexed_speech; DROP TABLE speech_index_progress;")
    monkeypatch.setattr(transcript_recall, "BACKFILL_TURNS", 1)
    blocked_at = now - 2 * 365 * 86400
    monkeypatch.setattr(read_boundary, "times_not_to_be_read", lambda: ((blocked_at - 1, blocked_at + 1),))

    reopened = persistence.ConversationPersistence(path)
    await reopened._prune_inactive_transcripts()
    assert reopened._backfill_speech_page() is True
    monkeypatch.setattr(persistence.time, "time", lambda: now - 5)
    reopened.record_exchange("Nacre now has a paper draft", "I saw it on Mars", session_id=third_epoch,
                             principal_id="owner-a", principal_surface="owner")

    backfill = reopened._backfill_speech_page
    attempts = 0

    def temporarily_busy() -> bool:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            error = sqlite3.OperationalError("database is locked")
            error.sqlite_errorcode = sqlite3.SQLITE_BUSY
            raise error
        return backfill()

    monkeypatch.setattr(reopened, "_backfill_speech_page", temporarily_busy)
    await reopened._index_retained_speech()
    assert attempts > 1

    persisted = persistence.ConversationPersistence(path)
    monkeypatch.setattr(persistence, "get_persistence", lambda: persisted)
    monkeypatch.setattr(past, "_what_they_watched", lambda: [])
    monkeypatch.setattr(persistence.time, "time", lambda: now)
    scope = past.SharedPastScope(third_epoch, "owner-a", "owner", desktop_continuity=True, admitted_at=now)
    result = " ".join(past.our_shared_past(scope, cue='How did Nacre come together?', now=now))
    earliest = datetime.fromtimestamp(now - 4 * 365 * 86400, UTC).date().isoformat()
    assert f"Readable user statements in this transcript begin on {earliest}" in result
    assert result.index("first sketch") < result.index("to prototype") < result.index("paper draft")
    assert result.count("paper draft") == 1
    for excluded in ("fictional", "Mars", "off-limits", "private", "paired", "during the question"):
        assert excluded not in result
    with sqlite3.connect(path) as con:
        assert con.execute("SELECT 1 FROM sessions WHERE id='paired-session'").fetchone() is None
        assert con.execute("SELECT count(*) FROM transcript_speech WHERE transcript_speech MATCH 'off'").fetchone() == (0,)

    # Explicit deletion still removes the source and its index entries.
    assert persisted.prune_old_sessions() == 4
    later = " ".join(past.our_shared_past(scope, cue="Nacre", now=now))
    assert "first sketch" not in later and "paper draft" in later
