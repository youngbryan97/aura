import json
import time
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from types import SimpleNamespace

import pytest

from core.memory.episodic_memory import EpisodicMemory


def test_idempotent_episode_retry_returns_same_committed_row(tmp_path):
    memory = EpisodicMemory(db_path=str(tmp_path / "episodic-idempotent.db"))
    memory._approve_memory_write = lambda *args, **kwargs: (True, None)
    kwargs = {
        "context": "User asked: retain this",
        "action": "Generated response in session durable",
        "outcome": "I retained it.",
        "success": True,
        "source": "chat_turn_logger",
        "idempotency_key": "session:exchange:r1",
        "metadata": {
            "memory_log_operation_id": "session:exchange:r1",
            "conversation_revision": 2,
            "origin": "desktop_ui",
        },
    }

    first = memory.record_episode(**kwargs)
    second = memory.record_episode(**kwargs)

    assert first == second
    assert first.startswith("idem-")
    with memory._get_conn() as con:
        row = con.execute(
            "SELECT COUNT(*) AS count, source, source_ref, source_revision, "
            "source_metadata FROM episodes WHERE episode_id = ?",
            (first,),
        ).fetchone()
    assert row["count"] == 1
    assert row["source"] == "chat_turn_logger"
    assert row["source_ref"] == "session:exchange:r1"
    assert row["source_revision"] == 2
    assert json.loads(row["source_metadata"])["origin"] == "desktop_ui"


def test_failed_semantic_projection_reports_its_own_fault_after_a_durable_episode(tmp_path, monkeypatch):
    from core.memory import episodic_memory

    reported = []
    monkeypatch.setattr(episodic_memory, "record_degradation",
                        lambda subsystem, exc, **details: reported.append((subsystem, details)))
    memory = EpisodicMemory(db_path=str(tmp_path / "projection.db"))
    memory._approve_memory_write = lambda *_args, **_kwargs: (True, None)
    memory._vector_memory = SimpleNamespace(add_memory=lambda *_args, **_kwargs: False)

    identity = memory.record_episode("A measured event", "observed", "retained", success=True)

    assert identity and memory._fetch_by_ids([identity])[0].episode_id == identity
    [(subsystem, details)] = reported
    assert subsystem == "episodic_memory.semantic_index"
    assert details["enforce_failure_policy"] is False


def test_unavailable_vault_leaves_episodes_durable_and_keeps_its_own_fault(tmp_path, monkeypatch):
    from unittest.mock import Mock

    from core.memory import episodic_memory

    degradation = Mock()
    monkeypatch.setattr(episodic_memory, "record_degradation", degradation)
    vault = SimpleNamespace(recovery_state=Mock(return_value="unavailable"), add_memory=Mock(return_value=True))
    memory = EpisodicMemory(db_path=str(tmp_path / "projection.db"), vector_memory=vault)
    memory._approve_memory_write = lambda *_args, **_kwargs: (True, None)

    retained = memory.record_episode(
        "An event during the outage", "observed", "retained", success=True, idempotency_key="during-outage",
    )
    assert retained and memory._fetch_by_ids([retained])
    vault.add_memory.assert_not_called()
    degradation.assert_not_called()

    vault.recovery_state.return_value = "ready"
    indexed = memory.record_episode(
        "An event after recovery", "observed", "retained", success=True, idempotency_key="after-recovery",
    )
    assert indexed and {row.episode_id for row in memory._fetch_by_ids([retained, indexed])} == {retained, indexed}
    vault.add_memory.assert_called_once()
    assert vault.add_memory.call_args.kwargs["metadata"]["episode_id"] == indexed


@pytest.mark.parametrize("source", ["episodic_memory", "chat_turn_logger"])
def test_idempotent_episode_insert_is_atomic_across_memory_instances(tmp_path, source):
    db_path = str(tmp_path / "episodic-concurrent.db")
    first_memory = EpisodicMemory(db_path=db_path)
    second_memory = EpisodicMemory(db_path=db_path)
    barrier = Barrier(2)

    def approve(*_args, **_kwargs):
        barrier.wait(timeout=5.0)
        return True, None

    first_memory._approve_memory_write = approve
    second_memory._approve_memory_write = approve
    kwargs = {
        "context": "User asked: retain one copy",
        "action": "Generated response in session concurrent",
        "outcome": "Only one durable row may exist.",
        "success": True,
        "idempotency_key": "session:concurrent:r1",
        "source": source,
        "metadata": {
            "session_id": "session",
            "conversation_exchange_id": "concurrent",
            "conversation_revision": 1,
            "principal_id": "alice",
            "principal_surface": "owner",
        },
    }

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(
            pool.map(
                lambda memory: memory.record_episode(**kwargs),
                [first_memory, second_memory],
            )
        )

    assert results[0] == results[1]
    with first_memory._get_conn() as con:
        assert con.execute(
            "SELECT COUNT(*) FROM episodes WHERE episode_id = ?",
            (results[0],),
        ).fetchone()[0] == 1


def _record_conversation_revision(
    memory: EpisodicMemory,
    *,
    revision: int,
    response: str,
) -> str:
    operation_id = f"session-1:exchange-1:r{revision}"
    return memory.record_episode(
        context="User asked: revise the explanation",
        action="Generated response in session session-1",
        outcome=response,
        success=True,
        source="chat_turn_logger",
        metadata={
            "session_id": "session-1",
            "conversation_exchange_id": "exchange-1",
            "conversation_revision": revision,
            "memory_log_operation_id": operation_id,
        },
        idempotency_key=operation_id,
    )


def test_identical_words_keep_distinct_durable_turns_and_revisions(tmp_path):
    memory = EpisodicMemory(db_path=str(tmp_path / "identical.db"))
    memory._approve_memory_write = lambda *args, **kwargs: (True, None)

    def record(exchange_id, revision):
        return memory.record_episode(
            "Repeat that", "Answer in session", "The same answer", True,
            source="chat_turn_logger",
            idempotency_key=f"session:{exchange_id}:r{revision}",
            metadata={
                "session_id": "session",
                "conversation_exchange_id": exchange_id,
                "conversation_revision": revision,
            },
        )

    first = record("first", 1)
    second = record("second", 1)
    revision = record("first", 2)

    assert len({first, second, revision}) == 3
    assert record("first", 1) == first
    assert {episode.episode_id for episode in memory._peek_recent(limit=4)} == {second, revision}


def test_chat_episode_revision_authority_stays_with_its_principal_after_migration(tmp_path):
    db_path = str(tmp_path / "scoped.db")
    memory = EpisodicMemory(db_path=db_path)
    memory._approve_memory_write = lambda *args, **kwargs: (True, None)

    def record(principal, revision, operation):
        return memory.record_episode(
            "Question", "Answer in session", "Identical reply", True,
            source="chat_turn_logger",
            idempotency_key=operation,
            metadata={
                "session_id": "session",
                "conversation_exchange_id": "exchange",
                "conversation_revision": revision,
                "principal_id": principal,
                "principal_surface": "owner",
            },
        )

    alice_first = record("alice", 1, "alice-first")
    bob_first = record("bob", 1, "bob-first")
    alice_second = record("alice", 2, "alice-second")
    with pytest.raises(ValueError, match="idempotency identity collision"):
        record("bob", 2, "alice-second")

    with memory._get_conn() as conn:
        conn.execute(
            "UPDATE episodes SET source_conversation_scope='', source_authoritative=0, "
            "superseded_by=?", (alice_second,)
        )
    reopened = EpisodicMemory(db_path=db_path)
    assert {episode.episode_id for episode in reopened._peek_recent(limit=4)} == {
        alice_second, bob_first,
    }
    for principal, expected in [("alice", (alice_first,)), ("bob", ())]:
        assert reopened.superseded_source_episode_ids(
            source="chat_turn_logger", session_id="session", exchange_id="exchange",
            metadata={"principal_id": principal, "principal_surface": "owner"},
        ) == expected


@pytest.mark.parametrize("arrival_order", [(1, 2), (2, 1)])
def test_only_latest_conversation_revision_is_cognitively_authoritative(
    tmp_path,
    arrival_order,
):
    memory = EpisodicMemory(db_path=str(tmp_path / "episodic-revisions.db"))
    memory._approve_memory_write = lambda *args, **kwargs: (True, None)
    responses = {
        1: "The obsolete answer says the core is cold.",
        2: "The corrected answer explains why Earth's core is hot.",
    }

    episode_ids = {
        revision: _record_conversation_revision(
            memory,
            revision=revision,
            response=responses[revision],
        )
        for revision in arrival_order
    }

    with memory._get_conn() as con:
        rows = con.execute(
            "SELECT episode_id, source_revision, source_authoritative, superseded_by "
            "FROM episodes ORDER BY source_revision"
        ).fetchall()
    assert [(row["source_revision"], row["source_authoritative"]) for row in rows] == [
        (1, 0),
        (2, 1),
    ]
    assert rows[0]["superseded_by"] == episode_ids[2]
    assert rows[1]["superseded_by"] == ""
    assert [episode.outcome for episode in memory.recall_recent(limit=10)] == [
        responses[2]
    ]
    assert memory._keyword_search("obsolete cold", limit=5) == []
    assert [episode.outcome for episode in memory._keyword_search("corrected hot", limit=5)] == [
        responses[2]
    ]
    assert memory._fetch_by_ids([episode_ids[1]]) == []


def test_consolidation_never_rehearses_superseded_conversation_revision(tmp_path):
    memory = EpisodicMemory(db_path=str(tmp_path / "episodic-consolidation.db"))
    memory._approve_memory_write = lambda *args, **kwargs: (True, None)
    old_id = _record_conversation_revision(memory, revision=1, response="Old answer")
    new_id = _record_conversation_revision(memory, revision=2, response="Corrected answer")
    with memory._get_conn() as con:
        con.execute(
            "UPDATE episodes SET next_decay_eval=0, access_count=5, decay_rate=0.01 "
            "WHERE episode_id IN (?, ?)",
            (old_id, new_id),
        )
        con.commit()

    result = memory._consolidate_sync()

    with memory._get_conn() as con:
        rows = {
            row["episode_id"]: row
            for row in con.execute(
                "SELECT episode_id, next_decay_eval, decay_rate FROM episodes "
                "WHERE episode_id IN (?, ?)",
                (old_id, new_id),
            ).fetchall()
        }
    assert result["boosted"] == 1
    assert rows[old_id]["next_decay_eval"] == 0
    assert rows[old_id]["decay_rate"] == 0.01
    assert rows[new_id]["next_decay_eval"] > 0
    assert rows[new_id]["decay_rate"] < 0.01


def test_cp359_rows_are_migrated_to_one_authoritative_revision(tmp_path):
    db_path = str(tmp_path / "episodic-migration.db")
    memory = EpisodicMemory(db_path=db_path)
    memory._approve_memory_write = lambda *args, **kwargs: (True, None)
    old_id = _record_conversation_revision(memory, revision=1, response="Old answer")
    new_id = _record_conversation_revision(memory, revision=2, response="New answer")
    with memory._get_conn() as con:
        for episode_id in (old_id, new_id):
            row = con.execute(
                "SELECT source_metadata FROM episodes WHERE episode_id=?",
                (episode_id,),
            ).fetchone()
            metadata = json.loads(row["source_metadata"])
            metadata.pop("conversation_exchange_id", None)
            con.execute(
                "UPDATE episodes SET source_session_id='', source_exchange_id='', "
                "source_authoritative=1, superseded_at=0.0, superseded_by='', "
                "source_metadata=? WHERE episode_id=?",
                (json.dumps(metadata), episode_id),
            )
        con.commit()

    migrated = EpisodicMemory(db_path=db_path)

    with migrated._get_conn() as con:
        rows = con.execute(
            "SELECT episode_id, source_exchange_id, source_authoritative, "
            "superseded_by FROM episodes ORDER BY source_revision"
        ).fetchall()
    assert [row["source_exchange_id"] for row in rows] == ["exchange-1", "exchange-1"]
    assert [row["source_authoritative"] for row in rows] == [0, 1]
    assert rows[0]["superseded_by"] == new_id
    assert migrated.get_summary()["total_episodes"] == 1
    assert migrated.get_summary()["stored_episode_rows"] == 2
    assert migrated.get_summary()["superseded_conversation_revisions"] == 1


def test_idempotent_episode_rejects_payload_collision(tmp_path):
    memory = EpisodicMemory(db_path=str(tmp_path / "episodic-collision.db"))
    memory._approve_memory_write = lambda *args, **kwargs: (True, None)
    memory.record_episode(
        context="first",
        action="answer",
        outcome="one",
        success=True,
        idempotency_key="same-operation",
    )

    with pytest.raises(ValueError, match="idempotency identity collision"):
        memory.record_episode(
            context="second",
            action="answer",
            outcome="two",
            success=True,
            idempotency_key="same-operation",
        )


def test_cooldown_does_not_report_an_unpersisted_episode(tmp_path):
    memory = EpisodicMemory(db_path=str(tmp_path / "episodic-cooldown.db"))
    memory._approve_memory_write = lambda *args, **kwargs: (True, None)
    memory._RECORD_COOLDOWN = 60.0

    first = memory.record_episode("one", "answer", "stored", True)
    second = memory.record_episode("two", "answer", "not stored", True)

    assert first
    assert second == ""
    with memory._get_conn() as con:
        assert con.execute("SELECT COUNT(*) FROM episodes").fetchone()[0] == 1


def test_recall_similar_skips_keyword_fallback_when_vector_results_suffice(tmp_path):
    class _VectorMemory:
        def search_similar(self, query, k, filter_metadata=None):
            return [{"metadata": {"episode_id": identity}} for identity in identities]

    memory = EpisodicMemory(db_path=str(tmp_path / "episodic.db"))
    memory._RECORD_COOLDOWN = 0.0
    memory._approve_memory_write = lambda *_args, **_kwargs: (True, None)
    identities = [
        memory.record_episode(summary, "worked", "completed", success=True, importance=importance)
        for summary, importance in (("continuity audit", 0.7), ("transcript verification", 0.6))
    ]
    assert all(identities)
    memory._vector_memory = _VectorMemory()
    memory._keyword_search = lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("keyword fallback should be skipped"))
    observed = {}
    memory._observe_ranked_recall = lambda ranked, *, returned_count: observed.update(
        candidates=len(ranked), returned_count=returned_count
    )

    result = memory.recall_similar("summarize our recent continuity work", limit=2)

    assert {ep.episode_id for ep in result} == set(identities)
    assert observed == {"candidates": 2, "returned_count": 2}


def test_recall_similar_keeps_keyword_fallback_for_exact_recall_queries(tmp_path):
    class _VectorMemory:
        def search_similar(self, query, k, filter_metadata=None):
            return [
                {"metadata": {"episode_id": "ep-a"}},
                {"metadata": {"episode_id": "ep-b"}},
            ]

    memory = EpisodicMemory(db_path=str(tmp_path / "episodic.db"), vector_memory=_VectorMemory())
    called = {"keyword": 0}
    episodes = [
        SimpleNamespace(episode_id="ep-a", importance=0.7, timestamp=time.time()),
        SimpleNamespace(episode_id="ep-b", importance=0.6, timestamp=time.time() - 1),
    ]

    memory._fetch_by_ids = lambda episode_ids: [ep for ep in episodes if ep.episode_id in episode_ids]

    def _keyword_search(*_args, **_kwargs):
        called["keyword"] += 1
        return []

    memory._keyword_search = _keyword_search

    memory.recall_similar('What did I tell you? Give me the exact words.', limit=2)

    assert called["keyword"] == 1


def test_ordinary_recall_applies_scope_before_recency_and_rehearsal(tmp_path, monkeypatch):
    import json
    import time

    from core.conversation.our_shared_past import SharedPastScope, bind_shared_past_scope
    from core.runtime import state_ownership

    path = str(tmp_path / "episodes.db")
    now = time.time()
    monkeypatch.setattr(state_ownership, "state_root", lambda: tmp_path)
    settings = tmp_path / "self" / "not_to_be_read.json"
    settings.parent.mkdir()
    memory = EpisodicMemory(db_path=path)
    retained_session = "127.0.0.1:aaaaaaaa:aaaaaaaa"
    foreign_session = "127.0.0.2:aaaaaaaa:aaaaaaaa"

    def record(identity, session, principal, at):
        episode_id = memory.record_episode(
            "The kiln gauge used a spiral scale", "conversation_reply", f"The reading was {identity}",
            success=False, tools_used=["read_scale"], source="chat_turn_logger", idempotency_key=identity,
            metadata={"session_id": session, "principal_id": principal, "principal_surface": "owner",
                      "conversation_exchange_id": identity, "conversation_turn": True},
        )
        assert episode_id
        with memory._get_conn() as conn:
            conn.execute("UPDATE episodes SET timestamp=? WHERE episode_id=?", (at, episode_id))
        return episode_id

    kept = record("kept", retained_session, "owner", now - 50)
    withheld = record("withheld", retained_session, "owner", now - 10)
    other = [
        record(f"other-{index}", foreign_session if index % 2 else retained_session,
               "owner" if index % 2 else "guest", now - 9 + index / 10)
        for index in range(10)
    ]
    settings.write_text(json.dumps([{"from": now - 11, "until": now - 9}]))
    reopened = EpisodicMemory(db_path=path)
    scope = SharedPastScope("127.0.0.1:bbbbbbbb:bbbbbbbb", "owner", "owner", desktop_continuity=True)
    with bind_shared_past_scope(scope):
        for selection in (
            reopened.recall_recent(1), reopened.recall_similar("kiln gauge", 1),
            reopened.pattern_complete(["kiln", "gauge"], 1), reopened.recall_failures(1),
            reopened.recall_by_tool("read_scale", 1),
        ):
            assert [episode.episode_id for episode in selection] == [kept]
        assert reopened.recall_by_tool("read_%", 1) == []
        assert all(episode.access_count == 0 for episode in reopened._fetch_by_ids([withheld, *other]))
        settings.write_text("{")
        assert reopened.recall_recent(1) == []
        assert reopened.recall_similar("kiln gauge", 1) == []
        assert reopened.pattern_complete(["kiln", "gauge"], 1) == []


def test_episode_projection_preserves_scope_and_speakers_after_unlocking(tmp_path):
    import threading

    indexed = []

    class Vector:
        def add_memory(self, text, *, metadata):
            completed = threading.Event()

            def read():
                with memory._lock:
                    assert memory._fetch_by_ids([metadata["episode_id"]])
                completed.set()

            other = threading.Thread(target=read)
            other.start()
            assert completed.wait(2), "the authoritative episode lock is held during indexing"
            other.join()
            indexed.append((text, metadata))
            return True

    memory = EpisodicMemory(db_path=str(tmp_path / "scoped.db"), vector_memory=Vector())
    memory._approve_memory_write = lambda *args, **kwargs: (True, None)
    identity = memory.record_episode(
        "What is the project for?", "conversation_reply", "Its recorded purpose is a tide chart.", True,
        metadata={"session_id": "scope-1", "principal_id": "owner-1", "principal_surface": "owner",
                  "conversation_turn": True, "conversation_revision": 2},
    )
    [(text, metadata)] = indexed
    assert "User: What is the project for?" in text and "Aura: Its recorded purpose" in text
    assert metadata["episode_id"] == identity
    assert metadata["session_id"] == "scope-1" and metadata["principal_id"] == "owner-1"
    assert metadata["principal_surface"] == "owner" and metadata["conversation_revision"] == 2


def test_partial_recall_deserializes_only_ranked_candidates_until_scope_fills(tmp_path, monkeypatch):
    memory = EpisodicMemory(db_path=str(tmp_path / "recall-rank.db"))
    with memory._get_conn() as conn:
        conn.executemany(
            "INSERT INTO episodes(episode_id, timestamp, context, action, outcome, success) "
            "VALUES (?, ?, ?, '', '', 1)",
            [(f"low-{index}", index, "ridge") for index in range(200)] + [
                ("restricted", 203, "ridge basalt"),
                ("allowed", 202, "ridge basalt"),
                ("second", 201, "ridge basalt"),
            ],
        )
        conn.execute(
            "INSERT INTO episodes(episode_id, timestamp, context, action, outcome, success, source_authoritative) "
            "VALUES ('superseded', 204, 'ridge basalt mica', '', '', 1, 0)"
        )

    row_to_episode = memory._row_to_episode
    parsed = []

    def count(row):
        parsed.append(row["episode_id"])
        return row_to_episode(row)

    monkeypatch.setattr(memory, "_row_to_episode", count)
    got = memory._keyword_search("ridge basalt mica", 2, admits=lambda row: row.episode_id != "restricted")
    assert [row.episode_id for row in got] == ["allowed", "second"]
    assert parsed == ["restricted", "allowed", "second"]
