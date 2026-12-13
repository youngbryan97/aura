"""Gateway record index — the Will/recall hot path must not stall the event loop.

Covers: cold-start bounded scan, background warm build, incremental refresh,
immediate pickup of fresh writes, and scoring parity with the legacy scan
(term-hit fraction + pin boost, best score first).
"""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import pytest

from core.memory.gateway_record_archive import GatewayRecordArchive
from core.memory.gateway_record_index import GatewayRecordIndex


def _write_record(
    root: Path,
    name: str,
    content: str,
    *,
    written_at: float | None = None,
    pin: bool = False,
    subdir: str = "episodic",
) -> Path:
    target_dir = root / subdir
    target_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "payload": {
            "content": content,
            "written_at": written_at or time.time(),
            "metadata": {"session_memory_pin": True} if pin else {},
        }
    }
    path = target_dir / f"{name}.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _wait_until_built(index: GatewayRecordIndex, timeout_s: float = 5.0) -> None:
    deadline = time.monotonic() + timeout_s
    while not index._built and time.monotonic() < deadline:
        time.sleep(0.01)
    assert index._built, "background index build did not complete"


def test_cold_search_serves_empty_instantly_and_warms_in_background(tmp_path):
    """Cold searches must cost the caller ZERO filesystem work.

    The old bounded cold scan still paid a stat per record file on the
    caller thread — inside Will.decide on the live event loop that scan
    ran 5.8s under load and killed a chat turn (stall dump 2026-07-03).
    """
    for i in range(10):
        _write_record(tmp_path, f"rec{i}", f"note number {i} about voltage plasticity")
    index = GatewayRecordIndex(tmp_path)

    t0 = time.monotonic()
    results = index.search("voltage plasticity", limit=3)
    elapsed = time.monotonic() - t0

    assert results == [], "cold search serves empty; freshness never costs loop time"
    assert elapsed < 0.05, f"cold search must be near-instant, took {elapsed:.3f}s"
    _wait_until_built(index)
    warm = index.search("voltage plasticity", limit=3)
    assert warm, "background build must make records searchable"


def test_warm_search_uses_index_without_reparsing(tmp_path, monkeypatch):
    _write_record(tmp_path, "a", "the sky was clear over the harbor")
    _write_record(tmp_path, "b", "reactor maintenance completed cleanly")
    index = GatewayRecordIndex(tmp_path)
    index.search("harbor", limit=2)
    _wait_until_built(index)

    import core.memory.gateway_record_index as mod

    parse_calls: list[str] = []

    def _explode(path, mtime):
        parse_calls.append(str(path))
        raise AssertionError("warm search must not re-parse record files")

    monkeypatch.setattr(mod, "_parse_record", _explode)
    results = index.search("reactor maintenance", limit=2)
    assert results
    assert results[0][1].content.startswith("reactor maintenance")


def test_hot_recall_drops_a_record_that_enters_mutation_after_admission(tmp_path):
    source = _write_record(tmp_path, "source", "record of an old friendship", pin=True)
    neighbor = _write_record(tmp_path, "neighbor", "older friendship", written_at=1000)
    index = GatewayRecordIndex(tmp_path)
    index.resync()

    def admit(content, _metadata):
        if content.startswith("record of"):
            index.begin_gateway_change(source)
        return True

    try:
        assert [entry.memory_id for _, entry in index.search("friendship", 1, admits=admit)] == ["neighbor"]
        assert [entry.memory_id for entry in index.recent(cause="")] == ["neighbor"]
        assert index.stamped("session_memory_pin") == []
        assert [entry.memory_id for entry in index.recent_matching(1, admits=lambda *_: True)] == ["neighbor"]
    finally:
        source.unlink()
        index.note_change(source, completes_gateway_change=True)
    assert [entry.memory_id for _, entry in index.search("friendship", 2)] == [neighbor.stem]


def test_recall_keeps_serving_the_snapshot_during_a_slow_disk_probe(tmp_path, monkeypatch):
    _write_record(tmp_path, "note", "the reactor maintenance finished", pin=True)
    index = GatewayRecordIndex(tmp_path)
    index.resync()
    index._last_write_hint_scan = 0.0
    caller = threading.get_ident()
    entered, release = threading.Event(), threading.Event()
    original_iterdir = Path.iterdir
    original_stat = Path.stat

    def iterdir(path):
        if path == tmp_path:
            assert threading.get_ident() != caller, "recall listed the store on the caller thread"
            entered.set()
            assert release.wait(5)
        return original_iterdir(path)

    def stat(path, **kwargs):
        if path == tmp_path:
            assert threading.get_ident() != caller, "recall statted the store on the caller thread"
        return original_stat(path, **kwargs)

    try:
        with monkeypatch.context() as patch:
            patch.setattr(Path, "iterdir", iterdir)
            patch.setattr(Path, "stat", stat)
            assert index.search("reactor maintenance")[0][1].memory_id == "note"
            assert entered.wait(5)
            assert index.recent(cause="")[0].memory_id == "note"
            assert index.stamped("session_memory_pin")[0].memory_id == "note"
            release.set()
            assert index._refresh_running.acquire(timeout=5)
            index._refresh_running.release()
    finally:
        release.set()


def test_fresh_write_is_visible_before_next_full_refresh(tmp_path):
    _write_record(tmp_path, "old", "ancient logbook entry about tides")
    index = GatewayRecordIndex(tmp_path)
    index.search("tides", limit=2)
    _wait_until_built(index)

    _write_record(tmp_path, "new", "brand new fact about the lighthouse keeper")
    index.WRITE_HINT_MIN_INTERVAL_S = 0.0  # allow an immediate hint kick
    index._last_write_hint_scan = 0.0

    deadline = time.monotonic() + 5.0
    results = []
    while time.monotonic() < deadline:
        results = index.search("lighthouse keeper", limit=2)
        if results:
            break
        time.sleep(0.05)

    assert results, "a just-written record must become recallable within seconds"
    assert "lighthouse" in results[0][1].content


def test_bounded_refresh_progresses_past_unreadable_records(tmp_path, monkeypatch):
    _write_record(tmp_path, "a", "a readable record")
    for name in ("b", "c", "d"):
        (tmp_path / "episodic" / f"{name}.json").write_text("{", encoding="utf-8")
    index = GatewayRecordIndex(tmp_path)
    monkeypatch.setattr(index, "MAX_PARSE_PER_PASS", 1)

    for _ in range(4):
        index._kick_refresh()
        assert index._refresh_running.acquire(timeout=5)
        index._refresh_running.release()

    assert not index._refresh_pending
    assert index.search("readable")[0][1].memory_id == "a"


def test_pinned_records_outrank_equal_matches(tmp_path):
    _write_record(tmp_path, "plain", "the password hint is a favorite mountain")
    _write_record(tmp_path, "pinned", "the password hint is a favorite mountain", pin=True)
    index = GatewayRecordIndex(tmp_path)
    index.search("password hint", limit=2)
    _wait_until_built(index)

    # Partial-match query (2 of 4 terms hit) keeps base score below the 1.0
    # clamp so the pin boost is observable in the ranking.
    results = index.search("password hint glacier orchard", limit=2)
    assert len(results) == 2
    assert results[0][1].memory_id == "pinned"
    assert results[0][0] > results[1][0]


def test_facade_search_sync_routes_through_index(tmp_path, monkeypatch):
    _write_record(tmp_path, "fact", "aura fused the crsm delta into the active model")

    from core.memory.memory_facade import MemoryFacade

    class _Gateway:
        root = tmp_path

    monkeypatch.setattr(
        "core.memory.memory_write_gateway.get_memory_write_gateway",
        lambda: _Gateway(),
    )
    # Reset the process-wide index so this test owns the root binding.
    import core.memory.gateway_record_index as mod

    monkeypatch.setattr(mod, "_INDEX", None)

    facade = MemoryFacade()
    # Warm the index first: cold searches intentionally serve empty.
    from core.memory.gateway_record_index import get_gateway_record_index

    shared_index = get_gateway_record_index(tmp_path)
    shared_index.search("warmup", limit=1)  # kick the background build
    _wait_until_built(shared_index)
    results = facade._search_gateway_records_sync("crsm delta fused", limit=3)
    assert results
    assert "crsm delta" in results[0]["content"]
    assert results[0]["metadata"].get("source_lane") or results[0]["id"] == "fact"


def test_recalled_metadata_cannot_rewrite_the_indexed_record(tmp_path):
    path = _write_record(tmp_path, "one", "a current fact")
    body = json.loads(path.read_text())
    body["payload"]["metadata"] = {"principal_id": "original", "receipt": {"roots": ["observed"]}}
    path.write_text(json.dumps(body))
    index = GatewayRecordIndex(tmp_path)
    index.resync()

    outputs = [index.search("current fact")[0][1], index.recent(cause="")[0], index.stamped("receipt")[0]]
    for entry in outputs:
        entry.metadata["principal_id"] = "replacement"
        entry.metadata["receipt"]["roots"].append("invented")

    assert index.stamped("receipt")[0].metadata == {
        "principal_id": "original", "receipt": {"roots": ["observed"]},
    }


def test_incremental_refresh_rechecks_a_replaced_record_with_its_old_timestamp(tmp_path):
    import os

    path = _write_record(tmp_path, "one", "formerly admissible")
    index = GatewayRecordIndex(tmp_path)
    index.resync()
    seen = path.stat()

    replacement = path.with_suffix(".replacement")
    replacement.write_bytes(b" " * seen.st_size)
    os.utime(replacement, ns=(seen.st_atime_ns, seen.st_mtime_ns))
    replacement.replace(path)
    assert path.stat().st_mtime_ns == seen.st_mtime_ns

    index._refresh_running.acquire()
    index._do_refresh()

    assert index.recent(cause="") == []


def test_index_and_named_read_refuse_linked_records(tmp_path):
    from core.memory.gateway_record_format import read_committed_memory_payload

    root = tmp_path / "real-memory"
    actual = _write_record(root, "source", "a scoped observation")
    alias = actual.with_name("linked.json")
    alias.symlink_to(actual)
    outside = _write_record(tmp_path / "other", "another", "outside observation")
    alternate = root / "linked-family"
    alternate.symlink_to(outside.parent, target_is_directory=True)
    assert read_committed_memory_payload(alias) is None
    assert read_committed_memory_payload(alternate / outside.name) is None
    index = GatewayRecordIndex(root)
    index.resync()
    assert [entry.memory_id for entry in index.recent(cause="")] == ["source"]


@pytest.mark.skipif(not GatewayRecordArchive.SUPPORTED, reason="SQLite lacks deletable contentless FTS")
async def test_facade_recalls_overflow_across_restart_in_scope(tmp_path, monkeypatch):
    """A newer weak match and a foreign strong match cannot hide the old evidence."""
    from core.memory import gateway_record_index as index_module
    from core.memory.memory_facade import MemoryFacade
    from core.runtime import state_ownership

    monkeypatch.setattr(GatewayRecordIndex, "MAX_ENTRIES", 2)
    monkeypatch.setattr(state_ownership, "state_root", lambda: tmp_path)
    monkeypatch.setattr(index_module, "_INDEX", None)
    monkeypatch.setattr("core.memory.memory_write_gateway.get_memory_write_gateway",
                        lambda: type("Gateway", (), {"root": tmp_path})())

    def store(name, text, at, principal, *, modified):
        import os

        path = _write_record(tmp_path, name, text, written_at=at)
        envelope = json.loads(path.read_text())
        envelope["payload"]["metadata"]["principal_id"] = principal
        path.write_text(json.dumps(envelope))
        os.utime(path, (modified, modified))
        return path

    original = store("old", "telescope prism", 1500, "owner", modified=1500)
    store("foreign", "telescope prism", 1600, "other", modified=1600)
    store("old-other", "prism repair", 1700, "owner", modified=1700)
    store("recent", "telescope tuning", 5000, "owner", modified=5000)
    store("later", "ordinary observation", 5001, "owner", modified=5001)
    index = GatewayRecordIndex(tmp_path)
    index.resync()
    assert index.search("telescope prism", 1)[0][1].memory_id == "recent"

    facade = MemoryFacade()
    def admitted(_content, metadata):
        return metadata.get("principal_id") == "owner"

    # A fresh index process can reuse on-disk postings. Source text is absent
    # from the FTS projection and must still come from its canonical source.
    matches = await facade._search_gateway_records("telescope prism", 3, admits=admitted)
    assert matches[0]["id"] == "old"
    assert matches[0]["content"] == "telescope prism"
    assert matches[0]["metadata"]["timestamp"] == 1500
    recent = await facade._search_gateway_records(None, 5, admits=admitted)
    assert [item["id"] for item in recent] == ["later", "recent", "old-other", "old"]

    settings = tmp_path / "self" / "not_to_be_read.json"
    settings.parent.mkdir()
    settings.write_text(json.dumps([{"from": 1000, "until": 1600}]))
    assert {item["id"] for item in await facade._search_gateway_records(
        "telescope prism", 3, admits=admitted,
    )}.isdisjoint({"old", "foreign"})
    assert [item["id"] for item in await facade._search_gateway_records(None, 5, admits=admitted)] == [
        "later", "recent", "old-other",
    ]
    settings.unlink()

    # A stale archive posting may never resurrect a revised or removed source.
    current_index = index_module.get_gateway_record_index(tmp_path)
    current_index.begin_gateway_change(original)
    try:
        assert all(item["id"] != "old" for item in await facade._search_gateway_records(
            "telescope prism", 3, admits=admitted,
        ))
        original.unlink()
    finally:
        current_index.note_change(original, completes_gateway_change=True)
    assert all(item["id"] != "old" for item in await facade._search_gateway_records(
        "telescope prism", 3, admits=admitted,
    ))


@pytest.mark.skipif(not GatewayRecordArchive.SUPPORTED, reason="SQLite lacks deletable contentless FTS")
def test_archive_rebuilds_bounded_batches_without_reusing_obsolete_postings(tmp_path, monkeypatch):
    import os

    monkeypatch.setattr(GatewayRecordIndex, "MAX_ENTRIES", 1)
    monkeypatch.setattr(GatewayRecordIndex, "MAX_PARSE_PER_PASS", 1)
    first = _write_record(tmp_path, "first", "violet orchard", written_at=2000)
    second = _write_record(tmp_path, "second", "violet orchard", written_at=3000)
    newest = _write_record(tmp_path, "recent", "ordinary observation")
    for path, at in [(first, 2000), (second, 3000), (newest, 4000)]:
        os.utime(path, (at, at))
    index = GatewayRecordIndex(tmp_path)
    index.resync()
    assert index._refresh_pending
    index.resync()
    assert not index._refresh_pending
    assert [entry.memory_id for _, entry in index.search_all_retained("violet violet orchard", 2)] == [
        "second", "first",
    ]

    first.unlink()
    index.resync()
    assert index._archive.path.parent.stat().st_mode & 0o777 == 0o700
    with index._archive._connect_writer() as con:
        assert con.execute("SELECT name FROM records").fetchall() == [("episodic/second.json",)]
        assert con.execute("SELECT text FROM cues").fetchall() == [(None,)]
    con.close()


@pytest.mark.skipif(not GatewayRecordArchive.SUPPORTED, reason="SQLite lacks deletable contentless FTS")
def test_association_backfills_legacy_archives_and_follows_canonical_edits(tmp_path, monkeypatch):
    import os

    monkeypatch.setattr(GatewayRecordIndex, "MAX_ENTRIES", 1)
    old = _write_record(tmp_path, "old", "glacier history", written_at=1000)
    hot = _write_record(tmp_path, "hot", "glacier", written_at=2000)

    def episode(path, context, at):
        envelope = json.loads(path.read_text())
        envelope["payload"]["metadata"].update(context=context, action="read", outcome="working record")
        path.write_text(json.dumps(envelope))
        os.utime(path, (at, at))

    episode(old, "glacier history", 1000)
    episode(hot, "glacier", 2000)
    index = GatewayRecordIndex(tmp_path)
    index.resync()
    with index._archive._connect_writer() as con:
        con.execute("DROP TABLE episode_cues")
        con.execute("ALTER TABLE records DROP COLUMN association_projection")

    new_reader = GatewayRecordIndex(tmp_path)
    new_reader.resync()

    def related():
        matches = new_reader.associated(frozenset({"glacier", "history"}), cause="", admits=lambda *_: True)
        return [(score, result.memory_id) for score, result in matches]

    assert related() == [(1.0, "old"), (0.5, "hot")]
    episode(old, "iron deposits", 1000)
    assert related() == [(0.5, "hot")]
    new_reader.resync()
    assert related() == [(0.5, "hot")]
    with new_reader._archive._connect_writer() as con:
        assert "glacier" not in {cue for cue, in con.execute("SELECT cue FROM episode_cues")}


@pytest.mark.skipif(not GatewayRecordArchive.SUPPORTED, reason="SQLite lacks deletable contentless FTS")
def test_historical_encoding_can_cue_recall_after_restart_without_words(tmp_path, monkeypatch):
    import os

    import numpy as np

    from core.conversation.our_shared_past import SharedPastScope, bind_shared_past_scope
    from core.memory import context_at_encoding, gateway_record_index, memory_write_gateway
    from core.memory.felt_at_encoding import FELT_KEY, encode
    from core.memory.memory_facade import MemoryFacade

    origin, other = np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])
    monkeypatch.setattr(GatewayRecordIndex, "MAX_ENTRIES", 1)
    monkeypatch.setattr(memory_write_gateway, "get_memory_write_gateway",
                        lambda: type("Gateway", (), {"root": tmp_path})())
    monkeypatch.setattr(gateway_record_index, "_INDEX", None)
    monkeypatch.setattr("core.memory.memory_facade.times_not_to_be_read", lambda: ())

    def save(name, when, field, feeling, principal):
        path = _write_record(tmp_path, name, f"recollection of {name}", written_at=when)
        envelope = json.loads(path.read_text())
        envelope["payload"]["metadata"].update({
            "principal_id": principal, "principal_surface": "remote", "session_id": "studio",
            "conversation_turn": True, FELT_KEY: encode(feeling),
            context_at_encoding.CONTEXT_KEY: context_at_encoding.encode(field),
        })
        path.write_text(json.dumps(envelope))
        os.utime(path, (when, when))
        return path

    original = save("original", 1000, origin, {"joy": 0.7}, "owner")
    save("other-principal", 2000, origin, {"joy": 0.9}, "someone else")
    save("latest", 3000, other, {"fear": 0.7}, "owner")
    builder = GatewayRecordIndex(tmp_path)
    builder.resync()
    # Reopen an older projection and backfill its encoding postings.
    with builder._archive._connect_writer() as con:
        con.execute("DROP TABLE record_stamps")
        con.execute("UPDATE records SET association_projection=1")
    reader = gateway_record_index.get_gateway_record_index(tmp_path)
    reader.resync()
    facade = MemoryFacade()
    with bind_shared_past_scope(SharedPastScope("studio", "owner", "remote")):
        assert [row["id"] for row in facade.search_by_context(origin)] == ["original"]
        assert [row["id"] for row in facade.search_by_feeling({"joy": 0.9})] == ["original"]
        monkeypatch.setattr("core.memory.memory_facade.times_not_to_be_read", lambda: ((900.0, 1100.0),))
        assert facade.search_by_context(origin) == []
        assert facade.search_by_feeling({"joy": 0.9}) == []
        monkeypatch.setattr("core.memory.memory_facade.times_not_to_be_read", lambda: ())
        original.unlink()
        assert facade.search_by_context(origin) == []
        assert facade.search_by_feeling({"joy": 0.9}) == []
