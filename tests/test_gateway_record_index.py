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
