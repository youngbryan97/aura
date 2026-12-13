import sqlite3

import pytest

from core.memory.cold_store import ColdMemoryStore


def test_cold_store_persists_and_recalls_across_instances(tmp_path):
    path = tmp_path / "cold.db"
    first = ColdMemoryStore(path)

    assert first.add_memory(
        "Bryan's favorite animal is the orca.",
        {"kind": "preference", "owner": "Bryan"},
    )
    assert first.count() == 1

    second = ColdMemoryStore(path)
    results = second.search("favorite orca", limit=3)

    assert second.is_ready() is True
    assert len(results) == 1
    assert results[0]["content"].endswith("orca.")
    assert results[0]["metadata"]["kind"] == "preference"


def test_cold_store_rejects_empty_and_bounds_query_count(tmp_path):
    store = ColdMemoryStore(tmp_path / "cold.db")

    assert store.add_memory("", {}) is False
    for index in range(3):
        assert store.add_memory(f"bounded archival record {index}", {"i": index})

    assert len(store.search("archival", limit=2)) == 2


def test_cold_store_count_is_a_cached_health_read_not_sqlite_io(tmp_path, monkeypatch):
    store = ColdMemoryStore(tmp_path / "cold.db")
    assert store.add_memory("one") is True

    def database_access_would_block():
        raise AssertionError("count reopened SQLite")

    monkeypatch.setattr(store, "_connect", database_access_would_block)

    assert store.count() == 1
    assert store.health_item_count == 1


def test_cold_store_reloads_cached_count_from_durable_state(tmp_path):
    path = tmp_path / "cold.db"
    first = ColdMemoryStore(path)
    assert first.add_memory("one") is True
    assert first.add_memory("two") is True

    reopened = ColdMemoryStore(path)

    assert reopened.count() == 2
    assert reopened.health_item_count == 2


def test_cold_store_search_preserves_unicode_tokens(tmp_path):
    store = ColdMemoryStore(tmp_path / "names.db")
    assert store.add_memory("I recorded the concert in İstanbul on Friedrichstraße.")
    assert store.search("İstanbul")[0]["content"].startswith("I recorded")
    assert store.search("Friedrichstraße")[0]["content"].startswith("I recorded")


def test_cold_store_keeps_fts_pointed_to_the_original_record_after_vacuum(tmp_path):
    path = tmp_path / "cold-vacuum.db"
    store = ColdMemoryStore(path)
    store.add_memory("Disposable message")
    store.add_memory("A violet lake")
    store.add_memory("A granite ridge")
    original = store.search("violet")[0]["id"]
    with sqlite3.connect(path) as con:
        con.execute("DELETE FROM cold_memories WHERE content = 'Disposable message'")
        con.commit()
        con.execute("VACUUM")
    reopened = ColdMemoryStore(path)
    [kept] = reopened.search("violet")
    assert kept["id"] == original and kept["content"] == "A violet lake"
    assert reopened.search("disposable") == []


@pytest.mark.asyncio
async def test_facade_retrieves_older_archived_evidence_under_exact_custody(tmp_path, monkeypatch):
    from core.memory.memory_facade import MemoryFacade

    path = tmp_path / "archive.db"
    store = ColdMemoryStore(path)
    own = {"principal_id": "device:a", "principal_surface": "paired_device", "session_id": "sitting"}
    assert store.add_memory("We investigated a citrine crystal", own)
    for index in range(55):
        assert store.add_memory(f"Investigating citrine crystals number {index}", {**own, "principal_id": "device:b"})
    assert store.add_memory("We investigated citrine crystallization in a private notebook", {**own, "session_id": "different"})
    # Upgrade a pre-index store with an existing archive.
    with sqlite3.connect(path) as con:
        con.executescript("DROP TRIGGER cold_memory_added; DROP TRIGGER cold_memory_removed;"
                          "DROP TRIGGER cold_memory_changed; DROP TABLE cold_memory_text;")
    facade = MemoryFacade()
    facade._cold = ColdMemoryStore(path)

    async def no_gateway(*_args, **_kwargs):
        return []

    monkeypatch.setattr(facade, "_search_gateway_records", no_gateway)
    assert await facade.search("investigating citrine crystals") == []
    [result] = await facade.search("investigating citrine crystals", limit=1,
                                   principal_id="device:a", principal_surface="paired_device",
                                   conversation_session_id="sitting")
    assert result["content"] == "We investigated a citrine crystal"
    assert result["metadata"]["principal_id"] == "device:a"
    assert result["metadata"]["session_id"] == "sitting"
