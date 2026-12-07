from __future__ import annotations

import asyncio
import sqlite3
import threading
from collections.abc import Iterator
from contextlib import closing
from pathlib import Path

import pytest

from core.memory import db_config
from core.runtime.shutdown_coordinator import (
    clear_shutdown_request,
    request_shutdown,
)


@pytest.fixture(autouse=True)
def _clean_sqlite_lifecycle() -> Iterator[None]:
    clear_shutdown_request()
    db_config.close_all_connections()
    yield
    clear_shutdown_request()
    db_config.close_all_connections()


def test_knowledge_snapshot_includes_committed_wal_rows(tmp_path: Path) -> None:
    from core.resilience.eternal_record import EternalRecord

    source = tmp_path / "source.db"
    with closing(sqlite3.connect(source)) as live:
        live.execute("PRAGMA journal_mode=WAL")
        live.execute("PRAGMA wal_autocheckpoint=0")
        live.execute("CREATE TABLE knowledge (value TEXT)")
        live.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        with live:
            live.execute("INSERT INTO knowledge VALUES ('committed after the checkpoint')")
        with closing(sqlite3.connect(source.as_uri() + "?immutable=1", uri=True)) as stale_image:
            assert stale_image.execute("SELECT value FROM knowledge").fetchall() == []

        archive = EternalRecord(tmp_path / "archive")
        record = archive.create_snapshot(source)
        assert record is not None and archive.list_records() == [record.name]
        with closing(sqlite3.connect(record / "knowledge_graph.db")) as restored:
            assert restored.execute("SELECT value FROM knowledge").fetchall() == [
                ("committed after the checkpoint",),
            ]


def test_corrupt_knowledge_snapshot_never_appears_in_the_archive(tmp_path: Path) -> None:
    from core.resilience.eternal_record import EternalRecord

    source = tmp_path / "source.db"
    source.write_bytes(b"unreadable input")
    archive = EternalRecord(tmp_path / "archive")
    assert archive.create_snapshot(source) is None
    assert list(archive.records_dir.iterdir()) == []


@pytest.mark.asyncio
async def test_concurrent_graph_health_checks_share_one_off_loop_read(tmp_path, monkeypatch):
    from core.memory.knowledge_graph import PersistentKnowledgeGraph

    graph = PersistentKnowledgeGraph(str(tmp_path / "live-graph.db"))
    loop = asyncio.get_running_loop()
    caller = threading.get_ident()
    started = asyncio.Event()
    release = threading.Event()
    checked = []
    read_health = graph._read_health

    def read():
        checked.append(threading.get_ident())
        loop.call_soon_threadsafe(started.set)
        assert release.wait(4)
        return read_health()

    monkeypatch.setattr(graph, "_read_health", read)
    first = asyncio.create_task(graph.check_health())
    second = None
    try:
        await asyncio.wait_for(started.wait(), 4)
        second = asyncio.create_task(graph.check_health())
        await asyncio.sleep(0)
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
    finally:
        release.set()
    assert second is not None
    result = await second
    assert len(checked) == 1 and checked[0] != caller
    assert result["status"] == "healthy" and result["node_count"] == 0


@pytest.mark.asyncio
async def test_registered_async_graph_observation_reaches_runtime_health(tmp_path):
    from core.adaptation.autonomous_resilience import IntegrationAuditor
    from core.cognitive.autopoiesis import AutopoiesisEngine
    from core.memory.knowledge_graph import PersistentKnowledgeGraph

    engine = AutopoiesisEngine()
    path = tmp_path / "graph.db"
    graph = PersistentKnowledgeGraph(str(path))
    services = {"autopoiesis": engine, "knowledge_graph": graph}

    class Catalogue:
        _services = services

    audit = IntegrationAuditor(service_resolver=services.get, container_cls=Catalogue)
    assert audit.auto_wire_autopoiesis()["health_probes_added"] == ["knowledge_graph"]
    await engine.tick()
    assert engine.get_component_health("knowledge_graph") == 1.0
    observed = engine.get_status()["component_health_observations"]["knowledge_graph"]
    assert observed["source"] == "knowledge_graph.sqlite"

    graph.close()
    path.unlink()
    await engine.tick()
    assert engine.get_component_health("knowledge_graph") is None
    assert not path.exists()


def test_cached_connections_are_globally_closed_and_recreated(tmp_path: Path) -> None:
    path = tmp_path / "memory.db"
    first = db_config.configure_connection(str(path))
    assert db_config.configure_connection(str(path)) is first
    first.execute("CREATE TABLE durable (value TEXT)")
    first.execute("INSERT INTO durable VALUES ('saved')")

    report = db_config.close_all_connections()

    assert report == {"clean": True, "registered": 1, "closed": 1, "failures": []}
    with pytest.raises(sqlite3.ProgrammingError, match="closed database"):
        first.execute("SELECT 1")

    second = db_config.configure_connection(str(path))
    assert second is not first
    assert second.execute("SELECT value FROM durable").fetchone()[0] == "saved"


def test_shutdown_latch_allows_existing_connection_but_refuses_new_one(
    tmp_path: Path,
) -> None:
    existing_path = tmp_path / "existing.db"
    existing = db_config.configure_connection(str(existing_path))
    request_shutdown("unit-test")

    assert db_config.configure_connection(str(existing_path)) is existing
    with pytest.raises(RuntimeError, match="refused new SQLite connection during shutdown"):
        db_config.configure_connection(str(tmp_path / "new.db"))


def test_path_scoped_close_does_not_release_another_store(tmp_path: Path) -> None:
    first_path = tmp_path / "first.db"
    second_path = tmp_path / "second.db"
    first = db_config.configure_connection(str(first_path))
    second = db_config.configure_connection(str(second_path))

    report = db_config.close_connections_for_path(first_path)

    assert report["clean"] is True
    assert report["registered"] == 1
    with pytest.raises(sqlite3.ProgrammingError, match="closed database"):
        first.execute("SELECT 1")
    assert second.execute("SELECT 1").fetchone() == (1,)


def test_db_config_registers_one_state_vault_shutdown_owner(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from core.runtime import shutdown_coordinator

    coordinator = shutdown_coordinator.ShutdownCoordinator()
    monkeypatch.setattr(shutdown_coordinator, "get_shutdown_coordinator", lambda: coordinator)
    monkeypatch.setattr(db_config, "_registered_shutdown_coordinator", None)
    connection = db_config.configure_connection(str(tmp_path / "registered.db"))

    assert coordinator.handler_names("state_vault").count("db_config_connections") == 1
    assert db_config.configure_connection(str(tmp_path / "registered.db")) is connection
    assert coordinator.handler_names("state_vault").count("db_config_connections") == 1


def test_goal_engine_close_commits_and_releases_connection(tmp_path: Path) -> None:
    from core.goals.goal_engine import GoalEngine

    engine = GoalEngine(db_path=str(tmp_path / "goals.db"))
    connection = engine._conn
    assert connection is not None

    engine.close()
    engine.close()

    assert engine._conn is None
    with pytest.raises(sqlite3.ProgrammingError, match="closed database"):
        connection.execute("SELECT 1")


def test_governance_vault_close_is_idempotent(tmp_path: Path) -> None:
    from core.security.governance_vault import GovernanceVault

    vault = GovernanceVault(tmp_path / "vault.db")
    connection = vault._conn
    assert connection is not None

    vault.close()
    vault.close()

    assert vault._conn is None
    with pytest.raises(sqlite3.ProgrammingError, match="closed database"):
        connection.execute("SELECT 1")


def test_governance_vault_singleton_is_recreated_after_shutdown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from core.security import governance_vault

    first = governance_vault.GovernanceVault(tmp_path / "vault.db")
    monkeypatch.setattr(governance_vault, "_instance", first)
    monkeypatch.setattr(governance_vault, "_register_vault_lifecycle", lambda: None)

    result = governance_vault.close_governance_vault()
    monkeypatch.setattr(governance_vault, "_DB_PATH", tmp_path / "vault.db")
    second = governance_vault.get_governance_vault()

    assert result == {"clean": True, "closed": True}
    assert second is not first
    assert second.is_open() is True


def test_governance_vault_singleton_rejects_a_dead_external_handle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from core.security import governance_vault

    first = governance_vault.GovernanceVault(tmp_path / "vault.db")
    assert first._conn is not None
    first._conn.close()
    monkeypatch.setattr(governance_vault, "_instance", first)
    monkeypatch.setattr(governance_vault, "_DB_PATH", tmp_path / "vault.db")
    monkeypatch.setattr(governance_vault, "_register_vault_lifecycle", lambda: None)

    second = governance_vault.get_governance_vault()

    assert second is not first
    assert second.is_open() is True


def test_memory_services_expose_path_scoped_container_close(tmp_path: Path) -> None:
    from core.memory.episodic_memory import EpisodicMemory
    from core.memory.knowledge_graph import PersistentKnowledgeGraph

    episodic = EpisodicMemory(db_path=str(tmp_path / "episodic.db"))
    graph = PersistentKnowledgeGraph(db_path=str(tmp_path / "knowledge.db"))
    episodic_connection = episodic._get_conn()
    graph_connection = graph._get_conn()

    episodic.close()
    assert graph_connection.execute("SELECT 1").fetchone()[0] == 1
    graph.close()

    with pytest.raises(sqlite3.ProgrammingError, match="closed database"):
        episodic_connection.execute("SELECT 1")
    with pytest.raises(sqlite3.ProgrammingError, match="closed database"):
        graph_connection.execute("SELECT 1")


def test_mission_state_close_is_idempotent(tmp_path: Path) -> None:
    from core.planning.mission_state import MissionState

    state = MissionState(data_dir=str(tmp_path / "missions"))
    state._init_db()
    connection = state._conn
    assert connection is not None

    state.close()
    state.close()

    assert state._conn is None
    with pytest.raises(sqlite3.ProgrammingError, match="closed database"):
        connection.execute("SELECT 1")
