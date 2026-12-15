from __future__ import annotations

import os
import sqlite3
import time
from types import SimpleNamespace

import pytest

from core.ops.backup import BackupManager


@pytest.mark.asyncio
async def test_vacuum_reports_partial_database_failure(monkeypatch, tmp_path):
    good_db = tmp_path / "a.db"
    bad_db = tmp_path / "b.db"
    good_db.touch()
    bad_db.touch()

    manager = BackupManager()
    manager.data_dir = tmp_path
    monkeypatch.setattr(
        "core.runtime.background_policy.background_activity_reason",
        lambda *_args, **_kwargs: "",
    )
    monkeypatch.setattr(
        "core.resilience.database_coordinator.get_db_coordinator",
        lambda: type("Coordinator", (), {"_connections": {}})(),
    )

    seen: list[str] = []

    def _vacuum(path):
        seen.append(path.name)
        if path == bad_db:
            raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(BackupManager, "_vacuum_database_sync", staticmethod(_vacuum))

    assert await manager.run_vacuum() is False
    assert seen == ["a.db", "b.db"]
    assert manager._last_vacuum_at == 0.0
    assert manager._last_vacuum_attempt_at > 0.0
    assert manager._last_vacuum_failures == [f"{bad_db}: OperationalError"]


@pytest.mark.asyncio
async def test_vacuum_defers_when_background_policy_fails_closed(monkeypatch):
    manager = BackupManager()

    def _policy_failure(*_args, **_kwargs):
        reason = "policy unavailable"
        raise RuntimeError(reason)

    monkeypatch.setattr(
        "core.runtime.background_policy.background_activity_reason",
        _policy_failure,
    )
    monkeypatch.setattr(
        BackupManager,
        "_vacuum_database_sync",
        staticmethod(lambda _path: pytest.fail("vacuum should be deferred")),
    )

    assert await manager.run_vacuum() is False
    assert manager._last_vacuum_attempt_at == 0.0


@pytest.mark.asyncio
async def test_get_health_reports_last_vacuum_failures(tmp_path):
    manager = BackupManager()
    manager.backup_dir = tmp_path
    manager._last_vacuum_failures = ["state.db: OperationalError"]

    health = await manager.get_health()

    assert health["status"] == "online"
    assert health["last_vacuum_failures"] == ["state.db: OperationalError"]


@pytest.mark.asyncio
async def test_backup_health_and_repair_share_the_disk_clock_after_restart(tmp_path, monkeypatch):
    from unittest.mock import AsyncMock

    manager = BackupManager()
    manager.backup_dir = tmp_path
    archive = tmp_path / "aura_state_20261215_010000-1.tar.gz"
    archive.write_bytes(b"archive")
    saved_at = time.time() - 290
    os.utime(archive, (saved_at, saved_at))
    create = AsyncMock()
    monkeypatch.setattr(manager, "create_backup", create)

    health = await manager.get_health()
    assert health["backup_count"] == 1 and health["latest_backup"] == archive.name
    assert 290 <= health["latest_backup_age_s"] < 300
    assert await manager.ensure_recent_backup(max_age_s=360) is None
    create.assert_not_awaited()


@pytest.mark.asyncio
async def test_guardian_preserves_an_unreadable_backup_inventory_as_unknown(tmp_path, monkeypatch):
    from unittest.mock import AsyncMock

    from core.container import ServiceContainer
    from core.resilience.stability_guardian import StabilityGuardian

    manager = BackupManager()
    manager.backup_dir = tmp_path / "unavailable"
    manager._maintenance_registered = True
    create = AsyncMock()
    monkeypatch.setattr(manager, "create_backup", create)
    monkeypatch.setattr(ServiceContainer, "get", lambda *_args, **_kwargs: manager)

    health = await manager.get_health()
    assert health["status"] == "unknown" and health["backup_count"] is None
    assert health["latest_backup_age_s"] is None
    guardian = StabilityGuardian(SimpleNamespace(start_time=time.time() - 400_000))
    report = await guardian._check_backup_maintenance()
    assert not report.healthy and report.message == "Backup freshness is unknown"
    assert report.action_taken is None
    assert await manager.ensure_recent_backup() is None
    create.assert_not_awaited()


def test_backup_create_cli_reports_the_archive_that_was_verified(tmp_path, monkeypatch, capsys):
    import json

    from tools import state_backup

    workspace = tmp_path / "source"
    data = workspace / "data"
    data.mkdir(parents=True)
    with sqlite3.connect(data / "test.db") as conn:
        conn.execute("CREATE TABLE example (name TEXT)")
        conn.execute("INSERT INTO example VALUES ('saved')")
    out = tmp_path / "archives"
    monkeypatch.setattr(state_backup, "live_data_dir", lambda: None)
    monkeypatch.setattr(state_backup, "_port_serving", lambda: False)

    assert state_backup.main(["create", "--root", str(workspace), "--out", str(out), "--result-json"]) == 0
    record = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert state_backup.main(["verify", "--out", str(out), "--archive", str(out / record["archive"])]) == 0
