"""Her data is exported, or removed, for real (tools/her_data.py), and the make targets do what they say.

Until 1 December 2026 `make data-export`, `memory-export`, `data-purge`, `memory-purge` and `identity-reset` slept and
printed that they were done. Every test here works in a scratch folder: none reaches her own data.
"""
from __future__ import annotations

import re
import sqlite3
import tarfile
from pathlib import Path

import pytest

from tools import her_data, state_backup

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[1]


def _her(tmp_path: Path) -> tuple[Path, Path]:
    root, live = tmp_path / "repo", tmp_path / "live"
    (root / "data" / "notes").mkdir(parents=True)
    (root / "data" / "notes" / "a.json").write_text('{"kept": 1}')
    (root / "data" / "training").mkdir()
    (root / "data" / "training" / "left.bin").write_text("not hers to back up")
    live.mkdir()
    (live / "conversation.txt").write_text("what was said")
    db = live / "memory.db"
    con = sqlite3.connect(db)
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("CREATE TABLE m (t TEXT)")
    con.execute("INSERT INTO m VALUES ('a memory')")
    con.commit()
    con.close()                                             # closed, what it wrote is in the store itself
    (live / "memory.db-wal").write_bytes(b"recent")      # a write-ahead log beside the store, to go with it
    return root, live


def test_an_export_is_a_verified_archive_of_every_store(tmp_path):
    root, live = _her(tmp_path)
    archive = her_data.export(tmp_path / "exports", root=root, live_data=live)
    assert archive is not None and archive.is_file()
    with tarfile.open(archive) as tar:
        names = {m.name for m in tar.getmembers() if m.isfile()}
    assert {"data/notes/a.json", "aura_data/conversation.txt", "aura_data/memory.db"} <= names
    assert (live / "conversation.txt").is_file()                              # an export removes nothing


@pytest.mark.parametrize("phrase, running", [("", False), ("yes", False), (her_data.PURGE_PHRASE, True)])
def test_a_purge_is_refused_without_its_phrase_or_while_she_runs_and_removes_nothing(tmp_path, phrase, running):
    root, live = _her(tmp_path)
    assert her_data.purge(phrase, root=root, live_data=live, backups=tmp_path / "b", running=lambda: running) == 1
    assert (live / "memory.db").is_file() and (root / "data" / "notes" / "a.json").is_file()


def test_a_purge_removes_what_its_verified_backup_holds_and_a_restore_puts_it_back(tmp_path, monkeypatch):
    root, live = _her(tmp_path)
    (live / "huge.bin").write_bytes(b"x" * 65536)
    monkeypatch.setattr(state_backup, "PER_FILE_BOUND_BYTES", 32768)          # over the bound: not backed up
    before = (live / "conversation.txt").read_text()
    backups = tmp_path / "before-purge"
    assert her_data.purge(her_data.PURGE_PHRASE, root=root, live_data=live, backups=backups,
                          running=lambda: False) == 0
    assert not (live / "conversation.txt").exists() and not (live / "memory.db").exists()
    assert not (live / "memory.db-wal").exists()                             # its log goes with the store
    assert not (root / "data" / "notes" / "a.json").exists()
    assert (root / "data" / "training" / "left.bin").is_file()               # left out of the backup, so left here
    assert (live / "huge.bin").is_file()                                     # over the bound, so left here
    (archive,) = sorted(backups.glob("aura_state_*.tar.gz"))
    assert state_backup.restore_archive(archive, root, live, force=True) == 0
    assert (live / "conversation.txt").read_text() == before
    with sqlite3.connect(live / "memory.db") as con:
        assert con.execute("SELECT t FROM m").fetchall() == [("a memory",)]


def test_her_logs_are_archived_before_they_are_removed(tmp_path):
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "aura.log").write_text("a line")
    assert her_data.purge_logs("", logs=logs, backups=tmp_path / "b", running=lambda: False) == 1
    assert her_data.purge_logs(her_data.LOG_PHRASE, logs=logs, backups=tmp_path / "b", running=lambda: True) == 1
    assert her_data.purge_logs(her_data.LOG_PHRASE, logs=logs, backups=tmp_path / "b", running=lambda: False) == 0
    assert not (logs / "aura.log").exists()
    (archive,) = list((tmp_path / "b").glob("aura_logs_*.tar.gz"))
    with tarfile.open(archive) as tar:
        assert tar.extractfile("aura.log").read() == b"a line"


def _target(name: str) -> list[str]:
    text = (ROOT / "Makefile").read_text()
    found = re.search(rf"^{re.escape(name)}:\n((?:\t.*\n)+)", text, re.MULTILINE)
    assert found, name
    return found.group(1).splitlines()


@pytest.mark.parametrize("name", ["memory-export", "data-export", "data-purge", "log-purge"])
def test_a_data_target_runs_the_tool_that_does_it(name):
    lines = _target(name)
    assert any("tools/her_data.py" in line for line in lines), lines
    assert not any(re.search(r"\bsleep\b", line) for line in lines)


@pytest.mark.parametrize("name", ["memory-purge", "identity-reset"])
def test_a_target_that_cannot_be_done_yet_refuses_and_says_why(name):
    lines = _target(name)
    assert lines[-1].strip() == "@exit 1" and any("Refused" in line for line in lines)
