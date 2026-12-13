"""A workspace with a commit of hers on it is brought up to her source where the only change in it is a test her loop wrote of
a fault (F15).

LIVE 27 November 2026, 22:54: "My workspace could not be brought up to my source (39e5952e1): error: cannot rebase: You have
unstaged changes." The change was her fault's test, written again at a hearing with its count changed.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from core.agency import her_goal_at_work as goals

pytestmark = pytest.mark.unit


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "core.fsmonitor=false", *args],
                          cwd=repo, check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    source = tmp_path / "source"
    (source / "tests" / "her_faults").mkdir(parents=True)
    (source / "app.py").write_text("def f():\n    return 1\n")
    (source / "tests" / "her_faults" / "test_fault_f.py").write_text('"""Heard 2 time(s)."""\n')
    _git(source, "init", "-q", "-b", "main")
    _git(source, "add", "-A")
    _git(source, "commit", "-qm", "base")
    base = _git(source, "rev-parse", "HEAD")
    work = tmp_path / "her_goals" / "mend-f"
    _git(source, "worktree", "add", "-q", "-b", "her/mend-f", str(work), base)
    (work / "app.py").write_text("def f():\n    return 2\n")
    _git(work, "commit", "-qam", "her draft")
    (source / "notes.txt").write_text("moved on\n")
    _git(source, "add", "-A")
    _git(source, "commit", "-qm", "her source moved")
    monkeypatch.setattr(goals, "source_head", lambda: _git(source, "rev-parse", "HEAD"))
    monkeypatch.setattr(goals, "workspaces_dir", lambda: tmp_path / "her_goals")
    record = goals.GoalRecord(goal="mend f", slug="mend-f", base=base)
    return record, work, source


def test_a_fault_test_her_loop_wrote_again_does_not_keep_her_workspace_back(workspace, monkeypatch):
    from core.self_modification import faults_she_can_reproduce as producer

    record, work, source = workspace
    generated = '"""Heard 4 time(s)."""\n'
    fault = object()
    monkeypatch.setattr(producer, "faults_heard", lambda: (fault,))
    monkeypatch.setattr(producer, "name_of", lambda observed: "test_fault_f.py" if observed is fault else "")
    monkeypatch.setattr(producer, "test_source", lambda observed: generated if observed is fault else "")
    (work / "tests" / "her_faults" / "test_fault_f.py").write_text(generated)
    goals._bring_it_up_to_the_source(record)
    assert record.base == _git(source, "rev-parse", "HEAD"), record.said
    assert (work / "app.py").read_text().endswith("return 2\n"), "her draft is carried onto the new source"
    assert (work / "notes.txt").exists()


def test_an_edit_of_hers_beside_it_keeps_the_workspace_where_it_is_and_she_is_told(workspace):
    record, work, source = workspace
    (work / "tests" / "her_faults" / "test_fault_f.py").write_text('"""Heard 4 time(s)."""\n')
    (work / "app.py").write_text("def f():\n    return 3\n")
    old = record.base
    goals._bring_it_up_to_the_source(record)
    assert record.base == old and "could not be brought up" in record.said[-1]["words"]
    assert (work / "app.py").read_text().endswith("return 3\n"), "an edit of hers is never put back"


def test_a_proved_replay_conflict_waits_for_new_source_without_losing_the_draft(workspace):
    record, work, source = workspace
    base, draft = record.base, _git(work, "rev-parse", "HEAD")
    (source / "app.py").write_text("def f():\n    return 3\n")
    _git(source, "commit", "-qam", "conflicting source change")
    head = _git(source, "rev-parse", "HEAD")
    goals._bring_it_up_to_the_source(record)
    assert record.replay_conflict == {"base": base, "source": head, "draft": draft, "files": ["app.py"]}
    assert _git(work, "rev-parse", "HEAD") == draft
    assert _git(work, "status", "--porcelain") == ""

    restored = goals.GoalRecord.from_dict(record.to_dict())
    goals._bring_it_up_to_the_source(restored)
    assert restored.said == record.said
    assert _git(work, "rev-parse", "HEAD") == draft

    _git(source, "restore", "--source", base, "app.py")
    _git(source, "commit", "-qam", "resolve the conflicting source change")
    goals._bring_it_up_to_the_source(restored)
    assert restored.base == _git(source, "rev-parse", "HEAD")
    assert not restored.replay_conflict
    assert (work / "app.py").read_text().endswith("return 2\n")


def test_adjacent_but_disjoint_commits_reconcile_using_each_original_git_blob(workspace):
    record, work, source = workspace
    (source / "app.py").write_bytes(b"def f(default=0):\n    return 1\n")
    _git(source, "commit", "-qam", "add a default argument")
    head = _git(source, "rev-parse", "HEAD")

    goals._bring_it_up_to_the_source(record)

    assert record.base == head and not record.replay_conflict, record.said
    assert (work / "app.py").read_bytes() == b"def f(default=0):\n    return 2\n"
    assert _git(work, "show", "HEAD:app.py") == "def f(default=0):\n    return 2"
    assert _git(work, "status", "--porcelain") == ""
    assert _git(work, "rev-parse", "HEAD^") == head


def test_a_live_offer_keeps_the_observed_conflict_after_reloading_its_record(workspace, monkeypatch, tmp_path):
    record, work, source = workspace
    monkeypatch.setattr(goals, "source_root", lambda: source)
    monkeypatch.setattr(goals, "records_dir", lambda: tmp_path / "records")
    monkeypatch.setattr(goals, "MEASURING_HOLD", tmp_path / "no-hold")
    draft = _git(work, "rev-parse", "HEAD")
    record.status = goals.OFFERED
    record.offer = {"commit": draft, "files": ["app.py"]}
    goals._write_now(record)
    (source / "app.py").write_text("def f():\n    return 5\n")
    _git(source, "commit", "-qam", "cannot merge another edit to the same value")
    head = _git(source, "rev-parse", "HEAD")

    result = goals.take_it_herself(record.slug)

    assert not result["ok"]
    restored = goals.load(record.slug, require_readable=True)
    assert restored.replay_conflict == {"base": record.base, "source": head, "draft": draft, "files": ["app.py"]}
    assert restored.offer["commit"] == draft and _git(work, "rev-parse", "HEAD") == draft
