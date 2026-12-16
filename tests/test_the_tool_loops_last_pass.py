"""Her tool loop ends by writing what it found, whatever it called on the way.

LIVE 18 November 2026: a question about her own source took ten calls in 24 minutes, the tenth on the loop's last turn,
and the person got no answer.
"""
from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from core.sandbox.untrusted_python import available_boundary
from core.skills.code_repl import CodeREPLSkill
from core.skills.her_draft import FindInSourceSkill, ReadSourceSkill

# It takes something, so each pass asks her model for the call: one that takes nothing her steps make themselves.
_TOOLS = {"look": {"description": "Look.", "parameters": {"type": "object", "properties": {"at": {"type": "string"}}}}}
_A_CALL = '```json\n{"tool": "look", "args": {}}\n```'


def test_reading_her_source_needs_no_goal(tmp_path, monkeypatch):
    (tmp_path / "core").mkdir()
    (tmp_path / "core" / "notes.py").write_text("WANTED = 1\n", encoding="utf-8")
    (tmp_path / ".env").write_text("SECRET=1\n", encoding="utf-8")
    monkeypatch.setattr("core.agency.her_goal_at_work.source_root", lambda: tmp_path)
    read = asyncio.run(ReadSourceSkill().execute({"path": "core/notes.py"}, {}))
    assert read["ok"] and "WANTED" in read["text"]
    assert not asyncio.run(ReadSourceSkill().execute({"path": ".env"}, {}))["ok"], "a secret stays out of reach"
    assert FindInSourceSkill.effect_scope == "read_only"


@pytest.mark.skipif(not available_boundary(), reason="this host has no kernel boundary")
def test_code_she_runs_reads_her_source_by_its_own_path_and_cannot_change_it(tmp_path, monkeypatch):
    skill = CodeREPLSkill()
    monkeypatch.setattr(skill, "_output_dir", tmp_path)
    session = asyncio.run(skill._get_session_dir("a-session"))
    assert (session / "core").resolve() == Path(__file__).resolve().parents[1] / "core"
    done = asyncio.run(skill._execute_via_sandbox_runner(
        "import os\nprint(len(os.listdir('core/brain')) > 3)\n"
        "try:\n    open('core/brain/planted.py', 'w')\nexcept OSError as e:\n    print(type(e).__name__)\n",
        30, session))
    assert done["ok"] and done["stdout"].split() == ["True", "PermissionError"], done
    assert not (Path(__file__).resolve().parents[1] / "core/brain/planted.py").exists()
