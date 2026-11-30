"""Three logs are appended to through the file gateway, which makes a folder that is not there.

Each made its folder first with a raw call that nothing governs. Those came out on 29 November 2026, and what they
were for still holds: the first thing written to a folder that is not there is kept.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.unit


def test_a_reflection_is_kept_where_its_folder_is_not_there(tmp_path, monkeypatch):
    from core.autonomic import reflection_loop

    monkeypatch.setattr(reflection_loop.ServiceContainer, "get", lambda *_args, **_how: None)
    kept = tmp_path / "not" / "there" / "journal.jsonl"
    reflection_loop.AutonomicReflectionLoop(journal_path=kept)._persist_reflection(reflection_loop.AutonomicReflection(trigger="a test"))
    assert '"trigger": "a test"' in kept.read_text(encoding="utf-8")


def test_an_integrity_audit_is_kept_where_its_folder_is_not_there(tmp_path):
    from core.brain.cognitive.integrity_check import AuditReport, IntegrityGuard

    kept = tmp_path / "not" / "there" / "audit.log"
    IntegrityGuard(audit_log_path=kept)._write_audit_log(AuditReport(beliefs_scanned=7))
    assert "7" in kept.read_text(encoding="utf-8")


def test_causal_telemetry_is_kept_where_its_folder_is_not_there(tmp_path, monkeypatch):
    from core import config as settings
    from core.consciousness.conscious_core import ConsciousnessCore

    monkeypatch.setattr(settings, "config", SimpleNamespace(paths=SimpleNamespace(data_dir=tmp_path / "not" / "there")))
    ConsciousnessCore._log_causal_telemetry(SimpleNamespace(), {"said": "once"})
    kept = tmp_path / "not" / "there" / "telemetry" / "causal_behavior.jsonl"
    assert kept.read_text(encoding="utf-8") == '{"said": "once"}\n'
