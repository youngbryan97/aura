"""The line that says what she is, is read when it is needed and not frozen at import (CP126 6781f9a4)."""

from __future__ import annotations


def test_runtime_anchor_is_available_without_a_personality_spec(tmp_path, monkeypatch):
    from core import synthesis
    from core.identity import live_revision

    store = live_revision.LiveIdentity(tmp_path, packaged_spec=tmp_path / "missing")
    monkeypatch.setattr(live_revision, "live_identity", lambda: store)
    lock = synthesis.reload_identity_lock()
    assert lock == "Aura Luna is the local cognitive runtime."
    assert store.snapshot.spec == live_revision.FALLBACK_SPEC


def test_no_prompt_path_reads_the_frozen_module_constant():
    """A module-level string IS the frozen thing; the ratchet keeps new call
    sites on the function."""
    import ast
    import pathlib

    offenders: list[str] = []
    for path in pathlib.Path("core").rglob("*.py"):
        if path.name in {"synthesis.py", "synaptic_plasticity.py"}:
            continue
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, SyntaxError, ValueError):
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id == "IDENTITY_LOCK":
                offenders.append(str(path))
                break

    assert not offenders, (
        "Use core.synthesis.get_identity_lock() so a personality revision "
        f"reaches a running process: {sorted(set(offenders))}"
    )
