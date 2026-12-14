"""The self-repair generator asks the router for code; it does not hand the
kernel an objective.

LIVE, 2026-09-15: through the cognitive engine the repair prompt became the
kernel's objective — "obj: You are fixing a bug in your own code." — and the
kernel answered it as a conversation, "I would handle this as a bounded...",
the same sentence every tick: 230 loop detections in one session.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from core.self_modification import code_repair


class _Router:
    calls: list[dict] = []

    async def think(self, **kwargs):
        _Router.calls.append(dict(kwargs))
        return "Here you go:\n```python\ndef fixed():\n    return 1\n```\n"


@pytest.mark.asyncio
async def test_the_fix_comes_from_the_router_as_code(monkeypatch):
    from core.container import ServiceContainer

    _Router.calls.clear()
    monkeypatch.setattr(
        ServiceContainer, "get", classmethod(lambda cls, name, default=None: _Router() if name == "llm_router" else default)
    )

    class _Brain:
        async def think(self, *a, **k):
            raise AssertionError("the kernel must not be handed a repair prompt as an objective")

    fixer = code_repair.CodeFixGenerator(_Brain(), str(Path(__file__).resolve().parent.parent))
    code = await fixer._generate_fix_code(
        "core/example.py",
        12,
        {"start_line": 10, "end_line": 14, "buggy_section": "def f():\n    return 0\n", "ast_summary": {}},
        {"root_cause": "off by one", "explanation": "x", "potential_fix": "y"},
    )
    assert code == "def fixed():\n    return 1"
    (request,) = _Router.calls
    assert request["origin"] == "code_repair"
    assert request["is_background"] is True
    assert request["prefer_tier"] == "primary"


def test_the_repair_module_never_thinks_through_the_brain():
    source = (Path(code_repair.__file__)).read_text(encoding="utf-8")
    assert "self.brain.think(" not in source


@pytest.mark.asyncio
async def test_the_proposer_has_the_observed_fault_without_a_model_diagnosis(tmp_path, monkeypatch):
    source = "def value():\n    return 1\n"
    (tmp_path / "example.py").write_text(source, encoding="utf-8")
    observation = {"file_path": "example.py", "line_number": 2, "error_type": "ValueError", "occurrences": 3}
    fixer = code_repair.CodeFixGenerator(None, str(tmp_path))

    async def ast_summary(_path):
        return {}

    async def propose(file_path, line_number, context, evidence):
        assert (file_path, line_number) == ("example.py", 2)
        assert evidence == {"observed_fault": observation, "proposed_explanations": []}
        return "def value():\n    return 2\n"

    monkeypatch.setattr(fixer.analyzer, "analyze_file", ast_summary)
    monkeypatch.setattr(fixer, "_generate_fix_code", propose)
    candidate = await fixer.generate_fix("example.py", 2, {"observation": observation})
    assert candidate is not None and candidate.confidence == "low"
    assert (tmp_path / "example.py").read_text(encoding="utf-8") == source
