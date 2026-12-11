"""Only admitted commitments belong in the ledger.

A past runtime used reply wording to create user-facing commitments without
connecting them to executable work. This also tests isolation of scaffold
records from older versions.
"""

from __future__ import annotations

import pytest

from core.agency.commitment_engine import (
    CommitmentEngine,
    CommitmentStatus,
)

# Verbatim openings from the 501 rows on the live runtime.
LEDGER_JUNK = [
    "You are the Master Synthesizer. Review the original problem and the analyses"
    " from your specialized swarm agents.",
    "Summarize the following sequence of internal system events and use them to"
    " answer the question.",
    "The following python code failed with an error in the sandbox:\n\nCODE:\n"
    "import numpy",
    "[SWARM PROTOCOL: You are The Architect] Decompose the objective.",
    "Your task is to evaluate the plan against the objective.",
    "ORIGINAL PROBLEM: how many pages are in the corpus",
]

# Things a person actually undertakes. None of these may be filtered.
REAL_PROMISES = [
    "I accept the commitment and I am able to act on it without further prompting",
    "I'll write the file to ~/Documents and tell you the path",
    "Finish the migration for Bryan by Friday",
    "Remember that Bryan prefers concise answers",
    "Follow up with Bryan about the orca demo tomorrow",
    "I promise to check the endurance log before the next restart",
]


@pytest.fixture()
def engine(tmp_path, monkeypatch) -> CommitmentEngine:
    """A ledger of its own — never Bryan's live data/commitments.json."""
    from core.agency import commitment_engine as mod

    monkeypatch.setattr(mod, "PERSIST_PATH", tmp_path / "commitments.json")
    return CommitmentEngine()


# ── 1. Prompt machinery is not a promise ───────────────────────────────────

@pytest.mark.parametrize("text", LEDGER_JUNK)
def test_scaffold_prompts_are_recognised(text: str) -> None:
    from core.utils.scaffold_prompt_intent import looks_like_scaffold_prompt

    assert looks_like_scaffold_prompt(text) is True


@pytest.mark.parametrize("text", REAL_PROMISES)
def test_real_promises_are_never_mistaken_for_scaffolds(text: str) -> None:
    """The direction that matters: a filter that eats real promises is worse."""
    from core.utils.scaffold_prompt_intent import looks_like_scaffold_prompt

    assert looks_like_scaffold_prompt(text) is False


@pytest.mark.parametrize("text", LEDGER_JUNK)
def test_scaffold_prompts_are_not_stored_at_all(engine: CommitmentEngine, text: str) -> None:
    """Isolation happens at the chokepoint, so every caller is covered."""
    engine.commit(description=text, outcome="irrelevant")

    assert engine._commitments == {}


def test_real_promise_is_stored(engine: CommitmentEngine) -> None:
    c = engine.commit(
        description="I accept the commitment and I am able to act on it",
        outcome="~/Documents/aura_commitment.txt contains READY",
    )

    assert engine._commitments.get(c.id) is c
    assert c.status == CommitmentStatus.ACTIVE


# ── 2. reliability_score counts lived promises only ────────────────────────

def test_reliability_ignores_scaffold_rows(engine: CommitmentEngine) -> None:
    """The live number was 0.028 over 501 rows, 500 of which were prompts."""
    kept = engine.commit(description="I'll send Bryan the summary", outcome="sent")
    engine.fulfill(kept.id)
    for text in LEDGER_JUNK:
        broken = engine.commit(description=text, outcome="x")
        broken.status = CommitmentStatus.BROKEN
        engine._commitments[broken.id] = broken  # force-store what commit() refused

    assert engine.reliability_score == 1.0


def test_reliability_reflects_genuinely_broken_promises(engine: CommitmentEngine) -> None:
    """Excluding prompts must not make the score unfalsifiable."""
    kept = engine.commit(description="I'll send Bryan the summary", outcome="sent")
    engine.fulfill(kept.id)
    dropped = engine.commit(description="I'll write READY to the file", outcome="written")
    engine.break_commitment(dropped.id, "never acted")

    assert engine.reliability_score == pytest.approx(0.5)


def test_no_lived_evidence_reports_no_evidence_not_the_counters(
    engine: CommitmentEngine,
) -> None:
    """The lifetime counters incremented once per stored row, prompts included.

    So they encode the very pollution the score now excludes, and must not be
    the fallback when nothing lived has resolved.
    """
    engine._fulfilled_count = 223
    engine._broken_count = 277

    assert engine.reliability_score == 1.0


# ── 3. The registration path must call a method that exists ────────────────

def test_chat_reply_processing_cannot_mint_a_commitment() -> None:
    """The reply pipeline may read the ledger but it may not schedule from prose."""
    import ast
    from pathlib import Path

    routes = Path(__file__).resolve().parents[2] / "interface" / "routes"
    for name in ("chat.py", "chat_desktop_repair.py", "chat_quality.py"):
        tree = ast.parse((routes / name).read_text(encoding="utf-8"))
        calls = [node.func for node in ast.walk(tree) if isinstance(node, ast.Call)]
        assert not any(isinstance(func, ast.Attribute) and func.attr in {"commit", "add_commitment"}
                       for func in calls), name


# ── 4. What gets fed back into her prompts ─────────────────────────────────

def test_context_block_cannot_quote_a_scaffold_back_to_her(
    engine: CommitmentEngine,
) -> None:
    """get_context_block() injects active commitments into the prompt."""
    for text in LEDGER_JUNK:
        row = engine.commit(description=text, outcome="x")
        row.status = CommitmentStatus.ACTIVE
        engine._commitments[row.id] = row  # force-store what commit() refused

    block = engine.get_context_block()

    assert "Master Synthesizer" not in block
    assert "SWARM PROTOCOL" not in block
    assert "the following" not in block.lower()


def test_one_definition_of_scaffold_preamble_across_subsystems() -> None:
    """core/brain and core/agency must not answer this differently.

    imagination.py carried its own copy for two weeks, and it was a strict
    subset — no "[SWARM PROTOCOL" branch, no "the following" branch. Nobody
    noticed, because each copy is only ever exercised through its own layer.
    """
    import ast
    import pathlib

    from core.brain import imagination_text
    from core.utils.scaffold_prompt_intent import SCAFFOLD_PREAMBLE_RE

    assert imagination_text._SCAFFOLD_PREAMBLE_RE is SCAFFOLD_PREAMBLE_RE

    # And no second copy has appeared anywhere else: the defect this test
    # exists for was a private re-implementation that nobody diffed, so
    # pinning one alias is not enough.
    root = pathlib.Path(__file__).resolve().parent.parent.parent / "core"
    for path in root.rglob("*.py"):
        if path.name == "scaffold_prompt_intent.py":
            continue
        for node in ast.walk(ast.parse(path.read_text(errors="ignore"))):
            if not isinstance(node, ast.Assign):
                continue
            names = {getattr(t, "id", "") for t in node.targets}
            if not names & {"SCAFFOLD_PREAMBLE_RE", "_SCAFFOLD_PREAMBLE_RE"}:
                continue
            assert isinstance(node.value, ast.Name), (
                f"{path} defines its own scaffold preamble pattern instead of "
                "aliasing the one in core/utils/scaffold_prompt_intent.py"
            )


# ── 5. The ledger heals itself on the next boot ────────────────────────────

def _write_ledger(path, rows) -> None:
    import json
    import time as _t

    path.write_text(json.dumps({
        "fulfilled_count": 223,
        "broken_count": 277,
        "commitments": {
            f"row{i}": {
                "id": f"row{i}",
                "commitment_type": "user_facing",
                "description": desc,
                "outcome": "x",
                "deadline": _t.time() + deadline_offset,
                "status": "active",
            }
            for i, (desc, deadline_offset) in enumerate(rows)
        },
    }))


def test_load_drops_scaffold_rows_instead_of_recording_them_as_failures(
    tmp_path, monkeypatch
) -> None:
    """The mechanism that manufactured 277 broken promises.

    _load fused two dispositions into one branch: overdue OR non-lived became
    BROKEN, incremented the lifetime broken counter, and saved that verdict
    back. So every restart re-read the same swarm prompts and recorded each one
    again as a promise she had failed to keep. A prompt is not a promise, so it
    cannot be a broken one — it is dropped, and the file is rewritten without
    it.
    """
    from core.agency import commitment_engine as mod

    store = tmp_path / "commitments.json"
    _write_ledger(store, [
        ("You are the Master Synthesizer. Review the original problem.", 3600),
        ("Summarize the following sequence of internal system events.", 3600),
        ("I'll write READY into the file for you", 3600),
    ])
    monkeypatch.setattr(mod, "PERSIST_PATH", store)

    engine = mod.CommitmentEngine()

    descriptions = [c.description for c in engine._commitments.values()]
    assert descriptions == ["I'll write READY into the file for you"]
    # Not recorded as failures.
    assert engine._broken_count == 277
    assert engine.reliability_score == 1.0

    # And the junk is gone from disk, so it does not come back next boot.
    import json
    on_disk = json.loads(store.read_text())["commitments"]
    assert len(on_disk) == 1


def test_load_still_breaks_a_genuinely_overdue_promise(tmp_path, monkeypatch) -> None:
    """Dropping non-promises must not stop real ones from counting against her."""
    from core.agency import commitment_engine as mod

    store = tmp_path / "commitments.json"
    _write_ledger(store, [("I'll write READY into the file for you", -3600)])
    monkeypatch.setattr(mod, "PERSIST_PATH", store)

    engine = mod.CommitmentEngine()

    row = next(iter(engine._commitments.values()))
    assert row.status == CommitmentStatus.BROKEN
    assert engine._broken_count == 278
    assert engine.reliability_score == 0.0


def test_narration_already_on_file_is_not_counted_or_quoted_back(engine: CommitmentEngine) -> None:
    kept = engine.commit(description="I'll send Bryan the summary", outcome="sent")
    engine.fulfill(kept.id)
    narrated = engine.commit(description="Let me work this out step by step", outcome="x")
    engine._commitments[narrated.id] = narrated
    engine.break_commitment(narrated.id, "never acted")
    assert engine.reliability_score == 1.0
    open_one = engine.commit(description="Let me count this carefully, segment by segment", outcome="x")
    engine._commitments[open_one.id] = open_one
    assert all(not c.description.startswith("Let me") for c in engine.get_active_commitments())
