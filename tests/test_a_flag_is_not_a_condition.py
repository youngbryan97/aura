"""The black-box exclusion condition, and the trust level that decides content.

Both were caller-supplied state. `black_box_steering` in response modifiers or
an environment variable turned on the causal-exclusion condition a whole
critique rests on, and nothing recorded whether the state text it excludes was
in fact excluded. `trust_level` in the same dictionary decided which telemetry,
identity, continuity and personhood blocks the prompt exposes.
"""
from __future__ import annotations

import ast
import re
from pathlib import Path

from core.brain.llm.context_assembler import (
    _BLACK_BOX_STATE_MARKERS,
    ContextAssembler,
)
from core.runtime.principal_context import relational_principal_scope
from core.security.trust_engine import TrustLevel
from core.state.aura_state import AuraState
from tests.source_contract import family_tree

ROOT = Path(__file__).resolve().parents[1]


def test_every_marker_is_a_string_this_module_actually_writes():
    """A first draft guessed "## SOMATIC" and "## PHENOMENAL". Neither is
    written anywhere, so both were checks that could never fail — which is the
    failure the receipt exists to prevent."""
    # the blocks the assembler writes were lifted into `context_assembler_blocks`
    tree = family_tree(ROOT / "core" / "brain" / "llm" / "context_assembler.py")

    emitted: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            emitted.add(node.value)
        elif isinstance(node, ast.JoinedStr):
            for part in node.values:
                if isinstance(part, ast.Constant) and isinstance(part.value, str):
                    emitted.add(part.value)

    for marker in _BLACK_BOX_STATE_MARKERS:
        assert any(
            marker in text and text not in _BLACK_BOX_STATE_MARKERS
            for text in emitted
        ), f"{marker!r} is never written; it is a check that cannot fail"


def test_a_receipt_says_the_condition_was_not_requested():
    state = AuraState.default()

    receipt = ContextAssembler.black_box_receipt(state, "## CURRENT VIBE\nanything")

    assert receipt["requested"] is False
    assert receipt["held"] is False
    assert receipt["source"] == "not_requested"


def test_a_clean_prompt_under_the_condition_holds():
    state = AuraState.default()
    state.response_modifiers["black_box_steering"] = True

    receipt = ContextAssembler.black_box_receipt(state, "identity lock only")

    assert receipt["requested"] is True
    assert receipt["held"] is True
    assert receipt["leaked_markers"] == []
    assert receipt["source"] == "response_modifier"


def test_a_leak_under_the_condition_is_named_not_assumed_away():
    """The flag said the condition held. The prompt says otherwise, and the
    prompt is the artifact the result rests on."""
    state = AuraState.default()
    state.response_modifiers["black_box_steering"] = True
    leaky = "identity\n## COGNITIVE TELEMETRY\n- Valence: +0.30\n"

    receipt = ContextAssembler.black_box_receipt(state, leaky)

    assert receipt["requested"] is True
    assert receipt["held"] is False
    assert receipt["leaked_markers"] == ["## COGNITIVE TELEMETRY"]


def test_the_receipt_binds_to_the_prompt_it_checked():
    state = AuraState.default()

    a = ContextAssembler.black_box_receipt(state, "one")
    b = ContextAssembler.black_box_receipt(state, "two")

    assert a["prompt_sha256"] != b["prompt_sha256"]


def test_a_trust_level_written_into_her_state_changes_nothing_she_is_given():
    """Until 20 December 2026 a level in her state raised what her prompt said of whoever was there, and a guard told a
    forged one from a real one. Nothing in her prompt goes by it now, so there is nothing to forge."""
    state = AuraState.default()
    plain = ContextAssembler.build_system_prompt(state)
    state.cognition.modifiers["trust_level"] = TrustLevel.SOVEREIGN

    # Her fences are marked with a nonce of their own for every prompt, and the clock moves.
    def same(prompt: str) -> str:
        return re.sub(r"[0-9A-F]{12}|\d+", "", prompt)

    assert same(ContextAssembler.build_system_prompt(state)) == same(plain)


class _Estimator:
    """The theory-of-mind model, holding whoever it last saw."""

    active_agent_id = "alice"

    def context_injection(self, _agent):
        return ""


class _RelationalMemory:
    def __init__(self) -> None:
        self.asked_for: list[str] = []

    def prompt_block(self, agent_id):
        self.asked_for.append(agent_id)
        return "what alice told her in confidence"


def _a_live_turn() -> AuraState:
    state = AuraState.default()
    state.cognition.current_origin = "gui"
    return state


def _with_relational_memory(service_container) -> _RelationalMemory:
    memory = _RelationalMemory()
    service_container.register_instance("other_agent_model", _Estimator(), required=False)
    service_container.register_instance("relational_memory", memory, required=False)
    return memory


def test_a_process_global_agent_id_cannot_key_stored_memory(service_container):
    """other_agent_model.active_agent_id holds whoever the estimator last saw.
    It was the last link in the fallback chain that keyed relational memory, so
    one interlocutor's stored history could be assembled into another's
    prompt.

    The estimator last saw alice, and nobody's principal is bound: her memory
    is not asked for and not in the prompt. Bound to alice, it is both.
    """
    memory = _with_relational_memory(service_container)

    prompt = ContextAssembler.build_system_prompt(_a_live_turn())
    assert memory.asked_for == []
    assert "in confidence" not in prompt

    with relational_principal_scope("alice"):
        prompt = ContextAssembler.build_system_prompt(_a_live_turn())
    assert memory.asked_for == ["alice"]
    assert "in confidence" in prompt


def test_withholding_relational_memory_is_recorded(service_container):
    from core.runtime.errors import recent_degradations

    _with_relational_memory(service_container)
    before = len(
        recent_degradations(limit=500, subsystem_prefixes=("context_assembler.relational_scope",))
    )
    ContextAssembler.build_system_prompt(_a_live_turn())
    after = recent_degradations(
        limit=500, subsystem_prefixes=("context_assembler.relational_scope",)
    )[before:]

    assert any("relational memory withheld" in record["error"] for record in after), after
