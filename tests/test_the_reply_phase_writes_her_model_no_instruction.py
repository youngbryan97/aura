"""What the phase that makes her replies hands her model: what was said, and what was read. F06, F25.

Until 18 December 2026 it wrote between 10,700 and 17,000 characters a turn, most of them rules on how to answer, and
her gate (core/brain/what_she_is_given.py) took them out again. A few passed the gate inside readings: "Narrate it
naturally", "quote it plainly instead of saying you do not remember".
"""
from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest

from core.container import ServiceContainer
from core.phases.response_generation_unitary import UnitaryResponsePhase
from core.phases.response_generation_unitary_proof_turns import _ask_the_strict_task_again
from core.state.aura_state import AuraState
from tools.where_she_is_still_prompted import prompting_in

ROOT = Path(__file__).resolve().parents[1]
PHASE = ("core/phases/response_generation_unitary.py", "core/phases/response_generation_unitary_proof_turns.py")


@pytest.mark.parametrize("path", PHASE)
def test_the_phase_holds_no_text_that_tells_her_model_what_to_do(path):
    """Her check of a reader that names headings ("## PRIORITY ...") is under the size the map counts."""
    assert prompting_in((ROOT / path).read_text(encoding="utf-8")) == []


def _asked(monkeypatch, said, *, origin="api", modifiers=None, returns="A plain answer to what was asked, in a sentence."):
    seen: list[dict] = []

    async def think(*_args, **kwargs):
        seen.append(kwargs)
        return returns
    monkeypatch.setattr("core.container.ServiceContainer.get",
                        staticmethod(lambda name, default=None: SimpleNamespace(think=think) if name == "llm_router" else default))
    state = AuraState.default()
    state.cognition.current_origin, state.cognition.current_objective = origin, said
    state.response_modifiers.update(modifiers or {})
    asyncio.run(UnitaryResponsePhase(SimpleNamespace(organs={})).execute(state, objective=said, priority=True))
    return seen


def test_a_proof_turn_is_the_task_and_nothing_else(monkeypatch):
    monkeypatch.setenv("AURA_PROOF_RUN", "1")
    (asked, *_rest) = _asked(monkeypatch, "Explain why a heavier ball does not fall faster than a light one.", origin="user",
                             returns="Both fall at the same rate. Gravity pulls harder on the heavy ball. It also takes "
                                     "more force to speed it up, and the two cancel exactly.")
    assert [message["role"] for message in asked["messages"]] == ["user"] and not asked["system_prompt"]


def test_what_a_page_said_goes_as_what_it_said(monkeypatch):
    payload = {"ok": True, "title": "Acme Refund Policy", "source": "https://example.com/refunds",
               "content": "Acme offers refunds within 30 days."}
    phase, state = UnitaryResponsePhase(SimpleNamespace(organs={})), AuraState.default()
    state.cognition.current_objective = "what does the policy say about refunds?"
    state.response_modifiers.update(last_skill_run="sovereign_browser", last_skill_ok=True, last_skill_result_payload=payload,
                                    evidence_turn_marker="t", last_skill_turn_marker="t")
    contract = SimpleNamespace(requires_search=True, required_skill="sovereign_browser", tool_evidence_available=True)
    monkeypatch.setattr(UnitaryResponsePhase, "_current_turn_targets_skill", classmethod(lambda *_a, **_k: True))
    evidence = phase._build_active_grounding_message(state, state.cognition.current_objective, contract)["content"]
    assert evidence.splitlines()[:2] == ["[ACTIVE GROUNDING EVIDENCE]", "Title: Acme Refund Policy"]
    assert phase._what_a_skill_returned(state) == (
        "## SKILL EXECUTION\nsovereign_browser completed.\nAcme Refund Policy | https://example.com/refunds")
    state.response_modifiers.update(last_skill_run="file_operation", last_skill_ok=False, last_skill_result_payload={"content": "x" * 20_000})
    read = phase._what_a_skill_returned(state)
    assert read.startswith("## SKILL EXECUTION\nfile_operation did not complete.\nWhat it returned:") and len(read) < 15_000


def test_how_something_was_meant_reaches_the_turn_it_was_said_in(monkeypatch):
    """The reading was joined to a lane every branch above it had already taken, so it reached no turn at all."""
    monkeypatch.setattr(UnitaryResponsePhase, "_pragmatic_reading", staticmethod(lambda _state: "## PRAGMATIC EVIDENCE\n- joking"))
    (asked, *_rest) = _asked(monkeypatch, "oh sure, you would say that about the greenhouse")
    assert any("## PRAGMATIC EVIDENCE\n- joking" in str(message["content"]) for message in asked["messages"])


def test_an_answer_that_names_no_option_of_the_task_is_not_given():
    """Her model was asked to pick one of the options until 18 December 2026. Code reads whether the answer names one."""
    allowed = UnitaryResponsePhase._strict_answer_value_allowed
    task, options = "Who is B (knight or knave)?", ["knight", "knave"]
    assert allowed(task, "B is a knave.", option_values=options) and not allowed(task, "B", option_values=options)


def test_a_failed_ask_again_is_no_answer():
    async def think(*_args, **_kwargs):
        raise RuntimeError("the lane is busy")
    got = asyncio.run(_ask_the_strict_task_again(
        SimpleNamespace(think=think), "2 + 2", model_tier="primary", origin="user", purpose="strict_proof_answer_repair",
        request_timeout=5.0, state=AuraState.default(), action="kept the first"))
    assert got == ""
    ServiceContainer.clear()
