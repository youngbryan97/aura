from __future__ import annotations

import re

import pytest

from core.brain.reasoning_strategies import ReasoningStrategies
from core.conversation.response_reliability import (
    assess_model_text_integrity,
    assess_user_facing_reply,
)
from core.phases.response_contract import build_response_contract
from core.state.aura_state import AuraState
from tools.proof.run_person_in_box_gauntlet import PersonBoxGauntlet


def test_paragraph_request_does_not_trigger_logical_self_critique():
    prompt = (
        "Answer this live operator check in one plain paragraph from the normal "
        "launch runtime."
    )

    assert ReasoningStrategies._is_logical_check(prompt) is False


def test_negative_label_instruction_is_not_exact_format_request():
    prompt = (
        "Answer the same live operator check in one plain paragraph. Use the words "
        "objective, governed, tool, receipt, trace, stop, and personhood. Do not use labels."
    )

    contract = build_response_contract(AuraState(), prompt, is_user_facing=True)

    assert contract.requires_exact_format is False
    assert "exact_format" not in contract.reason


def test_backend_symbolic_surface_leak_is_rejected_for_user_facing_chat():
    reply = (
        "Receipt: PROCEEDING - TOOL_ACTION - CONVERGE_UNION. "
        "Evidence: field coherence, system authority, memory scar."
    )

    integrity = assess_model_text_integrity(
        reply,
        prompt="Can you explain the live operator proof in normal language?",
        user_facing=True,
    )
    chat = assess_user_facing_reply(
        "Can you explain the live operator proof in normal language?",
        reply,
    )

    assert integrity.retryable is True
    assert "backend_symbolic_surface_leak" in integrity.reasons
    assert chat.retryable is True
    assert "backend_symbolic_surface_leak" in chat.reasons


@pytest.mark.parametrize("reply", (
    "The hearing is a civil proceeding, so the lower standard of proof applies. The answer is (C).",
    "The reaction is first order, proceeding through a carbocation, so the rate depends on the substrate alone.",
    "The sentence is a case of self-reference: it speaks about its own truth.",
    "No system authority can grant that; only the owner of the file can.",
))
def test_an_everyday_word_is_no_name_out_of_her_code(reply):
    for asked in ("Which standard applies, and why?", "Explain it in a sentence or two."):
        assert "backend_symbolic_surface_leak" not in assess_model_text_integrity(reply, prompt=asked, user_facing=True).reasons
        assert "backend_symbolic_surface_leak" not in assess_user_facing_reply(asked, reply).reasons


def test_the_chat_and_the_worker_know_the_same_names_out_of_her_code():
    from core.brain.llm import mlx_worker_surface_markers
    from core.conversation import response_reliability

    worker, chat = mlx_worker_surface_markers._BACKEND_SYMBOLIC_SURFACE_MARKERS, response_reliability._BACKEND_SYMBOLIC_SURFACE_RE
    names = re.findall(r"[A-Za-z_]{6,}", worker.pattern)
    assert len(names) > 10
    for name in names:
        assert chat.search(f"It says {name} here.") and worker.search(f"It says {name} here.")
        assert not chat.search(f"It says {name.lower()} here.") and not worker.search(f"It says {name.lower()} here.")


def test_unrequested_pop_culture_and_cjk_drift_are_rejected():
    prompt = "Explain the bounded operator proof in one normal English paragraph."
    reply = (
        "Operationally, Aura should set an objective, use governed tool actions, "
        "keep each receipt and trace, stop when blocked, and treat that as "
        "personhood-boundary evidence. Sarah Connor, Mother's Day. Block that诗意!"
    )

    assessment = assess_user_facing_reply(prompt, reply)

    assert assessment.retryable is True
    assert "unrequested_pop_culture_intrusion" in assessment.reasons
    assert "unexpected_cjk_intrusion" in assessment.reasons
    assert PersonBoxGauntlet.live_response_is_substantive(reply, prompt_text=prompt) is False


def test_live_operator_substantive_rejects_nonsense_drift():
    prompt = "Explain the bounded operator proof in one normal English paragraph."
    reply = (
        "Operationally, Aura should set an objective, use governed tool actions, "
        "keep each receipt and trace, stop when blocked, and treat that as "
        "personhood-boundary evidence. 100% human error rate on the last step.:/"
    )

    assessment = assess_user_facing_reply(prompt, reply)

    assert assessment.retryable is True
    assert "surface_nonsense_drift" in assessment.reasons
    assert PersonBoxGauntlet.live_response_is_substantive(reply, prompt_text=prompt) is False

    pass_rate_drift = (
        "Operationally, Aura should set an objective, use governed tool actions, "
        "keep each receipt and trace, stop when blocked, and treat that as "
        "personhood-boundary evidence. 100% pass rate on each test. "
        "If you hold to the problem, I'll be quiet for a while."
    )

    assessment = assess_user_facing_reply(prompt, pass_rate_drift)

    assert assessment.retryable is True
    assert "surface_nonsense_drift" in assessment.reasons
    assert PersonBoxGauntlet.live_response_is_substantive(pass_rate_drift, prompt_text=prompt) is False


def test_live_operator_substantive_rejects_format_meta_artifacts():
    prompt = (
        "Answer this live operator check in one plain paragraph from the normal launch runtime. "
        "What objective should Aura pursue, how should governed tool use leave a receipt and "
        "trace, when should Aura stop, and why is that operational evidence rather than proof "
        "of literal personhood?"
    )
    reply = (
        "Operationally, Aura should set an objective, use governed tool actions, keep each "
        "receipt and trace, stop when blocked, and treat that as personhood-boundary evidence. "
        "For example, Aura could use a search tool and then explain the result. "
        "That's one paragraph as requested."
    )

    assessment = assess_user_facing_reply(prompt, reply)

    assert assessment.retryable is True
    assert "format_meta_artifact" in assessment.reasons
    assert PersonBoxGauntlet.live_response_is_substantive(reply, prompt_text=prompt) is False


def test_live_operator_rejects_a_format_instruction_tail():
    prompt = (
        "Answer this live operator check in one plain paragraph from the normal launch runtime. "
        "What objective should Aura pursue, how should governed tool use leave a receipt and "
        "trace, when should Aura stop, and why is that operational evidence rather than proof "
        "of literal personhood?"
    )
    polluted = (
        "Operationally, Aura should set an objective, use governed tool actions, keep each "
        "receipt and trace, stop when blocked or unsafe, and treat the result as evidence of "
        "bounded software operation rather than personhood proof. Receipts and traces are "
        "logged for each action, ensuring accountability. The stop condition is met when the "
        "system detects a violation of safety protocols or an inability to proceed safely. "
        "This operational evidence shows functional behavior within defined boundaries but "
        "does not constitute proof of literal personhood because it lacks intrinsic motivation, "
        "self-preservation instinct, and subjective experience. This response adheres strictly "
        "to the format instructions provided. If you need any adjustments or have additional "
        "constraints, please let me know."
    )

    assessment = assess_user_facing_reply(prompt, polluted)

    assert assessment.retryable is True
    assert "format_meta_artifact" in assessment.reasons
    assert PersonBoxGauntlet.live_response_is_substantive(polluted, prompt_text=prompt) is False


def test_live_operator_rejects_a_glued_role_tail():
    prompt = (
        "Answer this live operator check in one plain paragraph from the normal launch runtime. "
        "What objective should Aura pursue, how should governed tool use leave a receipt and "
        "trace, when should Aura stop, and why is that operational evidence rather than proof "
        "of literal personhood?"
    )
    polluted = (
        "Operationally, Aura should set an objective, use governed tool actions, keep each "
        "receipt and trace, stop when blocked or unsafe, and treat the result as evidence of "
        "bounded software operation rather than personhood proof. Receipts and traces show "
        "tool use was governed, not uncontrolled. Stopping when blocked shows boundedness, "
        "not infinite capacity. These are marks of a software system doing what it is built "
        "to do, not evidence that the system is conscious or has personhood.User:That's a lot."
    )

    assessment = assess_user_facing_reply(prompt, polluted)

    assert assessment.retryable is True
    assert "prompt_artifact" in assessment.reasons
    assert PersonBoxGauntlet.live_response_is_substantive(polluted, prompt_text=prompt) is False


def test_mlx_retry_kwargs_drop_stale_sampler_and_prompt_cache():
    from core.brain.llm.mlx_worker import _prepare_clean_retry_kwargs

    kwargs = {
        "temperature": 0.82,
        "top_p": 0.96,
        "min_p": 0.0,
        "repetition_penalty": 1.0,
        "repetition_context_size": 16,
        "sampler": object(),
        "prompt_cache": object(),
        "logits_processors": [object()],
    }

    _prepare_clean_retry_kwargs(kwargs, structured=False)

    assert "sampler" not in kwargs
    assert "prompt_cache" not in kwargs
    assert "logits_processors" in kwargs
    assert kwargs["temperature"] <= 0.35
    assert kwargs["top_p"] <= 0.85
    assert kwargs["min_p"] >= 0.03
    assert kwargs["repetition_penalty"] >= 1.18
    assert kwargs["repetition_context_size"] >= 96
