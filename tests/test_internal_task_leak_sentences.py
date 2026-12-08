"""A leak verdict needs structural evidence from the output protocol."""

from core.brain.llm.mlx_worker_surface_quality import _surface_quality_failure_reasons
from core.conversation.response_reliability import assess_user_facing_reply


def test_a_reply_can_describe_an_earlier_attempt_in_ordinary_conversation():
    request = "What changed when you tried again?"
    draft = (
        "My earlier attempt was rejected for missing a numeric answer. "
        "I checked the arithmetic again and found the result is 391."
    )
    assessment = assess_user_facing_reply(request, draft)
    assert "possible_internal_task_commentary" in assessment.advisory_reasons
    assert "internal_task_prompt_leak" not in assessment.reasons
    job = {"clean_user_surface_contract": True, "user_surface_validation_prompt": request}
    assert _surface_quality_failure_reasons(job, draft) == []


def test_quick_worker_gate_continues_to_protect_the_actual_channel_boundary():
    request = "How did you know?"
    job = {"clean_user_surface_contract": True, "user_surface_validation_prompt": request}
    assert "internal_task_prompt_leak" in _surface_quality_failure_reasons(
        job, "Composition continuing.</think> I checked our conversation.",
    )


def test_a_literal_protocol_example_in_code_is_not_an_open_channel():
    request = "Show the private channel terminator in inline code."
    draft = "The protocol's closing marker is `</think>`."
    assessment = assess_user_facing_reply(request, draft)
    assert "internal_task_prompt_leak" not in assessment.reasons
