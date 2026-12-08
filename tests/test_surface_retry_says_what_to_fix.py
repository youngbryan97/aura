"""Rejection details belong to the runtime trace, outside the next model input."""

from core.brain.llm.reply_previews import her_retry_continues


def test_the_retry_keeps_the_exact_admitted_prompt_with_a_chat_template():
    prompt = "<|user|>Earlier question.<|assistant|>Earlier answer.<|user|>What did you learn?"
    messages = [
        {"role": "user", "content": "Earlier question."},
        {"role": "assistant", "content": "Earlier answer."},
        {"role": "user", "content": "What did you learn?"},
    ]
    job = {"stream_user_surface": True, "surface_quality_gate_reasons": ["internal_task_prompt_leak"]}
    assert her_retry_continues(job, prompt, messages, "") == prompt


def test_voice_retry_resumes_from_checked_public_words_only():
    prompt = "<|user|>What did you learn?<|assistant|>"
    job = {"stream_user_surface": True, "prompt": prompt, "surface_quality_gate_reasons": ["prompt_artifact"]}
    public = "I reproduced the failure."
    assert her_retry_continues(job, prompt, None, public) == prompt + public
