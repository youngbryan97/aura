"""The tool loop is told what the turn has already read.

LIVE, 2026-08-20. The evidence step fetched the document the person named and
the tool loop received the objective alone — "system=0 chars, objective=137
chars" — so the model fetched it again from a URL it rebuilt from memory, got
a 400, and told the person about the failure before giving the answer.
"""

from __future__ import annotations

import inspect

from core.brain.llm.mlx_client import MLXLocalClient, _tool_loop_evidence_messages
from core.utils.injected_blocks import is_stamped_grounding


def test_only_what_a_skill_produced_is_carried() -> None:
    """The conversational scaffold belongs to the reply, not to a tool call."""
    carried = _tool_loop_evidence_messages(
        [
            {"role": "system", "content": "READ https://x: 11.7", "metadata": {"type": "skill_result"}},
            {"role": "system", "content": "persona and present moment", "metadata": {"type": "identity"}},
            {"role": "user", "content": "the request"},
        ]
    )
    assert len(carried) == 1
    assert carried[0]["role"] == "system"
    assert carried[0]["content"] == "READ https://x: 11.7"
    assert is_stamped_grounding(carried[0])


def test_a_banner_is_recognised_without_matching_metadata() -> None:
    """The gap that made this land as "evidence=0 blocks" live.

    The block reaching the payload did not carry the metadata key this filter
    was written against. The banner vocabulary is the runtime's own, and it
    already distinguishes what was read from what describes her.
    """
    carried = _tool_loop_evidence_messages(
        [
            {"role": "system", "content": "[SKILL RESULT: http_request]\n{\"temperature\": 11.8}"},
            {"role": "system", "content": "[YOUR OWN SOURCE]\nfiles she can see"},
            {"role": "system", "content": "[DIRECT RESULT]: 11.8"},
        ]
    )
    assert len(carried) == 2
    assert all("YOUR OWN SOURCE" not in message["content"] for message in carried)


def test_nothing_in_means_nothing_out() -> None:
    for value in (None, [], "a string", 7, [{"role": "system"}], [{"metadata": {}}]):
        assert _tool_loop_evidence_messages(value) == []


def test_a_large_document_is_bounded() -> None:
    from core.brain.llm.mlx_client import _TOOL_LOOP_EVIDENCE_CHARS

    carried = _tool_loop_evidence_messages(
        [
            {"role": "system", "content": "x" * 50_000, "metadata": {"type": "skill_result"}},
            {"role": "system", "content": "y" * 50_000, "metadata": {"type": "skill_result"}},
        ]
    )
    assert sum(len(m["content"]) for m in carried) <= _TOOL_LOOP_EVIDENCE_CHARS


def test_the_loop_accepts_evidence() -> None:
    assert "evidence" in inspect.signature(MLXLocalClient.think_and_act).parameters


def test_the_reply_writer_receives_the_runtime_calls_after_the_request() -> None:
    from core.brain.inference_gate_turn_serving import _her_calls_after_the_persons_message
    from core.conversation.surface_disposition import record_tool_receipt
    from core.conversation.turn_evidence_custody import bind_turn_evidence_custody

    messages = [{"role": "system", "content": "Context"}, {"role": "user", "content": "What did it read?"}]
    with bind_turn_evidence_custody(session_id="f25", turn_id="native-read"):
        record_tool_receipt(
            "local_reference_search", ok=True, action="read", observed_content="A passage returned by the library",
            as_made={"id": "runtime-1", "arguments": {"query": "library"}, "returned": "A passage returned by the library"},
        )
        augmented = _her_calls_after_the_persons_message(messages)
    assert augmented[:2] == messages
    assert augmented[2]["tool_calls"][0]["function"]["name"] == "local_reference_search"
    assert "A passage returned by the library" in augmented[3]["content"]
