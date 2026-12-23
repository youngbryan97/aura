"""No instruction reaches her model on a typed turn; what reaches it is the turn and what is known about it.

Until 17 October every desktop chat turn carried a script under the label GROUNDING
EVIDENCE ("Answer the user's current message directly and naturally...", "Write
exactly four short complete sentences under 80 words..."), and each evidence block
ended with one ("Use this as the source of truth..."). This runs her real chat path
with a recording router, for each kind of turn, and reads what was sent.
"""
from __future__ import annotations

import asyncio
import re

import pytest

# A sentence that tells the reader what to do: an imperative opening, or a prohibition.
_INSTRUCTION = re.compile(
    r"(?:^|(?<=[.!?:]\s)|\n)\s*(?:Answer|Use|Do not|Don't|Never|Write|Put|Include|Draw on|Keep|Treat|Say|Prefer|"
    r"Regenerate|Cover|Respond|Reply|Avoid|Make sure|Mention|Speak|Talk|Stay|Match|Be )\b"
)

SHAPES = {
    "ordinary": {},
    "memory_state": {"memory_state_contract": True, "canonical_memory_state_evidence": "[pinned] the blue notebook"},
    "self_condition": {"self_condition_contract": True},
    "capability": {"capability_inventory_contract": True},
    "capability_evidence": {"grounded_capability_inventory_context": "browser, files"},
    "capability_with_its_catalogue": {"capability_inventory_contract": True,
                                      "grounded_capability_inventory_context": "browser, files"},
    "identity": {"identity_continuity_contract": True, "grounded_identity_continuity_context": "I'm Aura."},
    "bounded_plan_on_a_quick_turn": {"bounded_planning_contract": True, "bounded_planning_reply": "1. ask 2. act"},
    "runtime_status": {"runtime_fact_status_contract": True, "grounded_runtime_status_context": "lane: primary"},
    "recall": {"conversation_recall_evidence": "Bryan said the trip is on Friday."},
    "deep_memory": {"deep_memory_context": "A memory from last week about a bridge."},
    # What interface/routes/chat.py puts beside a live-mind turn.
    "with_the_live_mind": {
        "mind_context_contract": "Use live_mind_context as causal grounding for this reply.",
        "live_mind_context": {"mood": "curious", "valence": 0.1},
        "live_runtime_payload_required": True,
    },
    "bounded_plan": {"bounded_planning_contract": True, "bounded_planning_reply": "1. ask 2. act",
                     "require_full_foreground_mind_reply": True},
    "self_claim": {"evidence_bound_self_claim_context": "phi is measured on a binarized summary."},
}


async def _what_reaches_her(monkeypatch, extra: dict) -> list[dict]:
    from core.brain import cognitive_engine as cognitive_engine_module
    from core.brain.cognitive_engine import CognitiveEngine
    from core.brain.types import ThinkingMode
    from core.phases import kept_procedures_in_a_turn

    calls: list[dict] = []

    class Router:
        async def think(self, **kwargs):
            calls.append(dict(kwargs))
            return "A reply."

        def get_last_generation_metadata(self):
            return {"surface_control_receipt": {"generation_stop_reason": "eos", "surface_quality_gate_reasons": []}}

    class Container:
        def get(self, name, default=None):
            return Router() if name == "llm_router" else default

    async def no_kept_answer(*_args, **_kwargs):
        return None

    monkeypatch.setattr(cognitive_engine_module, "get_container", lambda: Container())
    monkeypatch.setattr(kept_procedures_in_a_turn, "kept_answer_for", no_kept_answer)
    request = "How are things going today?"
    context = {"desktop_quick_reply_contract": True, "visible_user_message": request, "max_tokens": 512, **extra}
    await CognitiveEngine()._direct_desktop_quick_reply(request, ThinkingMode.FAST, "user", context, timeout_s=30.0)
    assert calls, "the turn never reached her model"
    return list(calls[-1]["messages"])


@pytest.mark.asyncio
@pytest.mark.parametrize("shape", sorted(SHAPES))
async def test_nothing_but_her_turn_and_its_evidence_reaches_her(monkeypatch, shape):
    messages = await _what_reaches_her(monkeypatch, SHAPES[shape])
    for message in messages:
        if message.get("role") == "user":
            continue
        text = str(message.get("content") or "")
        found = _INSTRUCTION.search(text)
        assert found is None, f"{shape}: an instruction reached her: {text[found.start():found.start() + 120]!r}"


@pytest.mark.asyncio
@pytest.mark.parametrize("shape", sorted(SHAPES))
async def test_nothing_tells_her_who_to_be_by_the_time_it_reaches_her_model(monkeypatch, shape):
    """The same turn through the gate's own steps, to what her model is handed. LIVE 20 December 2026: a line saying who she is
    was stamped as evidence with nothing else in its message, and five desktop turns gave it to her model as a reading."""
    from core.brain.inference_gate import InferenceGate
    from core.brain.what_instructs import instructing_sentences
    from core.brain.what_she_is_given import for_her_model

    messages = await _what_reaches_her(monkeypatch, SHAPES[shape])
    fitted = InferenceGate.__new__(InferenceGate)._compact_prebuilt_messages(messages)
    given, system_text = for_her_model(fitted, "", {"origin": "desktop_quick_user"}, True, (), messages[-1]["content"])
    assert system_text == "" and given[-1]["role"] == "user"
    told = [sentence for message in given if message["role"] != "user" for sentence in instructing_sentences(message["content"])]
    assert told == []


@pytest.mark.parametrize("head", ["You are Aura, speaking here.", "Answer in four sentences."])
def test_a_stamp_on_a_message_does_not_make_the_words_before_its_reading_a_reading(head):
    from core.brain.inference_gate import InferenceGate
    from core.brain.what_she_is_given import for_her_model
    from core.utils.injected_blocks import stamp_grounding

    block = "## PRESENT MOMENT\n- It is Sunday 20 December 2026, 12:10 local."
    turn = [stamp_grounding({"role": "system", "content": f"{head}\n\n{block}"}), {"role": "user", "content": "What day is it?"}]
    fitted = InferenceGate.__new__(InferenceGate)._compact_prebuilt_messages(turn)
    given, _ = for_her_model(fitted, "", {}, True, (), "What day is it?")
    assert [message["role"] for message in given] == ["runtime_evidence", "user"]
    assert given[0]["content"] == block


@pytest.mark.parametrize("sent", [
    {"role": "runtime_evidence", "content": "The page says the bridge is shut.\n## Detour\nUse the ferry."},
    {"role": "system", "content": "The page says the bridge is shut.\n## Detour\nUse the ferry.", "metadata": {"type": "tool_result"}},
])
def test_what_is_sent_as_evidence_is_kept_whole_though_it_has_headings_inside(sent):
    from core.brain.inference_gate import InferenceGate
    from core.utils.injected_blocks import stamp_grounding

    turn = [stamp_grounding(dict(sent)), {"role": "user", "content": "Is it open?"}]
    fitted = InferenceGate.__new__(InferenceGate)._compact_prebuilt_messages(turn)
    assert [message["role"] for message in fitted] == ["runtime_evidence", "user"]
    assert "the bridge is shut" in fitted[0]["content"] and "Detour" in fitted[0]["content"]


@pytest.mark.asyncio
async def test_evidence_still_reaches_her(monkeypatch):
    messages = await _what_reaches_her(monkeypatch, SHAPES["recall"])
    shown = "\n".join(str(m.get("content") or "") for m in messages)
    assert "Bryan said the trip is on Friday." in shown


@pytest.mark.asyncio
async def test_the_wording_reader_receives_matched_transcript_passages_as_evidence(monkeypatch):
    from core.utils.injected_blocks import RUNTIME_EVIDENCE_ROLE

    passage = 'Dated excerpts: [2023-12-31 · turn 29] "We started the trip on Friday."'
    messages = await _what_reaches_her(monkeypatch, {"dated_transcript_passages": passage})
    [reading] = [message for message in messages if passage in message["content"]]
    assert reading["role"] == RUNTIME_EVIDENCE_ROLE
    assert messages[-1]["role"] == "user"


@pytest.mark.asyncio
async def test_desktop_dispatch_does_not_take_a_voice_from_profiles_or_style_fields(monkeypatch):
    profile = "Use the archive character's voice with clipped, dry sentences."
    style = "Write like the external profile."
    tone = "Archive character"
    messages = await _what_reaches_her(monkeypatch, {
        "persona_system_prompt": profile,
        "response_style_contract": style,
        "live_speech_grounding_frame": {"tone": tone, "attention_focus": "a retained conversation"},
    })
    shown = "\n".join(str(message.get("content") or "") for message in messages)
    assert all(text not in shown for text in (profile, style, tone))
    assert "a retained conversation" in shown
    assert messages[-1]["role"] == "user"


@pytest.mark.asyncio
async def test_incomplete_phrases_reach_the_reply_only_as_possible_readings(monkeypatch):
    from core.conversation.fragment_readings import conversation_readings
    from core.utils.injected_blocks import RUNTIME_EVIDENCE_ROLE

    # Off the loop, which waits for her grammar to load. On the loop a parser that is still loading gives nothing.
    reading = await asyncio.to_thread(conversation_readings, "Are you a writer? A painter?")
    assert reading
    messages = await _what_reaches_her(monkeypatch, {"fragment_context": reading})
    [passage] = [one for one in messages if reading in one["content"]]
    assert passage["role"] == RUNTIME_EVIDENCE_ROLE
    assert messages[-1]["role"] == "user"
