"""Her operational self context goes in where the turn bears on it, part by part (Bryan, 11 November 2026).

Live: asked "Hey Aura, can you hear me okay?" in voice mode she answered with her memory level and thermal state, and
"What's two plus two?" read the whole block before "Four." The measure is the one her history reach uses.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

from core.conversation import her_operational_self as her


def _verdict(relevant: bool, measured: bool = True):
    return SimpleNamespace(relevant=relevant, measured=measured)


def test_no_message_or_no_judgement_means_the_whole_block(monkeypatch):
    import core.cognition.evidence_relevance as relevance

    assert her.what_of_herself_bears("", {"state": "x"}) is None
    monkeypatch.setattr(relevance, "assess_evidence_alignments",
                        lambda request, passages: [_verdict(False, measured=False) for _ in passages])
    assert her.what_of_herself_bears("What's two plus two?", {"state": "x", "what_i_am": "y"}) is None


def test_the_parts_the_turn_bears_on_are_named(monkeypatch):
    import core.cognition.evidence_relevance as relevance

    monkeypatch.setattr(relevance, "assess_evidence_alignments",
                        lambda request, passages: [_verdict(i == 1) for i, _ in enumerate(passages)])
    assert her.what_of_herself_bears("Tell me about yourself", {"state": "a", "what_i_am": "b", "what_i_can_do_now": "c"}) == {"what_i_am"}


def _render(monkeypatch, bears):
    import core.consciousness.unified_self as unified
    import core.conversation.chat_preflight as preflight

    state = SimpleNamespace(name="Aura", current_state=SimpleNamespace(value="awake"), current_mood="calm",
                            sense_of_agency=0.5, sense_of_presence=0.5, continuity=0.9, identity_commitments=["be honest"])

    async def get_unified_self():
        return SimpleNamespace(get_state=lambda: state)

    monkeypatch.setattr(unified, "get_unified_self", get_unified_self)
    monkeypatch.setattr(preflight, "_live_internals_summary", lambda: ["Memory: 7.0GB in use by my runtime"])
    monkeypatch.setattr(preflight, "_reference_corpus_summary", lambda objective: [])
    monkeypatch.setattr(preflight, "_live_capability_affordance_block", lambda objective="": "- a_tool: does a thing")
    monkeypatch.setattr(her, "what_of_herself_bears", lambda objective, parts: bears)
    return asyncio.run(her.inject_operational_self_context("a turn"))


def test_a_turn_that_bears_on_nothing_of_her_gets_no_block(monkeypatch):
    assert _render(monkeypatch, set()) == ""


def test_her_internals_go_in_only_when_the_turn_bears_on_how_she_is(monkeypatch):
    block = _render(monkeypatch, {"what_i_am"})
    assert "What I am:" in block and "Memory: 7.0GB" not in block and "Mood:" not in block
    block = _render(monkeypatch, {"state"})
    assert "Memory: 7.0GB" in block and "Mood: calm" in block and "What I am:" not in block


def test_a_turn_that_asks_her_to_act_gets_her_live_capabilities(monkeypatch):
    block = _render(monkeypatch, {"what_i_can_do_now"})
    assert "Current actionable affordances:" in block and "a_tool" in block


def test_when_it_cannot_be_judged_the_whole_block_goes_in(monkeypatch):
    block = _render(monkeypatch, None)
    for part in ("Mood: calm", "What I am:", "Architectural capacities", "Current actionable affordances:",
                 "Current internals (live):", "My commitments in this conversation:"):
        assert part in block, part


def test_the_block_says_what_is_so_and_tells_her_nothing_to_do(monkeypatch):
    """Bryan, 11 November 2026: the binding rules were instructions in her turns; they are out."""
    block = _render(monkeypatch, None)
    assert "(binding)" not in block and "do not claim" not in block


def test_the_chat_preflight_still_offers_the_block_by_its_old_name():
    from core.conversation import chat_preflight

    assert chat_preflight.inject_operational_self_context is her.inject_operational_self_context


def test_whether_a_turn_is_about_how_she_is_is_read_off_the_loop_and_by_what_it_is_of(monkeypatch):
    """LIVE 25 November 2026 her state, in other figures each turn, was read anew by her encoder on the loop, a second of each turn."""
    import asyncio
    import threading

    seen, on = [], []

    def bears(objective, parts):
        on.append(threading.current_thread() is threading.main_thread())
        seen.append(parts["state"])
        return set()

    monkeypatch.setattr(her, "what_of_herself_bears", bears)

    async def twice():
        for said in ("How is the basil?", "How is the basil?"):
            await her.inject_operational_self_context(said)

    asyncio.run(twice())
    assert len(set(seen)) == 1 and not any(character.isdigit() for character in seen[0]) and on == [False, False]


def test_forecast_outcomes_and_developmental_history_are_separate_evidence(monkeypatch):
    import core.ontogeny.lifetime as lifetime
    import core.runtime.service_access as services

    monkeypatch.setattr(lifetime, "last_reading", lambda: SimpleNamespace(steps=1700, era=2, novelty=0.25))
    monkeypatch.setattr(services, "resolve_self_prediction", lambda: SimpleNamespace(
        forecast_record=lambda: {
            "paired_ticks": 9,
            "channels": {"valence": {"forecast_error": 0.17, "persistence_error": 0.09}},
        },
    ))

    history = _render(monkeypatch, {"development"})
    assert "1,700 state updates carried in era 2" in history
    assert "9 paired ticks" not in history

    forecasts = _render(monkeypatch, {"forecasts"})
    assert "9 paired ticks" in forecasts and "forecast error 0.17, no-change error 0.09" in forecasts
    assert "1,700 state updates" not in forecasts


def test_development_context_reports_restored_influence_from_decision_receipts(monkeypatch):
    import core.runtime.service_access as services

    monkeypatch.setattr(services, "optional_service", lambda name: SimpleNamespace(
        reentry_decision_evidence=lambda: (3, 9),
    ))
    block = _render(monkeypatch, {"development"})
    assert "3 of 9 recent decisions in this session" in block
    assert "obligations restored from an earlier session" in block


def test_a_longitudinal_measurement_request_is_answered_with_recorded_values(monkeypatch):
    import core.cognition.evidence_relevance as relevance
    import core.language.what_she_is_asked_to_do as grammar
    import core.self.what_she_holds_over_time as perspective

    question = "What has your record shown about your perspective and your development?"
    monkeypatch.setattr(grammar, "the_questions_put_to_her", lambda text: text.split(" | "))
    monkeypatch.setattr(relevance, "assess_evidence_alignments", lambda text, _passages: [
        SimpleNamespace(measured=True, relevant=text == question, score=score)
        for score in (0.5, 0.8, 0.88)
    ])
    monkeypatch.setattr(perspective, "said_of_how_she_has_held", lambda _: ["Three of sixteen comparisons disagree."])
    monkeypatch.setattr(her, "_development_evidence", lambda: ["2,443 accumulated updates in era 1."])
    report = her.longitudinal_self_report(question)
    assert "Three of sixteen" in report and "2,443 accumulated updates" in report
    assert "Self-forecast checks" not in report
    assert her.longitudinal_self_report(question + " | What changed in the browser?") == ""


def test_operational_reads_do_not_hold_the_event_loop(monkeypatch):
    import threading

    from core.conversation import chat_preflight as preflight

    owner = threading.get_ident()
    seen = []

    def reading(name, value):
        def read(*_args):
            seen.append((name, threading.get_ident()))
            return value
        return read

    monkeypatch.setattr(her, "what_of_herself_bears", lambda *_: {"forecasts", "development", "what_i_can_do_now"})
    monkeypatch.setattr(preflight, "_reference_corpus_summary", reading("corpus", []))
    monkeypatch.setattr(her, "_forecast_evidence", reading("forecasts", ["Forecast sample"]))
    monkeypatch.setattr(her, "_development_evidence", reading("development", ["Development sample"]))
    monkeypatch.setattr(preflight, "_live_capability_affordance_block", reading("catalogue", "Current ability"))
    block = asyncio.run(her.inject_operational_self_context("A request about Aura's capability and development"))

    assert {name for name, _ in seen} == {"corpus", "forecasts", "development", "catalogue"}
    assert all(thread != owner for _, thread in seen)
    assert all(value in block for value in ("Forecast sample", "Development sample", "Current ability"))
