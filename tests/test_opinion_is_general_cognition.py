"""A view of hers is formed by what she believes and kept in one store, and nothing tells her model whether it may
have one: until 10 December 2026 a standing disposition ("You are allowed to think things") rode every turn on which
she held nothing (core/epistemics/opinion_engine.OpinionEngine.as_held_now)."""
import asyncio

from core.knowledge.source_comprehension import (
    SourceComprehension,
    comprehend_source,
    reading_disposition,
    record_reading_opinion,
)


def test_reading_does_not_own_a_second_opinion_system():
    """Opinion formation from a reading lands in the general store."""
    import core.knowledge.source_comprehension as sc

    calls = []

    class _Engine:
        async def form_opinion(self, topic, context="", **evidence):
            calls.append((topic, context, evidence))
            return "stored"

    record = comprehend_source(
        url="https://example.com/a",
        title="A claim",
        text="Researchers say the effect is large. Everyone knows it is obvious.",
    )
    import core.runtime.service_access as sa

    real = sa.optional_service
    sa.optional_service = lambda *a, **k: _Engine()
    try:
        out = asyncio.run(record_reading_opinion(record))
    finally:
        sa.optional_service = real
    assert out == "stored"
    assert calls and calls[0][0]
    assert "Where I land:" in calls[0][1]
    # What she holds is worked out from where she lands and what bore on it, which it is handed.
    assert {"disposition", "grounds", "bore_out", "went_against"} <= set(calls[0][2])
    assert not hasattr(sc, "form_opinion"), "reading must not export its own form_opinion"


def test_from_dict_round_trips_so_a_stored_reading_still_yields_a_view():
    record = comprehend_source(
        url="https://example.com/b", title="T", text="Studies show the drug works."
    )
    again = SourceComprehension.from_dict(record.to_dict())
    assert again.claim == record.claim
    assert reading_disposition(again).disposition == reading_disposition(record).disposition


def test_unreadable_source_forms_no_opinion():
    empty = SourceComprehension(url="https://x", title="")
    assert asyncio.run(record_reading_opinion(empty)) is None


def test_the_reply_path_tells_her_model_nothing_of_whether_a_view_is_hers():
    """Asked her view with no opinion service, the reply path adds nothing: neither a permission nor a position."""
    from core.brain.inference_gate import InferenceGate

    gate = InferenceGate()
    compact = asyncio.run(
        gate._build_compact_living_mind_context("what do you think about tabs vs spaces", "api")
    )
    full = asyncio.run(
        gate._build_living_mind_context("what do you think about tabs vs spaces", "api")
    )
    for context in (compact, full):
        assert "HOLDING A VIEW" not in context and "allowed to think" not in context


def test_what_she_holds_reaches_the_reply_path_as_her_record_has_it(tmp_path, monkeypatch):
    from core.brain.inference_gate import InferenceGate
    from core.container import ServiceContainer
    from core.epistemics.opinion_engine import OpinionEngine

    engine = OpinionEngine(db_path=tmp_path / "opinions.json")
    asyncio.run(engine.form_opinion("Tabs are better than spaces", disposition="agree", bore_out=3, went_against=1))
    monkeypatch.setattr(engine, "weigh_what_was_said", lambda *_a: None)
    real_get = ServiceContainer.get
    monkeypatch.setattr(ServiceContainer, "get",
                        lambda name, default=None: engine if name == "opinion_engine" else real_get(name, default=default))
    full = asyncio.run(InferenceGate()._build_living_mind_context("Tabs are better than spaces, right?", "api"))
    assert "Held on Tabs are better than spaces, right?: Tabs are better than spaces" in full
    assert "67% (3 bore it out, 1 went against it)" in full
