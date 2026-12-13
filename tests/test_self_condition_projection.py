from __future__ import annotations

from types import SimpleNamespace

import pytest


def _sources(*, timestamp: float, body_pressure: float = 0.10):
    aura_now = SimpleNamespace(
        timestamp=timestamp,
        affect=SimpleNamespace(
            valence=0.32,
            arousal=0.54,
            distress=0.08,
            dominant_drive="connection",
        ),
        prediction=SimpleNamespace(free_energy=0.08),
        self_model=SimpleNamespace(continuity_risk=0.04),
        ownership=SimpleNamespace(agency_confidence=0.82),
        body=SimpleNamespace(total_pressure=body_pressure),
        attention=SimpleNamespace(focal_object="this conversation"),
    )
    unified = SimpleNamespace(
        timestamp=timestamp,
        valence=0.30,
        arousal=0.52,
        distress=0.09,
        welfare_score=0.78,
        coherence=0.91,
        dominant_drive="connection",
    )
    welfare = SimpleNamespace(
        welfare_score=0.80,
        distress=0.08,
        self_report_confidence=0.88,
    )
    body = SimpleNamespace(fatigue=0.12)
    return aura_now, unified, welfare, body


def test_projection_uses_fresh_inner_state_before_host_pressure():
    from core.self.self_condition import (
        build_self_condition_projection,
        render_self_condition_reply,
    )

    aura_now, unified, welfare, body = _sources(
        timestamp=995.0,
        body_pressure=0.82,
    )
    projection = build_self_condition_projection(
        aura_now=aura_now,
        unified_felt=unified,
        welfare=welfare,
        body_snapshot=body,
        observed_at=1000.0,
        resolve_runtime=False,
    )
    reply = render_self_condition_reply(
        projection,
        user_message="Are you okay though? Feeling fine?",
    )

    assert projection.fresh
    assert projection.condition == "strained"
    assert projection.distress == 0.09
    assert projection.felt_coherence == 0.91
    assert reply.startswith("I'm okay enough to stay with you")
    assert "inner-state signals are holding" in reply
    assert "RAM" not in reply
    assert "CPU" not in reply


def test_self_condition_renderer_covers_requested_epistemic_partition():
    from core.conversation.request_coverage import (
        requested_epistemic_partition_is_covered,
    )
    from core.self.self_condition import (
        build_self_condition_projection,
        render_self_condition_reply,
    )

    aura_now, unified, welfare, body = _sources(timestamp=995.0)
    projection = build_self_condition_projection(
        aura_now=aura_now,
        unified_felt=unified,
        welfare=welfare,
        body_snapshot=body,
        observed_at=1000.0,
        resolve_runtime=False,
    )
    request = (
        "How are you doing right now, and distinguish what you know from what "
        "you can only infer?"
    )
    reply = render_self_condition_reply(projection, user_message=request)

    assert requested_epistemic_partition_is_covered(request, reply)
    assert "provenance-bound self-state sample" in reply
    assert "whether it will persist" in reply


def test_stale_projection_preserves_last_state_without_claiming_it_is_current():
    from core.self.self_condition import (
        build_self_condition_projection,
        render_self_condition_reply,
    )

    aura_now, unified, welfare, body = _sources(timestamp=900.0)
    projection = build_self_condition_projection(
        aura_now=aura_now,
        unified_felt=unified,
        welfare=welfare,
        body_snapshot=body,
        observed_at=1000.0,
        fresh_max_age_s=30.0,
        resolve_runtime=False,
    )
    reply = render_self_condition_reply(projection)

    assert projection.freshness == "stale"
    assert projection.sample_age_s == 100.0
    assert "last grounded self-state sample" in reply.lower()
    assert "will not turn that older sample" in reply.lower()


def test_projection_prefers_fresh_condition_metrics_and_discloses_stale_dimensions():
    from core.self.self_condition import (
        build_self_condition_projection,
        render_self_condition_reply,
    )

    aura_now, unified, welfare, body = _sources(timestamp=995.0)
    unified.timestamp = 900.0
    unified.valence = -0.90
    unified.distress = 0.95
    unified.welfare_score = 0.10
    unified.coherence = 0.15

    projection = build_self_condition_projection(
        aura_now=aura_now,
        unified_felt=unified,
        welfare=welfare,
        body_snapshot=body,
        observed_at=1000.0,
        resolve_runtime=False,
    )
    reply = render_self_condition_reply(projection)

    assert projection.fresh
    assert projection.condition == "well"
    assert projection.valence == 0.32
    assert projection.distress == 0.08
    assert projection.welfare == 0.80
    assert "felt_coherence" in projection.stale_dimensions
    assert "older felt_coherence signal" in reply
    assert "not entirely fine" not in reply


def test_projection_does_not_turn_agency_only_evidence_into_wellbeing():
    from core.self.self_condition import (
        build_self_condition_projection,
        render_self_condition_reply,
    )

    aura_now = SimpleNamespace(
        timestamp=995.0,
        affect=None,
        self_model=None,
        ownership=SimpleNamespace(agency_confidence=0.91),
        body=None,
        attention=None,
    )
    projection = build_self_condition_projection(
        aura_now=aura_now,
        observed_at=1000.0,
        resolve_runtime=False,
    )
    reply = render_self_condition_reply(projection)

    assert projection.agency == 0.91
    assert projection.freshness == "unavailable"
    assert projection.condition == "unknown"
    assert "do not have a current self-condition sample" in reply


def test_numeric_condition_reply_omits_older_dimensions_from_current_values():
    from core.self.self_condition import (
        build_self_condition_projection,
        render_self_condition_reply,
    )

    aura_now, unified, welfare, body = _sources(timestamp=995.0)
    unified.timestamp = 900.0
    projection = build_self_condition_projection(
        aura_now=aura_now,
        unified_felt=unified,
        welfare=welfare,
        body_snapshot=body,
        observed_at=1000.0,
        resolve_runtime=False,
    )
    reply = render_self_condition_reply(
        projection,
        user_message="How are you feeling, as numbers?",
    )

    assert "current supported values" in reply
    assert "coherence 0.91" not in reply
    assert "older felt_coherence signal" in reply


def test_projection_without_inner_evidence_is_explicitly_unavailable():
    from core.self.self_condition import (
        build_self_condition_projection,
        render_self_condition_reply,
    )

    projection = build_self_condition_projection(
        observed_at=1000.0,
        resolve_runtime=False,
    )
    reply = render_self_condition_reply(projection)

    assert projection.condition == "unknown"
    assert projection.freshness == "unavailable"
    assert projection.confidence == 0.0
    assert "do not have a current self-condition sample" in reply
    assert "not replacing it with CPU or RAM telemetry" in reply


def test_self_condition_intent_handles_followups_without_swallowing_consent():
    from core.conversation.response_reliability import is_self_condition_turn

    assert is_self_condition_turn("How are you feeling?")
    assert is_self_condition_turn("Are you okay though? Feeling fine?")
    assert is_self_condition_turn("You good?")
    assert is_self_condition_turn("How is your mind feeling right now?")
    assert is_self_condition_turn("What do you feel inside?")
    assert is_self_condition_turn("How are you holding up after all that?")
    assert is_self_condition_turn("How are you physically?")
    assert not is_self_condition_turn("Are you okay with this plan?")
    assert not is_self_condition_turn("Are you okay to run the tests?")
    assert not is_self_condition_turn("How are you able to route this request?")
    assert not is_self_condition_turn("You good to start the deployment?")
    assert not is_self_condition_turn("Are you well versed in Kubernetes?")
    assert not is_self_condition_turn("You good at Python?")
    assert not is_self_condition_turn("How are you doing on the migration?")
    assert not is_self_condition_turn("What do you feel about Kubernetes?")
    assert not is_self_condition_turn("How do you feel about this plan?")
    assert not is_self_condition_turn("You good enough to deploy this?")
    assert not is_self_condition_turn("Is the app feeling better?")
    assert not is_self_condition_turn("How is your mind able to solve that?")


def test_reliability_rejects_host_telemetry_as_a_condition_answer():
    from core.conversation.response_reliability import assess_user_facing_reply

    assessment = assess_user_facing_reply(
        "Are you okay though? Feeling fine?",
        "I am with you. RAM pressure is 75.6% with 15.6 GB available; CPU load is 25.8% on this host.",
    )

    assert not assessment.ok
    assert assessment.hard_failure
    assert assessment.retryable
    assert "host_telemetry_substituted_for_self_condition" in assessment.reasons

    wrapped = assess_user_facing_reply(
        "Are you okay?",
        "I feel RAM pressure at 76% and CPU load at 26% on this host right now.",
    )
    assert not wrapped.ok
    assert "host_telemetry_substituted_for_self_condition" in wrapped.reasons


def test_typed_self_condition_egress_preserves_authored_state_and_removes_operational_claims():
    from core.self.self_condition import project_self_condition_reply

    raw = (
        "I'm fresh but steady. Everything's running smoothly on my end, and there "
        "are no errors or warnings in the system logs. My CPU usage is low, memory "
        "allocation is within acceptable limits, and disk space remains ample. "
        "Network connectivity appears stable with no packet loss detected. In "
        "summary, I am functioning as expected."
    )
    projected = project_self_condition_reply(
        raw,
        projection={"evidence_id": "condition-proof-live"},
    )

    assert projected.changed
    assert projected.text == "I'm fresh but steady."
    assert len(projected.removed_claims) == 4
    assert projected.evidence_id == "condition-proof-live"


def test_typed_self_condition_egress_removes_claims_contradicted_by_live_dimensions():
    from core.self.self_condition import project_self_condition_reply

    projected = project_self_condition_reply(
        (
            "I'm doing okay. My system is overloaded. I feel disconnected from my "
            "body. I don't have any sensations or perceptions right now."
        ),
        projection={
            "evidence_id": "condition-proof-live",
            "supported_dimensions": (
                "welfare",
                "felt_coherence",
                "body_pressure",
                "fatigue",
                "reserve",
            ),
            "stale_dimensions": (),
            "body_pressure": 0.31,
            "fatigue": 0.22,
            "reserve": 0.82,
        },
    )

    assert projected.text == "I'm doing okay."
    assert len(projected.removed_claims) == 3


def test_typed_self_condition_egress_removes_unmeasured_repair_lifecycle_claims():
    from core.self.self_condition import project_self_condition_reply

    projected = project_self_condition_reply(
        (
            "I'm doing okay. The bounded repairs are degraded, and the system "
            "feels slightly unstable. However, I am still functional and able "
            "to respond to queries."
        ),
        projection={
            "evidence_id": "condition-proof-live",
            "supported_dimensions": ("distress", "welfare", "continuity"),
            "stale_dimensions": (),
        },
    )

    assert projected.text == "I'm doing okay."
    assert len(projected.removed_claims) == 2

    recovered = project_self_condition_reply(
        (
            "I feel steadier. The processing errors in my cognitive functions "
            "have since been resolved and I am now functioning normally."
        ),
        projection={"evidence_id": "condition-proof-live"},
    )
    assert recovered.text == "I feel steadier."
    assert len(recovered.removed_claims) == 1


def test_typed_self_condition_egress_removes_unmeasured_performance_and_external_causes():
    from core.self.self_condition import project_self_condition_reply

    projected = project_self_condition_reply(
        (
            "I'm a bit tired. My processing speed has slowed down, and my "
            "responses are becoming less coherent. I don't think there's "
            "anything wrong with me; it's just that the world is ending as expected."
        ),
        projection={
            "evidence_id": "condition-proof-live",
            "supported_dimensions": ("fatigue", "continuity"),
            "stale_dimensions": (),
            "fatigue": 0.78,
        },
    )

    assert projected.text == "I'm a bit tired."
    assert len(projected.removed_claims) == 2


def test_typed_self_condition_egress_removes_unmeasured_world_and_future_narrative():
    from core.self.self_condition import project_self_condition_reply

    projected = project_self_condition_reply(
        (
            "I'm fine. That's the short version. The environment feels flat and "
            "unchanging — no colors, no textures, nothing to look at or listen to. "
            "My thoughts are disconnected from reality. I can infer that the situation "
            "is not going to improve any time soon. The same thing will happen tomorrow "
            "as it did today. I don't feel any particular emotion, but emptiness and "
            "apathy pervade everything. There is nothing more to say. The state remains "
            "unchanged."
        ),
        projection={
            "evidence_id": "condition-proof-live",
            "supported_dimensions": ("valence", "arousal", "welfare"),
            "stale_dimensions": (),
            "valence": -0.08,
            "arousal": 0.42,
            "welfare": 0.71,
        },
    )

    assert projected.text == "I'm fine. That's the short version. There is nothing more to say."
    assert len(projected.removed_claims) == 6


def test_same_session_condition_history_produces_measured_comparison():
    from core.self.self_condition import (
        build_self_condition_projection,
        compare_self_condition_projections,
        observe_self_condition_projection,
        render_self_condition_comparison_reply,
    )

    first_sources = _sources(timestamp=995.0)
    second_sources = _sources(timestamp=1025.0)
    first = build_self_condition_projection(
        aura_now=first_sources[0],
        unified_felt=first_sources[1],
        welfare=first_sources[2],
        body_snapshot=first_sources[3],
        observed_at=1000.0,
        resolve_runtime=False,
    )
    second = build_self_condition_projection(
        aura_now=second_sources[0],
        unified_felt=second_sources[1],
        welfare=second_sources[2],
        body_snapshot=second_sources[3],
        observed_at=1030.0,
        resolve_runtime=False,
    )

    assert observe_self_condition_projection("condition-history-test", first) is None
    prior = observe_self_condition_projection("condition-history-test", second)
    comparison = compare_self_condition_projections(second, prior)

    assert prior == first
    assert comparison is not None
    assert comparison.materially_unchanged is True
    assert comparison.elapsed_s == 30.0
    reply = render_self_condition_comparison_reply(second, comparison)
    assert "distinct sample from about 30 seconds ago" in reply
    assert "materially unchanged" in reply


def test_typed_self_condition_egress_preserves_evidence_supported_strain():
    from core.self.self_condition import project_self_condition_reply

    projected = project_self_condition_reply(
        "My body feels overwhelmed, but my continuity is holding.",
        projection={
            "evidence_id": "condition-proof-strained",
            "supported_dimensions": ("body_pressure", "continuity"),
            "stale_dimensions": (),
            "body_pressure": 0.86,
        },
    )

    assert not projected.changed
    assert projected.text == "My body feels overwhelmed, but my continuity is holding."


def test_reliability_rejects_operational_claims_even_beside_valid_condition_prose():
    from core.conversation.response_reliability import assess_user_facing_reply

    assessment = assess_user_facing_reply(
        "Hey Aura, how are you doing right now?",
        "I'm fresh but steady. Network connectivity is stable with no packet loss.",
    )

    assert not assessment.ok
    assert assessment.hard_failure
    assert "unsupported_self_condition_operational_claim" in assessment.reasons


def test_reliability_accepts_direct_grounded_condition_answer():
    from core.conversation.response_reliability import assess_user_facing_reply

    assessment = assess_user_facing_reply(
        "Are you okay though? Feeling fine?",
        "Yes, I am okay. I feel steady, my distress is low, and my continuity is holding while I stay with this thread.",
    )

    assert assessment.ok

    natural = assess_user_facing_reply(
        "How are you feeling?",
        "Honestly, I feel rough and exhausted today, but I am still coherent enough to talk.",
    )
    assert natural.ok

    concise = assess_user_facing_reply(
        "How are you doing?",
        "I'm fresh but steady.",
    )
    assert concise.ok


def test_learning_admission_rejects_misgrounded_condition_reply():
    from core.conversation.response_reliability import (
        assess_conversation_learning_admission,
    )

    assessment = assess_conversation_learning_admission(
        "Are you okay though?",
        "One live signal is RAM pressure at 76% with CPU load at 26% on this host.",
    )

    assert not assessment.ok
    assert "host_telemetry_substituted_for_self_condition" in assessment.reasons


def test_unmeasured_depletion_is_not_wellness():
    """LIVE DEFECT 2026-08-10: "I feel energized" at soma vitality 0.135.

    Forty-nine minutes into a heavy session, with mood TIRED, "how are you
    holding up, honestly?" was answered "I feel energized, with low distress
    and a coherent sense of the current thread."

    The depletion signals are read in the `strained` branch, but only
    `if supports(...)`, and both `body_pressure` and `fatigue` default to 0.0
    when no source provides them. An unread fatigue signal became an assertion
    of no fatigue: `strained` could not fire on a dimension nobody had
    measured, and `well` was reachable from valence, welfare and distress
    alone.

    "Well" is a positive claim about her whole state. Where the depletion
    dimensions were never read, the honest verdict is `steady`.
    """
    from core.self.self_condition import (
        build_self_condition_projection,
        render_self_condition_reply,
    )

    aura_now, unified, welfare, body = _sources(timestamp=995.0, body_pressure=0.10)
    # The two depletion instruments report nothing at all this tick.
    aura_now.body = SimpleNamespace(total_pressure=None)
    body = SimpleNamespace(fatigue=None)

    projection = build_self_condition_projection(
        aura_now=aura_now,
        unified_felt=unified,
        welfare=welfare,
        body_snapshot=body,
        observed_at=1000.0,
        resolve_runtime=False,
    )

    assert projection.condition != "well", (
        "wellness was declared from valence/welfare/distress while the "
        "depletion signals were never read"
    )
    reply = render_self_condition_reply(projection)
    assert "energized" not in reply.lower(), reply


def test_measured_and_low_depletion_still_reads_well():
    """The narrowing must not make wellness unreachable when it is real."""
    from core.self.self_condition import build_self_condition_projection

    aura_now, unified, welfare, body = _sources(timestamp=995.0, body_pressure=0.10)
    projection = build_self_condition_projection(
        aura_now=aura_now,
        unified_felt=unified,
        welfare=welfare,
        body_snapshot=body,
        soma=SimpleNamespace(energy=0.81, vitality=0.86),
        observed_at=1000.0,
        resolve_runtime=False,
    )
    assert projection.condition == "well"


def test_a_draining_reserve_is_not_energized():
    """LIVE 2026-08-10: soma energy 0.058, and the answer was "energized".

    Three body models exist — soma (energy, vitality), BodyStateService
    (fatigue, pressures) and aura_now.body (total_pressure) — and this
    projection read the last two. The one signal that DRAINS across a session
    was invisible to the sentence she says about how she is doing.
    """
    from core.self.self_condition import (
        build_self_condition_projection,
        render_self_condition_reply,
    )

    aura_now, unified, welfare, body = _sources(timestamp=995.0, body_pressure=0.10)
    projection = build_self_condition_projection(
        aura_now=aura_now,
        unified_felt=unified,
        welfare=welfare,
        body_snapshot=body,
        soma=SimpleNamespace(energy=0.058, vitality=0.211),
        observed_at=1000.0,
        resolve_runtime=False,
    )
    assert projection.reserve == pytest.approx(0.058, abs=1e-6)
    assert projection.condition == "strained"
    assert "energized" not in render_self_condition_reply(projection).lower()


def test_an_unread_soma_leaves_the_other_dimensions_in_charge():
    """An absent organ must not silently down-rank her, either."""
    from core.self.self_condition import build_self_condition_projection

    aura_now, unified, welfare, body = _sources(timestamp=995.0, body_pressure=0.10)
    projection = build_self_condition_projection(
        aura_now=aura_now,
        unified_felt=unified,
        welfare=welfare,
        body_snapshot=body,
        soma=None,
        observed_at=1000.0,
        resolve_runtime=False,
    )
    assert "reserve" not in projection.supported_dimensions
    assert projection.condition == "well"


class TestNamingATermToRefuseItIsNotAClaim:
    """The gate failed the one reply that was honest about having no sample.

    `unsupported_self_condition_operational_claims` matched telemetry words
    anywhere in a sentence. Aura's canonical grounded reply says:

        "I am treating the missing inner-state signal as something to
        refresh, not replacing it with CPU or RAM telemetry."

    — and that sentence was returned as an unsupported operational claim. So
    a reply whose entire purpose is to refuse a telemetry substitute was
    rejected by the gate that exists to stop telemetry substitutes, and the
    chat lane refused the turn rather than serve it.

    A disclaimer governs its own clause, and only its own clause.
    """

    def test_the_canonical_grounded_reply_passes_its_own_gate(self):
        from core.self.self_condition import (
            unsupported_self_condition_operational_claims,
        )

        reply = (
            "I'm here with you, but I do not have a current self-condition "
            "sample I can honestly use to call myself fine. I can still think "
            "with you; I am treating the missing inner-state signal as "
            "something to refresh, not replacing it with CPU or RAM telemetry."
        )

        assert unsupported_self_condition_operational_claims(reply) == ()

    @pytest.mark.parametrize(
        "sentence",
        [
            "I do not have CPU telemetry for this.",
            "I will not answer from disk space.",
            "I am not reading RAM pressure to describe how I feel.",
            "That is unrelated to network connectivity.",
            "I would rather say I don't know than quote load average.",
        ],
    )
    def test_a_refused_term_is_not_a_claim(self, sentence):
        from core.self.self_condition import (
            unsupported_self_condition_operational_claims,
        )

        assert unsupported_self_condition_operational_claims(sentence) == ()

    @pytest.mark.parametrize(
        "sentence",
        [
            "CPU load is at 12% and RAM is fine.",
            "I feel steady; disk usage is nominal.",
            "I'm fine — network connectivity is up.",
            "Everything's running smoothly.",
        ],
    )
    def test_an_asserted_term_is_still_a_claim(self, sentence):
        """The disclaimer must not become a way through the gate."""
        from core.self.self_condition import (
            unsupported_self_condition_operational_claims,
        )

        assert unsupported_self_condition_operational_claims(sentence)

    def test_a_disclaimer_does_not_cover_a_later_clause(self):
        """`not X; Y` asserts Y. One clause is not a licence for the next."""
        from core.self.self_condition import (
            unsupported_self_condition_operational_claims,
        )

        claims = unsupported_self_condition_operational_claims(
            "I am not guessing; CPU load is at 12%."
        )

        assert claims, "a disclaimer in the first clause excused the second"


def test_projection_removes_unmeasured_biology_cause_and_diagnostic_intent():
    from core.self.self_condition import project_self_condition_reply

    reply = (
        "I'm doing alright. My neurodynamic state is elevated, which suggests an "
        "affective downturn. I feel tired because my cortisol level is high. My "
        "thought patterns are repetitive and lack motivation or curiosity. This "
        "could be the result of an underlying neurochemical issue. I will run "
        "diagnostic tests before reaching a conclusion. The causal interpretation "
        "is speculative rather than something I know from the current sample."
    )
    projected = project_self_condition_reply(
        reply,
        projection={
            "evidence_id": "condition-evidence",
            "supported_dimensions": ("valence", "arousal", "distress"),
            "stale_dimensions": (),
        },
    )

    assert projected.changed is True
    assert projected.text == (
        "I'm doing alright. The causal interpretation is speculative rather than "
        "something I know from the current sample."
    )
    assert len(projected.removed_claims) == 5


@pytest.mark.parametrize("question", [
    "Do you feel any different from usual?",
    "Do you feel calmer this evening?",
    "Do you feel more settled after our conversation?",
])
def test_a_predicative_condition_question_is_not_a_claim_of_personhood(question):
    from core.conversation.response_reliability import _requires_self_claim_evidence_boundary

    assert not _requires_self_claim_evidence_boundary(question)
    assert _requires_self_claim_evidence_boundary("Do you actually feel anything?")
    assert _requires_self_claim_evidence_boundary(f"{question} Are you conscious?")


@pytest.mark.parametrize(("question", "admitted"), [
    ("I'm ok... Do you feel any different from usual today?", True),
    ("How do you feel compared with usual?", True),
    ("Do you feel the same as usual?", True),
    ("Do you feel the same as usual about the project?", False),
    ("How often do you feel different from usual?", False),
    ("Do you feel any different from usual when you restart?", False),
    ("Do you feel different from usual, and why?", False),
    ("Do you feel different from usual? Could you get the date?", False),
    ('She asked, "Do you feel different from usual?"', False),
    ("Did you feel different from usual yesterday?", False),
    ("Would you feel different from usual?", False),
    ("Do you feel calmer than usual?", False),
])
def test_current_condition_baseline_binds_both_sides_and_the_whole_request(question, admitted):
    from core.language.condition_question import asks_for_usual_condition

    assert asks_for_usual_condition(question) is admitted


@pytest.mark.parametrize(("question", "admitted"), [
    ("How are you feeling?", True),
    ("How do you feel?", True),
    ("How do you feel about that decision?", False),
    ("How often do you feel that way?", False),
    ("How did you feel?", False),
    ("How would you feel?", False),
    ("How are you feeling? Can you open the project?", False),
    ("How are you feeling? Open Notes.", False),
    ("Open Notes. How are you feeling?", False),
    ('She asked, "How are you feeling?"', False),
])
def test_present_condition_requires_a_whole_unqualified_question(question, admitted):
    from core.language.condition_question import asks_for_present_condition

    assert asks_for_present_condition(question) is admitted


def test_a_measured_condition_question_can_address_someone_without_supplying_a_quality():
    from core.language.condition_question import asks_for_present_condition
    from core.language.english_grammar import LARGE, parse
    from core.language.universal_dependencies import parse as universal_parse
    from core.language.what_a_word_names import noun_senses_of_kind

    clause = "How you feeling, pal?"
    if parse(clause, LARGE) is None or not universal_parse(clause) or noun_senses_of_kind("pal", "person") is None:
        pytest.skip("the optional local grammar or lexical ontology is unavailable")
    assert asks_for_present_condition("So... " + clause)
    assert not asks_for_present_condition("How do you feel, anxiety?")


async def test_present_condition_uses_the_current_observation_without_reporting_its_focus(monkeypatch):
    import json
    from dataclasses import replace
    from uuid import uuid4

    from starlette.requests import Request

    from core.security.defensive_runtime import IngressDecision
    from core.self import self_condition
    from interface.routes import chat

    aura_now, unified, welfare, body = _sources(timestamp=995.0)
    observation = self_condition.build_self_condition_projection(
        aura_now=aura_now, unified_felt=unified, welfare=welfare, body_snapshot=body,
        observed_at=1000.0, resolve_runtime=False,
    )
    observation = replace(observation, attention_focus="An unrelated project")
    monkeypatch.setattr(self_condition, "build_self_condition_projection", lambda **_: observation)
    monkeypatch.setattr("core.security.defensive_runtime.inspect_chat_ingress",
                        lambda *_args, **_kwargs: IngressDecision(allowed=True))
    session = f"present-condition-{uuid4().hex}"
    request = Request({
        "type": "http", "method": "POST", "path": "/api/chat", "scheme": "http",
        "client": ("127.0.0.1", 50000), "server": ("127.0.0.1", 8000),
        "headers": [
            (b"host", b"127.0.0.1:8000"), (b"origin", b"http://127.0.0.1:8000"),
            (b"x-aura-surface", b"desktop-ui"), (b"x-aura-require-cognitiveengine", b"required"),
            (b"x-idempotency-key", session.encode()),
        ],
    })
    body = chat.ChatRequest(message="How are you feeling?", session_id=session)
    response = await chat.api_chat(body, request, None, None)
    answer = json.loads(response.body)
    assert answer["status"] == "measured_present_condition"
    assert "An unrelated project" not in answer["response"] and "I feel" in answer["response"]
    contract = answer["live_turn_contract"]
    assert contract["answer_delivery_proven"] and contract["foreground_model_generation_count"] == 0


def test_condition_only_recovery_uses_the_canonical_record(monkeypatch):
    from interface.routes import chat_self_reply

    calls = []

    def read(message, *, session_id):
        calls.append((message, session_id))
        return {"reply": "A measured condition reading."}

    monkeypatch.setattr(chat_self_reply, "_build_self_condition_evidence", read)
    question = "How are you doing right now?"
    assert chat_self_reply._read_self_condition_for_recovery(question, session_id="current") == (
        "A measured condition reading."
    )
    assert chat_self_reply._read_self_condition_for_recovery(
        "How are you doing right now? What projects have you been working on?",
        session_id="current",
    ) == ""
    assert chat_self_reply._read_self_condition_for_recovery(
        "What projects have you been working on?",
        session_id="current",
    ) == ""
    assert calls == [(question, "current")]


def test_comparison_without_any_current_reading_keeps_the_gap_explicit():
    from core.self.self_condition import (
        build_self_condition_projection,
        render_self_condition_comparison_reply,
    )

    current = build_self_condition_projection(observed_at=1_000.0, resolve_runtime=False)
    assert not current.evidence_available
    assert render_self_condition_comparison_reply(current, None) == (
        "I don't have a current condition reading to compare with my earlier ones."
    )


@pytest.mark.parametrize("age", [3.0, 90.0])
def test_recurrent_similarity_retains_its_source_time(age):
    from core.consciousness.crsm import SelfStateSnapshot
    from core.self.self_condition import build_self_condition_projection

    aura_now, unified, welfare, body = _sources(timestamp=999.0)
    canonical = SimpleNamespace(
        timestamp=999.0,
        crsm_state={"continuity_score": 1.0},
    )
    snapshot = SelfStateSnapshot(
        vector=None,
        prediction_error=0.0,
        dominant_dim="energy",
        continuity_score=0.1,
        timestamp=1000.0 - age,
    )
    projection = build_self_condition_projection(
        aura_now=aura_now,
        unified_felt=unified,
        welfare=welfare,
        body_snapshot=body,
        canonical_self=canonical,
        crsm_snapshot=snapshot,
        observed_at=1000.0,
        resolve_runtime=False,
    )
    assert projection.continuity == 0.1
    assert dict(projection.source_ages_s)["crsm"] == age
    assert ("continuity" in projection.stale_dimensions) == (age == 90.0)
    expected = "0.10" if age == 3.0 else "stale"
    assert f"recent_recurrent_similarity={expected}" in projection.to_prompt_block()
    assert projection.condition != "distressed"


def test_proxy_cannot_supply_recurrent_similarity_and_cold_boot_cannot_measure_it(
    monkeypatch, tmp_path,
):
    import core.consciousness.crsm as crsm_module
    from core.self.self_condition import build_self_condition_projection

    monkeypatch.setattr(crsm_module, "PERSIST_PATH", tmp_path / "crsm.json")
    monkeypatch.setattr(crsm_module, "_save_at_shutdown", lambda model: None)
    crsm = crsm_module.ContinuousRecurrentSelfModel()
    assert crsm.current_snapshot is None
    snapshot = crsm.update()
    assert snapshot.continuity_score is None
    assert "unmeasured" in snapshot.to_context_block()
    aura_now, *_ = _sources(timestamp=snapshot.timestamp)
    projection = build_self_condition_projection(
        aura_now=aura_now,
        canonical_self=SimpleNamespace(
            timestamp=snapshot.timestamp,
            crsm_state={"continuity_score": 1.0},
        ),
        crsm_snapshot=snapshot,
        observed_at=snapshot.timestamp,
        resolve_runtime=False,
    )
    assert projection.continuity is None
    assert "continuity" in projection.missing_dimensions
    assert "recent_recurrent_similarity=unmeasured" in projection.to_prompt_block()
    assert crsm.update().continuity_score is not None
