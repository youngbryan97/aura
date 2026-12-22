"""Check that self-awareness signals affect the phenomenal integration step."""
from __future__ import annotations

from core.phenomenal_substrate.experience_engine import PhenomenalEngine
from core.phenomenal_substrate.types import Event, RuntimeBody


def _neutral_body() -> RuntimeBody:
    return RuntimeBody(
        energy=0.5,
        continuity=0.5,
        agency=0.2,
        safety=0.5,
        social_contact=0.5,
        novelty=0.2,
        uncertainty=0.6,
        compute_pressure=0.2,
        memory_pressure=0.2,
        error_pressure=0.2,
    )


def test_self_signals_are_stored_and_clamped():
    eng = PhenomenalEngine()
    eng.set_agency(2.0)        # out of range → clamps to 1.0
    eng.set_continuity(-1.0)   # clamps to 0.0
    eng.set_embodiment(0.7)
    eng.set_presence(0.9)
    assert eng._self_signals == {
        "agency": 1.0,
        "continuity": 0.0,
        "embodiment": 0.7,
        "presence": 0.9,
    }


def test_self_signals_modulate_the_body_before_inference():
    eng = PhenomenalEngine()
    body = _neutral_body()

    blended = eng._apply_self_signals(body)  # no signals yet → unchanged
    assert blended is body

    eng.set_agency(1.0)
    eng.set_continuity(1.0)
    eng.set_embodiment(1.0)
    eng.set_presence(1.0)

    blended = eng._apply_self_signals(body)
    # agency blends up from 0.2 toward 1.0
    assert blended.agency > body.agency
    # continuity blends up from 0.5 toward 1.0
    assert blended.continuity > body.continuity
    # embodiment raises grounded safety
    assert blended.safety > body.safety
    # presence reduces uncertainty (being-here resolves ambiguity)
    assert blended.uncertainty < body.uncertainty
    # original body is untouched (immutable blend)
    assert body.agency == 0.2


def test_self_signals_change_the_resulting_experience_state():
    """End-to-end: the same event yields a different ExperienceState once the
    self-model asserts high agency/presence — proof the bridge is causal."""
    event = Event(label="heartbeat", source="test")

    baseline_eng = PhenomenalEngine()
    baseline = baseline_eng.step(_neutral_body(), event)

    signalled_eng = PhenomenalEngine()
    signalled_eng.set_agency(1.0)
    signalled_eng.set_presence(1.0)
    signalled_eng.set_continuity(1.0)
    signalled = signalled_eng.step(_neutral_body(), event)

    # A strong sense of agency/presence/continuity must shift the phenomenal outcome.
    assert (
        signalled.policy_priors != baseline.policy_priors
        or signalled.self_presence != baseline.self_presence
        or signalled.integration != baseline.integration
    ), "self-model signals did not change the phenomenal state — bridge is not causal"
