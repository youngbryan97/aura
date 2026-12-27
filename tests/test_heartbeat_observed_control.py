"""The heartbeat reads only measured outcomes, published continuity and recorded damage."""
from dataclasses import replace
from time import time
from types import SimpleNamespace

import pytest

from core.affect import nociception
from core.affect.phenomenal_integration import PhenomenalIntegrator
from core.being.causal_self_state import vector_from_aura_now
from core.being.runtime import BeingRuntime
from core.consciousness import agency_comparator
from core.runtime import service_registry
from core.state.aura_state import AuraState


@pytest.mark.asyncio
@pytest.mark.parametrize("blocking", [False, True])
async def test_readback_pairs_the_same_pulse_with_only_its_measured_inputs(monkeypatch, blocking):
    import json

    from core.affect.phenomenal_integration import heartbeat_evidence
    from interface.routes.inner_state import get_inner_state

    state, comparator, _ = sources(monkeypatch)
    state.identity.stability = 0.0
    pump = SimpleNamespace(heartbeat_sensory_observations=lambda: {"novelty": 0.2, "secret": "owner"})
    host = SimpleNamespace(perceptual_pump=pump)
    monkeypatch.setattr(PhenomenalIntegrator, "_instance", None)
    assert heartbeat_evidence() is None and PhenomenalIntegrator._instance is None
    engine = PhenomenalIntegrator._sync_instance()
    if blocking:
        step = engine._pulse_blocking(orchestrator=host, person_key="private")
    else:
        step = await engine.pulse_from_orchestrator(host, person_key="private")
    assert step is not None
    state.identity.stability = 1.0
    comparator.emit_efference("control", {"closed": 1}, action_goal="hinge")
    outcome = comparator.compare_and_attribute(None, {"closed": 1}, action_goal="hinge")
    receipt = json.loads((await get_inner_state()).body)["heartbeat"]
    assert receipt["step"] == step.t and receipt["integration"] == step.integration
    assert receipt["policy"]["continue_goal"] == step.policy_priors["continue_goal"]
    assert receipt["measured_inputs"]["continuity"] == 0.0
    assert receipt["measured_inputs"]["novelty"] == 0.2
    assert "agency" not in receipt["measured_inputs"]
    assert "private" not in str(receipt) and "secret" not in str(receipt)
    later = engine._pulse_blocking(orchestrator=host)
    observed = heartbeat_evidence()
    assert observed["step"] == later.t and later.t > step.t
    assert observed["measured_inputs"]["agency"] == outcome.self_caused_fraction
    assert observed["measured_inputs"]["continuity"] == 1.0
    observed["measured_inputs"].clear()
    assert heartbeat_evidence()["measured_inputs"]
    engine._published = replace(engine._published, captured=engine._published.captured - 126)
    assert heartbeat_evidence() is None
    await engine.step()
    assert heartbeat_evidence()["measured_inputs"] == {}


def sources(monkeypatch):
    state = AuraState.default()
    prior = service_registry.get_runtime_service
    repository = SimpleNamespace(cached_current=lambda: state)
    monkeypatch.setattr(service_registry, "get_runtime_service",
                        lambda name, default=None: repository if name == "state_repository" else prior(name, default))
    comparator = agency_comparator.AgencyComparator()
    monkeypatch.setattr(agency_comparator, "_instance", comparator)
    damage = nociception.NociceptionEngine()
    monkeypatch.setattr(nociception, "get_nociception_engine", lambda: damage)
    return state, comparator, damage


def test_prior_outcomes_move_the_heartbeat_in_both_directions(monkeypatch):
    state, comparator, damage = sources(monkeypatch)
    engine = PhenomenalIntegrator()
    idle = engine.collect_observations(None)
    host = SimpleNamespace()
    assert engine.collect_observations(host)["agency"] == idle["agency"]
    state.identity.stability = 0.0
    assert engine.collect_observations(host)["continuity"] == 0.0
    frame = BeingRuntime().sample(state, objective="test continuity")
    assert frame.self_model.identity_stability == 0.0
    assert vector_from_aura_now(frame).value("continuity_pressure") == 1.0
    steady = replace(frame, self_model=replace(frame.self_model, identity_stability=1.0))
    assert vector_from_aura_now(frame).value("self_integrity") < vector_from_aura_now(steady).value("self_integrity")
    uncertain = replace(steady, will=replace(steady.will, confidence=0.0))
    assert vector_from_aura_now(uncertain).value("self_integrity") < vector_from_aura_now(steady).value("self_integrity")
    measured = []
    step = engine.engine.step

    def collect(**args):
        body = args["body"]
        measured.append((body.agency, body.continuity, body.safety))
        return step(**args)

    monkeypatch.setattr(engine.engine, "step", collect)
    comparator.emit_efference("control", {"open": 1}, action_goal="hinge")
    success = comparator.compare_and_attribute(None, {"open": 1}, action_goal="hinge")
    assert engine._pulse_blocking(orchestrator=host) is not None
    assert measured[0] == (success.self_caused_fraction, 0.0, idle["safety"])
    state.identity.stability = 0.42
    comparator.emit_efference("control", {"open": 1}, action_goal="handle")
    failure = comparator.compare_and_attribute(None, {"open": 0}, action_goal="handle")
    damage.register_damage(nociception.DamageChannel.GOVERNANCE_BREACH, 0.93)
    assert engine._pulse_blocking(orchestrator=host) is not None
    agency, continuity, safety = measured[1]
    assert failure.self_caused_fraction < agency < success.self_caused_fraction
    assert continuity == 0.42 and 0.069 <= safety < 0.10


@pytest.mark.parametrize("age", [300, -300, float("nan")])
def test_missing_and_misdated_observations_never_replace_defaults(monkeypatch, age):
    state, comparator, _ = sources(monkeypatch)
    state.updated_at = time() - age
    state.identity.stability = 0.01
    comparator.emit_efference("control", {"result": 1}, action_goal="latch")
    trace = comparator.compare_and_attribute(None, {"result": 1}, action_goal="latch")
    trace.timestamp = time() - age
    reader = PhenomenalIntegrator()
    actual, neutral = reader.collect_observations(SimpleNamespace()), reader.collect_observations()
    assert actual["continuity"] == neutral["continuity"] and actual["agency"] == neutral["agency"]


def test_missing_sources_and_real_zero_are_distinct(monkeypatch):
    state, _, damage = sources(monkeypatch)
    state.identity.stability = float("nan")
    monkeypatch.setattr(agency_comparator, "_instance", None)
    before = damage.snapshot()
    reader = PhenomenalIntegrator()
    actual = reader.collect_observations(SimpleNamespace())
    assert actual["continuity"] == reader.collect_observations()["continuity"]
    assert agency_comparator.peek_agency_comparator() is None
    assert damage.snapshot()["total_signals"] == before["total_signals"]
    damage.register_damage(nociception.DamageChannel.GOVERNANCE_BREACH, 1, now=100.0)
    assert damage.channel_pressure(nociception.DamageChannel.GOVERNANCE_BREACH, now=130.0) == 0.5


def test_a_newer_unmatched_outcome_cannot_revive_an_old_success(monkeypatch):
    state, comparator, _ = sources(monkeypatch)
    comparator.emit_efference("control", {"closed": 1}, action_goal="latch")
    old = comparator.compare_and_attribute(None, {"closed": 1}, action_goal="latch")
    old.timestamp -= 600
    comparator.compare_and_attribute(None, {"closed": 1}, action_goal="other")
    assert comparator.agency_reading() == old.self_caused_fraction
    assert comparator.agency_reading(max_age_s=125) is None
    reader = PhenomenalIntegrator()
    frame = reader.collect_observations(SimpleNamespace())
    assert frame["agency"] == reader.collect_observations()["agency"]
    assert frame["continuity"] == state.identity.stability
