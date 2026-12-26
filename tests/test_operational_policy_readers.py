"""Causal controls through production readers. No additional model, shell command or desktop action."""
from __future__ import annotations

import time
from dataclasses import replace
from types import SimpleNamespace

import pytest

from core.affect.phenomenal_integration import PhenomenalIntegrator, current_influence
from core.being import runtime
from core.being.policy_coupler import ClosedLoopPolicy


def test_heartbeat_reaches_actual_readers_without_orchestrator_stubs(monkeypatch):
    from core.affect import nociception
    from core.agency.agency_core import AgencyCore
    from core.consciousness.attention_gate import AttentionGate
    from core.container import ServiceContainer
    from core.memory.memory_facade import MemoryFacade
    from core.self_model import SelfModel

    integrator = PhenomenalIntegrator()
    monkeypatch.setattr(PhenomenalIntegrator, "_instance", integrator)
    # Session setup can record model discovery faults. This case measures
    # the heartbeat's consumers starting from an undamaged substrate.
    monkeypatch.setattr(nociception, "_engine", nociception.NociceptionEngine())
    monkeypatch.setattr(ServiceContainer, "get", lambda *args, **kwargs: None)
    attention = AttentionGate()
    identity = SelfModel(id="test")
    ordinary = attention._compute_threshold()
    assert current_influence() is None
    assert MemoryFacade._episodic_priority(0.5) == 0.5
    assert "functional_presence" not in identity.get_status()

    state = integrator._pulse_blocking(orchestrator=object())
    reading = current_influence()
    assert reading and reading.episodic_write == state.memory_weights["episodic_write"]
    assert identity.get_status()["functional_presence"]["integration"] == state.integration
    assert MemoryFacade._episodic_priority(0.5) != 0.5
    assert MemoryFacade._episodic_priority(0.7) == 0.7
    assert MemoryFacade._episodic_priority(0.95) == 0.95

    def ranking():
        actions = [{"type": "pursue_goal", "priority": 0.5}, {"type": "autonomous_research", "priority": 0.5}]
        AgencyCore._rank_proposals(actions)
        assert all(action["priority"] == 0.5 for action in actions)
        return actions[0]["type"]

    assert reading.winner == "curiosity" and attention._compute_threshold() < ordinary
    assert ranking() == "autonomous_research"
    state.policy_priors.update(seek_information=0.0, continue_goal=1.0)
    state.global_broadcast.update(winner="threat", ignited=True, availability=0.9)
    # Mutating the returned dictionaries cannot rewrite a published heartbeat.
    assert current_influence() == reading
    monkeypatch.setattr(integrator.engine, "step", lambda *args, **kwargs: state)
    integrator._pulse_blocking(orchestrator=object())
    assert ranking() == "pursue_goal" and attention._compute_threshold() > ordinary

    integrator._published = replace(current_influence(), captured=time.monotonic() - 126)
    assert current_influence() is None
    assert attention._compute_threshold() == ordinary
    assert MemoryFacade._episodic_priority(0.5) == 0.5
    state.memory_weights["episodic_write"] = float("nan")
    integrator._pulse_blocking(orchestrator=object())
    assert current_influence() is None


def test_heartbeat_imports_fresh_observed_sensory_values(monkeypatch):
    from core.perception.perceptual_pump import AudioState, PerceptualFrame, PerceptualPump, UserState

    stamp = time.monotonic_ns()
    audio = AudioState(available=True, confidence=0.95, source="test_playback_meter",
                       voice_activity=True, rms_energy=0.4, monotonic_ns=stamp)
    user = UserState(available=True, presence=0.8, idle_seconds=15.0, monotonic_ns=stamp)
    pump = PerceptualPump()
    pump.running = True
    pump._ingest_audio_state(audio)
    fusion = pump._synchronizer.fuse("heartbeat-test", anchor_monotonic_ns=stamp, emitted_at=time.time())
    frame = PerceptualFrame(audio=audio, user=user, fusion=fusion, monotonic_ns=stamp)
    pump._latest_frame = frame
    assert frame.observed_voice_activity is True

    integrator = PhenomenalIntegrator()
    runtime = SimpleNamespace(perceptual_pump=pump)
    captured = []
    step = integrator.engine.step

    def observe(body, *args, **kwargs):
        captured.append(body)
        return step(body, *args, **kwargs)

    monkeypatch.setattr(integrator.engine, "step", observe)
    assert integrator._pulse_blocking(orchestrator=runtime) is not None
    actual = captured[-1]
    assert actual.novelty == frame.novelty_score()
    assert actual.uncertainty == frame.epistemic_uncertainty()
    assert actual.social_contact == frame.social_signal()

    for older, ambient, running in [(True, True, True), (False, False, True), (False, True, False)]:
        pump._latest_frame = replace(frame, monotonic_ns=stamp - (3_000_000_000 if older else 0))
        pump._collect_ambient = ambient
        pump.running = running
        assert pump.heartbeat_sensory_observations() == {}
        assert integrator._pulse_blocking(orchestrator=runtime) is not None
        held = captured[-1]
        assert (held.novelty, held.uncertainty, held.social_contact) == (0.20, 0.25, 0.50)


@pytest.mark.asyncio
async def test_bound_heartbeat_reads_only_the_matching_bond(monkeypatch):
    from core.agency.agency_core import AgencyCore
    from core.affect import nociception
    from core.container import ServiceContainer

    monkeypatch.setattr(ServiceContainer, "get", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        nociception, "get_nociception_engine",
        lambda: SimpleNamespace(nociceptive_pressure=lambda: 0.0, grounded_valence=lambda: 0.0),
    )

    async def pulse(person_key):
        integrator = PhenomenalIntegrator()
        await integrator.record_attachment_event(
            "participant-a", "collaboration", "Verified shared work", "turn-1",
            trust_delta=0.5, care_delta=0.8, familiarity_delta=0.6,
        )
        agency = SimpleNamespace(orch=None, current_user_key=person_key)
        return AgencyCore._phenomenal_pulse_blocking(agency, integrator)

    bound = await pulse("participant-a")
    other = await pulse("participant-b")
    anonymous = await pulse(None)
    assert bound.care > other.care == anonymous.care
    assert bound.policy_priors["social_repair"] > other.policy_priors["social_repair"]


def test_policy_publication_expires_and_failed_sample_clears_the_previous_value(monkeypatch):
    being = runtime.BeingRuntime()
    monkeypatch.setattr(runtime, "_RUNTIME", being)
    assert runtime.current_closed_loop_policy() is None
    restricted = ClosedLoopPolicy(self_claim_policy="do_not_claim_stable_i")
    monkeypatch.setattr(being.policy_coupler, "modulate", lambda **kwargs: restricted)
    now = being.sample()
    assert "stable operational identity" in now.report_boundary.forbidden_claims
    assert "state-grounded self-presence" not in now.report_boundary.allowed_claims
    assert runtime.current_closed_loop_policy() is restricted
    being._last_closed_loop_policy = (time.monotonic() - 61, restricted)
    assert runtime.current_closed_loop_policy() is None
    being.sample()
    assert runtime.current_closed_loop_policy() is restricted

    def failed(**kwargs):
        raise ValueError("missing sample")

    monkeypatch.setattr(being.policy_coupler, "modulate", failed)
    being.sample()
    assert runtime.current_closed_loop_policy() is None


def test_lookahead_breaks_a_tie_without_advancing_pending_tasks(monkeypatch):
    from core.environment.strategy.htn_planner import HTNPlanner, TaskNode

    planner = HTNPlanner()
    for key, dependency in (("quick", None), ("long", None), ("a", "quick"), ("b", "long"), ("c", "b")):
        planner.tasks[key] = TaskNode(key, key, status="active" if dependency is None else "pending",
                                     prerequisites=[dependency] if dependency else [])
    planner.tasks["gate"] = TaskNode("gate", "gate", prerequisites=["quick"], gate_condition="external")
    planner.tasks["loop"] = TaskNode("loop", "loop", prerequisites=["quick", "loop"])
    policy = ClosedLoopPolicy(planning_depth=1)
    monkeypatch.setattr(runtime, "current_closed_loop_policy", lambda: policy)
    assert planner.get_active_tasks()[0].name == "quick"
    policy = replace(policy, planning_depth=3)
    assert [t.name for t in planner.get_active_tasks()] == ["long", "quick"]
    assert planner.tasks["b"].status == "pending"
    planner.tasks["quick"].priority = 1.0
    assert planner.get_active_tasks()[0].name == "quick"


def test_tool_limits_can_only_remove_effects(monkeypatch):
    from core.environment.action_semantics import ActionSemanticDecision
    from core.environment.command import ActionIntent, CommandSpec, CommandStep
    from core.environment.environment_kernel import _restrict_environment_effect

    command = CommandSpec("c", "e", ActionIntent("apply"), [], [CommandStep("click", "target")],
                          ["changed"], trace_id="bound", receipt_id="bound")
    policy = ClosedLoopPolicy(tool_risk_budget=0.2)
    monkeypatch.setattr(runtime, "current_closed_loop_policy", lambda: policy)
    low = ActionSemanticDecision(True, False, risk_score=0.1)
    assert _restrict_environment_effect(low, command, "bound").allowed
    assert not _restrict_environment_effect(low, command, "wrong").allowed
    assert not _restrict_environment_effect(low, replace(command, trace_id="wrong"), "bound").allowed
    assert not _restrict_environment_effect(replace(low, risk_score=0.25), command, "bound").allowed
    risky = replace(command, intent=ActionIntent("apply", risk="risky"))
    assert not _restrict_environment_effect(low, risky, "bound").allowed
    assert _restrict_environment_effect(low, risky, "bound", autonomous=False).allowed
    assert not _restrict_environment_effect(low, risky, "wrong", autonomous=False).allowed
    policy = replace(policy, allow_high_risk_tools=True, require_receipts=False, tool_risk_budget=1)
    assert not _restrict_environment_effect(replace(low, allowed=False), risky, "bound").allowed
    assert not _restrict_environment_effect(low, risky, "other").allowed


@pytest.mark.asyncio
async def test_recall_depth_changes_the_query_before_caching(monkeypatch):
    from core.phases.memory_retrieval import MemoryRetrievalPhase
    from core.state.aura_state import AuraState

    calls = []

    async def search(query, limit):
        calls.append(limit)
        return [{"content": "a measured result"}]

    services = {"memory_facade": SimpleNamespace(search=search), "memory_manager": SimpleNamespace()}
    phase = MemoryRetrievalPhase(SimpleNamespace(get=lambda name, default=None: services.get(name, default)))
    policy = ClosedLoopPolicy(memory_retrieval_depth=6)
    monkeypatch.setattr(runtime, "current_closed_loop_policy", lambda: policy)
    state = AuraState.default()
    state.cognition.working_memory.append({"role": "user", "content": "Tell me about the experiment again."})
    first = await phase.execute(state)
    policy = replace(policy, memory_retrieval_depth=13)
    second = await phase.execute(first)
    assert len(calls) == 2 and calls[-1] > calls[0]
    assert second.response_modifiers["memory_retrieval_signature"]["retrieval_limit"] >= 13


def test_optional_budget_and_measured_peers_never_increase_entitlement(monkeypatch):
    from core.brain.llm import model_artifact_profile
    from core.brain.llm_health_router_endpoint_call import _order_background_peers

    policy = ClosedLoopPolicy(max_tokens=1200, background_budget=0.125, model_size_preference="small")
    assert [policy.limit_background_tokens(n) for n in (80, 2400, 8192)] == [80, 600, 1200]
    monkeypatch.setattr(runtime, "current_closed_loop_policy", lambda: policy)
    monkeypatch.setattr(model_artifact_profile, "cached_weight_bytes", {"a": 120, "b": 80}.get)

    def endpoint(path, tier="local_fast"):
        return SimpleNamespace(client=SimpleNamespace(model_path=path), is_local=True, tier=tier)

    large, small, unknown, primary = endpoint("a"), endpoint("b"), endpoint("?"), endpoint("p", "local")
    ordered = [primary, large, unknown, small]
    _order_background_peers(ordered)
    assert ordered == [primary, small, unknown, large]
