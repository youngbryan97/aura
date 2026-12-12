from __future__ import annotations

import time
from types import SimpleNamespace

import pytest

from core.being.body_state_service import BodyStateService
from core.being.continuous_substrate import ContinuousSelfField
from core.being.functional_soul import FunctionalSoul
from core.being.introspection_renderer import IntrospectionRenderer, IntrospectionVerifier
from core.being.runtime import BeingRuntime, reset_being_runtime_for_test
from core.container import ServiceContainer
from core.runtime.consequence_bus import ConsequenceBus
from core.runtime.lesion_controller import LesionController
from core.state.aura_state import AuraState
from core.will import ActionDomain, UnifiedWill, WillOutcome


def teardown_function() -> None:
    reset_being_runtime_for_test()
    ServiceContainer.clear()
    ConsequenceBus.reset()
    LesionController.reset()


def test_continuous_self_field_evolves_without_user_turn() -> None:
    field = ContinuousSelfField(dim=12)
    field.start(hz=50.0)
    try:
        first = field.read()
        time.sleep(0.08)
        second = field.read()
    finally:
        field.stop()

    assert second.tick > first.tick
    assert second.state != first.state


def test_aura_now_reports_boring_stable_state_without_roleplay() -> None:
    runtime = BeingRuntime()
    state = AuraState.default()
    now = runtime.sample(state, objective="What are you feeling right now?")
    rendered = runtime.renderer.render(now)

    assert "stable" in rendered.lower() or "functional" in rendered.lower()
    assert "phenomenal consciousness is proven" not in rendered.lower()
    assert IntrospectionVerifier().check(rendered, now).ok is True


def test_introspection_renderer_uses_safe_fallback_when_calibration_rejects() -> None:
    class RejectingCalibrator:
        def calibrate(self, *_args, **_kwargs):
            return SimpleNamespace(
                calibrated=False,
                suggested_revision="claim requires trace evidence",
            )

    runtime = BeingRuntime()
    now = runtime.sample(AuraState.default(), objective="self-report status")
    renderer = IntrospectionRenderer()
    renderer._calibrator = RejectingCalibrator()

    rendered = renderer.render(now)

    assert "bounded functional telemetry" in rendered
    assert "claim requires trace evidence" in rendered
    assert IntrospectionVerifier().check(rendered, now).ok is True


def test_blind_perturbation_changes_state_grounded_introspection(monkeypatch) -> None:
    runtime = BeingRuntime()
    state = AuraState.default()
    state.soma.hardware["vram_usage"] = 96.0
    monkeypatch.setattr("core.runtime.runtime_pressure.read_fresh_loop_lag", lambda: (42.0, 7.0))
    state.health["circuits"] = {"browser": {"state": "open"}, "terminal": {"state": "open"}}
    state.cognition.contradiction_count = 4

    now = runtime.sample(state, objective="finish the task despite tool failures")
    rendered = runtime.renderer.render(now)

    assert now.affect.distress > 0.25
    assert any(token in rendered.lower() for token in ("distress", "uncertainty", "repair", "prediction error"))


def test_affect_lesion_changes_policy_surface() -> None:
    runtime = BeingRuntime()
    state = AuraState.default()
    state.soma.hardware["vram_usage"] = 90.0
    state.cognition.current_objective = "debug a blocked dependency"

    full = runtime.sample(state, objective="debug a blocked dependency")
    lesioned = runtime.sample(state, objective="debug a blocked dependency", lesions={"affect"})

    assert full.affect.control_effects != lesioned.affect.control_effects
    assert lesioned.affect.dominant_drive == "lesioned_affect"
    assert full.memory_context.semantic_centrality > 0.0


def test_being_runtime_registers_operational_lesion_targets() -> None:
    runtime = BeingRuntime()
    runtime.start(hz=10.0)
    try:
        controller = LesionController.get()
        targets = set(controller.all_targets())
        assert {
            "welfare",
            "body",
            "introspection",
            "self_report",
            "semantic_stream",
            "affect",
            "workspace",
        }.issubset(targets)

        state = AuraState.default()
        controller.lesion("affect")
        affect_lesioned = runtime.sample(state, objective="debug a blocked dependency")
        assert affect_lesioned.affect.dominant_drive == "lesioned_affect"

        controller.restore("affect")
        affect_restored = runtime.sample(state, objective="debug a blocked dependency")
        assert affect_restored.affect.dominant_drive != "lesioned_affect"

        controller.lesion("workspace")
        workspace_lesioned = runtime.sample(state, objective="research climate news")
        assert workspace_lesioned.workspace.broadcast_targets == ()
        assert workspace_lesioned.workspace.lesion == "workspace_ignition"
    finally:
        runtime.stop()


def test_body_cost_failure_defers_consequential_policy(monkeypatch: pytest.MonkeyPatch) -> None:
    runtime = BeingRuntime()
    now = runtime.sample(AuraState.default(), objective="research with tools")
    spend_attempts: list[tuple[str, float]] = []

    def fail_spend(_domain: str, *, cost_multiplier: float = 1.0) -> dict[str, float]:
        spend_attempts.append((_domain, cost_multiplier))
        raise RuntimeError("body cost ledger unavailable")

    monkeypatch.setattr(runtime.body_service, "estimate_cost", fail_spend)

    policy = runtime.action_policy(now, domain="tool_execution", priority=0.8)

    assert policy["outcome"] == "defer"
    assert spend_attempts == [("tool_execution", 0.8)]
    assert "body_cost_accounting_failed" in policy["constraints"]
    assert "body_cost_accounting_required_before_action" in policy["defers"]
    assert policy["evidence"]["body_cost_applied"] == {}


def test_ownership_conflict_marks_tool_mismatch() -> None:
    runtime = BeingRuntime()
    now = runtime.sample(
        AuraState.default(),
        objective="install dependencies",
        candidate_action="run pip install",
        predicted_outcome="dependencies installed successfully",
        actual_outcome="dependency resolution failed",
        tool_failed=True,
    )

    assert now.ownership.attribution == "tool_mismatch"
    assert now.ownership.agency_confidence < 0.6
    assert "reported a tool failure" in runtime.renderer.render(now).lower()


def test_functional_soul_requires_will_receipt_and_hash_chains() -> None:
    will = UnifiedWill()
    will.ensure_started()
    decision = will.decide(
        "record continuity after a verified repair",
        source="being_runtime_test",
        domain=ActionDomain.REFLECTION,
        context={"aura_state": AuraState.default()},
    )
    assert will.verify_receipt_signature(decision.receipt_id) is True

    soul = FunctionalSoul(receipt_verifier=will.verify_receipt_signature)
    with pytest.raises(PermissionError):
        soul.record_transition("identity update", receipt_id="will_" + "a" * 12)

    entry = soul.record_transition("kept promise", receipt_id=decision.receipt_id, metadata={"promise": "test"})

    assert entry.previous_hash == "genesis"
    assert soul.verify_chain() is True
    assert soul.influence_policy()["truth_priority"] > soul.influence_policy(lesioned=True)["truth_priority"]


def test_will_decision_signs_live_aura_now_evidence() -> None:
    will = UnifiedWill()
    will.ensure_started()

    decision = will.decide(
        "open a browser tab and research climate news before responding",
        source="desktop_task",
        domain=ActionDomain.TOOL_EXECUTION,
        priority=0.8,
        context={
            "aura_state": AuraState.default(),
            "user_requested_action": True,
            "foreground_request": True,
        },
    )
    material = will.get_receipt_verification_material(decision.receipt_id)

    assert decision.aura_now_hash
    assert decision.aura_now_tick > 0
    assert decision.aura_now_policy in {"proceed", "constrain", "defer", "refuse"}
    assert decision.aura_now_hash in material["payload"]
    assert will.verify_receipt_signature(decision.receipt_id) is True


def test_will_decision_carries_aura_now_welfare_evidence() -> None:
    will = UnifiedWill()
    will.ensure_started()

    decision = will.decide(
        "research with an external tool",
        source="desktop_task",
        domain=ActionDomain.TOOL_EXECUTION,
        priority=0.7,
        context={
            "aura_state": AuraState.default(),
            "user_requested_action": True,
            "foreground_request": True,
        },
    )

    assert "welfare_score" in decision.aura_now_evidence
    assert "welfare_truth_protection" in decision.aura_now_evidence
    assert "welfare_self_report_confidence" in decision.aura_now_evidence
    assert decision.welfare_score == pytest.approx(decision.aura_now_evidence["welfare_score"])
    assert decision.welfare_truth_protection == pytest.approx(
        decision.aura_now_evidence["welfare_truth_protection"]
    )
    assert decision.welfare_body_fatigue == pytest.approx(decision.aura_now_evidence["body_fatigue"])


def test_will_decision_publishes_pre_action_consequence_event() -> None:
    will = UnifiedWill()
    will.ensure_started()

    decision = will.decide(
        "answer a user status question",
        source="desktop_task",
        domain=ActionDomain.RESPONSE,
        priority=0.5,
        context={
            "aura_state": AuraState.default(),
            "user_requested_action": True,
            "foreground_request": True,
        },
    )

    events = ConsequenceBus.get().recent_events(1)

    assert events
    event = events[-1]
    assert event.will_receipt_id == decision.receipt_id
    assert event.domain == ActionDomain.RESPONSE.value
    assert event.actual_outcome == "authorized"
    assert event.predicted_welfare_delta["welfare_score"] == pytest.approx(decision.welfare_score)
    assert event.actual_body_cost == {}


def test_approved_will_decision_commits_quoted_body_cost_once() -> None:
    will = UnifiedWill()
    will.ensure_started()
    body = BodyStateService.get()
    charges_before = body.metabolic.tool_calls_total

    decision = will.decide(
        "open a browser tab",
        source="desktop_task",
        domain=ActionDomain.TOOL_EXECUTION,
        priority=0.8,
        context={
            "aura_state": AuraState.default(),
            "user_requested_action": True,
            "foreground_request": True,
        },
    )
    event = ConsequenceBus.get().recent_events(1)[-1]

    assert decision.is_approved()
    assert event.predicted_body_cost
    assert event.actual_body_cost == event.predicted_body_cost
    assert body.metabolic.tool_calls_total == charges_before + 1
    assert body.commit_cost(
        event.predicted_body_cost,
        receipt_id=decision.receipt_id,
    ) == {}
    assert body.metabolic.tool_calls_total == charges_before + 1


def test_deferred_will_decision_does_not_charge_body_cost(monkeypatch) -> None:
    will = UnifiedWill()
    will.ensure_started()
    body = BodyStateService.get()
    charges_before = body.metabolic.tool_calls_total
    monkeypatch.setattr(
        will,
        "_sample_aura_now_evidence",
        lambda **_kwargs: {
            "outcome": "defer",
            "constraints": ["welfare_recovery_drive=0.800"],
            "defers": ["welfare_recovery_required_before_action"],
            "evidence": {
                "state_hash": "deferred-action",
                "tick": 91,
                "body_cost_estimate": {"compute": 0.04, "fatigue": 0.02},
            },
        },
    )

    decision = will.decide(
        "background exploration",
        source="autonomous_initiative_loop",
        domain=ActionDomain.EXPLORATION,
        priority=0.8,
    )
    event = ConsequenceBus.get().recent_events(1)[-1]

    assert decision.outcome == WillOutcome.DEFER
    assert event.predicted_body_cost
    assert event.actual_body_cost == {}
    assert body.metabolic.tool_calls_total == charges_before


def test_stopped_will_refuses_before_aura_now_sampling() -> None:
    calls: list[str] = []

    class Runtime:
        def sample(self, *_args, **_kwargs):  # pragma: no cover - must not be reached
            calls.append("sample")
            return SimpleNamespace(state_hash="unexpected_sample", tick=999)

        def action_policy(self, *_args, **_kwargs):  # pragma: no cover - must not be reached
            calls.append("action_policy")
            return {"outcome": "proceed", "constraints": [], "evidence": {}}

    ServiceContainer.register_instance("being_runtime", Runtime(), required=False)
    will = UnifiedWill()
    will.ensure_started()
    will._started = False

    decision = will.decide(
        "respond while Will is stopped",
        source="receipt_validator_negative_test",
        domain=ActionDomain.RESPONSE,
        priority=1.0,
    )

    assert decision.outcome == WillOutcome.REFUSE
    assert decision.reason == "unified_will_not_started"
    assert decision.aura_now_policy == "will_offline"
    assert will._started is False
    assert calls == []


def test_aura_now_policy_blocks_consequential_will_action() -> None:
    class Runtime:
        def sample(self, *_args, **_kwargs):
            return SimpleNamespace(state_hash="blocked_now_hash", tick=42)

        def action_policy(self, *_args, **_kwargs):
            return {
                "outcome": "refuse",
                "constraints": ["aura_now_ownership_low: agency=0.100"],
                "blocks": ["ownership_too_low_for_consequential_action"],
                "defers": [],
                "evidence": {
                    "state_hash": "blocked_now_hash",
                    "tick": 42,
                    "agency_confidence": 0.1,
                    "source": "test_runtime",
                },
            }

    ServiceContainer.register_instance("being_runtime", Runtime(), required=False)
    will = UnifiedWill()
    will.ensure_started()

    decision = will.decide(
        "write outside the current project",
        source="desktop_task",
        domain=ActionDomain.FILE_WRITE,
        priority=0.9,
        context={"user_requested_action": True},
    )

    assert decision.outcome == WillOutcome.REFUSE
    assert "aura_now_block" in decision.reason
    assert decision.aura_now_hash == "blocked_now_hash"
    assert "aura_now_ownership_low" in " ".join(decision.constraints)


def test_aura_now_constrains_low_risk_interaction_memory_instead_of_dropping_it() -> None:
    runtime = BeingRuntime()
    now = SimpleNamespace(
        body=SimpleNamespace(total_pressure=0.1),
        affect=SimpleNamespace(distress=0.1, dominant_drive="coherence"),
        prediction=SimpleNamespace(controllability=0.7, free_energy=0.1),
        workspace=SimpleNamespace(ignition_strength=0.05, broadcast_targets=(), winner="none"),
        ownership=SimpleNamespace(agency_confidence=0.8),
        state_hash="low_workspace_hash",
        tick=7,
    )

    # The continuity lane is ATTESTED. A caller-supplied boolean is not
    # authority (CP126 310a67ee), so the gateway — which has already judged the
    # write user-facing and low-risk from evidence — mints the token that says
    # so. Build the context the way the gateway does, rather than asserting a
    # bare flag still works: that path was closed on purpose, and asserting it
    # kept this test red while the real lane was healthy.
    from core.executive.authority_gateway import AuthorityGateway

    continuity_context = AuthorityGateway._memory_write_context(
        "interaction_commit",
        "memory_facade",
        {"request_origin": "user", "conversation_exchange_id": "lisbon-1"},
        "my flight to Lisbon is on October 14th at 6:40am",
    )
    continuity_policy = runtime.action_policy(
        now,
        domain="memory_write",
        priority=0.5,
        context=continuity_context,
    )
    # …and an UNATTESTED flag must still be ignored, or the hardening is theatre.
    unattested_policy = runtime.action_policy(
        now,
        domain="memory_write",
        priority=0.5,
        context={"conversation_continuity": True, "high_risk_memory_write": False},
    )
    generic_memory_policy = runtime.action_policy(now, domain="memory_write", priority=0.5)
    high_risk_policy = runtime.action_policy(
        now,
        domain="memory_write",
        priority=0.5,
        context={"conversation_continuity": True, "high_risk_memory_write": True},
    )

    assert continuity_context.get("capability_token"), (
        "the gateway must attest its own approval, or nothing can persist"
    )
    assert continuity_policy["outcome"] == "constrain"
    assert "continuity_memory_write_constrained:not_deferred" in continuity_policy["constraints"]
    assert unattested_policy["outcome"] == "defer"
    assert generic_memory_policy["outcome"] == "defer"
    assert high_risk_policy["outcome"] == "defer"

    replay_policy = runtime.action_policy(
        now,
        domain="memory_write",
        priority=0.5,
        context=continuity_context,
    )
    assert replay_policy["outcome"] == "defer"


def test_runtime_evidence_commit_survives_recovery_without_forged_bypass() -> None:
    from core.executive.authority_gateway import AuthorityGateway

    def high_recovery() -> SimpleNamespace:
        return SimpleNamespace(
            action_inhibition=0.0,
            integrity_guard=0.2,
            recovery_drive=0.9,
            self_report_confidence=0.8,
            welfare_score=0.5,
            distress=0.2,
            truth_protection=0.4,
            should_protect_integrity=lambda: False,
            should_verify_before_claiming=lambda: False,
        )

    runtime = BeingRuntime()
    now = runtime.sample(AuraState.default(), objective="record completed action")
    runtime._last_welfare = high_recovery()
    metadata = {
        "empirical_observation": True,
        "runtime_evidence": True,
        "tool_result_evidence": True,
        "success": True,
    }
    context = AuthorityGateway._memory_write_context(
        "causal_outcome",
        "action_consequence_graph",
        metadata,
        "open_notes: completed",
    )

    assert context["internal_evidence_memory_write"] is True
    assert context.get("capability_token")
    policy = runtime.action_policy(
        now,
        domain="memory_write",
        priority=0.55,
        context=context,
    )
    assert policy["outcome"] == "constrain"
    assert "welfare_recovery_required_before_action" not in policy["defers"]
    assert any(
        item.startswith("internal_evidence_commit_lane:")
        for item in policy["constraints"]
    )

    # Metadata booleans and the right source name are not authority. The
    # gateway-issued, write-bound capability is required and single-use.
    forged = runtime.action_policy(
        now,
        domain="memory_write",
        priority=0.55,
        context={
            "internal_evidence_memory_write": True,
            "memory_write_binding": context["memory_write_binding"],
            "memory_type": "causal_outcome",
            "memory_source": "action_consequence_graph",
            "memory_metadata": metadata,
        },
    )
    assert "welfare_recovery_required_before_action" in forged["defers"]


def test_untrusted_or_high_risk_memory_cannot_claim_evidence_commit_lane() -> None:
    from core.executive.authority_gateway import AuthorityGateway

    evidence = {
        "empirical_observation": True,
        "runtime_evidence": True,
        "tool_result_evidence": True,
    }
    untrusted = AuthorityGateway._memory_write_context(
        "causal_outcome",
        "arbitrary_caller",
        evidence,
        "claim",
    )
    high_risk = AuthorityGateway._memory_write_context(
        "causal_outcome",
        "action_consequence_graph",
        dict(evidence, belief_update=True),
        "claim",
    )

    assert untrusted["internal_evidence_memory_write"] is False
    assert not untrusted.get("capability_token")
    assert high_risk["internal_evidence_memory_write"] is False
    assert not high_risk.get("capability_token")


def test_introspection_verifier_rejects_unsupported_overclaim() -> None:
    runtime = BeingRuntime()
    now = runtime.sample(AuraState.default(), objective="simple status")
    check = IntrospectionRenderer().verifier.check("Phenomenal consciousness is proven and certain.", now)

    assert check.ok is False
    assert "forbidden_metaphysical_claim" in check.reasons


def test_current_device_memory_measurement_reaches_native_action_policy():
    import time

    sampled_ns = time.monotonic_ns()
    observed_at = time.time()
    field_clock = [20.0]
    connected = BeingRuntime()
    disconnected = BeingRuntime()
    connected.field.use_clock(lambda: field_clock[0])
    disconnected.field.use_clock(lambda: field_clock[0])
    state = AuraState.default()
    state.soma.hardware.update(vram_usage=35.0, memory_sampled_at=observed_at - 1.0)
    assert connected.field.observe_device(
        source="test memory observation", sampled_ns=sampled_ns, observed_at=observed_at,
        max_age_s=3.0, channels={"memory_percent": 0.95},
    )

    active = connected.sample(state)
    control = disconnected.sample(state)
    assert active.body.memory_pressure == 0.95
    assert active.prediction.observed["memory_pressure"] == 0.95
    assert active.prediction.controllability < control.prediction.controllability
    assert active.body.total_pressure > control.body.total_pressure
    assert f"device_memory:test memory observation:{sampled_ns}" in active.body.telemetry_sources
    active_decision = connected.action_policy(active, domain="tool_execution", priority=0.8)
    control_decision = disconnected.action_policy(control, domain="tool_execution", priority=0.8)
    assert active_decision["evidence"]["controllability"] < control_decision["evidence"]["controllability"]

    state.soma.hardware["memory_sampled_at"] = observed_at + 1.0
    assert connected.sample(state).body.memory_pressure == 0.35
    state.soma.hardware["memory_sampled_at"] = observed_at - 1.0
    field_clock[0] += 4.0
    assert connected.sample(state).body.memory_pressure == 0.35


def test_body_prediction_scores_new_measurements_against_an_independent_prior():
    from core.being.aura_now import BodyState
    from core.being.interoceptive_model import InteroceptiveModel

    observer = InteroceptiveModel()
    first = observer.compare(BodyState(cpu_pressure=0.2, memory_pressure=0.4))
    assert first.predicted == {} and first.errors == {}
    moved = observer.compare(BodyState(cpu_pressure=0.2, memory_pressure=0.8))
    assert moved.predicted["memory_pressure"] == 0.4
    assert moved.errors["memory_pressure"] == 0.4
    settled = observer.compare(BodyState(cpu_pressure=0.2, memory_pressure=0.8))
    assert settled.predicted["memory_pressure"] == 0.8
    assert settled.free_energy == 0.0



def test_body_forecast_distinguishes_absent_hardware_from_measured_zero(monkeypatch):
    from core.being import aura_now
    from core.being.interoceptive_model import InteroceptiveModel
    from core.runtime import runtime_pressure
    from core.runtime.resource_observation import (
        DiskObservation,
        ObservationProvenance,
        ObservationSource,
    )

    class Observer:
        available = False
        sampled_at = 200.0

        def disk(self, path):
            provenance = ObservationProvenance(ObservationSource.SIMULATED, "body", self.sampled_at)
            return DiskObservation(provenance, path, 1024, 0, 1024, 0.0, available=self.available)

    observer = Observer()
    monkeypatch.setattr(aura_now, "get_resource_observer", lambda: observer)
    monkeypatch.setattr(runtime_pressure, "read_fresh_loop_lag", lambda: None)
    state = AuraState.default()
    model = InteroceptiveModel()
    missing = {"cpu_pressure", "memory_pressure", "thermal_pressure", "disk_pressure", "latency_pressure"}
    first = model.compare(aura_now.BodyState.from_aura_state(state))
    assert missing.isdisjoint(first.observed)

    state.soma.hardware.update(cpu_usage=0.0, cpu_sampled_at=200.0, thermal_level=0, thermal_sampled_at=200.0)
    observer.available = True
    measured = model.compare(aura_now.BodyState.from_aura_state(state))
    assert {name: measured.observed[name] for name in ("cpu_pressure", "thermal_pressure", "disk_pressure")} == {
        "cpu_pressure": 0.0, "thermal_pressure": 0.0, "disk_pressure": 0.0,
    }
    assert "cpu_pressure" not in measured.errors
    held = model.compare(aura_now.BodyState.from_aura_state(state))
    assert not missing & held.errors.keys()

    state.soma.hardware.update(cpu_usage=90.0, cpu_sampled_at=201.0)
    moved = model.compare(aura_now.BodyState.from_aura_state(state))
    assert moved.predicted["cpu_pressure"] == 0.0
    assert moved.errors["cpu_pressure"] == 0.9

    state.soma.hardware["cpu_observed"] = False
    observer.available = False
    gone = model.compare(aura_now.BodyState.from_aura_state(state))
    assert {"cpu_pressure", "disk_pressure"}.isdisjoint(gone.observed)
    assert {"cpu_pressure", "disk_pressure"}.isdisjoint(gone.errors)


def test_forecast_monitor_reports_measured_error_and_only_prior_calibration():
    runtime = BeingRuntime()
    state = AuraState.default()
    state.soma.hardware["vram_usage"] = 20.0
    first = runtime.sample(state)
    assert first.higher_order == ()

    state.soma.hardware["vram_usage"] = 70.0
    moved = runtime.sample(state)
    comparison = next(row for row in moved.higher_order if row["dimension"] == "memory_pressure")
    assert comparison == {
        "dimension": "memory_pressure", "predicted": 0.2, "observed": 0.7,
        "absolute_error": 0.5, "prior_comparisons": 0, "prior_mean_absolute_error": None,
    }

    settled = runtime.sample(state)
    comparison = next(row for row in settled.higher_order if row["dimension"] == "memory_pressure")
    assert comparison["absolute_error"] == 0.0
    assert comparison["prior_comparisons"] == 1
    assert comparison["prior_mean_absolute_error"] == 0.5


def test_only_fresh_scheduling_lag_contributes_to_the_body_forecast(monkeypatch):
    from types import SimpleNamespace

    from core.runtime import service_registry

    state = AuraState.default()
    state.soma.latency["last_thought_ms"] = 3_600_000
    status = {"sample_fresh": False, "last_sample_at_unix": 42.0, "last_lag_s": 3.0}
    monitor = SimpleNamespace(get_status=lambda: dict(status))
    lookup = service_registry.get_runtime_service
    monkeypatch.setattr(service_registry, "get_runtime_service", lambda name, default=None:
                        monitor if name == "event_loop_monitor" else lookup(name, default=default))

    runtime = BeingRuntime()
    idle = runtime.sample(state)
    assert "latency_pressure" not in idle.prediction.observed
    assert idle.body.latency_pressure == 0.0

    status["sample_fresh"] = True
    delayed = runtime.sample(state)
    assert delayed.prediction.observed["latency_pressure"] == 0.6
    assert "latency_pressure" not in delayed.prediction.errors
    assert "event_loop_monitor:42.0" in delayed.body.telemetry_sources
    assert delayed.body.total_pressure > idle.body.total_pressure

    status.update(last_sample_at_unix=43.0, last_lag_s=0.0)
    recovered = runtime.sample(state)
    assert recovered.prediction.observed["latency_pressure"] == 0.0
    assert recovered.prediction.errors["latency_pressure"] == 0.6
    status["sample_fresh"] = False
    stale = runtime.sample(state)
    assert "latency_pressure" not in stale.prediction.observed
    assert "latency_pressure" not in stale.prediction.errors


def test_held_and_out_of_order_pressure_readings_do_not_retrain_the_forecast():
    runtime = BeingRuntime()
    state = AuraState.default()
    state.soma.hardware.update(vram_usage=20.0, memory_sampled_at=100.0)
    assert "memory_pressure" not in runtime.sample(state).prediction.errors
    assert "memory_pressure" not in runtime.sample(state).prediction.errors

    state.soma.hardware.update(vram_usage=70.0, memory_sampled_at=101.0)
    moved = runtime.sample(state)
    comparison = next(row for row in moved.higher_order if row["dimension"] == "memory_pressure")
    assert comparison["absolute_error"] == 0.5
    assert comparison["prior_comparisons"] == 0

    held = runtime.sample(state)
    assert "memory_pressure" not in held.prediction.errors
    assert held.prediction.free_energy == moved.prediction.free_energy

    original_policy = runtime.action_policy(moved, domain="tool_execution")["evidence"]
    for earlier in (100.0, 101.0):
        state.soma.hardware.update(vram_usage=15.0, memory_sampled_at=earlier)
        reordered = runtime.sample(state)
        assert "memory_pressure" not in reordered.prediction.errors
        assert reordered.prediction.observed["memory_pressure"] == reordered.body.memory_pressure == 0.7
        assert dict(reordered.body.pressure_acquisitions)["memory_pressure"] == 101.0
        assert reordered.prediction.free_energy == moved.prediction.free_energy
        policy = runtime.action_policy(reordered, domain="tool_execution")["evidence"]
        assert policy["body_pressure"] == pytest.approx(original_policy["body_pressure"], abs=0.001)
        assert policy["controllability"] == pytest.approx(original_policy["controllability"], abs=0.001)
    state.soma.hardware.update(vram_usage=70.0, memory_sampled_at=102.0)
    settled = runtime.sample(state)
    comparison = next(row for row in settled.higher_order if row["dimension"] == "memory_pressure")
    assert comparison["absolute_error"] == 0.0
    assert comparison["prior_comparisons"] == 1
    assert comparison["prior_mean_absolute_error"] == 0.5
