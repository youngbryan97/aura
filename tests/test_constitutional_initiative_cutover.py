import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from core.consciousness.executive_authority import ExecutiveAuthority
from core.container import ServiceContainer
from core.state.aura_state import AuraState


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_no_direct_pending_initiative_appenders_remain():
    targets = [
        PROJECT_ROOT / "core" / "phases" / "initiative_generation.py",
        PROJECT_ROOT / "core" / "phases" / "motivation_update.py",
        PROJECT_ROOT / "core" / "phases" / "memory_consolidation.py",
        PROJECT_ROOT / "core" / "mind_tick.py",
        PROJECT_ROOT / "core" / "consciousness" / "executive_closure.py",
        PROJECT_ROOT / "core" / "autonomy" / "research_cycle.py",
        PROJECT_ROOT / "core" / "kernel" / "upgrades_10x.py",
    ]

    for path in targets:
        text = path.read_text(encoding="utf-8")
        assert "pending_initiatives.append(" not in text, f"direct initiative append still present in {path.name}"
        if path.name == "research_cycle.py":
            assert "state.cognition.pending_initiatives =" not in text, "research cycle still mutates initiative queue directly"


def test_active_seeders_route_through_proposal_governance_helper():
    targets = [
        PROJECT_ROOT / "core" / "phases" / "initiative_generation.py",
        PROJECT_ROOT / "core" / "phases" / "motivation_update.py",
        PROJECT_ROOT / "core" / "consciousness" / "executive_closure.py",
        PROJECT_ROOT / "core" / "kernel" / "upgrades_10x.py",
    ]

    for path in targets:
        text = path.read_text(encoding="utf-8")
        assert "propose_governed_initiative_to_state(" in text, f"{path.name} bypasses proposal governance"
        assert "get_executive_authority().propose_initiative_to_state(" not in text, f"{path.name} still calls executive authority directly"


def test_background_seeders_do_not_bind_objectives_directly():
    text = (PROJECT_ROOT / "core" / "kernel" / "upgrades_10x.py").read_text(encoding="utf-8")
    assert 'state.cognition.current_objective = (' not in text
    assert "state.cognition.current_objective = transcript" not in text


def test_kernel_pending_initiative_consumer_is_retired():
    text = (PROJECT_ROOT / "core" / "kernel" / "aura_kernel.py").read_text(encoding="utf-8")
    assert "await self._dispatch_pending_initiatives()" not in text
    assert "Retired compatibility hook." in text


def test_prose_thoughts_have_no_capability_dispatch_service():
    from importlib.util import find_spec

    assert find_spec("core.agency.thought_to_action") is None
    assert find_spec("core.agency.neural_intent_router") is None
    boot = (PROJECT_ROOT / "aura_main.py").read_text(encoding="utf-8")
    services = (PROJECT_ROOT / "core" / "service_registration.py").read_text(encoding="utf-8")
    assert "activate_thought_router" not in boot
    assert "create_neural_intent_router" not in services


@pytest.mark.asyncio
async def test_executive_authority_promotes_and_completes_initiatives():
    state = AuraState()
    authority = ExecutiveAuthority(SimpleNamespace())
    goal_engine_calls = {"add": [], "update": []}

    class _FakeGoalEngine:
        async def add_goal(self, name, objective=None, **kwargs):
            goal_engine_calls["add"].append((name, objective, kwargs))
            return {"id": "goal-1", "status": kwargs.get("status", "queued")}

        def get_goal(self, goal_id):
            assert goal_id == "goal-1"
            return {"id": goal_id, "status": "in_progress"}

        async def update_goal_status(self, goal_id, **kwargs):
            goal_engine_calls["update"].append((goal_id, kwargs))
            return {"id": goal_id, **kwargs}

    original_get = ServiceContainer.get
    ServiceContainer.get = staticmethod(
        lambda name, default=None: _FakeGoalEngine() if name == "goal_engine" else original_get(name, default)
    )

    try:
        state, _ = await authority.propose_initiative_to_state(
            state,
            "Investigate runtime drift",
            source="initiative_generation",
            urgency=0.7,
            triggered_by="curiosity",
        )
        state, _ = await authority.propose_initiative_to_state(
            state,
            "Stabilize thermal load",
            source="executive_closure",
            urgency=0.9,
            triggered_by="stability",
        )

        promoted_state, initiative, decision = await authority.promote_next_initiative(state, source="mind_tick")

        assert decision["action"] == "promoted"
        assert initiative is not None
        assert promoted_state.cognition.current_objective == "Stabilize thermal load"
        assert promoted_state.cognition.current_origin in {"executive_closure", "mind_tick"}
        assert len(promoted_state.cognition.pending_initiatives) == 1
        assert promoted_state.cognition.modifiers["current_objective_binding"]["goal_id"] == "goal-1"

        held_state, held = await authority.complete_current_objective(
            promoted_state,
            reason="tick_cycle_complete",
            source="mind_tick",
        )

        assert held["action"] == "held"
        assert held_state.cognition.current_objective == "Stabilize thermal load"

        completed_state, completion = await authority.complete_current_objective(
            promoted_state,
            reason="goal_completed",
            source="mind_tick",
            done=True,
        )

        assert completion["action"] == "completed"
        assert completed_state.cognition.current_objective is None
        assert all(item.get("goal") != "Stabilize thermal load" for item in completed_state.cognition.pending_initiatives)
        assert goal_engine_calls["add"]
        assert goal_engine_calls["update"][0][0] == "goal-1"
        assert goal_engine_calls["update"][0][1]["status"] == "completed"
    finally:
        ServiceContainer.get = original_get


@pytest.mark.asyncio
@pytest.mark.parametrize("arbiter_failed", [False, True])
async def test_an_unselected_queue_entry_does_not_become_the_objective(monkeypatch, arbiter_failed):
    from core.agency import initiative_arbiter

    async def read(_state):
        if arbiter_failed:
            raise RuntimeError("ranking unavailable")
        return None

    monkeypatch.setattr(initiative_arbiter, "get_initiative_arbiter", lambda: SimpleNamespace(arbitrate=read))
    authority = ExecutiveAuthority()
    monkeypatch.setattr(authority, "_autonomy_pause_reason", lambda: "")
    state = AuraState()
    state.cognition.pending_initiatives = [{"goal": "Inspect the draft", "source": "user"}]
    after, picked, decision = await authority.promote_next_initiative(state)
    assert picked is None and after is state and not after.cognition.current_objective
    assert decision["reason"] == ("arbitration_unavailable" if arbiter_failed else "no_selectable_initiatives")
    assert len(after.cognition.pending_initiatives) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("reading_after", [0.4, None])
async def test_objective_uses_its_own_measured_change_and_candidate(monkeypatch, tmp_path, reading_after):
    from core.agency import initiative_arbiter
    from core.consciousness import agency_comparator
    from core.consciousness.counterfactual_engine import CounterfactualEngine
    from core.consciousness.hedonic_gradient import HedoniGradientEngine

    primary = {"goal": "Measure remaining stock", "source": "inventory", "type": "measure"}
    excluded = {"goal": "Measure remaining stock", "source": "other", "type": "measure"}
    state = AuraState()
    state.cognition.pending_initiatives = [excluded, primary]
    async def ranked(_state):
        return initiative_arbiter.ScoredInitiative(primary, {}, 0.9, "selected")
    monkeypatch.setattr(initiative_arbiter, "get_initiative_arbiter", lambda: SimpleNamespace(arbitrate=ranked))
    comparator = agency_comparator.AgencyComparator()
    monkeypatch.setattr(agency_comparator, "get_agency_comparator", lambda: comparator)
    from core.cognition import outcome_ledger
    ledger = outcome_ledger.OutcomeLedger(db_path=str(tmp_path / "objective-outcomes.db"))
    monkeypatch.setattr(outcome_ledger, "get_outcome_ledger", lambda: ledger)
    forecast = CounterfactualEngine()
    hedonic = HedoniGradientEngine()
    allocation = hedonic.update(valence=0.7)
    before = allocation.hedonic_score
    services = {"counterfactual_engine": forecast, "hedonic_gradient": hedonic}
    monkeypatch.setattr(ServiceContainer, "get", staticmethod(lambda name, default=None: services.get(name, default)))
    authority = ExecutiveAuthority()
    monkeypatch.setattr(authority, "_autonomy_pause_reason", lambda: "")
    state, chosen, _ = await authority.promote_next_initiative(state)
    assert chosen["source"] == "inventory" and state.cognition.pending_initiatives == [excluded]
    if reading_after is None:
        services.pop("hedonic_gradient")
    else:
        allocation.hedonic_score = reading_after
    _, result = await authority.complete_current_objective(state, "verified stock count", done=True)
    assert result["action"] == "completed"
    (trace,) = comparator.get_recent_traces()
    assert "user_engagement" not in trace.actual_state and "valence_delta" not in trace.actual_state
    if reading_after is None:
        assert "hedonic_gain" not in trace.actual_state and not forecast._records
        assert ledger.measured_action_stats(category="objective_hedonic") == {}
    else:
        assert trace.actual_state["hedonic_gain"] == pytest.approx(reading_after - before)
        (record,) = forecast._records
        assert record.action_taken.action_type == "measure"
        assert record.action_taken.description == primary["goal"]
        assert record.actual_hedonic_change == pytest.approx(reading_after - before)
        assert record.action_taken.forecast_evidence == "none" and record.relief == 0.0
        assert ledger.measured_action_stats(category="objective_hedonic")[record.action_taken.observed_action_key]["n"] == 1
        future = await forecast.forecast_initiative(primary, {"hedonic_score": reading_after})
        assert future.forecast_evidence == "measured"
        assert future.simulated_hedonic_gain == pytest.approx(reading_after - before)
        assert future.observed_action_receipt != record.action_taken.observed_action_receipt
        other = await forecast.forecast_initiative(excluded, {"hedonic_score": reading_after})
        assert other.forecast_evidence == "none"
