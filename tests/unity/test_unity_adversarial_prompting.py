from __future__ import annotations

from types import SimpleNamespace

from core.phases import response_generation_unitary as unitary_module
from core.phases.response_generation_unitary import UnitaryResponsePhase
from core.state.aura_state import AuraState
from core.unity.unity_state import FragmentationReport, UnityState


def test_integrated_frame_warns_against_false_clarity(monkeypatch):
    state = AuraState()
    state.cognition.current_objective = "explain how I feel"
    state.response_modifiers["unity_claim"] = "Something is not sitting right."
    phase = UnitaryResponsePhase(kernel=None)

    report = FragmentationReport(
        unity_id="own-reading",
        top_causes=[("draft_conflict", 0.61, "conflicting drafts remain active")],
        safe_to_self_report=False,
    )
    mapping = {
        "unity_state": UnityState(
            unity_id=report.unity_id,
            level="fragmented",
            metadata={"fragmentation_report": report.to_dict()},
        ),
        "unity_fragmentation_report": FragmentationReport(
            unity_id="another-reading",
            top_causes=[("goal_conflict", 0.9, "conflicting goals remain active")],
        ),
        "unity_repair_plan": SimpleNamespace(steps=["preserve competing drafts and answer with qualified uncertainty"]),
        "coherence_report": SimpleNamespace(overall_coherence=0.42, tension_pressure=0.72),
        "phenomenal_now": None,
    }

    monkeypatch.setattr(
        unitary_module.ServiceContainer,
        "get",
        lambda name, default=None: mapping.get(name, default),
    )
    frame = phase._build_integrated_coherence_frame(state)

    assert "Do not claim clarity" in frame
    assert "Conflicting drafts remain active." in frame
    assert "0.61" not in frame and "conflicting goals remain active" not in frame
