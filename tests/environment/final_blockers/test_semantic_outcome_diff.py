import pytest

from core.environment.ontology import ResourceState, SemanticEvent
from core.environment.outcome_attribution import OutcomeAttributor
from core.environment.outcome.semantic_diff import SemanticDiffLearner
from core.environment.parsed_state import ParsedState

@pytest.fixture
def diff_learner():
    return SemanticDiffLearner()

def test_checked_blocked_movement_remains_distinct_from_uninterpreted_text(diff_learner):
    parsed_before = ParsedState(environment_id="test", sequence_id=1, self_state={"local_coordinates": (10, 10)})
    parsed_after = ParsedState(environment_id="test", sequence_id=2, raw_observation_ref="fresh",
                               self_state={"raw_text": "You hit a wall. The engine runs diesel.",
                                           "local_coordinates": (10, 10)})
    assert [event.name for event in diff_learner.compute_diff(parsed_before, parsed_after)] == ["position_unchanged"]

    def event(kind, evidence, sequence):
        return SemanticEvent(event_id=f"event-{kind}", kind=kind, label="any text", context_id="room",
                             evidence_ref=evidence, last_seen_seq=sequence)

    parsed_after.semantic_events = [
        event("blocked_by_wall", "fresh", 2),
        event("death", "stale", 1),
        event("message", "fresh", 2),
        event("success", "fresh", 1),
    ]
    names = [event.name for event in diff_learner.compute_diff(parsed_before, parsed_after)]
    assert names == ["position_unchanged", "blocked_by_wall"]


def test_successful_movement_detected_by_position_delta(diff_learner):
    parsed_before = ParsedState(environment_id="test", sequence_id=1, self_state={"raw_text": "...", "local_coordinates": (10, 10)})
    parsed_after = ParsedState(environment_id="test", sequence_id=2, self_state={"raw_text": "...", "local_coordinates": (11, 10)})
    
    events = diff_learner.compute_diff(parsed_before, parsed_after)
    
    event_names = [e.name for e in events]
    assert "position_changed" in event_names


def test_resource_changes_require_comparable_readings_on_both_sides(diff_learner):
    before = ParsedState(environment_id="test", resources={
        "battery": ResourceState("battery", 20.0, context_id="portable"),
        "pressure": ResourceState("pressure", 10.0, context_id="portable"),
        "charge": ResourceState("charge", 12.0, context_id="primary"),
    })
    after = ParsedState(environment_id="test", resources={
        "battery": ResourceState("battery", 12.0, context_id="portable"),
        "gas": ResourceState("gas", 8.0, context_id="portable"),
        "charge": ResourceState("charge", 5.0, context_id="secondary"),
    })
    assert diff_learner.resource_changes(before, after) == {"battery": -8.0}
    assert [event.name for event in diff_learner.compute_diff(before, after)] == ["resource_battery_decreased"]
    assert OutcomeAttributor.compute_resource_delta({"power": 20.0}, {"other": 8.0}) == {}
