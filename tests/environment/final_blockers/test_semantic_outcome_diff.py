import pytest

from core.environment.ontology import ResourceState
from core.environment.outcome_attribution import OutcomeAttributor
from core.environment.outcome.semantic_diff import SemanticDiffLearner
from core.environment.parsed_state import ParsedState

@pytest.fixture
def diff_learner():
    return SemanticDiffLearner()

def test_wall_bump_is_semantic_failure(diff_learner):
    parsed_before = ParsedState(environment_id="test", sequence_id=1, self_state={"raw_text": "...", "local_coordinates": (10, 10)})
    parsed_after = ParsedState(environment_id="test", sequence_id=2, self_state={"raw_text": "You hit a wall.", "local_coordinates": (10, 10)})
    
    events = diff_learner.compute_diff(parsed_before, parsed_after)
    
    event_names = [e.name for e in events]
    assert "blocked_by_wall" in event_names
    assert "position_unchanged" in event_names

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
