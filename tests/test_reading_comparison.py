"""A baseline and the observation compared with it must come from one series."""
from __future__ import annotations

import time
from dataclasses import replace

import pytest

from core.ontogeny import lifetime
from core.ontogeny.state import FeatureComparison, FeatureObservation
from core.self import capability_ledger as ledger
from core.self.reading_comparison import reconcile_comparisons

REQUEST = "Do you consider yourself to be a mind?"
CLAIM = "I am curious right now; that curiosity is measured at +0.12, well above my baseline of +0.35 over thousands of samples."


@pytest.fixture
def observation(monkeypatch):
    entry = FeatureObservation(lifetime.SETTLED_AFFECT_SCHEMA.schema_id, time.time(), (
        FeatureComparison("curiosity", 0.256, 3412, 0.352, 0.13),
        FeatureComparison("valence", -0.11, 200, -0.22, 0.3),
    ))
    monkeypatch.setattr(lifetime, "settled_affect_observation", lambda: entry)
    monkeypatch.setattr(ledger, "measured_self_metrics", lambda: {"curiosity": .12, "energy": .56})
    return entry


@pytest.mark.asyncio
async def test_the_delivery_pass_mends_the_relationship_and_preserves_a_separate_drive(observation, monkeypatch):
    from interface.routes import chat

    class Ledger:
        @staticmethod
        def contradicted_claims(_text):
            return []

    monkeypatch.setattr(ledger, "get_capability_ledger", lambda: Ledger())
    trace = {"live_mind_surface_control_receipt": {}}
    result = await chat._reanswer_when_the_runtime_contradicts_her(
        CLAIM + " My energy is 0.16.", user_message=REQUEST, turn_trace=trace,
    )
    assert result == ("I am curious right now; that curiosity is measured at 0.256, below my earlier mean of 0.352 "
                      "over 3,412 samples. My energy is 0.56.")
    assert trace["text_mutations"][0]["method"] == "same_observation_comparison"
    assert not ledger.contradicted_self_readings(result)
    assert reconcile_comparisons(result, REQUEST) == (result, [])


@pytest.mark.parametrize(("said", "expected"), [
    ("My curiosity is at 12%, higher than my mean of 5%.", "25.6%, below my earlier mean of 35.2%"),
    ("My valence is -0.03, below my baseline of -0.2.", "-0.110, above my earlier mean of -0.220"),
    ("My valence +0.156 today, which is statistically identical to my 4,161-sample mean of +0.155.",
     "-0.110, above my earlier mean of -0.220 over 200 samples."),
])
def test_no_statistics_are_inferred_from_a_comparison(observation, said, expected):
    revised, edits = reconcile_comparisons(said, REQUEST)
    assert edits and expected in revised
    assert reconcile_comparisons(revised, REQUEST) == (revised, [])


@pytest.mark.parametrize("text", [
    "They wrote “My curiosity is 0.17, below my baseline of 0.4.”",
    "Your curiosity is 0.17, below my baseline of 0.4.",
    "My curiosity was 0.17, below my baseline of 0.4.",
    "My substrate curiosity is 0.17, below my baseline of 0.4.",
    "Her curiosity is 0.17, below the mean of 0.4.",
    "The sample's valence is 0.16, above the average of 0.1.",
    "My curiosity is at 12%. The baseline of the other study is 9%.",
    "`My curiosity is 0.11, above my baseline of 0.2.`",
])
def test_quotes_other_subjects_and_other_sentences_are_left_alone(observation, text):
    assert reconcile_comparisons(text, "Could you edit this text?") == (text, [])
    assert ledger.with_her_readings_in_place(text, about_her=False) == (text, [])


@pytest.mark.parametrize("defect", ["old", "future", "other", "none", "duplicate", "empty", "nonfinite"])
def test_a_drive_cannot_fill_in_for_missing_comparison_evidence(observation, monkeypatch, defect):
    bad = {
        "old": replace(observation, sampled_at=time.time() - 150),
        "future": replace(observation, sampled_at=time.time() + 150),
        "other": replace(observation, schema_id="other"),
        "none": None,
        "duplicate": replace(observation, comparisons=observation.comparisons * 2),
        "empty": replace(observation, comparisons=()),
        "nonfinite": replace(observation, comparisons=(replace(observation.comparisons[0], earlier_mean=float("nan")),)),
    }
    monkeypatch.setattr(lifetime, "settled_affect_observation", lambda: bad[defect])
    revised, edits = reconcile_comparisons(CLAIM, REQUEST)
    assert edits == ["curiosity"]
    assert "0.12" not in revised and "above" not in revised and "0.35" not in revised
    assert "no current comparison" in revised
