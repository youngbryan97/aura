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


@pytest.mark.parametrize(("message", "fields"), [
    ("Is your engagement above its usual mean?", ("engagement",)),
    ("Your measured curiosty vs its historical average?", ("curiosity",)),
    ("Your curiosity vs its earlier mean?", ("curiosity",)),
    ("Your curiosity vs its earlier mean.", ()),
    ("Your curiosty vs its historical average?", ()),
    ("Their measured curiosty vs its usual mean?", ()),
    ("Your measured curiosty vs its usual mean? Change it.", ()),
    ("Which reading is lower? Please compare your latest valence with your earlier average.", ("valence",)),
    ("Could you compare your arousal and curiosity to their previous means?", ("arousal", "curiosity")),
    ("Ok, how does your measured curiosity compare with its historical average? Give me both numbers.", ("curiosity",)),
    ("Compare your curiosity to its mean. Is your arousal below its average?", ("curiosity", "arousal")),
    ("Are your arousal and your valence above their baselines? Which is higher?", ()),
    ("Is your curiosity above its average? Tell me how to change it.", ()),
    ("She asked, ‘Is your curiosity above its average?’", ()),
    ("Is my curiosity above its average?", ()),
    ("Compare your curiosity to my average.", ()),
    ("Is your curiosity higher than the average from Tuesday?", ()),
    ("Is your substrate curiosity below its earlier mean?", ()),
    ("Is your curiosity below its earlier mean? Just kidding.", ()),
    ("Is your curiosity below its earlier mean? Why?", ()),
    ("Is your curiosity below its mean? Is your patience above average?", ()),
    ("Do not compare your curiosity to its mean.", ()),
    ("Compare your curiosity and curiosity to their earlier means.", ()),
    ("Give me the two readings and tell me which is higher.", ()),
])
def test_an_entire_request_must_be_bound_to_the_instrument(message, fields):
    from core.language.baseline_request import requested_baselines

    assert requested_baselines(message, lifetime.SETTLED_AFFECT_SCHEMA.names) == fields


@pytest.mark.parametrize("count", [True, 0, 1.5, 1])
def test_partial_coverage_and_rounding_do_not_suggest_a_direction(observation, count):
    from core.self.reading_comparison import report_baselines

    row = replace(observation.comparisons[0], earlier_samples=count, observed=0.3521, earlier_mean=0.3522)
    entry = replace(observation, comparisons=(row, observation.comparisons[1]))
    reply, complete = report_baselines(("valence", "curiosity"), entry, now=entry.sampled_at)
    assert complete is (type(count) is int and count == 1)
    assert reply.startswith("My valence is -0.110, above my earlier mean of -0.220 over 200 samples.")
    if complete:
        assert "0.352, compared with my earlier mean of 0.352 over 1 sample." in reply
        assert "coincide to three decimal places" in reply
    else:
        assert "no fresh reading" in reply and "0.352" not in reply


def test_the_exposed_difference_uses_the_displayed_operands(observation, monkeypatch):
    row = replace(observation.comparisons[0], observed=0.3316, earlier_mean=0.3504)
    monkeypatch.setattr(lifetime, "settled_affect_observation", lambda: replace(observation, comparisons=(row,)))
    assert "curiosity +0.332, earlier mean +0.350 over 3,412 samples, difference -0.018" in (
        lifetime.affect_history_grounding()
    )



def test_an_instrument_cannot_resolve_two_equally_close_spellings():
    from core.language.baseline_request import requested_baselines

    message = "Your measured mater vs its earlier mean?"
    assert requested_baselines(message, ("meter", "water")) == ()
    assert requested_baselines(message, ("meter",)) == ("meter",)
    assert requested_baselines(message, ("mater", "meter")) == ("mater",)
