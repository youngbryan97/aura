"""Choosing what to look at, rather than describing what arrived.

Aura's perception is receptive: a camera sends an image and something
describes it. The observations she gets are the ones that happened to arrive.
The version worth having chooses — she is unsure whether X is true, some
observations would discriminate and most would not, and she takes the one that
would.

The property that matters most is the one a salience-based system gets wrong:
an observation every hypothesis predicts identically has zero gain however
interesting it looks.
"""

from __future__ import annotations

import math

import pytest

from core.perception.expected_information_gain import (
    SETTLED_BELOW_BITS,
    CountedObservation,
    Observation,
    Recommendation,
    best,
    choose,
    choose_counted,
    entropy,
    expected_information_gain,
    posterior,
    score,
)


def test_sparse_counts_match_likelihood_ranking_and_require_complete_support():
    counts = {"a": 12, "b": 7, "c": 3}
    rows = {"present": {"a": 3, "b": 7}, "absent": {"a": 9, "c": 3}}
    likelihoods = {outcome: {key: row.get(key, 0) / count for key, count in counts.items()}
                   for outcome, row in rows.items()}
    dense = score(counts, Observation("test", likelihoods))
    sparse, missing = choose_counted(counts, [
        CountedObservation("test", rows),
        CountedObservation("missing", {"present": rows["present"]}),
    ])
    assert sparse.recommendation is dense.recommendation
    assert sparse.prior_bits == pytest.approx(dense.prior_bits)
    assert sparse.expected_bits == pytest.approx(dense.expected_bits)
    assert missing.recommendation is Recommendation.UNMODELED


def test_one_changed_count_survives_near_independence():
    size = 10**32
    half = size // 2
    observations = [
        CountedObservation("dependent", {"left": {"a": half + 1, "b": half - 1},
                                         "right": {"a": half - 1, "b": half + 1}}),
        CountedObservation("independent", {"left": {"a": half, "b": half},
                                           "right": {"a": half, "b": half}}),
    ]
    dependent, independent = choose_counted({"a": size, "b": size}, observations)
    assert dependent.expected_bits == pytest.approx(2 / (size ** 2 * math.log(2)), rel=1e-13, abs=0)
    assert dependent.recommendation is Recommendation.TAKE
    assert independent.expected_bits == 0 and independent.recommendation is Recommendation.UNINFORMATIVE


THREE_WAY = {"mug": 1 / 3, "phone": 1 / 3, "nothing": 1 / 3}

CAMERA = Observation(
    "move the camera left",
    {
        "sees_cylinder": {"mug": 0.9, "phone": 0.05, "nothing": 0.02},
        "sees_flat": {"mug": 0.05, "phone": 0.9, "nothing": 0.02},
        "sees_bare": {"mug": 0.05, "phone": 0.05, "nothing": 0.96},
    },
    cost=0.1,
)
TEMPERATURE = Observation(
    "check the room temperature",
    {
        "warm": {"mug": 0.5, "phone": 0.5, "nothing": 0.5},
        "cool": {"mug": 0.5, "phone": 0.5, "nothing": 0.5},
    },
    cost=0.01,
)
SCAN = Observation(
    "take a full 3D scan",
    {
        "sees_cylinder": {"mug": 0.99, "phone": 0.005, "nothing": 0.005},
        "sees_flat": {"mug": 0.005, "phone": 0.99, "nothing": 0.005},
        "sees_bare": {"mug": 0.005, "phone": 0.005, "nothing": 0.99},
    },
    cost=5.0,
)


# ── the arithmetic ───────────────────────────────────────────────────────


def test_entropy_is_zero_when_one_hypothesis_has_the_mass():
    assert entropy({"a": 1.0, "b": 0.0}) == pytest.approx(0.0, abs=1e-6)


def test_entropy_is_maximal_when_nothing_is_known():
    assert entropy({"a": 0.5, "b": 0.5}) == pytest.approx(1.0)
    assert entropy(THREE_WAY) == pytest.approx(1.585, abs=0.01)


def test_a_posterior_moves_toward_what_the_outcome_favours():
    after = posterior({"a": 0.5, "b": 0.5}, {"a": 0.9, "b": 0.1})
    assert after["a"] > 0.8


def test_no_hypothesis_is_ever_driven_to_exactly_zero():
    """One that cannot be revived by evidence is not a belief state."""
    after = posterior({"a": 0.5, "b": 0.5}, {"a": 1.0, "b": 0.0})
    assert after["b"] > 0.0


# ── the property a salience-based system gets wrong ──────────────────────


def test_an_observation_every_hypothesis_predicts_alike_gains_nothing():
    assert expected_information_gain(THREE_WAY, TEMPERATURE) == pytest.approx(0.0, abs=1e-9)
    assert score(THREE_WAY, TEMPERATURE).recommendation is Recommendation.UNINFORMATIVE


def test_a_discriminating_observation_gains_most_of_the_entropy():
    gain = expected_information_gain(THREE_WAY, CAMERA)
    assert gain > 1.0
    assert gain < entropy(THREE_WAY)


def test_a_more_precise_instrument_gains_more():
    assert expected_information_gain(THREE_WAY, SCAN) > expected_information_gain(
        THREE_WAY, CAMERA
    )


# ── gain is not worth ────────────────────────────────────────────────────


def test_an_observation_that_settles_it_and_costs_too_much_is_refused():
    verdict = score(THREE_WAY, SCAN)
    assert verdict.expected_bits > 1.4
    assert verdict.recommendation is Recommendation.TOO_EXPENSIVE


def test_the_same_observation_flips_on_what_the_question_is_worth():
    assert score(THREE_WAY, SCAN, value_per_bit=1.0).recommendation is (
        Recommendation.TOO_EXPENSIVE
    )
    assert score(THREE_WAY, SCAN, value_per_bit=100.0).recommendation is (
        Recommendation.TAKE
    )


def test_the_best_observation_is_the_one_worth_most_not_the_one_that_gains_most():
    chosen = best(THREE_WAY, [CAMERA, TEMPERATURE, SCAN])
    assert chosen.observation == "move the camera left"
    assert expected_information_gain(THREE_WAY, SCAN) > chosen.expected_bits


# ── settled ──────────────────────────────────────────────────────────────


def test_a_settled_question_is_not_worth_looking_at():
    settled = {"mug": 0.9999, "phone": 5e-5, "nothing": 5e-5}
    assert entropy(settled) < SETTLED_BELOW_BITS
    assert score(settled, CAMERA).recommendation is Recommendation.SETTLED


def test_settled_is_reachable_and_distinct_from_uninformative():
    """It was unreachable: the noise floor was reused for a real question, and
    a belief at 99.9999% still carries more entropy than floating-point error."""
    nearly = {"x": 0.999, "y": 0.001}
    assert entropy(nearly) < SETTLED_BELOW_BITS
    assert score(nearly, CAMERA).recommendation is Recommendation.SETTLED
    assert score(THREE_WAY, TEMPERATURE).recommendation is Recommendation.UNINFORMATIVE


def test_nothing_worth_looking_at_returns_none():
    assert best(THREE_WAY, [TEMPERATURE]) is None
    assert best(THREE_WAY, []) is None


# ── ranking hygiene ──────────────────────────────────────────────────────


def test_the_ranking_does_not_depend_on_the_order_they_were_written_down():
    forward = [s.observation for s in choose(THREE_WAY, [CAMERA, TEMPERATURE, SCAN])]
    backward = [s.observation for s in choose(THREE_WAY, [SCAN, TEMPERATURE, CAMERA])]
    assert forward == backward


def test_every_recommendation_reports_why():
    for candidate in choose(THREE_WAY, [CAMERA, TEMPERATURE, SCAN]):
        assert candidate.because


def test_partial_likelihoods_and_no_outcomes_do_not_make_an_informative_probe():
    for probe in (
        Observation("no readings", {}),
        Observation("missing hypothesis", {"yes": {"a": 1.0}}),
        Observation("missing mass", {"yes": {"a": 0.7, "b": 0.0}, "no": {"a": 0.0, "b": 1.0}}),
    ):
        result = score({"a": 0.5, "b": 0.5}, probe)
        assert result.expected_bits == 0.0
        assert result.recommendation is Recommendation.UNMODELED


def test_proved_outcomes_can_eliminate_worlds_and_can_refute_the_instrument_model():
    prior = {"a": 1.0, "b": 1.0, "refuted": 0.0}
    test = Observation("exact computation", {
        "yes": {"a": 1.0, "b": 0.0},
        "no": {"a": 0.0, "b": 1.0},
    })

    assert expected_information_gain(prior, test) == 1.0
    after = posterior(prior, test.likelihoods["yes"], exact=True)
    assert after == {"a": 1.0, "b": 0.0, "refuted": 0.0}
    with pytest.raises(ValueError, match="contradicts"):
        posterior(after, test.likelihoods["no"], exact=True)


@pytest.mark.parametrize("invalid", [None, "0.5", True, float("nan")])
def test_malformed_sensor_likelihood_never_schedules_an_observation(invalid):
    obs = Observation("sensor", {"yes": {"a": invalid, "b": 0.0}, "no": {"a": 0.5, "b": 1.0}})
    assert score({"a": 0.5, "b": 0.5}, obs).recommendation is Recommendation.UNMODELED


def test_exact_conditioning_can_use_a_shared_subnormal_likelihood():
    tiny = 5e-324
    result = posterior({"a": 1, "b": 1, "c": 1}, {"a": tiny, "b": tiny, "c": 0}, exact=True)
    assert result == {"a": 0.5, "b": 0.5, "c": 0.0}


def test_exact_conditioning_retains_rare_worlds_after_the_dominant_world_is_refuted():
    prior = {"dominant": 1e300, "rare-east": 1e-300, "rare-west": 1e-300}
    likelihoods = {"dominant": 0.0, "rare-east": 0.2, "rare-west": 0.8}
    assert posterior(prior, likelihoods, exact=True) == pytest.approx(likelihoods)
    with pytest.raises(ValueError, match="every live hypothesis"):
        posterior(prior, {"dominant": 0.0, "rare-west": 0.8}, exact=True)


def test_exact_conditioning_scales_joint_mass_before_multiplication_can_underflow():
    prior = {"common": 1.0, "a": 1e-320, "b": 1e-318}
    likelihoods = {"common": 0.0, "a": 1.0, "b": 1e-6}
    after = posterior(prior, likelihoods, exact=True)
    assert after["common"] == 0.0
    assert after["b"] / after["a"] == pytest.approx((prior["b"] / prior["a"]) * likelihoods["b"])
    assert sum(after.values()) == pytest.approx(1.0)
