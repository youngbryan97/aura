"""core/perception/expected_information_gain.py — deciding what to look at.

Aura's perception is receptive: a camera sends an image and something
describes it. The observations she gets are the ones that happened to arrive.

The version worth having chooses. She is unsure whether X is true; some
observations would discriminate between the possibilities and most would not;
she takes the one that would. That is active sensing, and it is the difference
between a system that has senses and one that uses them.

The quantity is expected information gain — how much the entropy over her
hypotheses would fall, averaged over what the observation might return. It is
computable from three things she already has: a hypothesis set with
probabilities (``core/perception/belief_state.py`` keeps them), a model of
what each observation would show under each hypothesis, and the cost of
making it.

Two properties matter more than the arithmetic.

**An observation that cannot discriminate has zero gain however interesting it
looks.** If every hypothesis predicts the same reading, taking it changes
nothing, and a system that scores observations by salience rather than by
discrimination will keep taking it.

**Gain is not worth.** An observation that would settle the question and costs
more than the question is worth should not be made, which is the same
subtraction :mod:`core.cognition.value_of_computation` does for thinking. The
two are the same decision about different resources, and both come back
"already settled" when nothing further could change the answer.
"""

from __future__ import annotations

import logging
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from numbers import Real
from typing import Any

logger = logging.getLogger("Aura.Perception.EIG")

#: Default noise allowance for the legacy soft posterior. Declared
#: predictive models are scored using their supplied probabilities.
EPSILON = 1e-9

#: Bits of expected gain below which an observation is not discriminating.
#: Small rather than zero: floating-point noise on a non-discriminating
#: observation is not information.
MIN_INFORMATIVE_BITS = 1e-6

#: Entropy below which the question is settled and no observation is worth
#: making. A different quantity from the one above and it needs its own
#: number: reusing the noise floor here made SETTLED unreachable, because a
#: belief at 99.9999% still carries more entropy than floating-point error.
#: 0.02 bits is about 99.8% on one hypothesis.
SETTLED_BELOW_BITS = 0.02


class Recommendation(StrEnum):
    """What to do about an observation."""

    #: It discriminates and is worth what it costs.
    TAKE = "take"
    #: It discriminates and costs more than the question is worth.
    TOO_EXPENSIVE = "too_expensive"
    #: Every hypothesis predicts the same thing. Taking it changes nothing.
    UNINFORMATIVE = "uninformative"
    #: There is no probability distribution for at least one live hypothesis.
    UNMODELED = "unmodeled"
    #: There is nothing left to be unsure about.
    SETTLED = "settled"


@dataclass(frozen=True)
class Observation:
    """Something she could do, and what it would show.

    ``likelihoods[outcome][hypothesis]`` is how likely that outcome is if that
    hypothesis is true. This is the model of the instrument, and writing it
    down is most of the work — an observation nobody can say that much about
    cannot be scored, which is a better answer than scoring it anyway.
    """

    name: str
    likelihoods: Mapping[str, Mapping[str, float]]
    #: What making it costs, in the same unit as the value of the question.
    cost: float = 0.0
    description: str = ""

    @property
    def outcomes(self) -> tuple[str, ...]:
        return tuple(sorted(self.likelihoods))

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "outcomes": list(self.outcomes),
            "cost": self.cost,
            "description": self.description,
        }


@dataclass(frozen=True)
class Score:
    """What one observation is worth, and whether to make it."""

    observation: str
    #: Bits the entropy would fall by, averaged over what it might show.
    expected_bits: float
    #: Entropy over the hypotheses now.
    prior_bits: float
    cost: float
    value: float
    recommendation: Recommendation
    because: str

    @property
    def take(self) -> bool:
        return self.recommendation is Recommendation.TAKE

    def to_dict(self) -> dict[str, Any]:
        return {
            "observation": self.observation,
            "expected_bits": round(self.expected_bits, 5),
            "prior_bits": round(self.prior_bits, 5),
            "cost": round(self.cost, 5),
            "value": round(self.value, 5),
            "recommendation": str(self.recommendation),
            "take": self.take,
            "because": self.because,
        }


@dataclass(frozen=True, slots=True)
class CountedObservation:
    """Exact joint multiplicities, stored only where the count is positive."""

    name: str
    counts: Mapping[str, Mapping[str, int]]
    cost: float = 0.0


def _log_ratio(numerator: int, denominator: int) -> float:
    """Return log2 of a positive rational, retaining differences near one."""
    if denominator <= 2 * numerator <= 4 * denominator:
        return math.log1p((numerator - denominator) / denominator) / math.log(2)
    return math.log2(numerator) - math.log2(denominator)


def _counted_gain(prior: Mapping[str, int], population: int, observation: CountedObservation) -> float | None:
    accounted: Counter[str] = Counter()
    contributions = []
    for row in observation.counts.values():
        if not row or any(key not in prior or type(count) is not int or count <= 0 for key, count in row.items()):
            return None
        outcome = sum(row.values())
        for hypothesis, count in row.items():
            accounted[hypothesis] += count
            # I(H; O) sums the observed mass times its log ratio to
            # independent mass. Unrepresented pairs contribute zero.
            contributions.append((count / population) * _log_ratio(count * population, prior[hypothesis] * outcome))
    if accounted != prior:
        return None
    return max(0.0, math.fsum(contributions))


def _masses(weights: Mapping[str, float]) -> dict[str, float]:
    masses = {key: float(value) for key, value in weights.items()}
    if any(not math.isfinite(value) or value < 0.0 for value in masses.values()):
        raise ValueError("hypothesis mass must be finite and nonnegative")
    return masses


def _normalise(weights: Mapping[str, float], *, floor: float = 0.0) -> dict[str, float]:
    masses = {key: max(floor, value) for key, value in _masses(weights).items()}
    scale = max(masses.values(), default=0.0)
    if not scale:
        return {}
    scaled = {key: value / scale for key, value in masses.items()}
    total = math.fsum(scaled.values())
    return {key: value / total for key, value in scaled.items()}


def _entropy(probabilities: Mapping[str, float]) -> float:
    return -math.fsum(p * math.log2(p) for p in probabilities.values() if p > 0.0)


def entropy(beliefs: Mapping[str, float]) -> float:
    """Shannon entropy in bits. Zero when one hypothesis has all the mass."""
    return _entropy(_normalise(beliefs))


def _probability(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not 0 <= value <= 1:
        raise ValueError("likelihood must be a finite probability")
    return float(value)


def posterior(
    beliefs: Mapping[str, float], likelihoods: Mapping[str, float], *, exact: bool = False,
) -> dict[str, float]:
    """Condition on a reading. An exact contradiction requires revisiting the model."""
    if exact:
        return _exact_posterior(beliefs, likelihoods)
    prior = _normalise(beliefs, floor=EPSILON)
    weights = {key: p * max(EPSILON, _probability(likelihoods.get(key, EPSILON))) for key, p in prior.items()}
    return _normalise(weights, floor=EPSILON)


def _exact_posterior(
    beliefs: Mapping[str, float], likelihoods: Mapping[str, float],
) -> dict[str, float]:
    masses = _masses(beliefs)
    if any(mass > 0 and key not in likelihoods for key, mass in masses.items()):
        raise ValueError("exact conditioning needs every live hypothesis's likelihood")
    # Scale the products together after conditioning. Dividing the prior or
    # multiplying distinct subnormal weights first can erase surviving support.
    products: dict[str, tuple[float, int]] = {}
    for key, mass in masses.items():
        likelihood = _probability(likelihoods.get(key, 0.0))
        if mass > 0.0 and likelihood > 0.0:
            left, left_power = math.frexp(mass)
            right, right_power = math.frexp(likelihood)
            products[key] = left * right, left_power + right_power
    if not products:
        raise ValueError("observed result contradicts every live hypothesis")
    scale = max(power for _, power in products.values())
    total = math.fsum(math.ldexp(value, power - scale) for value, power in products.values())
    weights = dict.fromkeys(masses, 0.0)
    weights.update({key: math.ldexp(value / total, power - scale) for key, (value, power) in products.items()})
    return weights


def _modeled_gain(prior: Mapping[str, float], observation: Observation) -> float | None:
    live = {key: value for key, value in prior.items() if value > 0.0}
    if not live or not observation.likelihoods:
        return None
    by_outcome = []
    for likelihoods in observation.likelihoods.values():
        if not isinstance(likelihoods, Mapping) or not live.keys() <= likelihoods.keys():
            return None
        try:
            by_outcome.append({key: _probability(likelihoods[key]) for key in live})
        except ValueError:
            return None
    if any(not math.isclose(math.fsum(row[key] for row in by_outcome), 1.0, rel_tol=1e-12)
           for key in live):
        return None
    expected_after = 0.0
    for likelihoods in by_outcome:
        joint = {key: prior[key] * likelihoods[key] for key in live}
        marginal = math.fsum(joint.values())
        if marginal:
            expected_after += marginal * _entropy({key: value / marginal for key, value in joint.items()})
    return max(0.0, _entropy(prior) - expected_after)


def expected_information_gain(beliefs: Mapping[str, float], observation: Observation) -> float:
    """Return the information gain established by a complete likelihood model."""
    modeled = _modeled_gain(_normalise(beliefs), observation)
    return 0.0 if modeled is None else modeled


def score(
    beliefs: Mapping[str, float],
    observation: Observation,
    *,
    value_per_bit: float = 1.0,
) -> Score:
    """What this observation is worth, and whether to make it."""
    prior = _normalise(beliefs)
    return _score_gain(observation.name, observation.cost, _entropy(prior), _modeled_gain(prior, observation),
                       has_prior=bool(prior), value_per_bit=value_per_bit)


def _score_gain(
    name: str, cost: float, prior_bits: float, modeled: float | None, *,
    has_prior: bool, value_per_bit: float,
) -> Score:
    gain = 0.0 if modeled is None else modeled
    value = gain * float(value_per_bit) - float(cost)

    if has_prior and prior_bits <= SETTLED_BELOW_BITS:
        return Score(
            observation=name,
            expected_bits=gain,
            prior_bits=prior_bits,
            cost=cost,
            value=value,
            recommendation=Recommendation.SETTLED,
            because=(
                f"{prior_bits:.4f} bits of uncertainty is under the "
                f"{SETTLED_BELOW_BITS} that would make looking worthwhile"
            ),
        )
    if modeled is None:
        return Score(
            observation=name,
            expected_bits=0.0,
            prior_bits=prior_bits,
            cost=cost,
            value=value,
            recommendation=Recommendation.UNMODELED,
            because="The observation has no complete likelihood for the live hypotheses.",
        )
    if gain <= MIN_INFORMATIVE_BITS:
        return Score(
            observation=name,
            expected_bits=gain,
            prior_bits=prior_bits,
            cost=cost,
            value=value,
            recommendation=Recommendation.UNINFORMATIVE,
            because=f"the expected change is at most {MIN_INFORMATIVE_BITS} bits",
        )
    if value <= 0.0:
        return Score(
            observation=name,
            expected_bits=gain,
            prior_bits=prior_bits,
            cost=cost,
            value=value,
            recommendation=Recommendation.TOO_EXPENSIVE,
            because=(
                f"{gain:.3f} bits at {value_per_bit:.3f} a bit does not repay "
                f"{cost:.3f}"
            ),
        )
    return Score(
        observation=name,
        expected_bits=gain,
        prior_bits=prior_bits,
        cost=cost,
        value=value,
        recommendation=Recommendation.TAKE,
        because=(
            f"it would cut {gain:.3f} of {prior_bits:.3f} bits, which repays "
            f"{cost:.3f}"
        ),
    )


def choose(
    beliefs: Mapping[str, float],
    observations: Sequence[Observation],
    *,
    value_per_bit: float = 1.0,
) -> tuple[Score, ...]:
    """Rank what she could look at, best first.

    Ties break by name rather than by list order, so the choice does not
    depend on which observation somebody happened to write down first.
    """
    return _rank_scores([score(beliefs, o, value_per_bit=value_per_bit) for o in observations])


def choose_counted(
    hypotheses: Mapping[str, int], observations: Sequence[CountedObservation], *,
    value_per_bit: float = 1.0,
) -> tuple[Score, ...]:
    """Rank complete observed supports without converting counts to a dense probability table."""
    if not hypotheses or any(type(count) is not int or count <= 0 for count in hypotheses.values()):
        raise ValueError("each retained hypothesis needs a positive integer count")
    population = sum(hypotheses.values())
    prior_bits = math.fsum((count / population) * _log_ratio(population, count) for count in hypotheses.values())
    return _rank_scores([
        _score_gain(observation.name, observation.cost, prior_bits, _counted_gain(hypotheses, population, observation),
                    has_prior=True, value_per_bit=value_per_bit)
        for observation in observations
    ])


def _rank_scores(scored: list[Score]) -> tuple[Score, ...]:
    return tuple(sorted(scored, key=lambda item: (-item.value, -item.expected_bits, item.observation)))


def best(
    beliefs: Mapping[str, float],
    observations: Sequence[Observation],
    *,
    value_per_bit: float = 1.0,
) -> Score | None:
    """The one worth making, or None. None is a real answer."""
    for candidate in choose(beliefs, observations, value_per_bit=value_per_bit):
        if candidate.take:
            return candidate
    return None


__all__ = [
    "EPSILON",
    "MIN_INFORMATIVE_BITS",
    "SETTLED_BELOW_BITS",
    "CountedObservation",
    "Observation",
    "Recommendation",
    "Score",
    "best",
    "choose",
    "choose_counted",
    "entropy",
    "expected_information_gain",
    "posterior",
]
