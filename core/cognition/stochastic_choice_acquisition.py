"""Choose experiments and retain bounded evidence about competing stochastic choices."""

from __future__ import annotations

import random
from collections.abc import Callable, Sequence
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field

from core.cognition.how_sure_she_is import confidence_half_width
from core.runtime.chat_delivery_journal import canonical_request_hash


ChoiceName = Annotated[str, Field(min_length=1, max_length=96)]


class StochasticChoiceWorld(BaseModel):
    """An isolated Bernoulli simulator with reset trials and named offers."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    success_per_10000: dict[ChoiceName, Annotated[int, Field(ge=0, le=10_000)]] = Field(min_length=2, max_length=16)
    seed: int = Field(ge=0, lt=1 << 64)
    trials_per_choice: int = Field(default=128, ge=1, le=256)
    confidence: float = Field(default=0.95, ge=0.80, le=0.99)


def acquire_stochastic_choice(
    offered: Sequence[str],
    try_choice: Callable[[str], bool | None],
    *, trials_per_choice: int, confidence: float,
) -> dict[str, Any]:
    """Learn a preference from reset trials with stationary independent outcomes.

    The trial owner determines success at the same objective for every choice.
    Missing readings stop acquisition. The confidence budget covers all choices
    and all scheduled looks, including looks after which a choice was retired.
    """
    choices = tuple(sorted(set(offered)))
    if (not 2 <= len(choices) <= 16 or len(choices) != len(offered)
            or any(not item.strip() or len(item) > 96 for item in choices)
            or not 1 <= trials_per_choice <= 256 or not 0.80 <= confidence <= 0.99):
        raise ValueError("invalid choices or statistical trial budget")
    confidence_at_each_look = 1 - (1 - confidence) / (trials_per_choice * len(choices))
    trials: dict[str, list[bool]] = {name: [] for name in choices}
    successes = dict.fromkeys(choices, 0)
    bounds = {name: (0.0, 1.0) for name in choices}
    remaining = choices
    selection = None
    reason = "trial_budget"
    missing = inconsistent = None
    for count in range(1, trials_per_choice + 1):
        error = confidence_half_width(count, sure=confidence_at_each_look)
        for name in remaining:
            outcome = try_choice(name)
            if type(outcome) is not bool:
                missing = name
                break
            trials[name].append(outcome)
            successes[name] += outcome
            mean = successes[name] / count
            lower, upper = bounds[name]
            narrowed = max(lower, mean - error), min(upper, mean + error)
            if narrowed[0] > narrowed[1]:
                inconsistent = name
                break
            bounds[name] = narrowed
        if missing is not None:
            reason = "outcome_unavailable"
            break
        if inconsistent is not None:
            reason = "inconsistent_trial_intervals"
            break
        best_lower = max(bounds[name][0] for name in remaining)
        remaining = tuple(name for name in remaining if bounds[name][1] >= best_lower)
        if len(remaining) == 1:
            reason = "intervals_separated"
            selection, = remaining
            break
    body = {
        "schema": "aura.stochastic_choice_acquisition.v1",
        "status": "supported" if selection else "unresolved",
        "termination": reason,
        "selected": selection,
        "unobserved_choice": missing,
        "inconsistent_choice": inconsistent,
        "remaining": remaining,
        "simultaneous_confidence": confidence,
        "trials_per_choice_budget": trials_per_choice,
        "trials": trials,
        "success_intervals": bounds,
    }
    return {**body, "receipt_sha256": canonical_request_hash(body)}


def explore_stochastic_snapshot(spec: StochasticChoiceWorld) -> dict[str, Any]:
    """Expose named controls and success observations from a reset simulator."""
    rng = random.Random(spec.seed)
    rates = spec.success_per_10000

    def try_choice(name: str) -> bool:
        return rng.randrange(10_000) < rates[name]

    result = acquire_stochastic_choice(tuple(rates), try_choice, trials_per_choice=spec.trials_per_choice,
                                       confidence=spec.confidence)
    body = {name: value for name, value in result.items() if name != "receipt_sha256"}
    body.update(observation_source="resettable_bernoulli_simulator",
                simulator_sha256=canonical_request_hash(spec.model_dump(mode="json")))
    return {**body, "receipt_sha256": canonical_request_hash(body)}
