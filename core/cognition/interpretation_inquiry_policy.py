"""Find the least worst-case number of observations that separates given readings."""

from __future__ import annotations

from dataclasses import dataclass

from core.cognition.relational_generalization import DiscriminatingInquiry, Proposition
from core.reasoning.observation_separation import OBSERVATION_CANDIDATE_LIMIT, minimum_observation_plan

_MAX_INQUIRIES = 192


@dataclass(frozen=True, slots=True)
class InquiryPlan:
    status: str
    first_proposition: Proposition | None = None
    worst_case_observations: int | None = None
    subsets_checked: int = 0


def minimum_inquiry_plan(
    readings: tuple[str, ...], inquiries: tuple[DiscriminatingInquiry, ...],
) -> InquiryPlan:
    """Let a reading without a prediction survive either measured answer."""
    if not readings:
        return InquiryPlan("no_readings_remain")
    if len(readings) == 1:
        return InquiryPlan("one_reading_remains", worst_case_observations=0)
    if len(readings) > OBSERVATION_CANDIDATE_LIMIT or len(inquiries) > _MAX_INQUIRIES:
        return InquiryPlan("budget_exceeded")

    expected = set(readings)
    if len(expected) != len(readings):
        raise ValueError("Surviving readings must have distinct identities.")
    masks = []
    for inquiry in inquiries:
        predictions = dict(inquiry.predictions)
        if predictions.keys() != expected:
            raise ValueError("Each inquiry must describe the same surviving readings.")
        masks.append((
            sum(1 << i for i, name in enumerate(readings) if predictions[name] is not True),
            sum(1 << i for i, name in enumerate(readings) if predictions[name] is not False),
        ))

    # An empty branch means the measurement would rule out all readings.
    plan = minimum_observation_plan(len(readings), tuple(tuple(mask for mask in pair if mask) for pair in masks))
    first = inquiries[plan.first].proposition if plan.first is not None else None
    return InquiryPlan(plan.status, first, plan.worst_case_observations, plan.subsets_checked)
