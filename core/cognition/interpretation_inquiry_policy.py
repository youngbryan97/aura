"""Find the least worst-case number of observations that separates given readings."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache

from core.cognition.relational_generalization import DiscriminatingInquiry, Proposition

_MAX_READINGS = 12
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
    """Exact minimax over surviving readings and scoped Boolean observations.

    An unconstrained reading survives either result. A question that can
    leave the entire set alive cannot improve the worst case. Since all
    useful branches shrink the set, the remaining readings suffice to
    memoize the optimal continuation, without tracking question history.
    """
    if not readings:
        return InquiryPlan("no_readings_remain")
    if len(readings) == 1:
        return InquiryPlan("one_reading_remains", worst_case_observations=0)
    if len(readings) > _MAX_READINGS or len(inquiries) > _MAX_INQUIRIES:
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

    unresolved = len(readings) + 1

    @cache
    def solve(remaining: int) -> tuple[int, int | None]:
        if remaining.bit_count() <= 1:
            return 0, None
        best, first = unresolved, None
        lower_bound = (remaining.bit_count() - 1).bit_length()
        for index, (false_mask, true_mask) in enumerate(masks):
            after_false, after_true = remaining & false_mask, remaining & true_mask
            if after_false == remaining or after_true == remaining:
                continue
            depth = 1 + max(solve(after_false)[0], solve(after_true)[0])
            if depth < best:
                best, first = depth, index
                if best == lower_bound:
                    break
        return best, first

    worst_case, chosen = solve((1 << len(readings)) - 1)
    checked = solve.cache_info().currsize
    if chosen is None:
        return InquiryPlan("unresolved", subsets_checked=checked)
    return InquiryPlan("bounded_strategy", inquiries[chosen].proposition, worst_case, checked)
