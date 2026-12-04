"""Actual token counts compared with the serving worker's enforced budget."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction


@dataclass(frozen=True, slots=True)
class ContextBudgetUsage:
    request_id: str
    requested_tokens: int
    admitted_tokens: int
    reserved_tokens: int
    limit: int

    def __post_init__(self) -> None:
        counts = (self.requested_tokens, self.admitted_tokens, self.reserved_tokens, self.limit)
        if (
            not isinstance(self.request_id, str) or not self.request_id
            or any(type(count) is not int or count < 0 for count in counts)
            or self.limit <= 0 or self.admitted_tokens + self.reserved_tokens > self.limit
        ):
            raise ValueError("invalid context admission observation")

    @property
    def demand(self) -> Fraction:
        return Fraction(self.requested_tokens + self.reserved_tokens, self.limit)

    @property
    def reduced_to_fit(self) -> bool:
        return self.demand > 1 and self.admitted_tokens < self.requested_tokens
