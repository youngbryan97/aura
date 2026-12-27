"""Exact calculations on short integer series, with a second check of each result."""

from __future__ import annotations

from itertools import accumulate, pairwise
from typing import Any, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from core.skills.base_skill import BaseSkill


class Readings(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    readings: list[int] = Field(min_length=1, max_length=64, description="Readings")

    @field_validator("*")
    @classmethod
    def small_integers(cls, values: list[int]) -> list[int]:
        if any(abs(value) > 10**12 for value in values):
            raise ValueError("Each input must have a magnitude at most 10^12.")
        return values


class Adjacent(Readings):
    readings: list[int] = Field(min_length=2, max_length=64, description="Readings")


class Weighted(Readings):
    weights: list[int] = Field(min_length=1, max_length=64, description="Weights")

    @model_validator(mode="after")
    def same_length(self) -> Self:
        if len(self.weights) != len(self.readings):
            raise ValueError("Every reading needs exactly one weight.")
        return self


class SeriesResult(BaseModel):
    values: list[int] = Field(min_length=1, max_length=64)


class SumResult(BaseModel):
    total: int


class ChangeProfileResult(BaseModel):
    changes: list[int] = Field(min_length=1, max_length=63)
    net_change: int


class ChangeProfile(BaseSkill):
    """Adjacent changes and the net change across the same readings."""

    name = "change_profile"
    description = "Compute a change profile."
    effect_scope = "pure_compute"
    input_model = Adjacent
    result_model = ChangeProfileResult
    result_schema = ChangeProfileResult.model_json_schema()

    async def execute(self, params: Any, context: dict[str, Any]) -> dict[str, Any]:
        readings = self.given(params).readings
        changes = [after - before for before, after in pairwise(readings)]
        net = readings[-1] - readings[0]
        verified = sum(changes) == net and list(accumulate(changes, initial=readings[0])) == readings
        return {"ok": verified, "effect_verified": verified, "changes": changes, "net_change": net}


class ConsecutiveDifferences(BaseSkill):
    """Each change runs from the preceding reading to the following one."""

    name = "consecutive_differences"
    description = "Compute consecutive differences."
    effect_scope = "pure_compute"
    input_model = Adjacent
    result_model = SeriesResult
    result_schema = SeriesResult.model_json_schema()

    async def execute(self, params: Any, context: dict[str, Any]) -> dict[str, Any]:
        readings = self.given(params).readings
        changes = [after - before for before, after in pairwise(readings)]
        verified = list(accumulate(changes, initial=readings[0])) == readings
        return {"ok": verified, "effect_verified": verified, "values": changes}


class CumulativeTotals(BaseSkill):
    """One prefix sum per reading, starting at zero."""

    name = "cumulative_totals"
    description = "Compute cumulative totals."
    effect_scope = "pure_compute"
    input_model = Readings
    result_model = SeriesResult
    result_schema = SeriesResult.model_json_schema()

    async def execute(self, params: Any, context: dict[str, Any]) -> dict[str, Any]:
        readings = self.given(params).readings
        totals = list(accumulate(readings))
        verified = [b - a for a, b in pairwise([0, *totals])] == readings
        return {"ok": verified, "effect_verified": verified, "values": totals}


class WeightedSum(BaseSkill):
    """An exact dot product. The check uses the polarization identity."""

    name = "weighted_sum"
    description = "Compute a weighted sum."
    effect_scope = "pure_compute"
    input_model = Weighted
    result_model = SumResult
    result_schema = SumResult.model_json_schema()

    async def execute(self, params: Any, context: dict[str, Any]) -> dict[str, Any]:
        data = self.given(params)
        pairs = list(zip(data.readings, data.weights, strict=True))
        total = sum(x * w for x, w in pairs)
        verified = 4 * total == sum((x + w) ** 2 - (x - w) ** 2 for x, w in pairs)
        return {"ok": verified, "effect_verified": verified, "total": total}
