"""Report the exact arithmetic backend's measured scale, and bound factorial output."""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from core.runtime.chat_delivery_journal import canonical_request_hash

_REACH = re.compile(
    r"(?:what(?:['’]?s| is)\s+the\s+(?:largest|biggest)\s+(?:number|integer)\s+"
    r"(?:you can|can you)\s+(?:enumerate|represent|calculate|compute|handle)"
    r"|how (?:large|big) (?:a|an) (?:number|integer) can you (?:enumerate|represent|calculate|compute|handle))"
    r"[.!?]?", re.IGNORECASE,
)
_FACTORIAL = re.compile(
    r"(?:calculate|compute|evaluate|what(?:['’]?s| is))\s+"
    r"(?:\(\s*10\s*(?:\^|\*\*)\s*(?P<grouped>[0-9]{1,3})\s*\)\s*!"
    r"|factorial\s*\(\s*10\s*(?:\^|\*\*)\s*(?P<argument>[0-9]{1,3})\s*\))"
    r"[.!?]?", re.IGNORECASE,
)


class NumericScale(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    operation: Literal["backend_scale", "power_of_ten_factorial"]
    exponent: int | None = Field(default=None, ge=0, le=999)

    @model_validator(mode="after")
    def _condition(self) -> NumericScale:
        if (self.exponent is None) != (self.operation == "backend_scale"):
            raise ValueError("Give an exponent only for a factorial request.")
        return self


def read_numeric_scale_request(said: str) -> dict | None:
    if len(said) > 160:
        return None
    if _REACH.fullmatch(said.strip()):
        return {"operation": "backend_scale"}
    if match := _FACTORIAL.fullmatch(said.strip()):
        return {"operation": "power_of_ten_factorial", "exponent": int(match["grouped"] or match["argument"])}
    return None


def check_numeric_scale(spec: NumericScale) -> dict:
    from core.reasoning.read_as_mathematics import digits_allowed, read_expression

    limit = digits_allowed()
    data = {
        "schema": "aura.numeric_scale.v1", "operation": spec.operation,
        "backend": "exact integer and symbolic arithmetic", "decimal_budget_digits": limit,
    }
    if spec.exponent is None:
        exponent = min(512, limit - 2)
        value = int(read_expression(f"10**{exponent}+1"))
        difference = value - 10**exponent
        if difference != 1:
            raise ArithmeticError("The exact backend did not preserve the unit increment.")
        data.update(status="proved", example_exponent=exponent, example_decimal_digits=len(str(value)), exact_difference=difference)
    else:
        exponent = spec.exponent
        n = 10**exponent
        # For n = 10^k, k > 0, the last n/2 factors are each at least
        # 10^(k - 1). This is an integer lower bound, with no float conversion.
        lower = (n // 2) * max(0, exponent - 1) + 1
        data.update(exponent=exponent, digits_at_least=str(lower))
        if lower > limit:
            data.update(status="unresolved", materialization="exceeds_decimal_budget", bound_verified=True)
        else:
            from core.reasoning.read_as_mathematics import TooLargeError

            try:
                value = str(read_expression(f"factorial({n})"))
            except TooLargeError:
                data.update(status="unresolved", materialization="declined_by_backend")
            else:
                data.update(status="proved", materialization="exact", digits=len(value), value=value)
    return {**data, "receipt_sha256": canonical_request_hash(data)}
