"""A scoped exact address in a finite position space."""
from __future__ import annotations

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

PositionNumber = Annotated[str, Field(max_length=17_410, pattern=r"^(?:[0-9]+|0x[0-9a-f]+)$")]


class FloorPositionAddress(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    numerator: PositionNumber
    denominator: PositionNumber
    scope_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
