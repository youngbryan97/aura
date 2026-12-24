"""Source-bound pixels received from a currently admitted sensor."""

from dataclasses import dataclass
from typing import Literal

VisualSource = Literal["screen", "camera"]


@dataclass(frozen=True, slots=True)
class CapturedVisualFrame:
    source: VisualSource
    media_type: str
    data: bytes
    captured_at: float
    surface: str
